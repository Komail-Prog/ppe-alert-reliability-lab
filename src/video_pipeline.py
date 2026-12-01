
import argparse
import csv
from collections import Counter
from dataclasses import asdict
from math import floor, ceil
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from src.association import (
    association_candidates,
    select_person,
)
from src.spatial_validation import (
    associate_objects,
    classify_persons,
)
from src.track_state import TrackStateManager
from src.temporal_validation import record_observation
from src.event_manager import EventManager
from src.crop_cache import (
    should_run_crop,
    update_crop_cache,
    resolve_observation,
)


# Configuration

MODEL_PATH = "models/buildvision-hazards-v0.3.onnx"
TRACKER_CONFIG = "configs/bytetrack_T02.yaml"

PERSON = 0
HARDHAT = 1
NO_HARDHAT = 2

FULL_PPE_CONF = 0.25
CROP_HARDHAT_CONF = 0.40
CROP_NO_HARDHAT_CONF = 0.25

CROP_PADDING = 0.10
CROP_COOLDOWN = 0.4
MIN_IOA = 0.5

TRACK_TIMEOUT = 5.0

VIOLATION_WINDOW = 2.0
VIOLATION_THRESHOLD = 0.8

RECOVERY_WINDOW = 3.0
RECOVERY_THRESHOLD = 0.8

STATUSES = [
    "compliant",
    "violation",
    "unknown"
]

MODES = ["V-B0", "V-B1", "V-E1"]


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        required=True
    )

    parser.add_argument(
        "--mode",
        choices=MODES,
        required=True
    )

    return parser.parse_args()


def draw_detection(frame, bbox, label, color):

    x1, y1, x2, y2 = map(int, bbox)

    cv2.rectangle(
        frame, (x1, y1), (x2, y2), color, 2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


def classify_baseline(
    persons,
    hardhats,
    no_hardhats
):

    # Common compliance evidence for recovery.
    helmet_evidence = associate_objects(
        persons,
        hardhats,
        min_ioa=MIN_IOA
    )

    violation_evidence = set()

    # Direct no-hardhat detection.
    # Full person box association, without head validation.
    for box in no_hardhats:

        candidates = association_candidates(
            box,
            persons,
            use_head=False
        )

        person_id = select_person(
            candidates,
            min_ioa=MIN_IOA,
            use_distance=False
        )

        if person_id is not None:
            violation_evidence.add(person_id)

    statuses = {}

    for person in persons:

        person_id = person["person_id"]

        if person_id in violation_evidence:
            statuses[person_id] = "violation"

        elif person_id in helmet_evidence:
            statuses[person_id] = "compliant"

        else:
            statuses[person_id] = "unknown"

    return statuses


def get_full_statuses(
    mode,
    persons,
    hardhats,
    no_hardhats
):

    if mode == "V-B0":

        return classify_baseline(
            persons,
            hardhats,
            no_hardhats
        )

    return classify_persons(
        persons,
        hardhats,
        no_hardhats,
        min_ioa=MIN_IOA
    )


def run_crop(model, frame, person, persons):

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = person["bbox"]

    pad_x = (x2 - x1) * CROP_PADDING
    pad_y = (y2 - y1) * CROP_PADDING

    cx1 = max(0, floor(x1 - pad_x))
    cy1 = max(0, floor(y1 - pad_y))

    cx2 = min(width, ceil(x2 + pad_x))
    cy2 = min(height, ceil(y2 + pad_y))

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop = frame[cy1:cy2, cx1:cx2]

    result = model.predict(
        crop,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        max_det=300,
        classes=[HARDHAT, NO_HARDHAT],
        device="cpu",
        verbose=False
    )[0]

    boxes = result.boxes.cpu().numpy()

    hardhats = []
    no_hardhats = []

    for bbox, confidence, class_id in zip(
        boxes.xyxy,
        boxes.conf,
        boxes.cls
    ):

        bx1, by1, bx2, by2 = bbox

        mapped_bbox = [
            float(bx1 + cx1),
            float(by1 + cy1),
            float(bx2 + cx1),
            float(by2 + cy1),
        ]

        if (
            class_id == HARDHAT
            and confidence >= CROP_HARDHAT_CONF
        ):
            hardhats.append(mapped_bbox)

        elif (
            class_id == NO_HARDHAT
            and confidence >= CROP_NO_HARDHAT_CONF
        ):
            no_hardhats.append(mapped_bbox)

    statuses = classify_persons(
        persons,
        hardhats,
        no_hardhats,
        min_ioa=MIN_IOA
    )

    return statuses[person["person_id"]]


def log_event(action, event, timestamp):

    if action == "opened":

        print(
            f"\n[ALERT] Event {event.event_id} | "
            f"Worker ID {event.track_id} | "
            f"Time: {timestamp:.2f}s"
        )

    elif action == "closed":

        print(
            f"\n[CLOSED] Event {event.event_id} | "
            f"Worker ID {event.track_id} | "
            f"Time: {timestamp:.2f}s | "
            f"Reason: {event.end_reason}"
        )


def save_csv(path, rows, fields):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    args = parse_args()

    video_path = Path(args.video)
    mode = args.mode

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    output_dir = (
        Path("outputs/video_evaluation")
        / video_path.stem
        / mode
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "annotated.mp4"
    events_path = output_dir / "events.csv"
    summary_path = output_dir / "summary.csv"

    print(f"Video: {video_path}")
    print(f"Mode: {mode}")

    model = YOLO(MODEL_PATH, task="detect")

    tracker = BYTETracker(
        IterableSimpleNamespace(
            **YAML.load(TRACKER_CONFIG)
        )
    )

    state_manager = TrackStateManager(
        track_timeout=TRACK_TIMEOUT
    )

    event_manager = EventManager(
        violation_window=VIOLATION_WINDOW,
        violation_threshold=VIOLATION_THRESHOLD,
        recovery_window=RECOVERY_WINDOW,
        recovery_threshold=RECOVERY_THRESHOLD
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Cannot create output video"
        )

    frame_index = 0
    seen_ids = set()

    full_status_counts = Counter()
    final_status_counts = Counter()
    crop_status_counts = Counter()

    crop_calls = 0
    crop_seconds = 0.0

    start_time = perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps

            # Full-frame detection.

            result = model.predict(
                frame,
                imgsz=640,
                conf=0.1,
                iou=0.7,
                max_det=300,
                classes=[
                    PERSON,
                    HARDHAT,
                    NO_HARDHAT
                ],
                device="cpu",
                verbose=False
            )[0]

            boxes = result.boxes.cpu().numpy()

            person_boxes = boxes[
                boxes.cls == PERSON
            ]

            hardhat_boxes = boxes[
                (boxes.cls == HARDHAT)
                & (boxes.conf >= FULL_PPE_CONF)
            ]

            no_hardhat_boxes = boxes[
                (boxes.cls == NO_HARDHAT)
                & (boxes.conf >= FULL_PPE_CONF)
            ]

            # Shared person tracking.

            tracks = tracker.update(
                person_boxes, frame
            )

            persons = []

            for track in tracks:

                track_id = int(track[4])

                persons.append({
                    "person_id": track_id,
                    "bbox": track[:4].tolist(),
                    "confidence": float(track[5])
                })

                seen_ids.add(track_id)

            # Close expired tracks.

            expired_tracks = (
                state_manager.get_expired_tracks(
                    timestamp
                )
            )

            for track_id in expired_tracks:

                event = event_manager.close_event(
                    track_id,
                    timestamp,
                    reason="track_lost"
                )

                if event is not None:

                    log_event(
                        "closed", event, timestamp
                    )

                state_manager.tracks.pop(
                    track_id, None
                )

            # Select spatial method.

            full_statuses = get_full_statuses(
                mode,
                persons,
                hardhat_boxes.xyxy,
                no_hardhat_boxes.xyxy
            )

            annotated = frame.copy()

            for person in persons:

                track_id = person["person_id"]

                state = state_manager.update(
                    track_id,
                    timestamp
                )

                full_status = full_statuses[track_id]

                full_status_counts[full_status] += 1

                crop_result = None

                # Crop is enabled only in V-E1.

                if (
                    mode == "V-E1"
                    and should_run_crop(
                        state,
                        timestamp,
                        full_status,
                        cooldown_seconds=CROP_COOLDOWN
                    )
                ):

                    crop_start = perf_counter()

                    crop_result = run_crop(
                        model,
                        frame,
                        person,
                        persons
                    )

                    crop_seconds += (
                        perf_counter() - crop_start
                    )

                    if crop_result is not None:

                        crop_calls += 1

                        crop_status_counts[
                            crop_result
                        ] += 1

                        update_crop_cache(
                            state,
                            timestamp,
                            crop_result
                        )

                status = resolve_observation(
                    full_status,
                    crop_result
                )

                final_status_counts[status] += 1

                if full_status != "unknown":
                    source = "FULL"

                elif crop_result is not None:
                    source = "CROP"

                else:
                    source = "NONE"

                # Shared temporal validation.

                record_observation(
                    state,
                    timestamp,
                    status,
                    retention_seconds=max(
                        VIOLATION_WINDOW,
                        RECOVERY_WINDOW
                    )
                )

                # Shared event management.

                action = event_manager.update(
                    state,
                    timestamp
                )

                if action is not None:

                    action_type, event = action

                    log_event(
                        action_type,
                        event,
                        timestamp
                    )

                active_event = (
                    event_manager.active_events.get(
                        track_id
                    )
                )

                if active_event is not None:

                    event_label = (
                        f"ALERT #{active_event.event_id}"
                    )

                    color = (0, 0, 255)

                elif status == "violation":

                    event_label = "PENDING"
                    color = (0, 165, 255)

                elif status == "compliant":

                    event_label = "MONITORING"
                    color = (0, 200, 0)

                else:

                    event_label = "UNKNOWN"
                    color = (150, 150, 150)

                label = (
                    f"ID {track_id} "
                    f"{person['confidence']:.2f} "
                    f"{status.upper()} [{source}] "
                    f"| {event_label}"
                )

                draw_detection(
                    annotated,
                    person["bbox"],
                    label,
                    color
                )

            # Draw original PPE detections.

            for detections, color, label in [
                (
                    hardhat_boxes,
                    (0, 255, 0),
                    "Hardhat"
                ),
                (
                    no_hardhat_boxes,
                    (0, 0, 255),
                    "No-hardhat"
                )
            ]:

                for bbox, confidence in zip(
                    detections.xyxy,
                    detections.conf
                ):

                    draw_detection(
                        annotated,
                        bbox,
                        f"{label} {confidence:.2f}",
                        color
                    )

            summary = (
                f"{mode} | "
                f"Time: {timestamp:.2f}s | "
                f"Active: "
                f"{len(event_manager.active_events)} | "
                f"Alerts: "
                f"{event_manager.next_event_id - 1}"
            )

            cv2.putText(
                annotated,
                summary,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            writer.write(annotated)

            frame_index += 1

            if frame_index % 30 == 0:

                print(
                    f"Frame: {frame_index} | "
                    f"Time: {timestamp:.2f}s | "
                    f"Tracks: {len(tracks)} | "
                    f"Crop calls: {crop_calls} | "
                    f"Active alerts: "
                    f"{len(event_manager.active_events)}"
                )

    finally:

        cap.release()
        writer.release()

    elapsed = perf_counter() - start_time

    # Close remaining events.

    end_timestamp = (
        max(0, frame_index - 1) / fps
    )

    for track_id in list(
        event_manager.active_events
    ):

        event = event_manager.close_event(
            track_id,
            end_timestamp,
            reason="stream_ended"
        )

        if event is not None:

            log_event(
                "closed",
                event,
                end_timestamp
            )

    # Save event records.

    save_csv(
        events_path,
        [
            asdict(event)
            for event in event_manager.completed_events
        ],
        [
            "event_id",
            "track_id",
            "start_time",
            "end_time",
            "end_reason"
        ]
    )

    # Save experiment summary.

    summary = {
        "video": video_path.name,
        "mode": mode,
        "processed_frames": frame_index,
        "video_fps": round(fps, 3),
        "processing_seconds": round(elapsed, 3),
        "processing_fps": round(
            frame_index / elapsed, 3
        ),
        "unique_track_ids": len(seen_ids),
        "full_compliant": full_status_counts["compliant"],
        "full_violation": full_status_counts["violation"],
        "full_unknown": full_status_counts["unknown"],
        "final_compliant": final_status_counts["compliant"],
        "final_violation": final_status_counts["violation"],
        "final_unknown": final_status_counts["unknown"],
        "crop_calls": crop_calls,
        "crop_seconds": round(crop_seconds, 3),
        "crop_compliant": crop_status_counts["compliant"],
        "crop_violation": crop_status_counts["violation"],
        "crop_unknown": crop_status_counts["unknown"],
        "total_alerts": event_manager.next_event_id - 1,
        "completed_events": len(
            event_manager.completed_events
        )
    }

    save_csv(
        summary_path,
        [summary],
        list(summary.keys())
    )

    print("\n--- Experiment Summary ---")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n--- Event Statistics ---")

    for event in event_manager.completed_events:

        print(
            f"Event {event.event_id} | "
            f"Worker {event.track_id} | "
            f"Start: {event.start_time:.2f}s | "
            f"End: {event.end_time:.2f}s | "
            f"Reason: {event.end_reason}"
        )

    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
