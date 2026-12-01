
from pathlib import Path
from dataclasses import asdict

import cv2

from src import video_pipeline as pipeline
from src.event_manager import (
    EventManager,
    ViolationEvent,
)
from src.track_state import TrackStateManager
from src.temporal_validation import record_observation
from src.crop_cache import (
    should_run_crop,
    update_crop_cache,
    resolve_observation,
)


VIDEO_DIR = Path("data/videos/kaggle")

VIDEOS = [
    "1.mp4",
    "2.mp4",
    "3.mp4",
    "30sec.mp4",
    "20sec.mp4",
]

OUTPUT_DIR = Path("outputs/temporal_evaluation")


class ImmediateEventManager(EventManager):

    def update(self, state, timestamp):

        track_id = state.track_id
        status = state.current_status

        if track_id not in self.active_events:

            if status == "violation":

                event = ViolationEvent(
                    event_id=self.next_event_id,
                    track_id=track_id,
                    start_time=timestamp
                )

                self.next_event_id += 1
                self.active_events[track_id] = event

                return "opened", event

        elif status == "compliant":

            event = self.close_event(
                track_id,
                timestamp,
                reason="compliance_restored"
            )

            return "closed", event

        return None


def evaluate_video(video_path):

    print(f"\n--- Evaluating {video_path.name} ---")

    model = pipeline.YOLO(
        pipeline.MODEL_PATH,
        task="detect"
    )

    tracker = pipeline.BYTETracker(
        pipeline.IterableSimpleNamespace(
            **pipeline.YAML.load(
                pipeline.TRACKER_CONFIG
            )
        )
    )

    state_manager = TrackStateManager(
        track_timeout=pipeline.TRACK_TIMEOUT
    )

    managers = {
        "immediate": ImmediateEventManager(),

        "validated": EventManager(
            violation_window=pipeline.VIOLATION_WINDOW,
            violation_threshold=pipeline.VIOLATION_THRESHOLD,
            recovery_window=pipeline.RECOVERY_WINDOW,
            recovery_threshold=pipeline.RECOVERY_THRESHOLD
        ),
    }

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    frame_index = 0
    crop_calls = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps

            # Shared full-frame inference

            result = model.predict(
                frame,
                imgsz=640,
                conf=0.1,
                iou=0.7,
                max_det=300,
                classes=[
                    pipeline.PERSON,
                    pipeline.HARDHAT,
                    pipeline.NO_HARDHAT
                ],
                device="cpu",
                verbose=False
            )[0]

            boxes = result.boxes.cpu().numpy()

            person_boxes = boxes[
                boxes.cls == pipeline.PERSON
            ]

            hardhat_boxes = boxes[
                (boxes.cls == pipeline.HARDHAT)
                & (boxes.conf >= pipeline.FULL_PPE_CONF)
            ]

            no_hardhat_boxes = boxes[
                (boxes.cls == pipeline.NO_HARDHAT)
                & (boxes.conf >= pipeline.FULL_PPE_CONF)
            ]

            # Shared tracking

            tracks = tracker.update(
                person_boxes,
                frame
            )

            persons = [
                {
                    "person_id": int(track[4]),
                    "bbox": track[:4].tolist(),
                    "confidence": float(track[5])
                }
                for track in tracks
            ]

            # Shared track expiration

            for track_id in (
                state_manager.get_expired_tracks(
                    timestamp
                )
            ):

                for manager in managers.values():

                    manager.close_event(
                        track_id,
                        timestamp,
                        reason="track_lost"
                    )

                state_manager.tracks.pop(
                    track_id,
                    None
                )

            # Shared spatial validation

            full_statuses = pipeline.get_full_statuses(
                "V-E1",
                persons,
                hardhat_boxes.xyxy,
                no_hardhat_boxes.xyxy
            )

            for person in persons:

                track_id = person["person_id"]

                state = state_manager.update(
                    track_id,
                    timestamp
                )

                full_status = full_statuses[track_id]

                crop_result = None

                # Shared selective crop

                if should_run_crop(
                    state,
                    timestamp,
                    full_status,
                    cooldown_seconds=pipeline.CROP_COOLDOWN
                ):

                    crop_result = pipeline.run_crop(
                        model,
                        frame,
                        person,
                        persons
                    )

                    if crop_result is not None:

                        crop_calls += 1

                        update_crop_cache(
                            state,
                            timestamp,
                            crop_result
                        )

                status = resolve_observation(
                    full_status,
                    crop_result
                )

                record_observation(
                    state,
                    timestamp,
                    status,
                    retention_seconds=max(
                        pipeline.VIOLATION_WINDOW,
                        pipeline.RECOVERY_WINDOW
                    )
                )

                # Both managers receive identical evidence.
                # Immediate does not modify temporal history.

                for manager in managers.values():

                    manager.update(
                        state,
                        timestamp
                    )

            frame_index += 1

            if frame_index % 100 == 0:

                print(
                    f"Frame: {frame_index} | "
                    f"Immediate alerts: "
                    f"{managers['immediate'].next_event_id - 1} | "
                    f"Validated alerts: "
                    f"{managers['validated'].next_event_id - 1}"
                )

    finally:

        cap.release()

    end_timestamp = (
        max(0, frame_index - 1) / fps
    )

    event_rows = []
    summary_rows = []

    for mode, manager in managers.items():

        # Close events at end of video

        for track_id in list(manager.active_events):

            manager.close_event(
                track_id,
                end_timestamp,
                reason="stream_ended"
            )

        events = manager.completed_events

        for event in events:

            event_rows.append({
                "video": video_path.name,
                "mode": mode,
                **asdict(event)
            })

        summary = {
            "video": video_path.name,
            "mode": mode,
            "frames": frame_index,
            "crop_calls": crop_calls,
            "total_alerts": len(events),
            "unique_alerted_tracks": len({
                event.track_id
                for event in events
            }),
            "compliance_restored": sum(
                event.end_reason == "compliance_restored"
                for event in events
            ),
            "track_lost": sum(
                event.end_reason == "track_lost"
                for event in events
            ),
            "stream_ended": sum(
                event.end_reason == "stream_ended"
                for event in events
            ),
        }

        summary_rows.append(summary)

        print(
            f"{mode}: {len(events)} alerts"
        )

    return summary_rows, event_rows


def main():

    all_summaries = []
    all_events = []

    for filename in VIDEOS:

        video_path = VIDEO_DIR / filename

        summaries, events = evaluate_video(
            video_path
        )

        all_summaries.extend(summaries)
        all_events.extend(events)

    pipeline.save_csv(
        OUTPUT_DIR / "summary.csv",
        all_summaries,
        list(all_summaries[0].keys())
    )

    pipeline.save_csv(
        OUTPUT_DIR / "events.csv",
        all_events,
        [
            "video",
            "mode",
            "event_id",
            "track_id",
            "start_time",
            "end_time",
            "end_reason"
        ]
    )

    print("\n--- Temporal Evaluation Completed ---")

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
