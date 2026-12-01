
from pathlib import Path
from math import floor, ceil

import cv2
import numpy as np


VIDEO_PATH = Path("data/videos/kaggle/1.mp4")

OUTPUT_DIR = Path(
    "outputs/annotation_review/video_1"
)

TRANSITIONS = {
    "P02": (6.0, 7.2),
}

COLUMNS = 4
PADDING_SECONDS = 0.2


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    frames = []
    frame_index = 0

    # Read original frames sequentially.

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frames.append(frame)
            frame_index += 1

    finally:

        cap.release()

    if not frames:
        raise RuntimeError("No frames decoded")

    for person_id, interval in TRANSITIONS.items():

        start_time, end_time = interval

        start_frame = max(
            0,
            floor(
                (start_time - PADDING_SECONDS) * fps
            )
        )

        end_frame = min(
            len(frames) - 1,
            ceil(
                (end_time + PADDING_SECONDS) * fps
            )
        )

        tiles = []

        for index in range(
            start_frame,
            end_frame + 1
        ):

            frame = frames[index].copy()

            timestamp = index / fps

            label = (
                f"Frame {index} | "
                f"{timestamp:.3f}s"
            )

            tile = cv2.copyMakeBorder(
                frame,
                30, 0, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(25, 25, 25)
            )

            cv2.putText(
                tile,
                label,
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            tiles.append(tile)

        while len(tiles) % COLUMNS != 0:

            tiles.append(
                np.zeros_like(tiles[0])
            )

        rows = []

        for i in range(0, len(tiles), COLUMNS):

            row = np.hstack(
                tiles[i:i + COLUMNS]
            )

            rows.append(row)

        sheet = np.vstack(rows)

        output_path = (
            OUTPUT_DIR
            / f"{person_id}_transition.png"
        )

        if not cv2.imwrite(
            str(output_path),
            sheet
        ):
            raise RuntimeError(
                f"Could not save {output_path}"
            )

        print(
            f"{person_id} | "
            f"Frames {start_frame}-{end_frame}"
            f" | Saved: {output_path}"
        )


if __name__ == "__main__":
    main()
