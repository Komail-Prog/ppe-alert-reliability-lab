
import csv
import hashlib
from pathlib import Path

import cv2


VIDEO_DIR = Path("data/videos/kaggle")
OUTPUT_PATH = Path("outputs/video_audit/video_audit.csv")

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}


def calculate_hash(path):

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_video(path):

    cap = cv2.VideoCapture(str(path))

    try:

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open {path.name}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if fps <= 0 or total_frames <= 0:
            raise ValueError(
                f"Invalid metadata: {path.name}"
            )

        duration = total_frames / fps

        success, _ = cap.read()

        if not success:
            raise RuntimeError(
                f"Could not read first frame: {path.name}"
            )

    finally:

        cap.release()

    return {
        "filename": path.name,
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "size_mb": round(
            path.stat().st_size / 1_000_000, 3
        ),
        "sha256": calculate_hash(path),
    }


def main():

    if not VIDEO_DIR.is_dir():
        raise FileNotFoundError(VIDEO_DIR)

    video_paths = sorted(
        path for path in VIDEO_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_paths:
        raise RuntimeError("No video files found")

    results = []
    hashes = {}
    duplicates = []
    failed = []

    for path in video_paths:

        try:

            result = inspect_video(path)

            results.append(result)

            file_hash = result["sha256"]

            if file_hash in hashes:

                duplicates.append(
                    (path.name, hashes[file_hash])
                )

            else:

                hashes[file_hash] = path.name

            print(
                f"{path.name:<15} | "
                f"{result['duration_seconds']:>7.2f}s | "
                f"FPS: {result['fps']:>6.2f} | "
                f"{result['width']}x{result['height']} | "
                f"Frames: {result['total_frames']} | "
                f"Size: {result['size_mb']} MB"
            )

        except (RuntimeError, ValueError, OSError) as error:

            failed.append(path.name)

            print(f"ERROR: {error}")

    if not results:
        raise RuntimeError("No valid videos")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    total_duration = sum(
        row["duration_seconds"]
        for row in results
    )

    total_frames = sum(
        row["total_frames"]
        for row in results
    )

    print("\n--- Dataset Summary ---")

    print(f"Videos found: {len(video_paths)}")
    print(f"Valid metadata: {len(results)}")
    print(f"Failed videos: {len(failed)}")
    print(f"Total duration: {total_duration:.2f}s")
    print(f"Total frames: {total_frames}")
    print(f"Exact duplicates: {len(duplicates)}")

    for duplicate, original in duplicates:

        print(
            f"Duplicate: {duplicate} == {original}"
        )

    print(f"\nOutput: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
