from pathlib import Path
from collections import Counter
import hashlib
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "construction-ppe"
OUTPUT = ROOT / "outputs" / "dataset_audit"

CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_labels(label_path):
    counts = Counter()
    invalid = 0
    outside = 0

    if not label_path.exists():
        return counts, invalid, outside, "missing"

    lines = label_path.read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if line.strip()]

    if not lines:
        return counts, invalid, outside, "empty"

    for line in lines:
        try:
            cls, x, y, w, h = map(float, line.split())

            if not all(math.isfinite(v) for v in (cls, x, y, w, h)):
                raise ValueError

            if cls not in CLASSES:
                raise ValueError

            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError

            if not (0 < w <= 1 and 0 < h <= 1):
                raise ValueError

            counts[CLASSES[int(cls)]] += 1

            if (
                x - w / 2 < -1e-6
                or y - h / 2 < -1e-6
                or x + w / 2 > 1 + 1e-6
                or y + h / 2 > 1 + 1e-6
            ):
                outside += 1

        except ValueError:
            invalid += 1

    return counts, invalid, outside, "present"


def audit_dataset():
    rows = []

    for split in ["train", "val"]:
        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:
            relative = image_path.relative_to(image_dir)
            label_path = label_dir / relative.with_suffix(".txt")

            counts, invalid, outside, status = read_labels(label_path)

            image_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            rows.append({
                "image": str(image_path.relative_to(DATASET)),
                "split": split,
                "label_status": status,
                "invalid_annotations": invalid,
                "out_of_bounds": outside,
                "sha256": image_hash,
                **{
                    name: counts[name]
                    for name in CLASSES.values()
                }
            })

    if not rows:
        raise RuntimeError("No images found in the dataset")

    df = pd.DataFrame(rows)

    df["multiple_workers"] = df["person"] >= 2

    df["mixed_ppe_evidence"] = (
        (df["helmet"] > 0) &
        (df["no_helmet"] > 0)
    )

    df["mixed_multi_worker"] = (
        df["multiple_workers"] &
        df["mixed_ppe_evidence"]
    )

    return df


def report(df):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\n=== DATASET OVERVIEW ===")
    print(f"Total images: {len(df)}")
    print(df["split"].value_counts().to_string())

    print("\n=== CLASS DISTRIBUTION ===")

    distribution = pd.DataFrame({
        "instances": df[list(CLASSES.values())].sum(),
        "images_with_class": (
            df[list(CLASSES.values())] > 0
        ).sum()
    }).sort_values("instances", ascending=False)

    print(distribution.to_string())

    print("\n=== ANNOTATION QUALITY ===")
    print(f"Missing labels: {(df.label_status == 'missing').sum()}")
    print(f"Empty labels: {(df.label_status == 'empty').sum()}")
    print(f"Invalid annotations: {df.invalid_annotations.sum()}")
    print(f"Out-of-bounds boxes: {df.out_of_bounds.sum()}")

    print("\n=== PPE SCENARIOS ===")
    print(f"Images with workers: {(df.person > 0).sum()}")
    print(f"Images with helmets: {(df.helmet > 0).sum()}")
    print(f"Images with no-helmet: {(df.no_helmet > 0).sum()}")
    print(f"Multiple workers: {df.multiple_workers.sum()}")
    print(f"Mixed PPE evidence: {df.mixed_ppe_evidence.sum()}")
    print(f"Mixed multi-worker: {df.mixed_multi_worker.sum()}")

    print("\n=== EXACT DUPLICATES ===")

    duplicates = df[
        df.duplicated("sha256", keep=False)
    ].sort_values("sha256")

    cross_split = (
        df.groupby("sha256")["split"].nunique() > 1
    ).sum()

    print(f"Images involved in duplicates: {len(duplicates)}")
    print(f"Duplicate groups across splits: {cross_split}")

    df.to_csv(OUTPUT / "image_audit.csv", index=False)
    distribution.to_csv(OUTPUT / "class_distribution.csv")
    duplicates.to_csv(OUTPUT / "duplicates.csv", index=False)

    df[df["mixed_multi_worker"]].to_csv(
        OUTPUT / "association_candidates.csv",
        index=False
    )

    print(f"\nReports saved to: {OUTPUT}")


if __name__ == "__main__":
    df = audit_dataset()
    report(df)
