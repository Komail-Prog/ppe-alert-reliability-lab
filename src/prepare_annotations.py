import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.dataset_audit import ROOT, DATASET, OUTPUT

ANNOTATION_DIR = ROOT / "annotations" / "dev"
IMAGE_DIR = ANNOTATION_DIR / "review_images"

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

# Protect existing manual annotations.
if any(
    (ANNOTATION_DIR / name).exists()
    for name in ["persons.csv", "helmets.csv", "manifest.csv"]
):
    raise RuntimeError("Annotation files already exist.")

df = pd.read_csv(OUTPUT / "image_audit.csv")
val = df[df["split"] == "val"].copy()

# Reproducible random sample.
random_samples = val.sample(n=15, random_state=42)
random_samples = random_samples.assign(group="random")

# Difficult candidate images, excluding random samples.
challenge_candidates = val[
    val["mixed_multi_worker"]
    & ~val["image"].isin(random_samples["image"])
]

challenge_samples = challenge_candidates.sample(
    n=min(15, len(challenge_candidates)),
    random_state=42
)

challenge_samples = challenge_samples.assign(
    group="challenge"
)

samples = pd.concat(
    [random_samples, challenge_samples],
    ignore_index=True
)

persons = []
helmets = []
manifest = []

for i, row in enumerate(samples.itertuples(), 1):

    image_id = f"IMG{i:03d}"
    image_path = DATASET / row.image

    label_path = image_path.parent.parent.parent / "labels"
    label_path = label_path / row.split / image_path.with_suffix(".txt").name

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    w, h = image.size

    font_size = max(16, int(max(w, h) * 0.018))
    font = ImageFont.truetype("arial.ttf", font_size)

    person_count = 0
    helmet_count = 0

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        cls, x, y, bw, bh = map(float, line.split())

        if cls not in [0, 5]:
            continue

        bbox = [
            max(0, (x - bw / 2) * w),
            max(0, (y - bh / 2) * h),
            min(w, (x + bw / 2) * w),
            min(h, (y + bh / 2) * h)
        ]

        if cls == 5:

            person_count += 1
            object_id = f"P{person_count:02d}"
            color = "blue"

            persons.append({
                "image_id": image_id,
                "person_id": object_id,
                "bbox": bbox,
                "compliance": "",
                "head_visibility": "",
                "notes": ""
            })

        else:

            helmet_count += 1
            object_id = f"H{helmet_count:02d}"
            color = "green"

            helmets.append({
                "image_id": image_id,
                "helmet_id": object_id,
                "bbox": bbox,
                "helmet_state": "",
                "related_person_id": "",
                "notes": ""
            })

        draw.rectangle(
            bbox,
            outline=color,
            width=max(3, font_size // 5)
        )

        text_position = (
            bbox[0],
            max(0, bbox[1] - font_size - 4)
        )

        text_bbox = draw.textbbox(
            text_position,
            object_id,
            font=font
        )

        draw.rectangle(text_bbox, fill=color)

        draw.text(
            text_position,
            object_id,
            fill="white",
            font=font
        )

    image.save(IMAGE_DIR / f"{image_id}.jpg")

    manifest.append({
        "image_id": image_id,
        "source_image": row.image,
        "group": row.group,
        "persons": person_count,
        "helmets": helmet_count,
        "review_status": "pending",
        "annotation_issues": ""
    })

pd.DataFrame(persons).to_csv(
    ANNOTATION_DIR / "persons.csv", index=False
)

pd.DataFrame(helmets).to_csv(
    ANNOTATION_DIR / "helmets.csv", index=False
)

pd.DataFrame(manifest).to_csv(
    ANNOTATION_DIR / "manifest.csv", index=False
)

print("\n=== ANNOTATION WORKSPACE ===")
print(f"Images: {len(samples)}")
print(f"Persons: {len(persons)}")
print(f"Helmets: {len(helmets)}")
print(samples["group"].value_counts())
print(f"\nSaved to: {ANNOTATION_DIR}")
