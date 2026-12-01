from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from src.dataset_audit import DATASET, OUTPUT

df = pd.read_csv(OUTPUT / "image_audit.csv")

REVIEW_DIR = OUTPUT / "visual_review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: ("Helmet", "green"),
    5: ("Person", "blue"),
    6: ("No Helmet", "red")
}

groups = {
    "mixed_workers": df[df["mixed_multi_worker"]],
    "no_helmet_only": df[
        (df["no_helmet"] > 0) & (df["helmet"] == 0)
        & (df["person"] > 0)
    ],
    "helmet_only": df[
        (df["helmet"] > 0) & (df["no_helmet"] == 0)
        & (df["person"] > 0)
    ],
    "out_of_bounds": df[df["out_of_bounds"] > 0]
}

review_rows = []
selected = set()

for group, candidates in groups.items():

    candidates = candidates[
        ~candidates["image"].isin(selected)
    ]

    samples = candidates.sample(
        n=min(4, len(candidates)),
        random_state=42
    )

    folder = REVIEW_DIR / group
    folder.mkdir(exist_ok=True)

    for i, row in enumerate(samples.itertuples(), 1):

        selected.add(row.image)

        image_path = DATASET / row.image

        relative = Path(row.image).relative_to("images")

        label_path = (
            DATASET / "labels" / relative.with_suffix(".txt")
        )

        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        width, height = image.size

        for line in label_path.read_text().splitlines():

            if not line.strip():
                continue

            cls, x, y, w, h = map(float, line.split())

            if cls not in CLASSES:
                continue

            name, color = CLASSES[int(cls)]

            x1 = (x - w / 2) * width
            y1 = (y - h / 2) * height
            x2 = (x + w / 2) * width
            y2 = (y + h / 2) * height

            draw.rectangle(
                (x1, y1, x2, y2),
                outline=color,
                width=3
            )

            draw.text(
                (max(0, x1), max(0, y1 - 12)),
                name,
                fill=color
            )

        filename = f"{i:02d}_{image_path.stem}.jpg"

        image.save(folder / filename)

        review_rows.append({
            "group": group,
            "review_image": filename,
            "source_image": row.image,
            "out_of_bounds": row.out_of_bounds
        })

pd.DataFrame(review_rows).to_csv(
    REVIEW_DIR / "review_manifest.csv",
    index=False
)

print(f"Visual samples saved to: {REVIEW_DIR}")