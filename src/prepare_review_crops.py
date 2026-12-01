from ast import literal_eval
from PIL import Image
import pandas as pd

from src.dataset_audit import ROOT, DATASET

BASE = ROOT / "annotations" / "dev"
OUTPUT = BASE / "clean_review"

manifest = pd.read_csv(BASE / "manifest.csv")
persons = pd.read_csv(BASE / "persons.csv")
helmets = pd.read_csv(BASE / "helmets.csv")


def save_crop(image, bbox, path, padding=0.25):
    x1, y1, x2, y2 = literal_eval(bbox)

    w = x2 - x1
    h = y2 - y1

    crop = image.crop((
        max(0, int(x1 - w * padding)),
        max(0, int(y1 - h * padding)),
        min(image.width, int(x2 + w * padding)),
        min(image.height, int(y2 + h * padding))
    ))

    crop.save(path)


for row in manifest.itertuples():
    folder = OUTPUT / row.image_id
    folder.mkdir(parents=True, exist_ok=True)

    image = Image.open(
        DATASET / row.source_image
    ).convert("RGB")

    image.save(folder / "original.png")

    for person in persons[
        persons["image_id"] == row.image_id
    ].itertuples():

        save_crop(
            image,
            person.bbox,
            folder / f"{person.person_id}.png"
        )

    for helmet in helmets[
        helmets["image_id"] == row.image_id
    ].itertuples():

        save_crop(
            image,
            helmet.bbox,
            folder / f"{helmet.helmet_id}.png",
            padding=1.0
        )

print(f"Clean review images saved to: {OUTPUT}")