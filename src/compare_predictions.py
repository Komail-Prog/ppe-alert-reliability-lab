import pandas as pd
from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.dataset_audit import ROOT, DATASET, OUTPUT

MODEL_PATH = ROOT / "models" / "buildvision-hazards-v0.3.onnx"
REVIEW_DIR = OUTPUT / "visual_review"
SAVE_DIR = ROOT / "outputs" / "prediction_comparison"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH), task="detect")

manifest = pd.read_csv(REVIEW_DIR / "review_manifest.csv")
samples = manifest[manifest["group"] == "mixed_workers"]

audit = pd.read_csv(OUTPUT / "image_audit.csv").set_index("image")

predictions = []

for row in samples.itertuples():

    image_path = DATASET / row.source_image

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        rect=False,
        device="cpu",
        classes=[0, 1, 2],
        verbose=False
    )[0]

    ground_truth = Image.open(
        REVIEW_DIR / row.group / row.review_image
    ).convert("RGB")

    prediction_image = Image.fromarray(
        result.plot()[:, :, ::-1]
    )

    w, h = ground_truth.size

    comparison = Image.new(
        "RGB", (w * 2, h + 40), "white"
    )

    comparison.paste(ground_truth, (0, 40))
    comparison.paste(prediction_image, (w, 40))

    draw = ImageDraw.Draw(comparison)
    draw.text((10, 12), "Ground Truth", fill="black")
    draw.text((w + 10, 12), "Model Predictions", fill="black")

    comparison.save(SAVE_DIR / row.review_image)

    counts = {
        "person": 0,
        "hardhat": 0,
        "no-hardhat": 0
    }

    for box in result.boxes:
        class_name = result.names[int(box.cls.item())]
        confidence = box.conf.item()
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        counts[class_name] += 1

        predictions.append({
            "image": row.source_image,
            "class": class_name,
            "confidence": confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })

    gt = audit.loc[row.source_image]

    print(f"\nImage: {row.review_image}")

    for gt_name, pred_name in [
        ("person", "person"),
        ("helmet", "hardhat"),
        ("no_helmet", "no-hardhat")
    ]:
        print(
            f"{pred_name}: "
            f"GT={gt[gt_name]}, "
            f"Predicted={counts[pred_name]}"
        )

    print(f"Inference: {result.speed['inference']:.2f} ms")

pd.DataFrame(
    predictions,
    columns=[
        "image", "class", "confidence",
        "x1", "y1", "x2", "y2"
    ]
).to_csv(SAVE_DIR / "predictions.csv", index=False)

print(f"\nResults saved to: {SAVE_DIR}")
