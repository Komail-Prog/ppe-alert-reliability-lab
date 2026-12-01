import pandas as pd
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from src.dataset_audit import ROOT, DATASET

MODEL_PATH = ROOT / "models" / "buildvision-hazards-v0.3.onnx"
OUTPUT = ROOT / "outputs" / "detector_baseline"

OUTPUT.mkdir(parents=True, exist_ok=True)

GT_CLASSES = {
    0: "hardhat",
    5: "person",
    6: "no-hardhat"
}

MODEL_CLASSES = {
    0: "person",
    1: "hardhat",
    2: "no-hardhat"
}

THRESHOLDS = [0.05, 0.15, 0.25, 0.40]
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 640

model = YOLO(str(MODEL_PATH), task="detect")


def size_group(height):
    if height < 8:
        return "<8 px"
    if height < 16:
        return "8-15 px"
    if height < 32:
        return "16-31 px"
    return "32+ px"


def load_ground_truth(label_path, width, height):
    annotations = []
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        cls, x, y, w, h = map(float, line.split())

        if cls not in GT_CLASSES:
            continue

        original = [
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height
        ]

        bbox = [
            max(0, min(width, original[0])),
            max(0, min(height, original[1])),
            max(0, min(width, original[2])),
            max(0, min(height, original[3]))
        ]

        input_height = (bbox[3] - bbox[1]) * scale

        annotations.append({
            "class": GT_CLASSES[int(cls)],
            "bbox": bbox,
            "input_height": input_height,
            "size_group": size_group(input_height),
            "clipped": bbox != original
        })

    return annotations


def match_detections(gt, predictions, threshold, image_name):
    records = []

    for class_name in MODEL_CLASSES.values():

        targets = [
            g for g in gt
            if g["class"] == class_name
        ]

        preds = sorted(
            [
                p for p in predictions
                if p["class"] == class_name
                and p["confidence"] >= threshold
            ],
            key=lambda p: p["confidence"],
            reverse=True
        )

        gt_boxes = torch.tensor(
            [g["bbox"] for g in targets],
            dtype=torch.float32
        ).reshape(-1, 4)

        pred_boxes = torch.tensor(
            [p["bbox"] for p in preds],
            dtype=torch.float32
        ).reshape(-1, 4)

        overlaps = box_iou(pred_boxes, gt_boxes)
        matched = set()

        def add_record(status, target=None, prediction=None, iou=None):
            records.append({
                "image": image_name,
                "class": class_name,
                "threshold": threshold,
                "status": status,
                "size_group": target["size_group"] if target else None,
                "input_height": target["input_height"] if target else None,
                "gt_bbox": target["bbox"] if target else None,
                "pred_bbox": prediction["bbox"] if prediction else None,
                "confidence": prediction["confidence"] if prediction else None,
                "iou": iou
            })

        for i, prediction in enumerate(preds):

            available = [
                j for j in range(len(targets))
                if j not in matched
            ]

            if not available:
                add_record("FP", prediction=prediction)
                continue

            best = max(
                available,
                key=lambda j: overlaps[i, j].item()
            )

            best_iou = overlaps[i, best].item()

            if best_iou >= IOU_THRESHOLD:
                matched.add(best)
                add_record(
                    "TP", targets[best], prediction, best_iou
                )
            else:
                add_record("FP", prediction=prediction)

        for j, target in enumerate(targets):
            if j not in matched:
                add_record("FN", target=target)

    return records


def calculate_metrics(df):
    counts = df["status"].value_counts()

    tp = int(counts.get("TP", 0))
    fp = int(counts.get("FP", 0))
    fn = int(counts.get("FN", 0))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4)
    }


def evaluate():
    image_dir = DATASET / "images" / "val"

    images = sorted(
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp"
        }
    )

    if not images:
        raise RuntimeError("No validation images found")

    all_records = []
    all_predictions = []
    latency = []
    clipped_boxes = 0
    saturated_images = 0

    for index, image_path in enumerate(images, 1):

        image_name = image_path.relative_to(
            DATASET
        ).as_posix()

        label_path = (
            DATASET / "labels" / "val"
            / image_path.relative_to(image_dir).with_suffix(".txt")
        )

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=min(THRESHOLDS),
            iou=0.70,
            max_det=300,
            rect=False,
            device="cpu",
            classes=[0, 1, 2],
            verbose=False
        )[0]

        height, width = result.orig_shape

        gt = load_ground_truth(
            label_path, width, height
        )

        clipped_boxes += sum(
            g["clipped"] for g in gt
        )

        predictions = [
            {
                "class": MODEL_CLASSES[int(box.cls.item())],
                "confidence": box.conf.item(),
                "bbox": box.xyxy[0].tolist()
            }
            for box in result.boxes
        ]

        if len(predictions) >= 300:
            saturated_images += 1

        all_predictions.extend(
            {"image": image_name, **p}
            for p in predictions
        )

        for threshold in THRESHOLDS:
            all_records.extend(
                match_detections(
                    gt, predictions, threshold, image_name
                )
            )

        latency.append({
            "image": image_name,
            **result.speed
        })

        if index % 20 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)} images")

    df = pd.DataFrame(all_records)

    df.to_csv(
        OUTPUT / "detection_matches.csv", index=False
    )

    pd.DataFrame(all_predictions).to_csv(
        OUTPUT / "predictions.csv", index=False
    )

    pd.DataFrame(latency).to_csv(
        OUTPUT / "latency.csv", index=False
    )

    metrics_rows = []

    for (threshold, cls), group in df.groupby(
        ["threshold", "class"]
    ):
        metrics_rows.append({
            "threshold": threshold,
            "class": cls,
            **calculate_metrics(group)
        })

    metrics = pd.DataFrame(metrics_rows)

    metrics.to_csv(
        OUTPUT / "class_metrics.csv", index=False
    )

    baseline = df[df["threshold"] == 0.25]
    size_rows = []

    for (cls, size), group in baseline[
        baseline["status"].isin(["TP", "FN"])
    ].groupby(["class", "size_group"]):

        tp = int((group["status"] == "TP").sum())
        fn = int((group["status"] == "FN").sum())

        size_rows.append({
            "class": cls,
            "size_group": size,
            "GT": tp + fn,
            "TP": tp,
            "FN": fn,
            "Recall": round(tp / (tp + fn), 4)
        })

    size_metrics = pd.DataFrame(size_rows)

    size_metrics.to_csv(
        OUTPUT / "size_metrics.csv", index=False
    )

    print("\n=== BASELINE: CONFIDENCE 0.25 ===")
    print(
        metrics[metrics.threshold == 0.25]
        .to_string(index=False)
    )

    print("\n=== CONFIDENCE THRESHOLD ANALYSIS ===")
    print(metrics.to_string(index=False))

    print("\n=== RECALL BY OBJECT SIZE ===")
    print(size_metrics.to_string(index=False))

    print("\n=== EVALUATION NOTES ===")
    print(f"Clipped GT boxes: {clipped_boxes}")
    print(f"Images reaching max_det: {saturated_images}")

    print(f"\nReports saved to: {OUTPUT}")


if __name__ == "__main__":
    evaluate()
