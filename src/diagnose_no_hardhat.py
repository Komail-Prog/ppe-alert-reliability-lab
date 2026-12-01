from pathlib import Path
from ast import literal_eval

import pandas as pd
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "detector_baseline"

matches = pd.read_csv(OUTPUT / "detection_matches.csv")
predictions = pd.read_csv(OUTPUT / "predictions.csv")

predictions["bbox"] = predictions["bbox"].apply(literal_eval)

# Large no-hardhat objects missed at the baseline threshold.
failures = matches[
    (matches["threshold"] == 0.25)
    & (matches["class"] == "no-hardhat")
    & (matches["status"] == "FN")
    & (matches["size_group"] == "32+ px")
].copy()


def best_overlap(target, candidates):
    if candidates.empty:
        return 0.0

    gt_box = torch.tensor(
        [target], dtype=torch.float32
    )

    pred_boxes = torch.tensor(
        candidates["bbox"].tolist(),
        dtype=torch.float32
    )

    return box_iou(gt_box, pred_boxes).max().item()


rows = []

for row in failures.itertuples():
    target = literal_eval(row.gt_bbox)

    image_preds = predictions[
        predictions["image"] == row.image
    ]

    no_hat = image_preds[
        image_preds["class"] == "no-hardhat"
    ]

    helmet = image_preds[
        (image_preds["class"] == "hardhat")
        & (image_preds["confidence"] >= 0.25)
    ]

    rows.append({
        "image": row.image,
        "gt_bbox": target,
        "input_height": row.input_height,
        "no_hat_iou_025": best_overlap(
            target,
            no_hat[no_hat["confidence"] >= 0.25]
        ),
        "no_hat_iou_005": best_overlap(
            target,
            no_hat
        ),
        "helmet_iou_025": best_overlap(
            target,
            helmet
        )
    })

df = pd.DataFrame(rows)

print("\n=== LARGE NO-HARDHAT FAILURES ===")
print(f"Total failures: {len(df)}")

for col in [
    "no_hat_iou_025",
    "no_hat_iou_005",
    "helmet_iou_025"
]:
    print(f"\n=== {col} ===")

    groups = pd.cut(
        df[col],
        bins=[-0.001, 0.10, 0.25, 0.50, 1.001],
        labels=[
            "<0.10",
            "0.10-0.24",
            "0.25-0.49",
            ">=0.50"
        ],
        right=False
    )

    print(groups.value_counts(sort=False).to_string())

df.to_csv(
    OUTPUT / "no_hardhat_diagnosis.csv",
    index=False
)

print("\nDiagnosis saved successfully.")
