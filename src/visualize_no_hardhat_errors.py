from ast import literal_eval

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from src.dataset_audit import ROOT, DATASET

BASE = ROOT / "outputs" / "detector_baseline"
OUTPUT = BASE / "visual_diagnosis"

diagnosis = pd.read_csv(BASE / "no_hardhat_diagnosis.csv")
predictions = pd.read_csv(BASE / "predictions.csv")

diagnosis["gt_bbox"] = diagnosis["gt_bbox"].apply(literal_eval)
predictions["bbox"] = predictions["bbox"].apply(literal_eval)


def classify_case(row):
    if row["helmet_iou_025"] >= 0.5:
        return "classification_suspect"

    if row["no_hat_iou_005"] >= 0.5:
        return "low_confidence"

    if row["no_hat_iou_025"] >= 0.25:
        return "localization_suspect"

    return "missed_detection_suspect"


diagnosis["group"] = diagnosis.apply(classify_case, axis=1)


def draw_box(ax, bbox, color, label, style="-"):
    x1, y1, x2, y2 = bbox

    ax.add_patch(Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        fill=False,
        edgecolor=color,
        linewidth=2,
        linestyle=style
    ))

    if label:
        ax.text(
            x1, y1,
            label,
            color="white",
            fontsize=9,
            bbox={
                "facecolor": color,
                "alpha": 0.85,
                "pad": 2
            }
        )


for group, cases in diagnosis.groupby("group"):

    folder = OUTPUT / group
    folder.mkdir(parents=True, exist_ok=True)

    # Three distinct images per group.
    samples = cases.drop_duplicates("image").head(3)

    for index, row in enumerate(samples.itertuples(), 1):

        image = Image.open(
            DATASET / row.image
        ).convert("RGB")

        width, height = image.size
        x1, y1, x2, y2 = row.gt_bbox

        box_w = x2 - x1
        box_h = y2 - y1

        left = max(0, x1 - box_w)
        right = min(width, x2 + box_w)
        top = max(0, y1 - box_h)
        bottom = min(height, y2 + box_h)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for ax in axes:
            ax.imshow(image)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            ax.axis("off")

        axes[0].set_title("Ground Truth")

        draw_box(
            axes[0], row.gt_bbox,
            "green", "GT: No-Hardhat"
        )

        axes[1].set_title("Model Predictions")

        draw_box(
            axes[1], row.gt_bbox,
            "green", "", "--"
        )

        candidates = predictions[
            (predictions["image"] == row.image)
            & (
                (
                    (predictions["class"] == "no-hardhat")
                    & (predictions["confidence"] >= 0.05)
                )
                | (
                    (predictions["class"] == "hardhat")
                    & (predictions["confidence"] >= 0.25)
                )
            )
        ]

        for pred in candidates.itertuples():

            px1, py1, px2, py2 = pred.bbox

            if (
                px2 <= left or px1 >= right
                or py2 <= top or py1 >= bottom
            ):
                continue

            color = (
                "red" if pred._asdict().get("class") == "no-hardhat"
                else "blue"
            )

            # Access class name directly from the DataFrame.
            class_name = candidates.loc[pred.Index, "class"]
            color = "red" if class_name == "no-hardhat" else "blue"

            style = "-" if pred.confidence >= 0.25 else ":"

            draw_box(
                axes[1],
                pred.bbox,
                color,
                f"{class_name} {pred.confidence:.2f}",
                style
            )

        fig.suptitle(
            f"{group}\n"
            f"No-Hardhat IoU @0.25: {row.no_hat_iou_025:.3f} | "
            f"@0.05: {row.no_hat_iou_005:.3f}\n"
            f"Hardhat IoU @0.25: {row.helmet_iou_025:.3f}",
            fontsize=11
        )

        fig.tight_layout(rect=[0, 0, 1, 0.88])

        filename = f"case_{index:02d}_{row.Index}.jpg"

        fig.savefig(
            folder / filename,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

print("\n=== DIAGNOSTIC GROUPS ===")
print(diagnosis["group"].value_counts())
print(f"\nVisual comparisons saved to: {OUTPUT}")
