"""Replay E05-A with different crop hardhat acceptance thresholds."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "conflict_experiment"
OUTPUT = ROOT / "outputs" / "crop_threshold_experiment"
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.65, 0.70]


def main():
    persons = pd.read_csv(INPUT / "person_results.csv")
    evidence = pd.read_csv(INPUT / "person_evidence.csv")
    rows = persons.loc[persons["experiment"].eq("E05-A")].merge(
        evidence, on=["image_id", "group", "pred_id"],
        how="left", validate="many_to_one"
    )
    matched = rows["pred_id"].notna()
    positive = rows["gt_status"].eq("violation")
    negative = rows["gt_status"].eq("compliant")
    baseline = rows["pred_status"].eq("violation")
    metrics = []
    changes = []
    for threshold in THRESHOLDS:
        hardhat = (rows["full_hardhat_conf"].ge(0.25)
                   | rows["crop_hardhat_conf"].ge(threshold))
        no_hardhat = rows["no_hardhat_conf"].ge(0.25)
        alert = matched & (~hardhat | no_hardhat)
        if threshold == 0.25:
            assert alert.equals(baseline), "E05-A replay differs from baseline"
        tp = int((alert & positive).sum())
        fp = int((alert & negative).sum())
        fn = int((~alert & positive).sum())
        unmatched = int((alert & rows["gt_status"].eq("unmatched_prediction")).sum())
        metrics.append({
            "crop_threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "unmatched_alerts": unmatched,
            "alerts_on_gt_unknown": int((alert & rows["gt_status"].eq("unknown")).sum()),
        })
        for idx in rows.index[alert.ne(baseline)]:
            row = rows.loc[idx]
            changes.append({
                "crop_threshold": threshold, "image_id": row["image_id"],
                "gt_id": row["gt_id"], "pred_id": row["pred_id"],
                "gt_status": row["gt_status"],
                "crop_hardhat_conf": row["crop_hardhat_conf"],
                "before": row["pred_status"],
                "after": "violation" if alert.loc[idx] else "compliant",
            })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metrics)
    results.to_csv(OUTPUT / "threshold_metrics.csv", index=False)
    pd.DataFrame(changes).to_csv(OUTPUT / "threshold_changes.csv", index=False)
    print("E05-A reproduced exactly.")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
