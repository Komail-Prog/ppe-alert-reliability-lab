# Experiments and results

## 1. Data and evaluation boundaries

The November 2026 Ultralytics Construction-PPE dataset contains 1,000 images (800 train, 200 validation). The local audit found no missing/empty/invalid numeric labels, 94 out-of-bounds boxes and no exact duplicate files. The 200 validation images were used for detector development evaluation; 30 of them (15 random, 15 challenge) were reviewed for person-level compliance and helmet association. Neither image experiment is an independent final test. The pretrained detector's training-data overlap is unknown.

The corrected 30-image reference contains 98 persons: 50 compliant, 35 violations and 13 unknown. There are 61 annotated helmet boxes. IMG023 has a known missing worn-helmet box for a compliant worker; association results cover the known annotated relationships only. Review CSVs are local reference data, not a new fully validated dataset.

Pexels clips supported integration testing. Kaggle supplied five local evaluation clips, grouped before system evaluation: `1.mp4` and `2.mp4` for development; `3.mp4` and `30sec.mp4` for held-out scenario checks; `20sec.mp4` for accelerated stress testing. The two construction clips share a scene and workers, so they are not independent of one another. Do not interpret accelerated playback time as real-world violation time.

| Clip | Frames | Duration (s) | Scenario |
|---|---:|---:|---|
| 1.mp4 | 444 | 17.76 | Three workers remove helmets |
| 2.mp4 | 294 | 12.25 | Short violation followed by helmet donning |
| 3.mp4 | 421 | 14.05 | Two compliant walking workers |
| 30sec.mp4 | 900 | 30.03 | Crowded construction scene, mixed/uncertain compliance |
| 20sec.mp4 | 607 | 20.25 | Related scene, accelerated playback |

Video references were drafted with multimodal AI assistance and selectively reviewed. Transition timestamps are approximate. Full worker identity/event matching was not completed for the crowded clips; no overall event precision or recall is claimed for the five-clip set.

## 2. Detector baseline

Fixed ONNX model, 640 input, confidence 0.25, IoU matching threshold 0.50. Use same-class, one-to-one greedy matching in descending prediction confidence on 200 validation images.

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Person | 401 | 29 | 80 | 93.26% | 83.37% | 88.04% |
| Hardhat | 181 | 37 | 113 | 83.03% | 61.56% | 70.70% |
| No-hardhat | 27 | 27 | 152 | 50.00% | 15.08% | 23.18% |

Lowering the threshold to 0.05 improved no-hardhat recall to 27.37%, with precision 49.00%. Size analysis showed that 109 of 113 hardhat misses at confidence 0.25 were below 16 pixels in height at model-input scale. Visual review also identified head-versus-face annotation differences, low-confidence detections and hair/headwear confusion. Original box metrics were retained rather than retroactively adjusted.

## 3. Static spatial experiments

| Experiment | Method | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | Direct no-hardhat | 8 | 0 | 27 | 100.00% | 22.86% | 37.21% |
| B1 | Full-person helmet association | 29 | 13 | 6 | 69.05% | 82.86% | 75.32% |
| E01 | Head region | 29 | 13 | 6 | 69.05% | 82.86% | 75.32% |
| E02 | Head region + distance tie-break | 29 | 13 | 6 | 69.05% | 82.86% | 75.32% |
| E04 | Selective crop | 27 | 1 | 8 | 96.43% | 77.14% | 85.71% |
| E05-A | No-hardhat priority | 29 | 1 | 6 | 96.67% | 82.86% | 89.23% |
| E05-B | Higher confidence wins | 28 | 1 | 7 | 96.55% | 80.00% | 87.50% |
| E05-A (crop hardhat 0.40) | Selected threshold | 30 | 1 | 5 | 96.77% | 85.71% | 90.91% |

Metrics cover the 85 people with known compliance; predicted persons are matched one-to-one to the reference at IoU >= 0.50. Missed violating persons count as FN. The final row has two additional alerts on unmatched predictions and three on reference-unknown people, reported separately. If the two unmatched alerts are counted as FP, precision is 90.91% and F1 is 88.24%; uncertain reference cases remain unscored. A true negative means no alert, not necessarily verified compliance.

Oracle association uses annotated boxes instead of detector outputs. In the saved `oracle_metrics.csv`, B1 correctly links 48/49 worn helmets and rejects 3/6 non-worn helmets; E01/E02 link 48/49 and reject 6/6. Overall accuracy changes from 51/55 (92.73%) to 54/55 (98.18%). This is a geometric test, not an independent detector evaluation.

E04 recovers 12 of 13 prior false alerts while losing two true alerts. E05-A recovers two true alerts relative to E04. The crop-hardhat threshold sweep yields the same best F1 at 0.30, 0.35, 0.40 and 0.45 among the tested values; 0.40 was selected on development data. No independent static test validates the selected configuration.

## 4. Video spatial comparison

All modes use the same tracker, conflict policy, temporal validation and event lifecycle. V-B0 uses full-person no-hardhat association; V-B1 restricts it to the head region; both share head-based helmet compliance evidence. V-E1 adds the unknown-triggered crop.

| Clip | Alerts B0 / B1 / E1 | Unknown B1 | Unknown E1 | Crop calls | FPS B1 | FPS E1 |
|---|---|---:|---:|---:|---:|---:|
| 1.mp4 | 3 / 3 / 3 | 253 | 249 | 34 | 6.227 | 5.186 |
| 2.mp4 | 0 / 0 / 0 | 9 | 8 | 1 | 5.657 | 5.704 |
| 3.mp4 | 0 / 0 / 0 | 0 | 0 | 0 | 4.491 | 4.543 |
| 30sec.mp4 | 0 / 0 / 0 | 2142 | 2099 | 284 | 4.973 | 3.937 |
| 20sec.mp4 | 0 / 0 / 0 | 1209 | 1202 | 243 | 5.051 | 3.729 |

B0 and B1 produce identical observation totals on all five clips. Crop changes 55 of 562 attempted unknown observations (9.79%), but event times and counts are unchanged. CPU throughput drops about 20.8% and 26.2% on the two crowded clips relative to B1, based on single runs. No controlled repeated speed benchmark was performed.

In `1.mp4`, the left, middle and right workers correspond to track IDs 2, 1 and 3. The estimated violation onsets are 5.36, 6.08 and 4.24 s. Validated alert times are 6.72, 8.96 and 10.08 s, with estimated delays of 1.36, 2.88 and 5.84 s (mean 3.36 s). The right worker was temporarily unknown before sufficient evidence arrived. All events ended at the last processed frame, 17.72 s.

In `2.mp4`, the short initial violation was estimated at about 2 s with +/- 0.5 s uncertainty. It generated pending status but no confirmed event. This is a boundary case, not proof of a successful confirmed recovery or a definitive missed alert.

## 5. Temporal ablation

Both managers consume identical spatial observations in one inference pass. Immediate opens on first violation evidence and closes on first compliant evidence; validated requires the sliding-window conditions for both transitions. Unknown alone changes neither manager's event state.

| Clip | Immediate events | Validated events | Immediate distinct alerted tracks |
|---|---:|---:|---:|
| 1.mp4 | 4 | 3 | 3 |
| 2.mp4 | 1 | 0 | 1 |
| 3.mp4 | 0 | 0 | 0 |
| 30sec.mp4 | 7 | 0 | 2 |
| 20sec.mp4 | 9 | 0 | 3 |
| Total | 21 | 3 | — |

The 85.71% reduction is alert volume only. On the three-worker development clip, the middle worker's immediate event opened at 6.16 s, closed at 6.20 s and reopened at 7.48 s without actual recovery according to the visual reference. The validated mode produced one event for that worker. The left worker's immediate alert began at 5.04 s, before the approximate 5.36 s reference onset; onset precision is insufficient to claim exact event timing. With provisional identity matching and one event per real violation, immediate gives 3 true events and 1 extra event (F1 85.71%); validated gives 3 and 0 (F1 100%). These are clip-specific development estimates, not general event scores.

In clip 2, immediate opened at 0 s and closed at 1.542 s. In crowded clips, validated suppressed all alerts, including possible true violations. There is no verified mapping of all immediate alerts to reference workers, so they cannot be called false alarms. The spatial evidence is too sparse or unstable in these scenes to reliably support the selected temporal policy.

Pexels integration tests: the helmet-removal clip produced a single validated event (5.32–11.84 s, stream ended); a brief spurious person track produced no separate event. The helmet-adjustment clip produced no alerts. These are scenario checks, not a population-level benchmark.

## 6. Reproduction and limitations

Run commands from the repository root with the locked environment. Obtain the specified model and the November 2026 image dataset from the sources in the [README](../README.md); extract the latter to `data/construction-ppe/` with `images/val` and `labels/val`. Restore the reviewed `annotations/dev/{manifest,persons,helmets}.csv` reference files before running the spatial chain. Do not regenerate them with the preparation utility over the reviewed copies. They must be supplied or approved for distribution separately for exact reproduction.

```powershell
uv sync --locked
uv run --locked pytest -q
uv run python -m src.dataset_audit
uv run python -m src.evaluate_detector
uv run python -m src.evaluate_compliance
uv run python -m src.evaluate_crop
uv run python -m src.evaluate_conflicts
uv run python -m src.evaluate_crop_threshold
```

The image scripts write intermediate predictions, associations, evidence and metric CSVs under `outputs/`. Use the same input data and annotations. Archive previous outputs before rerunning, because repeated runs can overwrite them.

Place the five Kaggle videos in `data/videos/kaggle/` using the filenames above.

```powershell
uv run python -m src.video_audit
foreach ($video in @('1','2','3','30sec','20sec')) {
    foreach ($mode in @('V-B0','V-B1','V-E1')) {
        uv run python -m src.video_pipeline --video "data/videos/kaggle/$video.mp4" --mode $mode
    }
}
uv run python -m src.evaluate_temporal
```

Spatial video summaries and event logs are under `outputs/video_evaluation/`; paired temporal results are under `outputs/temporal_evaluation/`. Use `events.csv` to inspect event start, end and reason. No original or annotated videos, model weights, or raw experiment artifacts are included in the public documentation package.

Key limitations: small and partly uncertain evaluation set; no completed full event-level reference for crowded videos; unknown overlap with model training data; simplified head geometry; unstable identities in overlapping scenes; distant headwear recognition; no calibrated confidence; no repeated performance benchmark; no live production validation. The central engineering outcome is a demonstrated trade-off between spatial evidence quality, temporal stability, sensitivity and compute cost, rather than a universally improved safety system.
