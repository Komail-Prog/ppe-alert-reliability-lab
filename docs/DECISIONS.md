# Engineering decisions

## 1. Fixed pretrained detector

Use Constructelligence BuildVision v0.3 (YOLOv8s, ONNX, 640 input) for person, hardhat and no-hardhat detection on CPU. It provides the relevant classes and runs in the available environment. This is a practical selection, not a claim that it is the best detector on a comparative benchmark. Keep the detector fixed to investigate system-level logic instead of adding training complexity.

## 2. Association instead of independent box counting

A helmet inside a person box may be carried, held or belong to a nearby worker. Use IoA = intersection area / PPE-box area, rather than IoU, to measure containment of a small object in a larger person region. Require IoA >= 0.50. Select the highest-IoA person; for head-based association break equal scores by shortest center distance, then retain the first candidate on an exact tie. This is a deterministic heuristic, not proof of identity.

Use the upper 25% of a person box as an approximate head region. The oracle association experiment rejected more non-worn helmets than full-body association; it did not improve end-to-end static F1 in isolation. Bending, partial person boxes, nearby people and helmets extending above boxes remain failure cases. Distance was not shown to improve the measured development results.

## 3. Selective crop and conflict handling

Crop a detected person from the original, unannotated image, with 10% padding of width and height on each side. Map crop detections back to full-image coordinates and associate against the available person candidates; accept evidence only for the target person. This can increase effective object size but cannot recover an undetected person or guarantee correct association.

The static experiment re-inferred when there was no accepted hardhat; its final crop-hardhat threshold was selected at 0.40 on development data. The video policy differs: re-infer only when both types of accepted evidence are absent, using a 0.4-second per-track cooldown. Full-frame PPE and crop no-hardhat thresholds are 0.25. No-hardhat evidence takes priority over conflicting accepted hardhat evidence. Raw detector confidence is not a calibrated probability that can justify comparing classes directly.

The crop improved static development results but did not improve event results in the five Kaggle clips. Its computational cost is a real trade-off, not an assumed benefit.

## 4. Tracking and explicit unknown

Use ByteTrack T02 with track buffer 90, matching cost threshold 0.90, high/new-track thresholds 0.25, low threshold 0.10 and score fusion enabled. T01 and BoT-SORT T03 remain as historical alternatives. Selection was provisional and based on visual development review; no quantitative identity-tracking benchmark establishes superiority. Occlusion, detection merging and ID switches can transfer history to the wrong worker or fragment an event.

The video system returns `unknown` when there is no accepted evidence. This avoids treating every missing helmet detection as a violation but increases dependency on the weak no-hardhat class. The static absence-of-helmet rule is not the same policy. This distinction is essential when interpreting image versus video results.

## 5. Temporal evidence and event lifecycle

| Setting | Value |
|---|---:|
| Violation window | 2.0 s |
| Recovery window | 3.0 s |
| Target status ratio among known observations | 0.80 |
| Minimum known observations | 5 |
| Minimum observed span / window | 0.80 |
| Maximum gap between known observations | 1.0 s |
| Track-state timeout | 5.0 s |

Use a sliding window rather than a consecutive-frame counter. Exclude unknown observations from the ratio, require the current observation to match the target status, and enforce evidence span and gap constraints. The minimum spans are 1.6 s and 2.4 s respectively; this is not a strict requirement for continuous violation for two seconds or continuous compliance for three seconds. Observations are not assumed statistically independent.

Fresh crop evidence is recorded once. During cooldown with no accepted full-frame evidence, the observation remains unknown. An unknown observation alone cannot open or close an event. Only one event is active per track; confirmation and recovery clear the temporal history. Close on confirmed compliance, expired track or end of stream. A track-lost closure indicates loss of observation, not restored safety. Recovery and timeout have unit tests, but a confirmed violation followed by recovery was not demonstrated by the validated video runs.

## 6. Evaluation and project freeze

Use separate box-level, person-level, association and event-level measurements. Keep original detector scores even when annotation semantics differ. Compare video spatial modes with the same tracker and temporal policy; compare immediate and validated event management using the same observations in one pass. Keep ambiguous references separate from confirmed cases.

Freeze the algorithms and thresholds after the experiments. Keep historical scripts and local outputs; archive unused learning scripts rather than deleting experiment evidence. The cleanup commit is `eb83de6`. The reported 63 unit tests passed after cleanup and the reference event CSV matched. No claims of production readiness, general industrial accuracy or independent improvement are made.
