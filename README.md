# PPE Alert Reliability Lab

An experimental computer vision pipeline for studying the reliability of helmet-compliance alerts. The focus is the logic between object detections and actionable events, rather than training a new detector.

## Demo

The demo illustrates sustained violation detection,
temporal confirmation, event management, and key
experimental findings.

https://github.com/user-attachments/assets/9f6cd87c-9493-4e85-85f0-6625680e7fc6

## Problem

A helmet detection does not necessarily mean a worker is wearing it. A missed detection does not necessarily mean a violation. In video, occlusion, small objects and unstable track IDs can also cause inconsistent decisions and repeated alerts.

This project investigates spatial association, selective re-inference and temporal event validation using a fixed pretrained detector.

## Architecture

```mermaid
flowchart TD
    A[Video frame] --> B[Pretrained YOLOv8s / ONNX Runtime]
    B --> C[Person detections]
    B --> D[Hardhat and no-hardhat detections]
    C --> E[ByteTrack]
    E --> F[Person-PPE association and head validation]
    D --> F
    F --> G{Evidence available?}
    G -->|Yes| I[Current observation]
    G -->|No, cooldown permits| H[Person crop and re-inference]
    G -->|No, cooldown active| I
    H --> I
    I --> J[Per-track history and temporal validation]
    J --> K[Event manager]
    K --> L[Annotated video and event CSV]
```

The video pipeline distinguishes `compliant`, `violation` and `unknown`. It associates PPE evidence using intersection over object area (IoA), checks the upper 25% of a person's box, and uses center distance to break equal-IoA ties. A fresh crop may resolve an unknown observation; cached decisions are not counted again as fresh evidence. When accepted helmet and no-helmet evidence conflict, no-helmet evidence takes priority.

Temporal validation uses a 2-second violation window and a 3-second recovery window, with additional evidence-count, span and gap conditions. Only one event may be active per track. Events close on confirmed recovery, track timeout or the end of the video.

## Results

**Static image development experiment** (30 reviewed images; 85 people with known compliance status):

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Direct no-hardhat baseline | 100.00% | 22.86% | 37.21% |
| Full-person helmet association | 69.05% | 82.86% | 75.32% |
| Head validation + selective crop | 96.43% | 77.14% | 85.71% |
| Crop + violation-priority conflict policy | 96.67% | 82.86% | 89.23% |
| Final crop threshold (0.40) | 96.77% | 85.71% | 90.91% |

These are development-set person-level results, not detector mAP or video event accuracy. The final configuration also produced two unmatched-person alerts and three alerts on uncertain ground-truth persons, reported separately. Including the unmatched alerts as false positives gives 88.24% F1. The static experiment treats missing accepted helmet evidence as a violation; the video system uses a more conservative unknown state.

**Video experiments** (five Kaggle clips; 2,666 frames; about 94 seconds):

- All three spatial modes produced the same events: three alerts in the three-worker helmet-removal clip, and none in the other four clips.
- Selective crop resolved 55 of 562 unknown observations, without changing event counts or alert times. Correctness of these additional decisions was not fully verified.
- Temporal validation reduced issued events from 21 to 3 in a paired replay of the same spatial observations. This is a reduction in alert volume, not a measured reduction in false alerts.
- In the three-worker development clip, immediate alerts produced four events for three continuous violations; temporal validation produced three. One fragmented 0.04-second event was eliminated. Mean estimated alert delay for the validated events was 3.36 seconds.
- No validated alert was issued in the crowded construction clips, despite candidate violations. This is an important limitation, not evidence of perfect precision.

See [experiments](docs/EXPERIMENTS.md) for counts, evaluation scope and failure analysis, and [decisions](docs/DECISIONS.md) for design trade-offs.

## Run locally

Tested with Python 3.11, uv and CPU inference on Windows. Install [uv](https://docs.astral.sh/uv/) and run from the repository root:

```powershell
uv sync --locked
uv run --locked pytest -q
```

The cleanup checkpoint passed 63 unit tests and reproduced the reference video's event CSV. Unit tests cover core logic, not detector accuracy or industrial safety certification.

Download `buildvision-hazards-v0.3.onnx` from the [original model repository](https://huggingface.co/constructelligence/construction-site-safety-hazards) and place it in `models/`. Supply a locally obtained, authorized video under `data/`.

```powershell
uv run --locked python -m src.video_pipeline --video data/videos/kaggle/1.mp4 --mode V-E1
```

Modes: `V-B0` uses full-person association of direct no-hardhat evidence; `V-B1` restricts violation evidence to the head region; `V-E1` adds selective crop. All three use head-based helmet evidence, conflict priority, the same tracker, temporal policy and event management.

Outputs: `outputs/video_evaluation/<video-stem>/<mode>/annotated.mp4`, `events.csv`, and `summary.csv`. Event start times indicate confirmation, not the true onset of a violation. Video timestamps use frame index divided by FPS; CPU throughput is not real-time alert latency.

## Repository layout

```text
src/          Core pipeline, evaluation scripts and review utilities
tests/        Unit tests
configs/      Tracker configurations
docs/         Engineering decisions and experimental results
annotations/ Reviewed reference CSVs (local unless approved for release)
```

`data/`, `models/`, `outputs/`, and `runs/` remain local. Image-review artifacts are excluded from Git as well. See [experiments](docs/EXPERIMENTS.md) for the reproduction sequence and required input files.

## Scope and limitations

This is a research/portfolio prototype, not a production-ready safety system. It does not establish reliable compliance under all conditions. Small or occluded heads, ambiguous headwear, overlapping workers and track identity switches remain unresolved. The video sample is small, some reference labels are uncertain, and training-data overlap with the pretrained model has not been ruled out. No model fine-tuning was performed. CPU processing was slower than the source videos' frame rates.

## Third-party materials

- [Constructelligence construction-site safety hazards model](https://huggingface.co/constructelligence/construction-site-safety-hazards): BuildVision v0.3 weights, published under AGPL-3.0.
- [Ultralytics](https://github.com/ultralytics/ultralytics): detection wrapper and tracker integration; see [licensing terms](https://www.ultralytics.com/license). Retained tracker configurations include upstream notices.
- [Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe), Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Development annotations were reviewed and adapted for person/helmet association and compliance.
- [Sample Videos for Helmet Detection on YOLOv8](https://www.kaggle.com/datasets/ayushraj2349/sample-videos-for-helmet-detection-on-yolov8), Ayush Raj: local video evaluation. Redistribution rights have not been verified; original and annotated videos are not included.
- [Pexels](https://www.pexels.com/license/): supplementary integration-test footage. Any public demo requires a suitable clip and compliance with the applicable media terms.

Project release and licensing must be finalized before public distribution. Third-party assets retain their respective licenses.
