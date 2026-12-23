# MOT17 Sequence Split Declaration

**Committed before any tracker parameter tuning or algorithm ablation.**

## Selected Split

| Role | Sequence | Camera Motion | Resolution (`seqinfo.ini`) | Preview Video Resolution | Scale Factor | Frames | FPS | FRCNN Detections | Reason for Selection |
|---|---|---|---|---|---|---|---|---|---|
| **Tuning (Still)** | `MOT17-02-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 600 | 30 | 8,186 | Static elevated street scene with moderate crowding and partial occlusions; used to tune baseline Kalman filter, association cost weights, gates, and track lifecycle. |
| **Tuning (Moving)** | `MOT17-05-FRCNN` | Moving | `640x480` | `640x480` | `1.0x` | 837 | 14 | 3,848 | Handheld moving camera at lower frame rate (14 FPS), producing significant inter-frame camera displacement; used to tune Camera Motion Compensation (CMC) optical flow and RANSAC fallback thresholds. |
| **Testing (Still)** | `MOT17-04-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 1,050 | 30 | 28,406 | Held-out static street scene with dense pedestrian traffic and long-duration occlusions. Never inspected or used during parameter tuning. |
| **Testing (Moving)** | `MOT17-11-FRCNN` | Moving | `1920x1080` | `960x540` | `2.0x` | 900 | 30 | 6,007 | Held-out forward-moving camera inside a busy shopping corridor with background parallax and scale changes. Never inspected or used during parameter tuning. |

## Experimental Discipline Rules

1. **Strict Separation:** All parameter selection and qualitative tuning decisions are made exclusively on `MOT17-02-FRCNN` and `MOT17-05-FRCNN`.
2. **Zero Test Leakage:** `MOT17-04-FRCNN` and `MOT17-11-FRCNN` are evaluated only once per frozen tracker configuration (`Baseline` and `Improved + CMC`) to obtain the unbiased held-out results table.
3. **Identical Conditions:** Both `Baseline` and `Improved + CMC` share the exact same FRCNN detections (`det/det.txt`), Kalman parameters, association weights/gates, and lifecycle thresholds. The only variable changed between Version A and Version B is enabling Camera Motion Compensation (`cmc.enabled = True`).
4. **Coordinate Alignment:** Preview `.webm` videos for `MOT17-02`, `MOT17-04`, and `MOT17-11` are `960x540` while `seqinfo.ini` and `det/det.txt` are `1920x1080` (2.0x scale). Foreground masks and estimated affine camera translations are scaled cleanly between video pixels and `seqinfo.ini` coordinates.
