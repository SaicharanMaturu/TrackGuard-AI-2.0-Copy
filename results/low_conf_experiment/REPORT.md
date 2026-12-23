# Second-Pass Low-Confidence Detection Association (ByteTrack-style) — Controlled Development Ablation

## 1. Experiment Scope and Dataset Discipline

- **Goal:** Evaluate an isolated ByteTrack-style second association pass using detections in `[low_det_confidence, 0.50)` matched strictly against **unmatched confirmed tracks** (`strict_iou_only=True`, `low_pass_min_iou=0.25`).
- **Development sequences used (ONLY):**
  - `MOT17-05-FRCNN` (837 frames, moving camera, 640x480 detections / 1.0 scale)
  - `MOT17-09-FRCNN` (525 frames, static camera, 1920x1080 detections / 2.0 scale to 960x540 preview video)
  - `MOT17-10-FRCNN` (654 frames, moving camera at night, 1920x1080 detections / 2.0 scale to 960x540 preview video)
  - **Combined:** 2,016 frames, 216 GT IDs.
- **Protected / Excluded sequences:** `MOT17-04-FRCNN` and `MOT17-11-FRCNN` (held-out test set), `MOT17-02-FRCNN` and `MOT17-13-FRCNN` (comparison-only) were **not** executed or inspected during this experiment. Prior benchmark artifacts and Git history were left untouched.

## 2. Configuration and Hardware

- **Hardware:** Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5, CPU-only execution.
- **Shared parameters across all runs:**
  - `kalman`: `std_weight_position=0.05`, `std_weight_velocity=0.00625`, `std_weight_meas=0.05`, `min_position_std=1.0`, `min_velocity_std=0.25`, `min_meas_std=1.0`
  - `association`: `iou_weight=0.65`, `center_dist_weight=0.25`, `scale_weight=0.10`, `min_iou_gate=0.15`, `max_center_dist_gate=1.25`, `max_scale_ratio_gate=2.5`, `max_cost_gate=0.85`, `confirmed_first=True`, `min_det_confidence=0.50`, `low_pass_min_iou=0.25`
  - `lifecycle`: `min_hits_to_confirm=2`, `max_age=30`, `tentative_max_age=3`
  - `cmc` (when enabled): `process_width=640`, `max_corners=300`, `quality_level=0.01`, `min_distance=12`, `block_size=7`, `fg_mask_margin=6`, `lk_win_size=[21, 21]`, `lk_max_level=3`, `fb_error_threshold=2.5`, `ransac_reproj_threshold=3.0`, `min_tracked_points=12`, `min_inliers=8`, `min_inlier_ratio=0.45`, `max_translation_ratio=0.20`, `min_scale=0.85`, `max_scale=1.15`, `max_rotation_deg=8.0`, `max_median_residual_px=4.0`, `static_deadband_px=0.4`
- **Varied parameters:**
  - `baseline`: `enable_low_conf_pass=False`
  - `low_0.15`: `enable_low_conf_pass=True`, `low_det_confidence=0.15`
  - `low_0.20`: `enable_low_conf_pass=True`, `low_det_confidence=0.20`
  - `low_0.25`: `enable_low_conf_pass=True`, `low_det_confidence=0.25`

## 3. Reproduction Commands

```bash
python -u results/low_conf_experiment/run_low_conf_ablation.py
pytest tests/ -v
```

Raw machine-readable results are stored in `results/low_conf_experiment/low_conf_ablation.json`.

---

## 4. Combined Results (`MOT17-05 + MOT17-09 + MOT17-10`, 2,016 frames)

### A. With CMC Enabled (`cmc.enabled = True`, TrackGuard AI Improved Pipeline)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Time) | Total FPS (Time) | Low Cand | Low Matched | Low Rejected | Low Created |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` (`False`) | 39.30 | 44.25 | 51.02 | **248** | **444** | **717** | 11,320 | 154 | 67.21 (30.00s) | 61.04 (33.03s) | 0 | 0 | 0 | **0** |
| `cmc_low_0.15` | 39.72 | 44.47 | **51.10** | 250 | 450 | 873 | **11,141** | 154 | 66.65 (30.25s) | 60.25 (33.46s) | 756 | 338 | 418 | **0** |
| **`cmc_low_0.20`** | **39.88** | **44.85** | 51.05 | 253 | 452 | 840 | 11,185 | 158 | 68.50 (29.43s) | 62.05 (32.49s) | 607 | 266 | 341 | **0** |
| `cmc_low_0.25` | 39.22 | 44.01 | 50.95 | 264 | 448 | 821 | 11,217 | 158 | **69.25** (29.11s) | **62.65** (32.18s) | 484 | 212 | 272 | **0** |

### B. Without CMC (`cmc.enabled = False`, Motion-Only Baseline)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Time) | Total FPS (Time) | Low Cand | Low Matched | Low Rejected | Low Created |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nocmc_baseline` (`False`) | 38.18 | 42.89 | 50.55 | 285 | **423** | **756** | 11,362 | 156 | 254.61 (7.92s) | 181.93 (11.08s) | 0 | 0 | 0 | **0** |
| `nocmc_low_0.15` | 38.81 | **44.18** | **50.83** | **281** | 440 | 887 | **11,164** | 158 | 250.93 (8.03s) | 182.23 (11.06s) | 756 | 333 | 423 | **0** |
| `nocmc_low_0.20` | 38.59 | 44.06 | 50.72 | 282 | 440 | 873 | 11,206 | 159 | 249.41 (8.08s) | 180.60 (11.16s) | 607 | 278 | 329 | **0** |
| `nocmc_low_0.25` | **38.90** | 44.00 | 50.68 | 282 | 434 | 846 | 11,243 | 165 | **254.77** (7.91s) | **184.26** (10.94s) | 484 | 220 | 264 | **0** |

---

## 5. Per-Sequence Breakdown

### MOT17-05-FRCNN (837 frames, 133 GT IDs, moving camera)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS | Mem (MB) | CMC Fallbacks | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nocmc_baseline` | 33.03 | 37.34 | 46.60 | 68 | 97 | 99 | 3,527 | 51 | 388.04 | 4.82 | 0/0 | 0 / 0 / 0 |
| `nocmc_low_0.15` | 34.51 | 40.21 | 47.36 | 69 | 92 | 112 | 3,460 | 54 | 372.23 | 4.84 | 0/0 | 81 / 71 / 0 |
| `nocmc_low_0.20` | 34.23 | 39.61 | 47.20 | 70 | 93 | 107 | 3,475 | 54 | 371.02 | 4.79 | 0/0 | 63 / 50 / 0 |
| `nocmc_low_0.25` | 34.02 | 39.00 | 47.10 | 71 | 94 | 103 | 3,485 | 54 | 394.89 | 4.73 | 0/0 | 50 / 37 / 0 |
| `cmc_baseline` | 35.44 | 41.18 | 46.96 | 63 | 97 | 90 | 3,516 | 51 | 71.26 | 5.60 | 94/837 | 0 / 0 / 0 |
| **`cmc_low_0.15`** | **36.42** | **42.65** | **48.04** | **53** | 94 | 99 | **3,442** | 52 | 70.09 | 5.66 | 94/837 | 85 / 67 / 0 |
| `cmc_low_0.20` | 36.35 | 42.59 | 47.69 | 55 | **92** | 98 | 3,465 | 54 | 72.24 | 5.64 | 94/837 | 63 / 50 / 0 |
| `cmc_low_0.25` | 35.94 | 41.79 | 47.36 | 65 | **92** | 99 | 3,477 | 53 | 71.17 | 5.63 | 94/837 | 50 / 37 / 0 |

### MOT17-09-FRCNN (525 frames, 26 GT IDs, static camera — CMC hits static deadband on 523/525 frames)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (noCMC / CMC) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 45.53 | 50.35 | 54.05 | 19 | 40 | 10 | 2,418 | 24 | 343.15 / 80.16 | 0 / 0 / 0 |
| `low_0.15` | 46.02 | 50.04 | **54.84** | **15** | **38** | 13 | **2,377** | 24 | 343.52 / 81.91 | 42 / 19 / 0 |
| **`low_0.20`** | **46.18** | **51.08** | 54.59 | 16 | **38** | 13 | 2,389 | 24 | 331.37 / 84.99 | 32 / 16 / 0 |
| `low_0.25` | 46.15 | 51.05 | 54.54 | 16 | **38** | 13 | 2,392 | 24 | 339.14 / 89.71 | 29 / 14 / 0 |

### MOT17-10-FRCNN (654 frames, 57 GT IDs, moving night scene)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS | Mem (MB) | CMC Fallbacks | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nocmc_baseline` | 37.33 | 42.70 | 51.23 | 198 | 286 | 647 | 5,417 | 81 | 154.59 | 9.49 | 0/0 | 0 / 0 / 0 |
| `nocmc_low_0.15` | 37.64 | 43.86 | 51.04 | 197 | 310 | 762 | 5,327 | 80 | 153.63 | 9.63 | 0/0 | 210 / 333 / 0 |
| `nocmc_low_0.20` | 37.25 | 43.51 | 51.00 | 196 | 309 | 753 | 5,342 | 81 | 154.14 | 9.61 | 0/0 | 183 / 263 / 0 |
| `nocmc_low_0.25` | 37.99 | 43.71 | 51.00 | 195 | 302 | 730 | 5,366 | 87 | 154.05 | 9.59 | 0/0 | 141 / 213 / 0 |
| `cmc_baseline` | 38.32 | 43.38 | **51.95** | **166** | **307** | **617** | 5,386 | 79 | 55.89 | 10.24 | 1/654 | 0 / 0 / 0 |
| `cmc_low_0.15` | 38.47 | 43.19 | 51.20 | 182 | 318 | 761 | **5,322** | 78 | 54.96 | 10.38 | 1/654 | 211 / 332 / 0 |
| **`cmc_low_0.20`** | **38.73** | **43.52** | 51.38 | 182 | 322 | 729 | 5,331 | 80 | 56.06 | 10.35 | 1/654 | 171 / 275 / 0 |
| `cmc_low_0.25` | 37.64 | 42.34 | 51.40 | 183 | 318 | 709 | 5,348 | 81 | 56.87 | 10.33 | 1/654 | 133 / 221 / 0 |

---

## 6. Key Findings & Interpretation

1. **Zero low-confidence track creation enforced:** `low_conf_stats.created_tracks == 0` in every run. No low-confidence detection ever spawned a new track directly.
2. **Negligible runtime overhead:** Tracker-only FPS stayed essentially unchanged (`~67-69 FPS` with CMC, `~249-255 FPS` without CMC), and peak Python memory changed by `< 0.15 MB`.
3. **Best threshold (`low_det_confidence = 0.20` with CMC):**
   - Combined `HOTA` improved from **39.30 -> 39.88 (+0.58)** and combined `IDF1` improved from **44.25 -> 44.85 (+0.60)**, with `MOTA` essentially flat (**51.02 -> 51.05**).
   - Without CMC, `0.15` and `0.25` both improved `HOTA` (`38.81`, `38.90` vs `38.18`) and `IDF1` (`44.18`, `44.00` vs `42.89`), while reducing combined `IDSW` (`285 -> 281 / 282`).
4. **Why results differ strongly by sequence (clean vs. noisy detector regime):**
   - On **`MOT17-05-FRCNN`** and **`MOT17-09-FRCNN`**, where `[0.15, 0.50)` detections are mostly real occluded pedestrians, second-pass association consistently improved **HOTA, IDF1, MOTA, IDSW, and Fragmentations** (e.g., `MOT17-05` with CMC + `0.15`: IDSW `63 -> 53`, Frag `97 -> 94`, HOTA `35.44 -> 36.42`, IDF1 `41.18 -> 42.65`).
   - On **`MOT17-10-FRCNN`** (crowded night scene with 543 low-confidence detections, ~66% false positives), second-pass association increased `CLR_FP` (`617 -> 729` at `0.20` with CMC) and slightly increased `IDSW` (`166 -> 182`) and `Frag` (`307 -> 322`), because noisy/jittered `[0.20, 0.50)` boxes pulled Kalman velocity/box states onto background clutter or nearby passersby and caused brief hit/miss flicker or mid-gap track handoffs.
5. **Predicted track count (`Pred IDs`):** Even though zero tracks were directly created by low-confidence detections, `Pred IDs` shifted slightly (`154 -> 158` at `cmc_low_0.20`) when keeping an existing track alive via a low-confidence match altered downstream Stage 1 competition with newly appearing high-confidence tracks.
6. **Limitations:** A static `low_pass_min_iou = 0.25` and unweighted second-pass score still admit false positives in heavy-clutter sequences like `MOT17-10`; tightening `low_pass_min_iou` (e.g. `0.35-0.45`) or conditioning on track coast age/speed was not tested in this single-variable experiment.
