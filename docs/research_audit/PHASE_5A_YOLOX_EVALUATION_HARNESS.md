# TrackGuard AI 2.0 — Phase 5A: YOLOX-Nano Evaluation Harness and Baseline Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, preserving Phase 3A & Phase 3B edits intact)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Hardware:** Windows 11, Python `3.12.5`, `Intel64 Family 6 Model 154 Stepping 3`, `16` logical CPUs, ONNX Runtime `CPUExecutionProvider`  
**Phase 5A Guardrail:** Detection evaluation harness and unchanged `TrackerConfig.v2_video()` baseline **only**. Confidence-adaptive NSA Kalman was **not** implemented yet, `A6` remains disabled (`stage1a_refuse_thresh = 0.0`) in `v2_video()`, `MOT17-04`/`11` are strictly rejected by `validate_dev_sequences()`, and zero historical benchmark files or FRCNN configs were altered.

---

## 1. Files Created or Modified During Phase 5A

| Status | File | Purpose |
|---|---|---|
| **Created** | [`scripts/eval_yolox_dev.py`](../../scripts/eval_yolox_dev.py) | Standalone YOLOX-Nano MOT17 development evaluator with held-out sequence guard, decoupled detection/tracking stages, coordinate scaling, pedestrian-class TrackEval export, reproducibility checks, and isolated Phase 5 preset specs (`A–D`). |
| **Created** | [`tests/test_eval_yolox_dev.py`](../../tests/test_eval_yolox_dev.py) | 4 focused unit tests covering dev-only sequence guardrails (`04`/`11` blocked), preset isolation (`v2_video()` untouched, `C/D` gated until Phase 5B), box scaling/clipping, and class/distractor detector metric math. |
| **Created** | `results/v2/phase5a_yolox_baseline/` | Artifact directory containing [`yolox_dev_baseline.json`](../../results/v2/phase5a_yolox_baseline/yolox_dev_baseline.json), cached detections (`yolox_detections_cache.json`), TrackEval `.txt` runs, and `_repro_tmp/` parity outputs. |
| **Created** | `docs/research_audit/PHASE_5A_YOLOX_EVALUATION_HARNESS.md` | This Phase 5A verification report. |
| **Zero Phase 5A Changes** | `trackguard/`, `backend/`, `frontend/`, `experiments/`, prior `results/` | Verified via `git diff` that Phase 3B code, `TrackerConfig` presets, splits, and historical results remain untouched. |

---

## 2. Evaluation Methodology & Isolated Presets

### 2.1 Application Detector Fidelity
`scripts/eval_yolox_dev.py` instantiates the exact detector configuration used in `backend/app/main.py:46`:
- Model: `models/yolox_nano.onnx` (`input_size=(416, 416)`, `onnxruntime` CPU backend)
- Thresholds: `conf_threshold = 0.20`, `nms_threshold = 0.45` (`per_class_nms`)
- Classes: `TRACKABLE_COCO_CLASSES` (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, `6: train`, `7: truck`, `8: boat`)

### 2.2 Strict Two-Stage Separation (Detection vs. Tracking)
1. **Detection & Detector-Only Evaluation Stage (`run_yolox_detection_stage`):**
   - Decodes frames `1..seqLength` from `data/mot17/videos/<seq>-raw.webm`.
   - Scales frame detections by `coord_scale = (meta.width / video_width, meta.height / video_height)` into MOT17 sequence/GT coordinates and stores unrounded float boxes (`[x, y, w, h, conf, class_id]`) in `yolox_detections_cache.json`.
   - Evaluates **detector-only** quality against `gt/gt.txt` pedestrian ground truth (`cls==1, mark==1`) using greedy `IoU >= 0.50` matching at both `conf >= 0.20` and `conf >= 0.50`, reporting distractor-excluded precision (`MOT17` GT classes `2, 7, 8, 12`).
2. **Tracking & Official TrackEval Stage (`run_tracker_on_yolox_sequence` + `run_trackeval_dev`):**
   - Feeds identical cached detections + video frames + `coord_scale` + `frame_dt_sec = 1.0 / meta.fps` to `TrackGuardTracker.step(...)`.
   - Keeps multi-class tracks active internally (providing valid vehicle/bicycle foreground masks to CMC without cross-class ID contamination via Phase 3B `enforce_class_match=True`), then writes **pedestrian tracks only (`trk.class_id == 0`)** to MOTChallenge `.txt` files for `TrackEval` (`MotChallenge2DBox`, `pedestrian` class).
   - Evaluates `HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `CLR_FP`, `CLR_FN`, `IDs`, `GT_IDs`, plus separate `det_only_fps`, `tracker_only_fps`, `det_plus_tracker_fps`, and `peak_python_mem_mb`.

### 2.3 Registered Phase 5 Experiment Presets (`EXPERIMENT_PRESET_SPECS`)
| Preset ID | Status in Phase 5A | Description |
|---|---|---|
| `A_v2_video_baseline` | **READY (Evaluated here)** | Unchanged `TrackerConfig.v2_video()` (`P1 + P4`, `stage1a_refuse_thresh=0.0`, NSA off) |
| `B_v2_video_a6` | **READY (Queued for Phase 5B)** | Isolated `v2_video()` copy + `stage1a_refuse_thresh = 0.65` (default `v2_video()` untouched) |
| `C_v2_video_nsa` | **PENDING_PHASE_5B** | Raises `NotImplementedError` until `KalmanConfig.use_nsa_conf` is implemented in Phase 5B |
| `D_v2_video_a6_nsa` | **PENDING_PHASE_5B** | Raises `NotImplementedError` until Phase 5B, for combined `A6 + NSA` run after individual runs |

---

## 3. Verification of Alignment, Conversion, Class Filtering, and Reproducibility

| Check | Sequence(s) | Observed Result |
|---|---|---|
| **Frame Alignment & Length** | `MOT17-05` (`837/837`), `MOT17-09` (`525/525`), `MOT17-10` (`654/654`) | **PASS** — `frames_decoded == seq_length`, `extra_frames_after_seq_length: false` on all 3 sequences (`2,016` total frames). |
| **Coordinate Conversion & Bounds** | `05` (`640x480`, scale `1.0x`), `09` & `10` (`960x540 -> 1920x1080`, scale `2.0x`) | **PASS** — `oob_boxes = 0` across all 3 sequences (`[0, width] x [0, height]` preserved cleanly). |
| **Multi-Class Detection & Pedestrian Filtering** | All 3 dev sequences | **PASS** — Detector emitted non-person objects (`539` on `05`, `4` on `09`, `320` on `10`); tracker isolated classes cleanly and filtered `filtered_non_person_rows = 189` (`05`), `0` (`09`), `26` (`10`) prior to TrackEval `pedestrian` scoring. |
| **Repeat Cached Determinism (`SHA-256`)** | `MOT17-05`, `MOT17-09`, `MOT17-10` | **PASS** — `cached_repeat_exact`: `{'MOT17-05-FRCNN': True, 'MOT17-09-FRCNN': True, 'MOT17-10-FRCNN': True}`. |
| **Live Uncached vs. Cached Parity** | `MOT17-05-FRCNN` (`837` frames) | **PASS** — `count_mismatches = 0`, `max_bbox_diff_px = 0.0`, `max_conf_diff = 0.0`, tracking output `output_exact_match = True` (`SHA-256: 68fdcb962816b94e273cf656261a134708745f748834b858516d7a8fb1d9a870`). |
| **Dev Unit & Full Regression Suite** | `pytest` (`TrackGuard AI 2.0`) | **PASS** — **`45 passed, 1 warning in 14.48s`** (`41` existing + `4` new in `tests/test_eval_yolox_dev.py`). |

---

## 4. Baseline Results (`YOLOX-Nano conf=0.20`, Do NOT Mix with FRCNN)

> **Important Scientific Note:** These metrics reflect the CPU `YOLOX-Nano 416x416` (`conf=0.20`) detector rather than MOT17's heavy `Faster R-CNN` (`det/det.txt`) proposals. Do **not** compare these numbers directly against historical FRCNN tables as though both used identical detections.

### 4.1 Stage 1: Standalone `YOLOX-Nano` Detector Evaluation (`IoU >= 0.50` vs. MOT17 GT Pedestrians)

| Sequence | Res (`Video -> GT`) | `detFPS` | GT Pedestrians | Person `>=0.50` / `[0.20,0.50)` | Recall `@0.20` / `@0.50` | Prec Excl-Dist `@0.20` / `@0.50` | F1 Excl-Dist `@0.20` / `@0.50` | Non-Person Dets |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-05-FRCNN` | `640x480 -> 640x480` | `23.52` | `6,917` | `4,189` / `1,836` | `60.71%` / `53.48%` | `69.98%` / `88.47%` | `65.02%` / `66.66%` | `539` |
| `MOT17-09-FRCNN` | `960x540 -> 1920x1080` | `14.28` | `5,325` | `3,042` / `1,887` | `63.59%` / `54.22%` | `77.87%` / `95.28%` | `70.01%` / `69.11%` | `4` |
| `MOT17-10-FRCNN` | `960x540 -> 1920x1080` | `14.77` | `12,839` | `2,893` / `2,681` | `31.55%` / `21.14%` | `75.58%` / `93.81%` | `44.52%` / `34.50%` | `320` |

### 4.2 Stage 2: Unchanged `A_v2_video_baseline` (`TrackerConfig.v2_video()`) TrackEval Results

| Sequence | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | IDs / GT_IDs | `low_conf` (`match/rej`) | `cmc_fb` | `trkFPS` | `det+trk FPS` | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-05-FRCNN` | `33.32` | `38.88` | `28.67` | `42.76` | `44.07` | `83` | `144` | `612` | `3,174` | `107 / 133` | `342 / 1,871` | `76 / 837` | `28.36` | `12.86` | `6.63 MB` |
| `MOT17-09-FRCNN` | `39.72` | `42.46` | `37.40` | `49.49` | `51.76` | `57` | `83` | `182` | `2,330` | `39 / 26` | `199 / 1,692` | `525 / 525` | `54.80` | `11.33` | `5.95 MB` |
| `MOT17-10-FRCNN` | `22.86` | `17.95` | `29.23` | `29.02` | `20.98` | `35` | `121` | `245` | `9,865` | `57 / 57` | `389 / 2,596` | `4 / 654` | `29.90` | `9.89` | `6.35 MB` |
| **`COMBINED_SEQ`** | **`30.34`** | **`29.19`** | **`31.71`** | **`38.20`** | **`33.88`** | **`175`** | **`348`** | **`1,039`** | **`15,369`** | **`203 / 216`** | **`930 / 6,159`** | **`605 / 2,016`** | **`33.06`** | **`11.35`** | **`6.63 MB`** |

---

## 5. Runtime, Observations, and Limitations

1. **Runtime Separation:** Across `2,016` dev frames, `YOLOX-Nano` detection takes **`116.624 s` (`17.29 FPS`)**, while `v2_video()` tracking takes **`60.972 s` (`33.06 FPS`)**, yielding combined `det+trk` throughput of **`11.35 FPS`** (`9.89–12.86 FPS`, `6.63 MB` traced peak Python RAM). Caching exact detections separates detector cost cleanly for rapid Phase 5B tracking ablations.
2. **Nighttime / Small-Scale Detector Bottleneck on `MOT17-10`:** Lowering `conf` from `0.50` to `0.20` recovers `+10.41%` recall on `MOT17-10` (`21.14% -> 31.55%`), but `416x416` `YOLOX-Nano` misses `8,788` of `12,839` dark/distant GT pedestrians (`DetA = 17.95`, tracker `CLR_FN = 9,865`).
3. **Strong Relevance of Phase 5B Experiments (`A6` + `NSA Kalman`):** In `A_v2_video_baseline`, TrackEval reports **`175 IDSW` (`AssA = 31.71`)** and **`1,039 CLR_FP`**, with **`930` low-confidence `[0.20, 0.50)` matches** influencing track trajectories under confidence-blind Kalman `R`. Presets `B_v2_video_a6`, `C_v2_video_nsa`, and `D_v2_video_a6_nsa` are cleanly staged for controlled Phase 5B isolation.
4. **Known Limitation of Preview Videos vs. Full 1080p MP4s:** `MOT17-09` and `MOT17-10` preview `.webm` videos are `960x540` (`0.5x` native height/width), which slightly reduces small-target edge crispness before `YOLOX` `416x416` resize; `scale_detection_to_sequence` keeps geometry exact, and this affects all variants equally because every run shares the exact same cached frames/detections.

---

## 6. Exact Reproduction Commands

```powershell
# 1. Inspect registered Phase 5 presets
python "D:\Documents\TrackGuard AI 2.0\scripts\eval_yolox_dev.py" --list-presets

# 2. Run YOLOX-Nano MOT17-dev baseline + reproducibility & live-parity verification
python "D:\Documents\TrackGuard AI 2.0\scripts\eval_yolox_dev.py" --variants A_v2_video_baseline --verify-reproducibility

# 3. Run the complete automated test suite (45 tests)
pytest -v -c "D:\Documents\TrackGuard AI 2.0\pyproject.toml" "D:\Documents\TrackGuard AI 2.0\tests"
```
