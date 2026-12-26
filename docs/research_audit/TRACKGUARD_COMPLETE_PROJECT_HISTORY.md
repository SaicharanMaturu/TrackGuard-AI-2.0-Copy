# TrackGuard AI 2.0 — Complete Project History

**Repository:** `D:\Documents\TrackGuard AI 2.0` (`trackguard-2.0` worktree; linked `main` worktree at `D:\Documents\Trackguard AI`)  
**Remote Configured:** `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git`  
**HEAD Commit (`trackguard-2.0`):** `ae06ce2` (preceded by `56190da`, branched from `main` @ `7b1e389`)  
**Audit Scope:** Reconstructed directly from Git commits (`dc9bdb3` through `ae06ce2`), `experiments/sequence_split.md`, `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`, `results/`, `docs/`, and source code. Unknown items or unrecorded micro-steps are marked explicitly rather than invented.

---

## 1. Original Project Objectives (RSKD Labs CV-2)

**TrackGuard AI** was created from scratch for the RSKD Labs Computer Vision Internship Assessment (**CV-2**: *"Keep the ID: tracking from a moving camera"*). Its core constraints and goals were:

- **Research question:** Can CPU-friendly Camera Motion Compensation (CMC) improve multi-object identity preservation compared with an uncompensated motion tracker?
- **No external complete trackers:** Do not wrap SORT, DeepSORT, ByteTrack, BoT-SORT, or StrongSORT as the association engine; build Kalman prediction, composite association costing, gating, Hungarian matching, and track lifecycle state management independently.
- **CPU-only constraint:** All inference and container execution must run purely on CPU without PyTorch/CUDA dependencies inside runtime deployment.
- **Assessment scoring categories:** Finished product (25 pts), Tracker (25 pts), Measurement (20 pts), Walkthrough video (10 pts), Scaling questions (10 pts), Code & README (10 pts).

---

## 2. Phase-by-Phase Reconstruction from Git History

All `10` commits on `trackguard-2.0` span **TrackGuard AI 1.0 (`dc9bdb3` -> `7b1e389`)** and **TrackGuard AI 2.0 (`56190da` -> `ae06ce2`)**:

| Commit | Date / Branch | Milestone | Key Changes & Verified Facts |
|---|---|---|---|
| `dc9bdb3` | `2026-12-23` (`main` ancestry) | **Phase 1: Split & Architecture** | Committed `experiments/sequence_split.md` **before any tuning**, locking Tuning (`MOT17-02-FRCNN`, `MOT17-05-FRCNN`) and Held-Out Testing (`MOT17-04-FRCNN`, `MOT17-11-FRCNN`), plus `docs/architecture_and_compliance.md`, `scripts/download_mot17.py`, `scripts/inspect_mot17.py`. |
| `3dc54d3` | `2026-12-23` (`main` ancestry) | **Phase 2: Baseline Tracker (Version A)** | Implemented `trackguard/config.py`, `geometry.py`, `kalman.py` (8-D `[cx, cy, w, h, vx, vy, vw, vh]` Joseph-form KF), `association.py` (`0.65 IoU + 0.25 norm_dist + 0.10 scale`), `track.py` (`max_age=30`, `min_hits=2`), `tracker.py`, `mot17.py`, and initial unit tests (`tests/test_tracker.py`). |
| `fe492b4` | `2026-12-23` (`main` ancestry) | **Phase 4: CMC (Version B)** | Implemented `trackguard/tracker/cmc.py` (background-masked Shi-Tomasi corners, bidirectional FB Lucas-Kanade optical flow, RANSAC `estimateAffinePartial2D`, 7 safety gates, `static_deadband_px=0.4`), `tests/test_cmc.py`, `results/tuning_baseline.json`, and `results/tuning_comparison.json`. |
| `0bb4dfb` | `2026-12-23` (`main` ancestry) | **Phase 5: Held-Out Test & 1.0 ID Switches** | Executed frozen held-out test comparison (`results/test_comparison.json`: Baseline `46.36` -> CMC `46.54` HOTA; `MOT17-11` HOTA `39.38 -> 40.60`, `IDSW=74`), generated 3 `1.0` ID-switch analyses (`results/id_switches/analysis.md` + 3 PNGs), and comparison chart (`results/mot17_comparison_chart.png`). |
| `a167075` | `2026-12-23` (`main` ancestry) | **Phase 6–7: Product & Docker Stack** | Added `YOLOXOnnxDetector`, `process_video()`, FastAPI `backend/app/`, React+TS `frontend/`, Nginx `gateway/`, `docker-compose.yml`, `samples/mot17_05_moving_8s.mp4`, and `tests/test_api_and_video.py`. |
| `28a13ce` | `2026-12-23` (`main` ancestry) | **Phase 8: Docs & Walkthrough Script** | Added TrackGuard 1.0 `README.md`, `docs/scaling_answers.md`, and `docs/walkthrough_script.md`. |
| `d0dc1fe` | `2026-12-23` (`main` ancestry) | **Cleanups & Evaluator Fix** | Updated `.gitignore` to keep task PDFs untracked (`*.pdf`) and fixed `TrackEval` `sys.path` in `trackguard/eval/mot17.py`. |
| `7b1e389` | `2026-12-23` (`main` HEAD) | **Final 1.0 Verification** | Installed WSL 2 + Docker Desktop on `D:`, deployed 1.0 stack on `:8080`, verified `/health`, `/track`, video output, UI, and committed `docs/FINAL_VERIFICATION_REPORT.md`. |
| `56190da` | `2026-12-23` (`trackguard-2.0`) | **TrackGuard AI 2.0 Core + Dev Ablations** | Recorded earlier 1.0 low-conf ablations (`results/low_conf_*`, `results/heldout_guard_c3_unlim/`), `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`, and implemented all four TrackGuard 2.0 components (`fast_mode` CMC, `freeze_size_on_miss`, HSV clothing appearance, `max_lost_seconds=4.0`), validated on held-out `MOT17-04/11` (`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`). |
| `ae06ce2` | `2026-12-24` (`trackguard-2.0` HEAD) | **v2_video Split, A6 Candidate & Complete Docs** | Implemented P1–P4 findings, separated `TrackerConfig.v2()` (benchmark) from `TrackerConfig.v2_video()` (`P1+P4` for uploaded video) and `TrackerConfig.v2_candidate()` (`A6` `stage1a_refuse_thresh=0.65`), updated FastAPI/Docker (`:8081`), wrote `README.md`, `docs/*`, `evidence/*`, and `TRACKGUARD_AI_COMPLETE_REVIEW.md`. |

*(Note: After `7b1e389`, an unmerged comparison run on `MOT17-13-FRCNN` remained untracked inside the `1.0` worktree at `D:\Documents\Trackguard AI\results\mot17_13_comparison\`: Baseline `44.51` HOTA / `196` IDSW / `29.50` total FPS vs. CMC `45.17` HOTA / `190` IDSW / `12.00` total FPS.)*

---

## 3. Evolution of the Tracking Algorithm

### Stage 1 — TrackGuard 1.0 (`main` @ `7b1e389`)
- **Kalman & Geometry:** Linear 8-D `[cx, cy, w, h, vx, vy, vw, vh]` filter (`dt = 1.0` frame units) with dimension-proportional process/measurement noise, pixel floors (`1.0 px` / `0.25 px`), clamp `>= 4.0 px`, and Joseph-form covariance update.
- **Association:** Two-stage priority (`confirmed` -> `tentative`), weighted cost `0.65*(1-IoU) + 0.25*(dist/1.25) + 0.10*scale_diff`, 4 hard gates, Hungarian `linear_sum_assignment`.
- **CMC:** Background Shi-Tomasi (`max_corners=300`), forward + backward LK optical flow (`fb_error <= 2.5 px`), RANSAC partial affine, `0.4 px` static-camera deadband, 7 physical/quality fallback checks. **Cost bottleneck on CPU:** bidirectional LK flow ran every frame (`MOT17-13` total FPS `29.50 -> 12.00`).
- **Limitation diagnosed:** Fixed `max_age=30` (`1.0s` at 30 FPS vs `2.14s` at 14 FPS), unbounded `vw/vh` size drift during misses, no appearance cue during crossings or occlusion recovery.

### Stage 2 — Low-Confidence Second-Pass Experiments (Rejected from 1.0 Benchmark Default)
Between 1.0 verification and 2.0, three ByteTrack-style Stage `3b` `[low_det_confidence, 0.50)` experiments were ran on `MOT17-05, 09, 10`:
1. **`low_conf_experiment` (`low_pass_min_iou=0.25`):** Tested `0.15, 0.20, 0.25`. `0.20` raised dev HOTA (`39.30 -> 39.88`) but added false positives and IDSW on noisy night sequence `MOT17-10` (`IDSW 166 -> 182`, `FP 617 -> 729`).
2. **`low_conf_iou_ablation` (`low_det_confidence=0.20`):** Tightened `low_pass_min_iou` (`0.25 -> 0.35 -> 0.40`). `0.40` reached dev HOTA `40.25`, IDF1 `45.67`, yet diagnostics (`DIAGNOSTIC_REPORT.md`) caught `"ghost track"` survival (`MOT17-10 Track 28` kept alive indefinitely by background clutter).
3. **`low_conf_guard_ablation` (`c3_unlim`) & Held-Out Rejection (`heldout_guard_c3_unlim`):** Added `consecutive_low_conf_updates < 3` and `reset_time_since_update=False`. It passed dev checks (`40.20` HOTA, killed `Track 28`), **but regressed on held-out moving `MOT17-11`** (`HOTA 40.60 -> 40.06`, `IDF1 41.36 -> 41.02`, `IDSW 74 -> 78`, `FP 129 -> 167`). Therefore it was **correctly rejected** from the MOT17 benchmark default.

### Stage 3 — Workflow Comparison & Design of TrackGuard AI 2.0
Comparing the author's **`Claude + Keep the ID`** and **`Antigravity + TrackGuard AI`** workflows (`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`), TrackGuard AI 2.0 integrated four ideas into `Antigravity + TrackGuard AI` while explicitly rejecting `det_score_min=0.95` and deadband removal:
- **A. `fast_mode` CMC (`cmc.py`):** Feature reuse up to `10` frames (`>= 45%` survival) + skip backward LK when forward RANSAC consensus satisfies `inlier_ratio >= 0.70` and `median_residual <= 1.5 px`. *(Pyramids were NOT cached because OpenCV 4.10 Python `calcOpticalFlowPyrLK` rejected `buildOpticalFlowPyramid` outputs directly — recorded in `results/v2/TRACKGUARD_2_0_REPORT.md`.)*
- **B. `freeze_size_on_miss` (`track.py`):** Zero `vw, vh` when missed.
- **C. Dual-region HSV clothing appearance (`appearance.py` + Stage 1a/1b split):** 72-D Bhattacharyya embedding (`8x4` `H,S` + `4` `V` with `v_weight=0.10`), EMA `alpha=0.10`, active `Stage 1a` matched before coasting `Stage 1b` (`Pass A` veto `0.75` + `Pass B` wide rescue `>= 0.85`).
- **D. Seconds-based `max_lost_seconds = 4.0` (`track.py`):** Frame-rate-independent occlusion survival.

On held-out `MOT17-04 + 11`, `TrackerConfig.v2()` improved HOTA `46.54 -> 50.92`, IDF1 `51.56 -> 56.87`, MOTA `54.08 -> 54.31`, and cut IDSW `142 -> 80 (-43.7%)`.

### Stage 4 — Uploaded-Video Failure Investigation (`P1–P4`) & Preset Separation
Testing `v2()` with `YOLOX-Nano` on a user-uploaded 13.38s (`401`-frame) street clip revealed box dropouts and ID handoffs. Four targeted fixes (`P1–P4`) were tested on both the street video and a 9-way MOT17 dev isolation:
- **P1** (Guarded low-conf `0.20–0.50`, `IoU>=0.40`, `<=3` consec) fixed street-video dropouts (`short 7->1, gaps 126->80`) but added FRCNN clutter on `MOT17-10`.
- **P2** (Relaxed Pass-A `0.75->0.45` grace + Pass-B tiebreakers) **regressed** MOT17 dev (`HOTA 44.72 -> 44.22`, `IDF1 53.14 -> 51.53`) — **rejected**.
- **P3** (`velocity_damp` `after=1.0s, tau=0.75s`) gained dev HOTA (`44.72 -> 45.74`) mostly on `MOT17-10` while hurting 14 FPS `MOT17-05` (`-0.99` HOTA), so it was **kept disabled** pending dedicated validation.
- **P4** (Step-4 duplicate init suppression `IoU>=0.38` + `sim>=0.85 or IoA>=0.80`) removed overlapping YOLO double-boxes (`tracks 27->22` on street video) with zero MOT17 FRCNN regression.

Decision: `TrackerConfig.v2()` stays pure for MOT17 benchmarking; `TrackerConfig.v2_video()` (`v2 + P1 + P4`) powers uploaded videos via `process_video()` + `YOLOXOnnxDetector(conf_threshold=0.20)`.

### Stage 5 — Advanced Identity Consistency Research (`A`-Series & `A6` Held-Out Validation)
Dev trace diagnostics across `188` raw dev switches showed `120 / 188 (63.8%)` occurred in **Stage 1a** because Stage 1a ignored `det_hists`. Across 17 isolated ablations (`results/v2/adv_identity_ablation.json`), `B1/B2` (`Pass B` changes), `C1` (Stage-1b split), `D1–D3` (damping), `E1` (EMA IoU gate), and `A1` (soft appearance cost) were **all rejected**. Hard Stage-1a refusal thresholds (`A3–A9`: `0.50` to `0.70`) peaked cleanly at `A5` (`0.60`, lowest IDSW `170`) and **`A6` (`0.65`, best HOTA `46.63`, IDF1 `55.57`)**. Held-out validation (`results/v2/final_candidate_heldout_validation.json`) verified **`A6` (`TrackerConfig.v2_candidate()`)** across *both* unseen sequences (`HOTA 50.92 -> 53.02`, `IDF1 56.87 -> 60.11`, `IDSW 80 -> 60`). It remains opt-in (`v2_candidate()`) rather than overwriting `v2()`.

---

## 4. Major Bug Fixes & Engineering Events Recorded in History
1. **`TrackEval` `sys.path` & NumPy 2.x shim (`d0dc1fe`, `trackguard/eval/mot17.py`):** Added `np.float/int/bool` compatibility attributes and dynamic `third_party/TrackEval` path injection without mutating `third_party` files.
2. **Docker Compose Coexistence & `/health` Version Fix (`ae06ce2`):** Resolved container name/port collision against 1.0 (`trackguard2-*` containers, host port `8081:80`), updated `/health` to `version: "2.0.0"` and `tracker_mode: "v2_video_cmc_appearance_p1_p4"`, and ensured `process_video` calls `TrackerConfig.v2_video()` without losing 2.0 flags when `mode="baseline"` disables CMC.
3. **Observed Residual Code Bug (Unfixed on `HEAD`):** `trackguard/tracker/cmc.py:23-32` defines `def reset(self)` twice, leaving `_prev_pts` and `_frames_since_reseed` uncleared between `reset()` and the next `_prev_gray is None` frame init.
