# TrackGuard AI 2.0 — Motion-Aware Multi-Object Tracking and Identity Preservation System

**RSKD Labs Computer Vision Internship Assessment (CV-2)**

> **Core Research Question:** Can CPU-friendly global Camera Motion Compensation (CMC), paired with seconds-based track retention and dual-region clothing-colour association, preserve target identities across moving cameras and occlusions better than an uncompensated baseline tracker?

---

## Table of Contents

1. [Problem Statement & Overview](#1-problem-statement--overview)
2. [System Capabilities & End-to-End Workflow](#2-system-capabilities--end-to-end-workflow)
3. [System Architecture](#3-system-architecture)
4. [Tracking Engine — Technical & Mathematical Foundations](#4-tracking-engine--technical--mathematical-foundations)
5. [Development Improvements P1–P4 & Configuration Separation](#5-development-improvements-p1p4--configuration-separation)
6. [Benchmark Methodology & MOT17 Held-Out Results](#6-benchmark-methodology--mot17-held-out-results)
7. [Identity-Switch Evidence](#7-identity-switch-evidence)
8. [API Documentation](#8-api-documentation)
9. [Installation & Deployment](#9-installation--deployment)
10. [Limitations & Future Work](#10-limitations--future-work)
11. [Repository Structure & Additional Deliverables](#11-repository-structure--additional-deliverables)

---

## 1. Problem Statement & Overview

Object detection answers **what** is in a single image frame and **where** it is located, producing an independent set of unordered bounding boxes on every frame. **Multi-Object Tracking (MOT)** goes a step further: it links detections across time into coherent temporal trajectories, assigning each real-world object a unique, persistent identity (`track_id`) from entry to exit.

Maintaining persistent IDs across video frames is difficult for three coupled reasons:

- **Camera ego-motion:** On handheld cameras or moving platforms (such as small vessels), platform pan, tilt, and translation shift every stationary background object in image coordinates. At lower frame rates, an entire pedestrian width can vanish between consecutive frames, causing image-space overlap (`IoU`) to drop to zero even when the object never moved in the real world.
- **Occlusion and detector dropout:** Targets frequently pass behind foreground objects, railings, or each other. Detectors produce partial boxes, confidence drops below high-confidence thresholds, or complete frame misses.
- **Identity switches:** When a tracker loses continuity during an occlusion or camera pan—or when two targets cross paths—the tracker either spawns a **brand-new track ID** on re-emergence or **swaps IDs** between adjacent targets. In maritime situational awareness, robotics, or safety monitoring, an identity switch silently breaks velocity estimation, dwell-time analytics, and obstacle avoidance state.

**TrackGuard AI 2.0** implements an original, transparent, CPU-only tracking engine from scratch (8-state linear Kalman filter, composite geometric association cost, Hungarian assignment, two-stage confirmed/coasting lifecycle, optical-flow RANSAC CMC, and HSV clothing-colour re-identification) delivered inside a containerized FastAPI + React + Nginx application.

---

## 2. System Capabilities & End-to-End Workflow

When a user submits a video through the web dashboard or REST API, the system executes the following pipeline:

1. **Upload:** The React + TypeScript UI (or `curl` client) sends a multipart MP4/WebM/AVI/MOV/MKV/M4V clip (`<= 20s`, `<= 100 MB`) to `POST /track` via the Nginx gateway.
2. **Backend Validation & Queueing:** FastAPI (`backend/app/main.py`) validates extension, size, decodable frames, and duration (`<= 20.0s`), creates a non-blocking job in `JobManager` (`ThreadPoolExecutor`, 2 workers), and returns HTTP `202` with a `job_id`.
3. **Detection (`trackguard/detector/yolox_onnx.py`):** Each decoded BGR frame is letterboxed to `416x416` and run through quantized CPU `YOLOX-Nano` ONNX Runtime (with an OpenCV DNN fallback), retaining detections at `conf_threshold = 0.20` (`person` and vehicle COCO classes).
4. **Motion Prediction & CMC (`kalman.py`, `cmc.py`):** Active tracks advance via the 8-state Kalman filter. When CMC is enabled (`mode=cmc`), global 2D affine camera motion is estimated from background features outside foreground boxes and applied to warp predicted track centers, sizes, velocities, and covariances.
5. **Custom Data Association (`association.py`, `appearance.py`):** Confirmed active tracks match first, followed by coasting/lost confirmed tracks (with dual-region HSV colour veto & rescue), tentative tracks, and—in the uploaded-video preset (`TrackerConfig.v2_video()`)—a guarded second pass over `[0.20, 0.50)` detections plus Step-4 duplicate birth suppression.
6. **Identity Lifecycle (`track.py`, `tracker.py`):** Tracks transition cleanly through `TENTATIVE -> CONFIRMED -> DELETED` using monotonic integer IDs, retaining occluded targets up to `max_lost_seconds = 4.0s`.
7. **Live Progress Reporting:** As frames complete, `JobManager` updates percentage progress and frame counts readable via `GET /track/{job_id}`.
8. **Annotated Output & Trajectory Export:** Trailing paths, color-coded bounding boxes, and HUD telemetry are rendered onto each frame, transcoded with `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for browser playback, and returned alongside per-track `first_seen`, `last_seen`, confidence, class name, and trajectory history.

| Capability | Implementation |
|---|---|
| **Tracker Engine** | Custom `TrackGuardTracker` (`BoxKalmanFilter`, composite cost + gating, `linear_sum_assignment`, lifecycle state machine) |
| **Benchmark vs. Video Presets** | `TrackerConfig.v2()` (frozen Original 2.0 MOT17 baseline) & `TrackerConfig.v2_video()` (P1 + P4 enabled for live uploaded video) |
| **Camera Motion Compensation** | Masked Shi-Tomasi corners + pyramidal LK optical flow + RANSAC 2D partial affine + `fast_mode` feature reuse & conditional single-pass verification + 7 safety fallbacks |
| **Appearance Descriptor** | Dual-region 72-D unit-L2 HSV Bhattacharyya histogram (torso & legs, EMA smoothed) used for coasting/lost track veto & wide-radius re-ID |
| **Pretrained Detector (App Only)** | `YOLOX-Nano` ONNX (`3.66 MB` weights, CPU ONNX Runtime / OpenCV DNN fallback) |
| **Web Stack & Deployment** | React 18 + Vite + TypeScript UI, FastAPI async job API, Nginx single-origin gateway, CPU-only Docker Compose (`http://localhost:8081`) |

---

## 3. System Architecture

TrackGuard AI 2.0 uses three Docker services behind one Nginx gateway, with synchronous HTTP ingestion decoupled from CPU-bound video processing through an in-memory `ThreadPoolExecutor` (`JobManager`). No external database or message broker is required.

```text
Browser / Client (http://localhost:8081)
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ gateway (Nginx :8081 -> :80)                                            │
│   /                      ──▶ frontend:80 (React + TypeScript + Vite)    │
│   /health                ──▶ tracker:8000/health                        │
│   /track, /track/{id}*   ──▶ tracker:8000 (FastAPI, buffering off)      │
│   /samples               ──▶ tracker:8000/samples                       │
└─────────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ tracker (FastAPI + Uvicorn + JobManager ThreadPoolExecutor)             │
│   POST /track              ─▶ validate_video_file() ─▶ HTTP 202 job_id  │
│   GET  /track/{job_id}     ─▶ progress (0–100%), metadata, track list   │
│   GET  /track/{job_id}/video ─▶ browser-ready H.264 MP4 stream          │
│                                                                         │
│   Per-Frame Processing (trackguard/video/processor.py):                 │
│     Frame BGR ─▶ YOLOXOnnxDetector (416x416 CPU, conf >= 0.20)          │
│               ─▶ BoxKalmanFilter.predict()                              │
│               ─▶ CameraMotionEstimator (640px LK Flow + RANSAC + Gate)  │
│               ─▶ TrackGuardTracker.step() [Stage 1a ─▶ Stage 1b ─▶      │
│                    Stage 2 ─▶ Stage 3b (P1) ─▶ Step 4 (P4)]             │
│               ─▶ _draw_annotations() ─▶ ffmpeg libx264 MP4              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Component Summary

- **Frontend (`frontend/src/App.tsx`, `types.ts`):** Lets users drag-and-drop a video or run a bundled sample clip, select `CMC` vs. `Baseline`, monitor live progress, compare original and annotated MP4s, inspect track first-seen/last-seen tables, and view rendered trajectory paths. Internal `P1–P4` knobs are **not** exposed to end users.
- **API & Job Manager (`backend/app/main.py`, `job_manager.py`):** Loads one shared `YOLOXOnnxDetector` instance at startup (`conf_threshold=0.20`), serves `/health`, `/track`, `/track/{job_id}`, `/track/{job_id}/video`, `/track/{job_id}/input`, and `/samples`, and manages job states (`queued -> processing -> completed | failed`).
- **Video Processor (`trackguard/video/processor.py`):** Validates uploaded clips (`MAX_VIDEO_DURATION_SEC = 20.0`), executes `TrackerConfig.v2_video()` frame-by-frame, renders overlays (`_draw_annotations`), and transcodes to `yuv420p` H.264 via `ffmpeg` (`_transcode_browser_mp4`).
- **Benchmark Harness (`trackguard/eval/mot17.py`, `scripts/evaluate_mot17.py`):** Evaluates `TrackerConfig()` (`1.0`) or `TrackerConfig.v2()` (`2.0`) strictly on official MOT17 FRCNN detections (`det.txt`) and `TrackEval`, never calling `process_video()`.

---

## 4. Tracking Engine — Technical & Mathematical Foundations

All core tracking components live under [`trackguard/tracker/`](trackguard/tracker/) and are parameterized centrally in [`trackguard/config.py`](trackguard/config.py).

### A. Kalman Filter (`trackguard/tracker/kalman.py`)

Each object is modeled in image coordinates by an 8-dimensional constant-velocity Gaussian state vector:

$$\mathbf{x} = \begin{bmatrix} c_x & c_y & w & h & v_x & v_y & v_w & v_h \end{bmatrix}^T \in \mathbb{R}^8$$

where $(c_x, c_y)$ is the bounding-box center, $(w, h)$ are box width and height, and $(v_x, v_y, v_w, v_h)$ are their per-frame rates of change. During prediction over step $\Delta t$:

$$\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}(\Delta t)\,\mathbf{x}_{k-1|k-1}, \qquad \mathbf{P}_{k|k-1} = \mathbf{F}(\Delta t)\,\mathbf{P}_{k-1|k-1}\,\mathbf{F}(\Delta t)^T + \mathbf{Q}(\Delta t)$$

where $\mathbf{F}(\Delta t) = \begin{bmatrix} \mathbf{I}_4 & \Delta t\,\mathbf{I}_4 \\ \mathbf{0}_4 & \mathbf{I}_4 \end{bmatrix}$ and $\mathbf{Q}(\Delta t)$ scales position and velocity standard deviations proportionally to object dimensions $w, h$ (`std_weight_position = 0.05`, `std_weight_velocity = 0.00625`) floored by `(min_position_std=1.0, min_velocity_std=0.25)` to avoid singular matrices on small boxes. Predicted dimensions $(w, h)$ are clamped to $\ge 4.0\text{ px}$ to prevent degenerate collapse across missed frames.

Measurement updates project the 8-D state to 4-D observation space $\mathbf{z} = [c_x, c_y, w, h]^T$ via $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$ and compute covariance using the **Joseph stabilized form** (`BoxKalmanFilter.update`, lines 121–137):

$$\mathbf{K} = \mathbf{P}\mathbf{H}^T(\mathbf{H}\mathbf{P}\mathbf{H}^T + \mathbf{R})^{-1}$$

$$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}_{k|k-1}\,(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$$

followed by explicit symmetrization $\mathbf{P} \leftarrow \tfrac{1}{2}(\mathbf{P} + \mathbf{P}^T)$. Unlike the naive $(\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}$ update, the sum of two symmetric positive semi-definite congruence terms prevents negative-eigenvalue drift from floating-point rounding over long trajectories.

When detections miss on a frame, `predict()` continues propagating center coordinates and expanding uncertainty $\mathbf{P}_{k|k-1}$, allowing tracks to bridge brief occlusions and widen spatial capture smoothly without manual resets.

---

### B. Detection-to-Track Association (`trackguard/tracker/association.py`)

High-confidence detections ($c \ge 0.50$, excluding sub-pixel boxes $w \le 1$ or $h \le 1$) are scored against predicted tracks using a weighted composite pairwise cost matrix (`build_cost_matrix`):

$$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{d_{\text{gate}}},\, 1.0\right) + 0.10\,s_{ij}$$

where:
- $\text{IoU}_{ij}$ measures intersection-over-union overlap (`iou_weight = 0.65`).
- $d_{ij} = \|\mathbf{c}_i - \mathbf{c}_j\|_2 / \sqrt{w_i^2 + h_i^2}$ is the Euclidean distance between predicted and detected box centers normalized by track diagonal length (`center_dist_weight = 0.25`, `d_gate = 1.25`). Normalizing by diagonal prevents large foreground boxes and small distant pedestrians from requiring different pixel thresholds.
- $s_{ij} = \tfrac{1}{2}\big[(r_{w,ij} - 1) + (r_{h,ij} - 1)\big]$, where $r_{w,ij} = \max(w_i/w_j, w_j/w_i)$ and $r_{h,ij} = \max(h_i/h_j, h_j/h_i)$, penalizes sudden aspect/scale distortion (`scale_weight = 0.10`).

Before assignment, **hard geometric gates** reject physically implausible pairings by writing `INVALID_COST = 1e6`:
1. Both width and height scale ratios must satisfy $\max(r_{w,ij}, r_{h,ij}) \le 2.5$ (`max_scale_ratio_gate`).
2. Either $(\text{IoU}_{ij} \ge 0.15 \land d_{ij} \le 1.25)$, or—when `strict_iou_only=False`—centers lie very close ($d_{ij} \le 0.5 \times 1.25 = 0.625$), allowing small fast boxes with $0$ pixel overlap to remain eligible if centroids align closely.
3. Composite cost must satisfy $C_{ij} \le 0.85$ (`max_cost_gate`).

#### Dual-Region Clothing-Colour Appearance (`trackguard/tracker/appearance.py`)
TrackGuard AI 2.0 extracts a compact `72`-D appearance vector per high-confidence box:
- Splits each box vertically into **torso** (`15%–50%` height) and **legs** (`50%–90%` height), trimming `20%` off left/right edges to suppress background clutter.
- Computes an `8 x 4` `(Hue, Saturation)` + `4`-bin `(Value)` histogram per part (`v_weight = 0.10` softly down-weights brightness to tolerate shadow/illumination changes).
- Concatenates both parts, applies element-wise $\sqrt{\cdot}$, and L2-normalizes so the dot product $\langle \mathbf{e}_i, \mathbf{e}_j \rangle \in [0, 1]$ equals the exact **Bhattacharyya coefficient**. Track embeddings update on high-confidence matches via L2-renormalized EMA (`alpha = 0.10`).

Appearance is invoked **only** in **Stage 1b** (`associate_lost_tracks`) for coasting/lost confirmed tracks (`time_since_update > 1`):
- **Pass A (Overlap Veto):** Blocks geometric matches when `similarity < 0.75` (`appearance_refuse_thresh`).
- **Pass B (Wide-Radius Re-ID):** Matches remaining lost tracks and detections when `similarity >= 0.85` (`appearance_accept_thresh`), center gap lies within a growing search radius $\min(0.5 + 0.5\,\text{lost\_s},\, 2.0)$ body heights, and height ratio $\le 1.35$.

---

### C. Hungarian Assignment

`associate_tracks_to_detections` and `associate_lost_tracks` solve the masked bipartite matrix with `scipy.optimize.linear_sum_assignment` (Jonker-Volgenant / Hungarian algorithm) and discard any assigned pair with cost $\ge \text{INVALID\_COST}/2$ or $> 0.85$.

Solving the **global sum-of-costs** optimization prevents the classic greedy nearest-neighbor failure where Track A takes a slightly close Detection 1 even though Detection 1 is the *only* feasible box for Track B (forcing Track B onto a false ID switch). Using `INVALID_COST = 1e6` instead of `np.inf` also guarantees `linear_sum_assignment` never encounters an infeasible subproblem; invalid pairs are pruned cleanly after assignment.

---

### D. Track Lifecycle & Identity Management (`track.py`, `tracker.py`)

`TrackGuardTracker.step()` enforces strict priority stages so noisy detections cannot steal established IDs:

```text
High-conf dets (>= 0.50)
   ├──▶ Stage 1a: Active Confirmed (time_since_update <= 1)     [Geometry + Hungarian]
   ├──▶ Stage 1b: Coasting Confirmed (time_since_update > 1)    [Pass A Veto + Pass B Re-ID]
   ├──▶ Stage 2:  Tentative Tracks (hits < 2)                   [Geometry + Hungarian]
   ├──▶ Stage 3b (v2_video only): [0.20, 0.50) Low-Conf Dets vs. Unmatched Confirmed (strict IoU >= 0.40 + guard)
   └──▶ Step 4: Remaining High-Conf Dets ──▶ Dup Suppression (v2_video only) ──▶ New TENTATIVE ID
```

- **Creation & Confirmation:** Every remaining high-confidence detection calls `_allocate_id()` (strictly increasing integer ID) and creates a `TENTATIVE` track (`hits = 1`). Promoting to `CONFIRMED` requires `min_hits_to_confirm = 2` hits; only confirmed tracks are emitted to evaluation or rendered video overlays, suppressing single-frame detector glitches.
- **Missed Frames & Size Freeze:** In TrackGuard 2.0 (`freeze_size_on_miss = True`), `Track.mark_missed()` zeroes `vw` and `vh` (`mean[6:8] = 0`) whenever a frame misses, freezing box dimensions at the last reliable observation instead of letting linear size velocity shrink or explode a coasting box during occlusion.
- **Retention & Termination:** `TENTATIVE` tracks delete quickly after `tentative_max_age = 3` missed frames. `CONFIRMED` tracks track elapsed wall-clock `lost_seconds` (`frame_dt_sec = 1 / fps`) and remain recoverable up to `max_lost_seconds = 4.0s` regardless of video frame rate before transitioning permanently to `TrackState.DELETED`.
- **Duplicate Birth Suppression (Step 4 in `v2_video`):** Before initializing a new track in crowded scenes, unmatched detections that substantially overlap an already matched active confirmed track (`IoU >= 0.38`) are suppressed if their appearance matches (`sim >= 0.85`) or the detection is mostly contained inside the track box (`IoA >= 0.80`).

---

### E. Camera Motion Compensation (`trackguard/tracker/cmc.py`)

When a camera pans by displacement $\mathbf{t}$, stationary objects shift by $\mathbf{t}$ in pixel space—something per-object linear velocity cannot predict when camera acceleration or missed frames intervene. Before data association, `CameraMotionEstimator.estimate()` models inter-frame global background motion as a 4-DOF partial 2D affine matrix $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}] \in \mathbb{R}^{2 \times 3}$ (translation, isotropic scale, in-plane rotation):

1. **Background Isolation:** Downscales the frame to `process_width = 640 px` and masks out current high-confidence foreground boxes plus a `6 px` margin (`fg_mask_margin`, relaxed if $< 8\%$ background remains) so moving pedestrians never corrupt the background motion estimate.
2. **Fast Feature Tracking (`fast_mode = True`):** Detects Shi-Tomasi corners (`max_corners = 300`) and propagates them via pyramidal Lucas-Kanade optical flow (`winSize = 21x21`, `3` pyramid levels). To cut CPU cost, surviving RANSAC inlier points are cached and reused across up to `10` frames (whenever $\ge 45\%$ remain in background), and the expensive backward LK pass is skipped whenever forward RANSAC consensus reaches `inlier_ratio >= 0.70` and `median_residual <= 1.5 px` (falling back to full bidirectional FB filtering `<= 2.5 px` otherwise).
3. **Physical Safety Gates & Static Deadband:** Reverts safely to identity motion ($\mathbf{A}=\mathbf{I}, \mathbf{t}=\mathbf{0}$) on any failure: initial/missing frame, `< 12` features or matches, `< 8` inliers or `< 45%` inlier ratio, median residual `> 4.0 px`, scale outside `[0.85, 1.15]`, rotation `> 8°`, translation `> 20%` of frame diagonal, or stationary camera jitter below deadband (`< 0.4 px` translation, `< 0.05°` rotation, `< 0.002` scale drift).
4. **Coordinate Scaling & Kalman Warping (`Track.apply_camera_motion`):** Scales $\mathbf{M}$ cleanly by `coord_scale` when video preview resolution differs from detection space (e.g., `2.0x` on `MOT17-04/11`), then transforms predicted state and covariance prior to association:

$$\mathbf{c}' = \mathbf{A}\mathbf{c} + \mathbf{t}, \quad \mathbf{v}'_{xy} = \mathbf{A}\mathbf{v}_{xy}, \quad (w', h', v'_w, v'_h) = s\,(w, h, v_w, v_h), \quad \mathbf{P}' = \mathbf{R}_8\,\mathbf{P}\,\mathbf{R}_8^T$$

where $s = \text{clip}(\sqrt{|\det \mathbf{A}|},\, 0.75,\, 1.35)$ and $\mathbf{R}_8 = \text{diag}(\mathbf{A}, s, s, \mathbf{A}, s, s)$.

---

## 5. Development Improvements P1–P4 & Configuration Separation

Following TrackGuard AI 2.0's held-out MOT17 verification, four targeted refinements (**P1–P4**) were investigated to address gaps observed on real street video clips (`13.38s`, `401` frames, `YOLOX-Nano conf >= 0.20`): temporary low-confidence box dropouts, partial-occlusion color dips in Stage 1b, unbounded velocity drift during missed frames, and overlapping duplicate track births.

To prevent overfitting or silent metric regressions, all combinations were isolated on the MOT17 development sequences (`MOT17-05`, `MOT17-09`, `MOT17-10`, `2,016` frames) **and** on the `13.38s` street video without touching held-out MOT17 test sequences (`MOT17-04`, `MOT17-11`).

### Summary of Improvements P1–P4

| ID | Improvement | Problem Addressed & Mechanism | MOT17 Dev Ablation vs. `Orig_2_0` | Live Video Effect (`13.38s` Street Clip) | Final Decision |
|---|---|---|---|---|---|
| **P1** | **Guarded low-confidence recovery** | Bridges brief occlusion dips using `[0.20, 0.50)` dets in Stage 3b (`IoU >= 0.40`), capped at `<= 3` consecutive low-conf frames without resetting `time_since_update` or updating `appearance_hist` | HOTA `44.72` (neutral), IDF1 `-0.39` (`52.75`), FN `-154` (`11,137`), FP `+116`, IDSW `+25` | Short clutter tracks `7 -> 1`, gaps `126 -> 80`, visible frames `4,477 -> 4,751` | **Enabled in `v2_video()`**; disabled in `v2()` |
| **P2** | **Stage-1b appearance refinement** | Relaxes Pass-A refuse threshold (`0.75 -> 0.45`) for `<= 1.5s` when `IoU >= 0.45` and adds proximity tie-breakers in Pass B (`accept_thresh=0.84`) | **Regressed:** HOTA `-0.50` (`44.22`), IDF1 `-1.61` (`51.53`), IDSW `+4` (`186`) | Fixed one re-ID case, left duplicate births & caused MOT17-10 swaps | **Disabled everywhere** (`default=False/0.0`) |
| **P3** | **Kalman velocity damping** | Decays `vx, vy` (`exp(-dt/0.75s)`) after a `1.0s` coasting grace period to limit drift during long misses | Improved dev HOTA `+1.02` (`45.74`), IDF1 `+0.61` (`53.75`) | Fixed 2 coasting-drift handoffs when paired with P1+P2+P4 | **Kept separate/disabled** pending dedicated held-out evaluation |
| **P4** | **Duplicate initialization suppression** | Suppresses new tentative births in Step 4 if `IoU >= 0.38` with an active confirmed track and `(sim >= 0.85 or IoA >= 0.80)` | Neutral on FRCNN (`44.72 / 53.14` exact parity), preserves IDs against detector double-boxes | Eliminated overlapping duplicate boxes (`tracks 27 -> 22`, short tracks `0` in P4 alone; `1` in P1+P4, gaps `73`) | **Enabled in `v2_video()`**; disabled in `v2()` |

### Controlled 9-Way MOT17 Development Isolation (`MOT17-05 + MOT17-09 + MOT17-10`)

| Configuration | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1_Orig_2_0` (Frozen `TrackerConfig.v2()`)** | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 26.21 |
| `2_Orig_plus_P1` | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 25.26 |
| `3_Orig_plus_P2` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 32.46 |
| `4_Orig_plus_P3` | **45.74** | **53.75** | 51.58 | 184 | 436 | 671 | 11,288 | 26.01 |
| `5_Orig_plus_P4` | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 14.88 |
| **`6_P1_plus_P4` (Selected `TrackerConfig.v2_video()`)** | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 16.53 |
| `7_P2_plus_P4` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 12.37 |
| `8_P3_plus_P4` | 45.74 | 53.75 | 51.58 | 184 | 436 | 671 | 11,288 | 10.46 |
| `9_Combined_P1_P4` | 44.17 | 51.56 | 51.67 | 204 | 448 | 787 | 11,130 | 14.13 |

### Why Benchmark (`v2()`) and Uploaded-Video (`v2_video()`) Presets Are Separated

- **FRCNN MOT17 detections vs. CPU YOLOX-Nano:** On MOT17 FRCNN (`min_det_confidence=0.50`), low-confidence `[0.20, 0.50)` boxes contain background false positives (notably on `MOT17-10`) that raise IDSW/FP slightly without improving HOTA (`44.72` -> `44.72`). Conversely, on real CPU YOLOX-Nano (`416x416`) videos with dense overlap, partially occluded pedestrians frequently dip into `[0.20, 0.49]` confidence and trigger duplicate YOLO predictions.
- **Resulting separation in [`trackguard/config.py`](trackguard/config.py#L144-L180):**
  - `TrackerConfig.v2()` stays untouched as the frozen Original TrackGuard 2.0 benchmark configuration (`P1–P4` disabled).
  - `TrackerConfig.v2_video()` is used exclusively by `process_video()` ([`processor.py`](trackguard/video/processor.py#L203)), enabling **P1 + P4** on top of `v2()` while keeping **P2 and P3** disabled.

---

## 6. Benchmark Methodology & MOT17 Held-Out Results

### Evaluation Protocol & Frozen Split ([`experiments/sequence_split.md`](experiments/sequence_split.md))

Controlled tracking benchmarks use official MOT17 ground-truth labels and pre-computed `-FRCNN` detections (`det.txt`) paired with official preview `.webm` videos and `TrackEval` (avoiding the 5.9 GB raw image archive). **Zero held-out leakage** was enforced by committing [`experiments/sequence_split.md`](experiments/sequence_split.md) to Git before any parameter tuning:

| Split | Sequence | Camera Motion | `seqinfo.ini` | Preview Video | Scale | Frames | FPS | Purpose |
|---|---|---|---|---|---|---|---|---|
| **Tuning** | `MOT17-02-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 600 | 30 | Baseline Kalman, gating & deadband |
| **Tuning** | `MOT17-05-FRCNN` | Moving (Pan) | `640x480` | `640x480` | `1.0x` | 837 | 14 | Moving-camera CMC tuning & dev ablation |
| **Held-Out Test** | `MOT17-04-FRCNN` | Still (Dense) | `1920x1080` | `960x540` | `2.0x` | 1,050 | 30 | Frozen still-camera generalization test |
| **Held-Out Test** | `MOT17-11-FRCNN` | Moving (Corridor) | `1920x1080` | `960x540` | `2.0x` | 900 | 30 | Frozen moving-camera generalization test |

### Evaluation Metrics Explained

- **HOTA (Higher Order Tracking Accuracy):** Balances detection accuracy (`DetA`) and association accuracy (`AssA`) via geometric mean across IoU thresholds—the most informative single score for identity preservation, though insensitive to latency/runtime.
- **IDF1 (Identity F1):** Ratio of correctly identified detections to average ground-truth and predicted track detections—strongly penalizes long ID swaps and missed recoveries, though thresholded at `IoU >= 0.50`.
- **MOTA (Multi-Object Tracking Accuracy):** $1 - (\text{FN} + \text{FP} + \text{IDSW})/\text{GT}$—useful for detection/false-positive accounting, but dominated by detection errors (`FN = 25,832` vs. `IDSW = 80`) and relatively insensitive to long-range identity swaps.
- **IDSW / Frag / CLR_FP / CLR_FN:** Exact counts of identity switches, trajectory interruptions (fragmentations), false positive boxes, and missed detections under CLEAR-MOT.
- **Tracker FPS vs. End-to-End FPS:** Isolates pure algorithmic tracker cost from video decoding / file I/O overhead.

### Historical TrackGuard AI 1.0 vs. Frozen Held-Out TrackGuard AI 2.0 (`MOT17-04 + MOT17-11`)

*Historical TrackEval results (`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`) measured on Windows 11, 16-thread Intel CPU, Python 3.12.5, CPU-only:*

| Metric | TrackGuard AI 1.0 (Historical Baseline) | TrackGuard AI 2.0 (`TrackerConfig.v2()`) | Change (`2.0 vs. 1.0`) |
|---|---:|---:|---:|
| **HOTA** | 46.54 | **50.92** | **+4.38** |
| **IDF1** | 51.56 | **56.87** | **+5.31** |
| **MOTA** | 54.08 | **54.31** | **+0.23** |
| **ID Switches** | 142 | **80** | **-62 (-43.7%)** |
| **Fragmentations** | 181 | **167** | **-14** |
| **False Positives (`CLR_FP`)** | 159 | **129** | **-30** |
| **False Negatives (`CLR_FN`)** | 25,868 | **25,832** | **-36** |
| **Tracker FPS** | **40.53** | 38.93 | -1.60 (-3.9%) |
| **End-to-End Runner FPS** | **36.10** | 35.07 | -1.03 (-2.9%) |

#### Per-Sequence Held-Out Breakdown

| Sequence | Version | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-04-FRCNN` (Still) | TrackGuard AI 1.0 | 47.63 | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | **32.52** (28.83) |
| `MOT17-04-FRCNN` (Still) | **TrackGuard AI 2.0** | **51.91** | **58.49** | **53.86** | **32** | **104** | **17** | **21,892** | 29.91 (27.06) |
| `MOT17-11-FRCNN` (Moving) | TrackGuard AI 1.0 | 40.60 | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 (51.16) |
| `MOT17-11-FRCNN` (Moving) | **TrackGuard AI 2.0** | **45.59** | **48.95** | **56.55** | **48** | **63** | **112** | **3,940** | **60.03** (53.56) |

*Note:* Benchmark results above use `TrackerConfig.v2()` on FRCNN detections and are kept strictly separate from live application smoke tests run with `TrackerConfig.v2_video()` + `YOLOX-Nano`.

---

## 7. Identity-Switch Evidence

Three genuine TrackGuard AI 2.0 ID-switch cases—verified directly against official MOT17 ground truth (`gt/gt.txt`)—are documented in [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md) with side-by-side screenshots (yellow = GT box, green = previous ID, red = reassigned ID):

1. **Case 1 — Stage-1a Crossing Hijack on Held-Out Still Camera (`MOT17-04-FRCNN`, `TrackerConfig.v2()`, Frames `36 -> 53`, `GT 85`: `ID 19 -> ID 31`):**  
   When `GT 85` dipped behind overlapping `GT 89` (`F37–F51`), Stage 1a (`time_since_update <= 1`) matched purely on geometry without an appearance veto, allowing `ID 19` to lock onto `GT 89` (`IoU = 0.89`) and forcing `GT 85` to confirm as `ID 31` (`IoU = 0.907`) upon re-emergence.  
   ![Case 1 MOT17-04 GT 85](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)

2. **Case 2 — Moving-Camera Foreground Passing Swap (`MOT17-11-FRCNN`, `TrackerConfig.v2()`, Frames `314 -> 338`, `GT 14`: `ID 10 -> ID 24`):**  
   Although fast CMC tracked background motion cleanly (`180` inliers, `0.236 px` residual), when `GT 14`'s confidence dropped below `0.50` at Frame 315 while a passerby crossed, Stage 1a carried active `ID 10` onto `GT 25` (`IoU = 0.94` by F337), spawning `ID 24` (`IoU = 0.963`) when `GT 14` returned.  
   ![Case 2 MOT17-11 GT 14](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)

3. **Case 3 — Stage-1a Priority Steal Over Low-Confidence Recovery (`MOT17-05-FRCNN`, `v2_video` / `P1 + P4`, Frames `305 -> 311`, `GT 36`: `ID 22 -> ID 24`, gap = `6` frames / `0.43s`):**  
   When `GT 36` dipped into `[0.20, 0.50)` confidence at Frame 306 (`IoU = 0.79`), Stage 1a matched active `ID 22` onto an overlapping high-confidence neighbor (`GT 33`, `IoU = 0.82`) before `P1` Stage 3b could recover `ID 22`, spawning `ID 24` (`IoU = 0.892`) upon re-acquisition while `ID 22` remained alive (`lost_seconds == 0.0`).  
   ![Case 3 MOT17-05 GT 36](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)

*(See [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md) for frame-by-frame diagnostics and the separate visually assessed non-GT check on the `13.38s` user-uploaded clip.)*

---

## 8. API Documentation

The backend preserves the required endpoint paths (`/track`, `/track/{job_id}`, `/health`) via [backend/app/main.py](backend/app/main.py) and [gateway/nginx.conf](gateway/nginx.conf):

| Endpoint | Method | Success Status | Description |
|---|---|---|---|
| `/health` | `GET` | `200` | Returns readiness, tracker class, `version`, active `tracker_mode`, detector & ONNX backend |
| `/track` | `POST` | `202` | Multipart upload (`file`, optional `mode=cmc\|baseline`, `<= 20s`, `<= 100 MB`) returning `job_id` |
| `/track/{job_id}` | `GET` | `200` | Returns `status`, `progress` (`0–100`), `processed_frames`, `metadata`, `annotated_video_url`, and confirmed `tracks` |
| `/track/{job_id}/video` | `GET` | `200` | Streams the annotated H.264 MP4 output (`409` if still queued/failed, `404` if unknown) |
| `/track/{job_id}/input` | `GET` | `200` | Streams the uploaded input video for side-by-side comparison |
| `/samples` | `GET` | `200` | Lists bundled public test videos under `samples/` |
| `/track/sample/{name}` | `POST` | `202` | Enqueues a bundled sample video (`?mode=cmc\|baseline`) |

**Error Handling:** Empty uploads, unsupported extensions (allowed: `.mp4`, `.webm`, `.avi`, `.mov`, `.mkv`, `.m4v`), corrupted streams, durations `> 20.0s`, and invalid `mode` values return HTTP `400` with explicit detail messages; missing `file` returns `422`; uploads `> 100 MB` return `413`; unknown job IDs return `404`; unexpected worker errors transition `status` to `"failed"` with `error` populated.

### Verified Examples (Live Docker Stack on Port `8081`)

**Health check:**
```bash
curl http://localhost:8081/health
```
```json
{
  "status": "ready",
  "ready": true,
  "version": "2.0.0",
  "tracker": "TrackGuardTracker",
  "tracker_mode": "v2_video_cmc_appearance_p1_p4",
  "detector": "yolox_nano_onnx",
  "detector_backend": "onnxruntime"
}
```

**Submit video & poll result:**
```bash
curl -X POST http://localhost:8081/track \
  -F "file=@samples/mot17_05_moving_8s.mp4" \
  -F "mode=cmc"
# -> 202 Accepted: {"job_id": "e15177afeacf", "status": "queued", ...}

curl http://localhost:8081/track/e15177afeacf
```
Completed response excerpt (observed on `samples/mot17_05_moving_8s.mp4`, 112 frames, 14.0 FPS):
```json
{
  "job_id": "e15177afeacf",
  "status": "completed",
  "progress": 100,
  "metadata": {
    "width": 640,
    "height": 480,
    "fps": 14.0,
    "total_frames": 112,
    "duration_sec": 8.0,
    "processing_time_sec": 3.48,
    "processing_fps": 32.14,
    "tracker_mode": "improved_cmc",
    "cmc_enabled": true,
    "cmc_fallbacks": 30,
    "detector_backend": "onnxruntime",
    "total_tracks": 11
  },
  "tracks": [
    {
      "track_id": 1,
      "first_seen_frame": 1,
      "last_seen_frame": 112,
      "first_seen_sec": 0.0,
      "last_seen_sec": 7.93,
      "total_hits": 112,
      "confidence": 0.902,
      "class_name": "person"
    }
  ]
}
```

**Download annotated MP4:**
```bash
curl -o trackguard_output.mp4 http://localhost:8081/track/e15177afeacf/video
```

---

## 9. Installation & Deployment

### Prerequisites
- **Docker path:** Docker Engine + Docker Compose v2 (`>= 4 GB` RAM, CPU-only; no NVIDIA GPU required). Internet access during image build downloads `python:3.12-slim`, `node:22-alpine`, `nginx:1.27-alpine`, Python/npm packages, and `yolox_nano.onnx` (`3.66 MB`).
- **Local Python/Node path:** Python `3.12+`, Node `22+`, `ffmpeg` on PATH.

### One-Command Docker Deployment (Recommended)

```bash
git clone <private-repo-url> trackguard-ai-2.0
cd trackguard-ai-2.0
docker compose up --build -d
```

- **Web Application & Gateway:** `http://localhost:8081` *(Note: TrackGuard AI 2.0 binds host port `8081` in [`docker-compose.yml`](docker-compose.yml) so it can coexist alongside TrackGuard AI 1.0 on `8080`.)*
- **Verify health:** `curl http://localhost:8081/health`
- **Process bundled sample video:** `curl -X POST "http://localhost:8081/track/sample/mot17_05_moving_8s.mp4?mode=cmc"`
- **Shutdown:** `docker compose down`

### Local Development & Test Suite

```bash
pip install -r requirements-dev.txt
pytest -v

# Start API locally:
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# In a second terminal (optional frontend dev server):
cd frontend && npm install && npm run dev
```

*Troubleshooting:* If browser `<video>` playback fails on a local Windows/Linux host without Docker, install `ffmpeg` so `_transcode_browser_mp4` encodes H.264 `yuv420p`; inside Docker, `ffmpeg` is pre-installed in `backend/Dockerfile`.

---

## 10. Limitations & Future Work

### Observed System Limitations
- **Crossing targets without Stage-1a appearance gating:** As shown in Cases 1, 2, and 3, active tracks (`time_since_update <= 1`) use geometric cost only (and execute before `P1` Stage 3b), allowing adjacent crossings or foreground passersby to hijack an existing ID when the target's high-confidence box briefly drops.
- **Full occlusions beyond `4.0s`:** Once `lost_seconds > max_lost_seconds`, deleted tracks are retired cleanly and not archived in a longer-term ReID gallery, preventing recovery across multi-second complete occlusions.
- **Global 2D affine CMC under 3D parallax:** A single 4-DOF affine matrix cannot separate near-camera parallax motion from distant backgrounds during strong forward movement (`MOT17-11`).
- **Similar clothing ambiguity:** Low-dimensional HSV histograms (`72-D`) help veto contrasting outfits but cannot separate two pedestrians wearing identical uniforms/dark coats without structural CNN embeddings.
- **Single-machine synchronous scale:** Running ONNX detection + optical flow + Python association sequentially per job in a 2-worker `ThreadPoolExecutor` handles single interactive uploads smoothly (`~18–35 FPS`) but is not designed for dozens of concurrent real-time RTSP feeds.

### Proposed Future Improvements (Not Yet Implemented)
- Lightweight quantized CNN ReID (`OSNet-x0.25` ONNX) plus Stage-1a appearance sanity checking and an archival deleted-track gallery.
- Spatial grid gating and connected-component decomposition for crowded `500+`-target association ([`docs/scaling_answers.md`](docs/scaling_answers.md)).
- Dynamic variable-FPS Kalman `dt` from frame timestamps + jitter reorder buffer + multi-camera homography projection for cross-camera ID sharing.
- Controlled held-out evaluation of P3 velocity damping (`velocity_damp_after_sec`, `velocity_damp_tau_sec`) on frozen benchmarks if promoted later.

---

## 11. Repository Structure & Additional Deliverables

```text
TrackGuard AI 2.0/
├── trackguard/
│   ├── config.py                 # KalmanConfig, AssociationConfig, LifecycleConfig, CMCConfig; v2() & v2_video()
│   ├── tracker/
│   │   ├── kalman.py             # 8-state linear Kalman filter + Joseph covariance update
│   │   ├── association.py        # Composite cost, hard gates, Hungarian matching, Stage-1b Pass A/B
│   │   ├── appearance.py         # 72-D dual-region HSV Bhattacharyya extractor & EMA blending
│   │   ├── cmc.py                # Masked optical flow + RANSAC partial affine + fast_mode + 7 fallbacks
│   │   ├── geometry.py           # IoU, normalized center distance, scale mismatch, box conversions
│   │   ├── track.py              # Track lifecycle, freeze_size_on_miss, max_lost_seconds, history
│   │   └── tracker.py            # TrackGuardTracker step orchestrator (Stage 1a/1b, 2, 3b, Step 4)
│   ├── detector/yolox_onnx.py    # CPU YOLOX-Nano ONNX Runtime / OpenCV DNN detector + auto-download
│   ├── video/processor.py        # Upload validation, TrackerConfig.v2_video() loop, ffmpeg H.264 output
│   └── eval/mot17.py             # MOT17 loader + TrackEval runner (strictly benchmark-only)
├── backend/
│   ├── Dockerfile                # Python 3.12-slim + ffmpeg + CPU ONNX Runtime + YOLOX weights bake-in
│   └── app/{main.py,job_manager.py}
├── frontend/                     # React + TypeScript + Vite dashboard & nginx static Dockerfile
├── gateway/                      # Nginx single-origin reverse proxy (port 8081 -> backend & frontend)
├── evidence/
│   ├── id_switch_summary.md      # Three GT-verified TrackGuard 2.0 ID-switch analyses + non-GT note
│   └── id_switch_examples/       # Before-and-after annotated MOT17 comparison PNGs
├── docs/
│   ├── scaling_answers.md        # Five official scaling answers (<= 200 words each)
│   ├── final_readiness_report.md # Input validation matrix & fresh-clone submission readiness check
│   └── FINAL_VERIFICATION_REPORT.md
├── experiments/sequence_split.md # Frozen tuning vs. held-out MOT17 split (committed before tuning)
├── results/                      # Historical MOT17 1.0, 2.0, ablation JSONs & reports
├── samples/                      # Bundled public test clips (mot17_05_moving_8s.mp4, invalid txt)
├── scripts/                      # MOT17 download, benchmark runner, ID-switch diagnostic extraction
└── tests/                        # 33 pytest unit & integration tests (tracker, CMC, P1–P4, API/video)
```

### Mandatory Assignment Deliverables & Documentation Links
- **Three Genuine ID-Switch Analyses & Visuals:** [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md)
- **Five Scaling Answers (`<= 200` words each):** [`docs/scaling_answers.md`](docs/scaling_answers.md)
- **Frozen MOT17 Split Record:** [`experiments/sequence_split.md`](experiments/sequence_split.md)
- **TrackGuard 2.0 Development & Held-Out Comparison Report:** [`results/v2/TRACKGUARD_2_0_REPORT.md`](results/v2/TRACKGUARD_2_0_REPORT.md)
- **Input Validation & Fresh-Clone Readiness Audit:** [`docs/final_readiness_report.md`](docs/final_readiness_report.md)
