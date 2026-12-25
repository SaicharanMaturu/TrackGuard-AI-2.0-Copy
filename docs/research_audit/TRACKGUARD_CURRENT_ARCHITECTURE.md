# TrackGuard AI 2.0 — Current System Architecture

**Verified Source Tree:** `D:\Documents\TrackGuard AI 2.0` (`HEAD` commit `ae06ce2`, branch `trackguard-2.0`)  
This document separates **implemented & active production behavior** from **implemented opt-in presets** and **planned future capabilities**.

---

## 1. End-to-End Architecture Overview

```text
Client / React UI (http://localhost:8081)
   │
   ▼
gateway/nginx.conf (:8081 -> :80)
   ├── /                      ──▶ frontend:80 (React 18 + Vite + TS static Nginx build)
   ├── /health, /track*, /samples ──▶ tracker:8000 (FastAPI + Uvicorn + JobManager)
   │
   ▼
backend/app/main.py  [YOLOXOnnxDetector(conf_threshold=0.20) + JobManager(max_workers=2)]
   │
   ▼
trackguard/video/processor.py :: process_video() [TrackerConfig.v2_video()]
   ├─ 1. YOLOXOnnxDetector.detect(frame)       -> [0.20..1.0] detections (8 COCO classes)
   ├─ 2. TrackGuardTracker.step()
   │     ├─ extract_clothing_histograms()      -> 72-D HSV embeddings for dets >= 0.50
   │     ├─ BoxKalmanFilter.predict()          -> 8-D constant-velocity prior + covariance
   │     ├─ CameraMotionEstimator.estimate()   -> (if use_cmc) 2x3 partial affine -> apply_camera_motion()
   │     ├─ Stage 1a: active_conf (tsu <= 1) vs high_dets (>= 0.50) [composite cost + Hungarian]
   │     ├─ Stage 1b: coasting_conf (tsu > 1) vs rem high_dets [Pass A veto 0.75 + Pass B >= 0.85]
   │     ├─ Stage 2:  tentative vs rem high_dets [composite cost + Hungarian]
   │     ├─ Stage 3b (P1): unmatched_confirmed vs [0.20, 0.50) low_dets [IoU >= 0.40, consec < 3, no tsu reset]
   │     ├─ Step 4 (P4): unmatched high_dets -> duplicate check (IoU >= 0.38 & sim>=0.85/IoA>=0.80) -> new TENTATIVE
   │     └─ Step 5: prune DELETED; emit confirmed tracks updated on current frame
   └─ 3. _draw_annotations() + _transcode_browser_mp4() (ffmpeg libx264 yuv420p)
```

---

## 2. Configuration Presets (`trackguard/config.py`)

| Preset Method | Version | Intended Call Path | CMC (`fast_mode`) | Appearance (`72-D`, `v_weight`) | Lifecycle (`freeze_size`, `max_lost_s`) | `P1` Low-Conf | `P2` / `P3` | `P4` Dup Suppr | `A6` S1a Veto |
|---|---|---|---|---|---|---|---|---|---|
| `TrackerConfig()` | `1.0.0` | Default / 1.0 parity | `False` (`False`) | `False` (`0.15`) | `False` / `None` (`max_age=30`) | `False` | `False` / `None` | `0.0` | `0.0` |
| `TrackerConfig.v2()` | `2.0.0` | Frozen MOT17 benchmark | `True` (`True`) | `True` (`0.10`) | `True` / `4.0s` | `False` | `False` / `None` | `0.0` | `0.0` |
| `TrackerConfig.v2_video()` | `2.0.0` | **`process_video()` (Live API)** | `True` (`True`) | `True` (`0.10`) | `True` / `4.0s` | **`True`** (`0.20`, IoU `0.40`, `c<3`) | `False` / `None` | **`0.38`** (`0.85`/`0.80`) | `0.0` |
| `TrackerConfig.v2_candidate()` | `2.0.0` | Validated held-out candidate (**opt-in**) | `True` (`True`) | `True` (`0.10`) | `True` / `4.0s` | `False` | `False` / `None` | `0.0` | **`0.65`** |

---

## 3. Detector Pipeline (`trackguard/detector/yolox_onnx.py`)

- **Class:** `YOLOXOnnxDetector` (auto-downloads `yolox_nano.onnx` `3.66 MB` on missing weights if network exists; pre-baked in `backend/Dockerfile`).
- **Backends:** CPU `onnxruntime.InferenceSession` (`intra_op_num_threads=4`, `CPUExecutionProvider`) with automatic OpenCV `cv2.dnn.readNetFromONNX` fallback.
- **Target Classes (`TRACKABLE_COCO_CLASSES`):** `0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, `6: train`, `7: truck`, `8: boat`.
- **Preprocessing & Postprocessing:** Letterboxes BGR frame to `416x416` with `114` gray padding (`float32` NCHW `[0, 255]`), decodes grid strides `(8, 16, 32)` with exponent clipping `[-10.0, 10.0]`, computes `obj_conf * cls_conf`, filters `>= conf_threshold` (`0.20` in `backend/app/main.py:46`, class default `0.35`), and runs **class-agnostic** `cv2.dnn.NMSBoxes` (`nms_threshold=0.45`).

---

## 4. Motion Model & Kalman Filter (`trackguard/tracker/kalman.py`, `track.py`)

- **State (`BoxKalmanFilter`):** 8-D linear vector $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$, $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$, constant-velocity $\mathbf{F}(\Delta t)$ with block `dt * I_4` (`dt = 1.0` nominal frame unit in current callers).
- **Noise (`KalmanConfig`):** Position/measurement std weight `0.05 * {w, h}` (floor `1.0 px`), velocity std weight `0.00625 * {w, h}` (floor `0.25 px`), initial `std_vel = 10 * 0.00625 * max(w, h)`.
- **Prediction & Safeguards:** Clamps predicted/updated `w, h >= 4.0`. When `freeze_size_on_miss=True`, `Track.mark_missed()` sets `mean[6] = mean[7] = 0.0` so occluded bounding-box dimensions stay anchored to the last observation.
- **Joseph-Form Update (`BoxKalmanFilter.update`):** $\mathbf{P}_{k|k} = (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}_{k|k-1}(\mathbf{I}-\mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$, followed by `0.5 * (P + P^T)` symmetrization to prevent negative eigenvalues on CPU `float64`.

---

## 5. Camera Motion Compensation (`trackguard/tracker/cmc.py`)

- **Class:** `CameraMotionEstimator` estimates 2x3 partial 2D affine matrix $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}]$ (translation, rotation, isotropic scale; 4 DOF).
- **Foreground Masking (`_prepare_gray_and_mask`):** Resizes frame to `process_width=640`, zeros pixels inside high-confidence detection boxes `+ fg_mask_margin (6 px)`. If foreground occupies `> 92%` of pixels (`< 8%` background), mask relaxes to full image (`255`).
- **Optical Flow (`fast_mode=True` in 2.0):**
  - Reuses previous RANSAC inlier points (`_prev_pts`) masked against background up to `10` frames if `kept >= max(12, 0.45 * 300) = 135`; otherwise re-detects Shi-Tomasi corners (`maxCorners=300`, `qualityLevel=0.01`, `minDistance=12`, `blockSize=7`).
  - Runs forward pyramidal LK (`winSize=(21,21)`, `maxLevel=3`), tests RANSAC `estimateAffinePartial2D` (`reproj=3.0`, `maxIters=2000`, `confidence=0.99`), and **skips backward LK** when forward `inlier_ratio >= 0.70` and `median_residual <= 1.5 px`; otherwise computes full backward LK and filters `fb_err <= 2.5 px`.
- **7 Safety Fallback Gates + Deadband:** Returns identity (`used_fallback=True`) for: missing frame, initial frame, `< 12` features, flow failure, `< 12` consistent matches, RANSAC failure, `< 8` inliers or `< 0.45` ratio, `median_residual > 4.0 px`, non-positive `det(A)`, `scale` outside `[0.85, 1.15]`, `rot_deg > 8.0°`, `trans > 0.20 * diag`, or **static deadband** (`trans < 0.4 px` and `rot < 0.05°` and `|scale - 1| < 0.002`).
- **State Warping (`Track.apply_camera_motion`):** Scales $\mathbf{M}$ by `coord_scale` (`S @ A @ S^-1`), maps center `A c + t`, rotates/scales linear velocity `A v_xy`, scales `w, h, vw, vh` by `clip(sqrt(|det A|), 0.75, 1.35)`, and transforms covariance via `R8 P R8^T`.

---

## 6. Clothing-Colour Appearance (`trackguard/tracker/appearance.py`)

- **Function:** `extract_clothing_histograms()` extracts a **72-D** float32 vector per high-confidence (`>= 0.50`) box:
  - Crops horizontal `[0.20, 0.80]` width into upper torso `[0.15, 0.50]` height and lower legs `[0.50, 0.90]` height (`BODY_PARTS`).
  - Per region (`36` dims): L1-normalized `8 x 4` `(Hue, Saturation)` weighted `(1 - v_weight)` (`0.90` in 2.0) concatenated with `4`-bin `Value` weighted `v_weight` (`0.10` in 2.0).
  - Applies `np.sqrt(...)` and L2 normalization so `a @ b` in `compute_appearance_similarity_matrix()` yields the exact **Bhattacharyya coefficient** $\in [0, 1]$.
- **Updates (`blend_appearance`):** L2-renormalized EMA `alpha=0.10` only on high-confidence matches (`not is_low_conf`).

---

## 7. Data Association & Track Lifecycle (`association.py`, `tracker.py`, `track.py`)

- **Composite Geometric Cost (`build_cost_matrix`):**
  $$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{1.25},\,1.0\right) + 0.10\,\left(1 - \tfrac{1}{2}\left(\frac{\min w}{\max w} + \frac{\min h}{\max h}\right)\right)$$
- **Hard Gates:** Valid only if `scale_ratio <= 2.5` AND `((IoU >= min_iou and d <= 1.25) or (not strict_iou_only and d <= 0.625))` AND `raw_cost <= 0.85`; invalid entries get `INVALID_COST = 1e6`. Solved globally via `scipy.optimize.linear_sum_assignment`.
- **Execution Priority inside `TrackGuardTracker.step()`:**
  1. **Stage 1a (`active_conf`, `time_since_update <= 1`):** Pure geometry in `v2()` / `v2_video()`, OR Stage-1a appearance veto (`sim < 0.65`) when `v2_candidate()` is selected.
  2. **Stage 1b (`coasting_conf`, `time_since_update > 1` -> `associate_lost_tracks`):**
     - *Pass A:* Geometry + `sim < 0.75` veto (`appearance_refuse_thresh`).
     - *Pass B:* Wide-radius appearance rescue for remaining lost tracks/dets when `sim >= 0.85` (`appearance_accept_thresh`), `center_dist / track_h <= min(0.5 + 0.5*lost_s, 2.0)`, and `h_ratio <= 1.35`, minimizing `(1 - sim) + 0.05 * d_norm`.
  3. **Stage 2 (`tentative_tracks`, `hits < 2`):** Geometry vs remaining high-conf detections.
  4. **Stage 3b (`P1`, enabled in `v2_video()` only):** Unmatched confirmed tracks vs `[0.20, 0.50)` dets, `strict_iou_only=True`, `min_iou=0.40`, `consecutive_low_conf_updates < 3`, `reset_time_since_update=False`. Never creates new tracks or touches tentative tracks.
  5. **Step 4 (`P4` dup suppression in `v2_video()`):** Remaining high-conf dets create `TENTATIVE` tracks unless `IoU >= 0.38` against an active confirmed track on this frame AND `(sim >= 0.85 or IoA >= 0.80)`.
  6. **Step 5 (Retention & Expiry):** `TENTATIVE` expires after `tentative_max_age = 3` misses; `CONFIRMED` expires when `lost_seconds > max_lost_seconds (4.0s)` (`TrackState.DELETED`), freeing FPS/FPS mismatch between `14` FPS and `30` FPS videos.

---

## 8. Application Stack (`backend/`, `frontend/`, `gateway/`)

- **FastAPI Backend (`backend/app/main.py`, `job_manager.py`):** Exposes `/health`, `/track` (`POST`, 202), `/track/{job_id}`, `/track/{job_id}/video`, `/track/{job_id}/input`, `/samples`, `/track/sample/{name}` (`POST`, 202). Enforces `<= 100 MB` upload and `<= 20.0s` (+`0.25s` tolerance) duration across `.mp4/.webm/.avi/.mov/.mkv/.m4v`. Uses `ThreadPoolExecutor(max_workers=2)` with in-memory `TrackJob` dictionary.
- **Video Rendering (`trackguard/video/processor.py`):** Draws color-coded bounding boxes (`_palette_color`), trailing 20-point paths, HUD bar (`TrackGuard AI [2.0 + CMC] | Frame ...`), writes `.raw.mp4`, and transcodes via `ffmpeg -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart`.
- **React Dashboard (`frontend/src/App.tsx`, `TrajectoryViewer.tsx`):** Drag/drop upload, sample button, `CMC`/`baseline` selector (never exposes P1–P4), progress bar polling at `500 ms`, side-by-side `<video>` comparison, Identity Registry table with timeline bars, and interactive SVG 2D trajectory viewer.
- **Docker Compose & Gateway (`docker-compose.yml`, `gateway/nginx.conf`):** Builds 3 CPU containers (`trackguard2-tracker`, `trackguard2-frontend`, `trackguard2-gateway`) exposing single-origin access at `http://localhost:8081` (`client_max_body_size 110M`, `proxy_read_timeout 180s`).

---

## 9. Planned / Proposed Capabilities (Not Implemented in Production Code)
- **Stage-1a `0.65` appearance veto (`TrackerConfig.v2_candidate()`):** Implemented in `trackguard/`, validated on held-out MOT17, but intentionally disabled (`0.0`) by default in both `v2()` and `v2_video()`.
- **CNN / OSNet Re-ID embeddings, spatial grid indexing for 500+ targets, dynamic variable-FPS Kalman `dt`, jitter reorder buffer, multi-camera homography / vessel handoff, and air-gapped JSONL telemetry export:** Documented as future work only (`README.md`, `docs/scaling_answers.md`).
- **Disk `job.json` persistence across container restarts and automated cleanup of old uploads/outputs:** Not implemented (`JobManager` state is volatile in-memory).
