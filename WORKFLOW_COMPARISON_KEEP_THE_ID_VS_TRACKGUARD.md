# Technical Comparison: `Claude + Keep the ID` vs. `Antigravity + TrackGuard AI`

> **Scope & Compliance:** Side-by-side architectural, algorithmic, experimental, and product comparison between two workflows developed for this assessment: **`Claude + Keep the ID`** and **`Antigravity + TrackGuard AI`**, whose validated insights were subsequently integrated into **`TrackGuard AI 2.0`**. All recorded workflow metrics and baseline splits remain preserved verbatim.

---

## 1. Architecture Comparison

| Layer | `Claude + Keep the ID` (`keepid`) | `Antigravity + TrackGuard AI` (`trackguard`) |
|---|---|---|
| **Core Tracker Package** | `keepid/` — 6 concise files (`tracker.py`, `motion.py`, `camera.py`, `association.py`, `appearance.py`, `geometry.py`) | `trackguard/tracker/` — 7 modular files (`config.py`, `tracker.py`, `track.py`, `kalman.py`, `cmc.py`, `association.py`, `geometry.py`) |
| **Frame Pipeline (`process` / `process_video`)** | `YOLOX-nano` (`score >= 0.4`) $\rightarrow$ `CameraMotion.update()` $\rightarrow$ `appearance.describe()` $\rightarrow$ `Tracker.update(..., dt=1/fps)` $\rightarrow$ draw boxes $\rightarrow$ `imageio-ffmpeg` pipe to H.264 MP4 | `YOLOXOnnxDetector` (`conf >= 0.35` raw in 1.0; `>= 0.20` in 2.0) $\rightarrow$ `TrackGuardTracker.step()` (`Kalman predict` $\rightarrow$ `CameraMotionEstimator.estimate()` $\rightarrow$ multi-stage association) $\rightarrow$ draw boxes + trajectories $\rightarrow$ `VideoWriter` + `ffmpeg` transcode |
| **State & Diagnostics** | Minimal dataclasses (`Track`, `TrackedBox`), `tracker.predicted` debug snapshot | Rich `Track` with `TrackHistoryPoint` trajectory list, `archive` map, `FrameDiagnostics`, `low_conf_stats` |
| **Configuration Model** | `TrackerConfig` + `tracker_config.json` (MOT17) overridden in `service/video.py` via env vars | Centralized frozen nested dataclasses (`KalmanConfig`, `AssociationConfig`, `LifecycleConfig`, `CMCConfig`, `TrackerConfig`) |
| **Web Service & Queue** | FastAPI `service/app.py` (`POST /track`, `GET /track/{job_id}`, `GET /track/{job_id}/video`, `GET /health`), `queue.Queue(10)` + 1 worker thread, `job.json` persistence on disk (`KEEP_JOBS=50`) | FastAPI `backend/app/main.py` (`POST /track` with `mode` selector `cmc`/`baseline`, `GET /track/{job_id}`, `/input`, `/video`, `/health`), `ThreadPoolExecutor(2)`, JSON persistence + FIFO cleanup (`max_stored_jobs=50` added in 2.0 hardening) |
| **Frontend & Gateway** | Vanilla HTML/CSS/JS (`web/`) behind Nginx gateway with clickable seek timeline | React + TypeScript + Vite (`frontend/`) in Nginx container behind Nginx gateway (`:8081`), dual original/annotated video playback, mode switch, interactive SVG trajectory viewer |
| **Container Topology** | 3 containers (`gateway`, `tracker`, `web`); single `Dockerfile` (`python:3.12-slim` + `ffmpeg` via `imageio-ffmpeg`) | 3 containers (`gateway`, `tracker`, `frontend`); separate Dockerfiles (`backend/Dockerfile`, `frontend/Dockerfile`, `gateway/Dockerfile`) |

---

## 2. Feature-by-Feature Comparison Matrix

| Feature | `Claude + Keep the ID` (`keepid`) | `Antigravity + TrackGuard AI` (1.0 Baseline) | Technical Contrast | Value for `TrackGuard AI 2.0` Integration | Risks & Trade-Offs |
|---|---|---|---|---|---|
| **Kalman Filter & Time Units** | Continuous-time `dt = 1/fps` seconds (`keepid/motion.py`), velocities in px/s, continuous-time white-noise `Q`, **calls `freeze_size()` (`vw=vh=0`) on miss**, standard `(I-KH)P` cov update | Frame-unit `dt = 1.0` default (`trackguard/tracker/kalman.py`), separate `w, h` scaling + pixel variance floors, **Joseph-form** `(I-KH)P(I-KH)^T + KRK^T` cov update | `Keep the ID` handles mixed frame rates (`14` vs `30` FPS) uniformly in seconds and stops box dimensions drifting via `freeze_size()`; `TrackGuard AI` provides Joseph-form PSD numerical stability and avoids tiny-box underflow | **High:** `freeze_size_on_miss` & seconds-based `max_lost_seconds` natively solve mixed-FPS + size-drift issues (`MOT17-05` 14fps vs `MOT17-11` 30fps) | **Low:** `freeze_size_on_miss` is ~3 lines; full `dt` scaling affects velocity parameterization |
| **Camera Motion Compensation** | Single-direction `calcOpticalFlowPyrLK` (`WORK_WIDTH=640`, `400` corners, `minDist=8`), RANSAC `2.0 px`, `MIN_INLIERS=12`, zoom `0.8–1.25`, no deadband (`keepid/camera.py`). ~2.7 ms/frame | Forward + **backward** optical flow FB-error check (`<= 2.5 px`), `fg_mask_margin=6` + `<8%` mask relaxation, 7 safety gates + **static-camera deadband** (`<0.4 px`, `<0.05 deg`, `<0.002` scale) (`trackguard/tracker/cmc.py`) | `Keep the ID` single-pass optical flow is **~2–3x faster** (`2.7 ms` vs 1.0 ~`10–30 ms` on CPU), **but** lacks static-camera deadband—hurting static `MOT17-02` (`IDF1 41.3 -> 40.6`, `IDSW 16 -> 17`). `TrackGuard AI` falls back cleanly on static cameras (`598/600` on `02`, `1050/1050` on `04`) | **Moderate:** Caching/reusing surviving corners or conditionally skipping backward flow in `fast_mode` cuts CMC runtime while retaining deadband safety | **Low–Moderate:** Dropping FB check unconditionally risks noisier outliers on blur/night scenes |
| **Normal Detection Association** | Pure **IoU maximization** (`iou >= iou_min = 0.1` MOT17 / `0.3` default), 3 sequential groups: **`VISIBLE -> LOST -> TENTATIVE`** (`keepid/association.py`, `tracker.py`) | Composite cost `0.65*(1-IoU) + 0.25*norm_dist + 0.10*scale_diff`, 4 hard gates (`min_iou=0.15`, `center<=1.25`, `scale<=2.5`, `cost<=0.85`), 2 stages: **`CONFIRMED -> TENTATIVE`** | `TrackGuard AI` center-distance + scale-ratio penalties avoid extreme box-size jumps; `Keep the ID` splits `VISIBLE` ahead of `LOST` so coasting tracks cannot steal detections from active visible tracks (proven on `05/09/10` in `keepid`: `76 vs 87` IDSW; TrackGuard `TG_split_only`: `208 vs 248` IDSW) | **High:** Splitting `CONFIRMED` into active Stage 1a ahead of coasting Stage 1b | **Low:** Still vulnerable to overlapping active swaps (`02_frame273` in `keepid`), motivating `A6` Stage-1a appearance veto |
| **Appearance / Clothing Colour** | Dual-part HSV histograms (upper `15–50%`, legs `50–90%`, side crop `20%`), Bhattacharyya coefficient via dot product, used **only for `LOST` tracks** (`look_refuse=0.80` overlap veto, `look_accept=0.85` far match up to `2.0` body heights) (`keepid/appearance.py`) | 1.0 Baseline used motion + geometry only | Enables wide-radius occlusion re-ID (`0.5–2.0` heights without IoU) and rejects wrong-coloured swaps on `LOST` tracks with `<1 ms` CPU cost; weakens under dark lighting (`people.mp4`, `MOT17-10` YOLOX) | **High:** Directly addresses `MOT17-11` long-occlusion gaps & crossing swaps without heavy CNN ReID | **Moderate:** Requires careful lighting/brightness calibration (`people.mp4` failure where `0.59 < 0.80` broke a valid ID) |
| **Detection Score Threshold & Lifecycle** | MOT17 FRCNN tuned to **`det_score_min=0.95`**, **`confirm_hits=1`**, **`max_lost_s=5.0 s`** (`150` frames at 30fps). Product YOLOX uses `0.40` & `confirm_hits=3` (`service/video.py`) | Unified **`min_det_confidence=0.50`**, **`min_hits_to_confirm=2`**, **`max_age=30` frames** (`1.0 s` at 30fps in 1.0; `4.0 s` in 2.0) | **Single largest driver of MOT17 score differences:** `det_score_min=0.95` + `5.0 s` retention cut `Keep the ID` MOT17 baseline+CMC IDSW (`12` vs `74` on `11`, `26` vs `68` on `04`) at a small `MOTA` trade-off (`53.1` vs `53.71` on `04`, `30.5` vs `31.97` on `02`) | **High (for retention):** Extending retention via `max_lost_seconds` bridges multi-second occlusions while preserving TrackGuard's unified `0.50` threshold discipline | **Low:** Threshold `0.95` is overly tuned to FRCNN calibration and had to be lowered to `0.40` on live YOLOX |
| **Sequence Split Discipline** | Strictly separated: Tune (`09, 10`) $\rightarrow$ Test (`02, 13`), then Follow-up Dev (`05, 09, 10`) $\rightarrow$ Follow-up Test (`04, 11`) (`SEQUENCES.md`) | Strictly separated: Tune (`02, 05`) $\rightarrow$ Test (`04, 11`), Comparison (`13`), Follow-up Dev (`05, 09, 10`) (`experiments/sequence_split.md`) | Both workflows maintained leakage-free split declarations and recorded negative results transparently | Complementary validation methodology | N/A |
| **API, Streaming & UI** | Raw-body or multipart `POST /track`, `imageio-ffmpeg` inline H.264 pipe (1-pass encode), `job.json` restart recovery, disk cleanup (`KEEP_JOBS=50`), timeline bar click-to-seek | React+TS dashboard with original + annotated side-by-side player, mode toggle (`cmc`/`baseline`), Identity Registry + Trajectory Viewer | `Keep the ID` disk `job.json` persistence + FIFO cleanup (`KEEP_JOBS=50`) strengthened container reliability across restarts; `TrackGuard AI` React UI delivered richer visual inspection | **High (engineering):** Disk `job.json` persistence + 50-job FIFO pruning were integrated into TrackGuard AI 2.0 (`job_manager.py`) | **Low:** Cleanly isolated to `backend/app/` |

---

## 3. Most Interesting Technical Differences (Why Scores Differed)

Empirical comparison across both workflows showed why the **`Claude + Keep the ID`** camera-motion-only configuration scored higher `HOTA`/`IDF1` and fewer `IDSW` on FRCNN `det.txt` than **`Antigravity + TrackGuard AI` 1.0**:

| Sequence (with CMC, no appearance) | `Claude + Keep the ID` (`det>=0.95, iou>=0.1, confirm=1, lost<=5.0s`) | `Antigravity + TrackGuard AI` 1.0 (`det>=0.50, iou>=0.15, confirm=2, age<=30f`) | Primary Cause of Gap |
|---|---|---|---|
| **MOT17-04** (still) | HOTA **53.0** / IDF1 **60.7** / MOTA 53.1 / IDSW **26** | HOTA 47.63 / IDF1 53.66 / MOTA **53.71** / IDSW 68 | `0.95` cutoff drops noisy mid-confidence FRCNN jitter; `5.0 s` (`150` frames) survives long occlusions vs `1.0 s` (`30` frames) |
| **MOT17-11** (moving) | HOTA **53.8** / IDF1 **62.9** / MOTA **56.4** / IDSW **12** | HOTA 40.60 / IDF1 41.36 / MOTA 55.98 / IDSW 74 | `5.0 s` (`150` frames) + `freeze_size()` bridges corridor occlusions cleanly (`IDSW 74 -> 12`) |
| **MOT17-05** (moving, 14fps) | HOTA **43.0** / IDF1 **53.9** / MOTA **47.0** / IDSW **19** | HOTA 35.44 / IDF1 41.18 / MOTA 46.96 / IDSW 63 | At `14 FPS`, `max_lost_s = 5.0` = `70` frames vs `30` frames + `det>=0.95` drops crowd noise |
| **MOT17-10** (moving night) | HOTA **44.1** / IDF1 **52.2** / MOTA 51.3 / IDSW **44** | HOTA 38.32 / IDF1 43.38 / MOTA **51.95** / IDSW 166 | Raising `det_score_min` `0.5 -> 0.95` cut `MOT17-10` IDSW `209 -> 91`, and `iou_min=0.1` + `5.0s` took it to `44` |
| **MOT17-02** (still) | HOTA **34.8** / IDF1 **40.6** / MOTA 30.5 / IDSW **17** | HOTA 31.32 / IDF1 34.54 / MOTA **31.97** / IDSW 88 | High `det_score_min=0.95` improves identity continuity (`40.6` vs `34.54`) while losing ~`1.5` MOTA on dim targets |
| **MOT17-13** (turning bus) | HOTA **47.9** / IDF1 **56.6** / MOTA **49.0** / IDSW **41** | HOTA 45.17 / IDF1 52.34 / MOTA 48.52 / IDSW 190 | Long `5.0 s` retention + `det>=0.95` + `iou>=0.1` handles severe bus turns & brief occlusion gaps |

**Crucial insight:** On the live **YOLOX-nano** product setup, `Claude + Keep the ID` had to lower its threshold to `DETECTOR_SCORE_MIN = 0.4` and `CONFIRM_HITS = 3` (`results/product_check.md`), yielding realistic small-detector scores (`MOT17-05/09/10` mean `HOTA 36.0 -> 36.2`, `IDF1 47.5 -> 48.3`, `MOTA 39.8 -> 40.0`, `IDSW 112 -> 95`) rather than the idealized `FRCNN >= 0.95` regime. Meanwhile, **TrackGuard AI's CMC module proved safer on static cameras** (`0` degradation on `MOT17-02` and `04` thanks to the 7-gate fallback and static deadband, whereas un-deadbanded CMC hurt `MOT17-02` `IDSW 16 -> 17`).

---

## 4. Deep Dive: Clothing-Colour Matching Design

1. **Dual-Region Snapshot (`keepid/appearance.py` / `trackguard/tracker/appearance.py`):** Crops the central `60%` width (`20%` side trim) split into upper torso (`15%–50%` height) and legs (`50%–90%` height).
2. **HSV Histogram Buckets & Normalization:** Computes quantized `8x4` `(H, S)` + `V` histograms; `TrackGuard AI 2.0` down-weights `V` (`v_weight = 0.10`, `72-D` total) and explicitly L2-renormalizes after EMA blending (`alpha = 0.10`) so self-similarity remains `1.0`.
3. **Bhattacharyya Similarity:** Dot product `a @ b.T` yields exact Bhattacharyya similarity $\in [0, 1]$ in a single BLAS call.
4. **Stage Separation & Safeguards:** `Visible` Stage 1a runs before coasting Stage 1b, scale/radius gates bound wide searches (`<= 2.0` body heights, `< 1.35x` scale ratio), and `TrackGuard AI 2.0` later added `stage1a_refuse_thresh = 0.65` (`A6`) to curb crossing swaps without dropping real pedestrians under varying light.
5. **Known Failure Modes Observed:** Uniform dark coats and lighting shifts reduce discrimination (e.g., `people.mp4` dark-outfit drop to `0.59` below `0.80`, and `MOT17-10` YOLOX `HOTA 26.0 -> 24.5` in `Claude + Keep the ID`).

---

## 5. Strengths and Weaknesses Summary

### `Claude + Keep the ID` Workflow
- **Strengths:** Time-aware seconds Kalman (`dt = 1/fps`) + `freeze_size()`, fast single-pass CPU CMC (`~2.7 ms/frame`), `LOST`-only HSV matching, and clean backend `job.json` persistence + FIFO cleanup (`KEEP_JOBS=50`).
- **Weaknesses:** No static-camera deadband or FB optical flow check (regressed `MOT17-02`), FRCNN scores depended heavily on `det_score_min=0.95` + `confirm_hits=1`, un-renormalized EMA `look` vectors, and light-sensitive `V` weighting (`8/40` bins).

### `Antigravity + TrackGuard AI` Workflow
- **Strengths:** Safe 7-gate CMC fallback + `0.4 px` static deadband (`0` static regressions), Joseph-form Kalman PSD stability, unified `0.50` / `confirm=2` calibration, React+TS inspection dashboard, `FrameDiagnostics`, and comprehensive `pytest` coverage.
- **Weaknesses (1.0 Baseline Addressed in 2.0):** Short `max_age=30`f without `freeze_size`, zero appearance gating, and slower unconditional backward optical flow on static/smooth frames.

---

## 6. How Both Workflows Integrated into `TrackGuard AI 2.0`

**Adopted from `Claude + Keep the ID` insights (re-implemented cleanly inside `Antigravity + TrackGuard AI`):**
1. **`freeze_size_on_miss` (`track.py`)** and **seconds-based `max_lost_seconds = 4.0` (`config.py`, `track.py`)** — stabilized occlusion recovery without overfitting FRCNN to `0.95`.
2. **Stage-1a / Stage-1b split + dual-region HSV re-ID (`appearance.py`, `association.py`)** — strengthened with L2 EMA renormalization (`alpha=0.10`), reduced `V`-channel sensitivity (`v_weight=0.10`), and later extended in TrackGuard `2.0` with **`A6` (`stage1a_refuse_thresh=0.65`)**.
3. **Faster optical-flow CMC (`cmc.py` `fast_mode`)** — reuses surviving inlier corners and skips redundant backward optical flow on high-consensus frames **while retaining** TrackGuard's 7 safety fallbacks and `0.4 px` static deadband.
4. **File-backed `job.json` persistence + `50`-job FIFO cleanup (`backend/app/job_manager.py`)** — hardened container restart resilience without introducing external databases.

**Explicitly Rejected from `Claude + Keep the ID`:**
- Globally setting `det_score_min = 0.95` & `confirm_hits = 1` (over-tuned to MOT17 FRCNN; inconsistent with real small detectors).
- Removing static-camera deadband or bidirectional fallback checks (`MOT17-02` regression evidence).
- Replacing composite `(IoU, center_dist, scale)` matching with bare `IoU >= 0.1`.
