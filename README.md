# TrackGuard AI 2.0 — Motion-Aware Multi-Object Tracking and Identity Preservation System

**RSKD Labs Computer Vision Internship Assessment (CV-2)**

> **Core Research Question:** Can CPU-friendly global Camera Motion Compensation (CMC), paired with seconds-based occlusion retention, dual-region clothing-colour association, Stage-1a appearance hijack vetoing (`A6`), and confidence-adaptive measurement noise (`NSA < 0.50`), preserve target identities across moving cameras and crowded crossings better than an uncompensated baseline tracker?

---

## Table of Contents

1. [Problem Statement & Overview](#1-problem-statement--overview)
2. [System Capabilities & End-to-End Workflow](#2-system-capabilities--end-to-end-workflow)
3. [System Architecture](#3-system-architecture)
4. [Tracking Engine — Technical & Mathematical Foundations](#4-tracking-engine--technical--mathematical-foundations)
5. [Candidate E Promotion, P1–P4 Development & Configuration Separation](#5-candidate-e-promotion-p1p4-development--configuration-separation)
6. [Evaluation Methodology & Experimental Results](#6-evaluation-methodology--experimental-results)
7. [Identity-Switch Evidence](#7-identity-switch-evidence)
8. [API Documentation](#8-api-documentation)
9. [Installation, Docker Deployment & Reproducibility](#9-installation-docker-deployment--reproducibility)
10. [Known Limitations & Future Work](#10-known-limitations--future-work)
11. [Repository Structure & Deliverables](#11-repository-structure--deliverables)
12. [AI Tools Usage & Attribution](#12-ai-tools-usage--attribution)

---

## 1. Problem Statement & Overview

Object detection answers **what** is in a single frame and **where** it sits, producing unordered bounding boxes per frame. **Multi-Object Tracking (MOT)** links those boxes over time into coherent temporal trajectories with persistent numeric IDs (`track_id`).

Maintaining persistent IDs across moving cameras fails for three coupled reasons:

- **Camera ego-motion:** Platform pan, tilt, and translation shift even stationary objects in pixel space. At lower frame rates (e.g., `14 FPS` on `MOT17-05`), box `IoU` between adjacent frames can drop to zero even when a pedestrian hardly moved in world coordinates.
- **Occlusion and confidence drops:** Targets passing behind pedestrians, vehicles, or street furniture yield partial boxes whose detector confidence dips below standard high-confidence gates (`0.50`) or disappears temporarily.
- **Identity switches during crossings:** Without class consistency and appearance vetoing on active/coasting tracks, overlapping pedestrians steal existing track IDs or fragment into new IDs upon re-emergence.

**TrackGuard AI 2.0** builds a transparent, CPU-only multi-object tracking engine from scratch (`8`-state linear Kalman filter with Joseph covariance update and low-confidence `NSA`, composite geometric cost + Hungarian assignment, fast optical-flow RANSAC CMC, class-aware association, `72`-D HSV clothing-colour re-ID, and guarded low-conf recovery) delivered inside a containerized FastAPI + React + Nginx analytics application.

---

## 2. System Capabilities & End-to-End Workflow

1. **Upload Studio (`frontend/src/components/UploadStudio.tsx`):** Drag-and-drop or keyboard-browse `.mp4/.webm/.avi/.mov/.mkv/.m4v` clips (`<= 20s`, `<= 100 MB`), inspect codec-tolerant local validation & previews, pick bundled clips from `GET /samples`, and select **TrackGuard AI 2.0 — CMC Enabled** (`mode="cmc"`) vs **No CMC** (`mode="baseline"`), with read-only Candidate E specifications visible.
2. **Backend Validation & Queueing (`backend/app/main.py`, `job_manager.py`):** Validates format, file size, decodable frames, and `<= 20.0s` duration cleanly via OpenCV, enqueues asynchronous CPU execution (`ThreadPoolExecutor`, 2 workers), and returns HTTP `202` + `job_id`.
3. **Class-Aware Detection (`trackguard/detector/yolox_onnx.py`):** Runs quantized CPU `YOLOX-Nano` ONNX Runtime (OpenCV DNN fallback) at `416x416` with `conf_threshold = 0.20` and **per-class NMS** across trackable COCO classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`, `boat`).
4. **Kalman Prediction, Low-Conf NSA & Fast CMC (`kalman.py`, `cmc.py`):** Advances 8-D box state (`freeze_size_on_miss = True`), scales measurement noise via NSA when detection confidence `< 0.50`, and—when `mode="cmc"`—estimates background 4-DOF affine motion outside foreground boxes and warps predicted tracks & covariances.
5. **Multi-Stage Association (`association.py`, `appearance.py`, `tracker.py`):** Enforces same-class gating (`enforce_class_match = True`), Stage-1a **A6 appearance hijack veto (`0.65`)**, Stage-1b coasting/lost `72`-D HSV re-ID (`0.75` veto / `0.85` rescue), Stage-2 tentative matching, guarded **P1 Stage-3b** recovery (`[0.20, 0.50)`), and **P4 Step-4** duplicate birth suppression.
6. **Live Processing Pipeline (`ProcessingTracker.tsx`):** Polls `GET /track/{job_id}` cleanly every `500 ms` across 4 stages (`Queued` -> `Detection & Tracking` -> `Encoding` -> `Completed`).
7. **Video Results Showcase & Analytics Workbench (`VideoResultsStage.tsx`, `AnalyticsWorkbench.tsx`, `IdentityRegistry.tsx`, `TrajectoryViewer.tsx`, `SelectedTrackPanel.tsx`):** Presents an **Annotated Hero** video player, optional synchronized **Side-by-Side Comparison**, MP4 download, live KPI cards, clickable **Object Category Breakdown**, frame-accurate **Track Presence Timeline**, searchable/filterable/sortable **Identity Registry** with JSON & CSV exports, and zoomable/pannable X/Y **Trajectory Viewer**.

| Capability | Implementation |
|---|---|
| **Tracker Engine** | Custom `TrackGuardTracker` (`BoxKalmanFilter` + low-conf NSA, composite cost, `linear_sum_assignment`, seconds-based lifecycle) |
| **Promoted App Default (`v2_video()`)** | **Candidate E:** Fast CMC + HSV appearance (`72`-D) + `4.0s` retention + `freeze_size` + `P1` + `P4` + `A6` (`0.65`) + `NSA < 0.50` + class-aware matching |
| **Preserved Benchmark / Rollback Presets** | `TrackerConfig.v2()` (frozen `2.0` FRCNN), `TrackerConfig.v2_candidate()` (FRCNN A6 `0.65`), `v2_video_a6()` (Candidate B fallback), `v2_video_baseline()` (`P1+P4`), `TrackerConfig()` (`1.0`) |
| **Pretrained Detector (App Only)** | `YOLOX-Nano` ONNX (`3.66 MB`, CPU ONNX Runtime / OpenCV DNN fallback, `conf_threshold = 0.20`) |
| **Web Stack & Deployment** | React 18 + Vite + TypeScript UI ("Deep Space Precision Observatory"), FastAPI API, Nginx gateway, CPU-only Docker Compose (`http://localhost:8081`) |

---

## 3. System Architecture

Three Docker services operate behind one Nginx single-origin gateway (`http://localhost:8081`), decoupling HTTP uploads from CPU video tracking with zero external databases required:

```text
Browser Client (http://localhost:8081)
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ gateway (Nginx :8081 -> :80, gateway/nginx.conf)                        │
│   /                      ──▶ frontend:80 (React 18 + TypeScript SPA)    │
│   /health                ──▶ tracker:8000/health                        │
│   /track, /track/{id}*   ──▶ tracker:8000 (FastAPI, buffering off)      │
│   /samples               ──▶ tracker:8000/samples                       │
└─────────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ tracker (FastAPI + Uvicorn + JobManager ThreadPoolExecutor)             │
│   POST /track              ─▶ validate_video_file() ─▶ HTTP 202 job_id  │
│   GET  /track/{job_id}     ─▶ status, progress, metadata, tracks[]      │
│   GET  /track/{job_id}/video ─▶ H.264 MP4 annotated stream              │
│   GET  /track/{job_id}/input ─▶ uploaded input stream (side-by-side)    │
│                                                                         │
│   Per-Frame Pipeline (trackguard/video/processor.py -> v2_video()):     │
│     BGR Frame ─▶ YOLOXOnnxDetector (416x416 CPU, per-class NMS >= 0.20) │
│               ─▶ BoxKalmanFilter.predict() (+ NSA conf < 0.50)          │
│               ─▶ CameraMotionEstimator (640px LK Flow + RANSAC + Gate)  │
│               ─▶ TrackGuardTracker.step() [Stage 1a (A6=0.65) ─▶        │
│                    Stage 1b (HSV) ─▶ Stage 2 ─▶ Stage 3b (P1) ─▶        │
│                    Step 4 (P4)]                                         │
│               ─▶ _draw_annotations() ─▶ ffmpeg libx264 MP4              │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Benchmark Isolation:** Official MOT17 evaluation scripts ([`scripts/evaluate_mot17.py`](scripts/evaluate_mot17.py), [`trackguard/eval/mot17.py`](trackguard/eval/mot17.py)) invoke `TrackGuardTracker` directly on pre-computed FRCNN `det.txt` without touching `process_video()`. Separate YOLOX development scripts ([`scripts/eval_yolox_dev.py`](scripts/eval_yolox_dev.py)) keep app-detector tuning cleanly on MOT17 dev splits (`05/09/10`).

---

## 4. Tracking Engine — Technical & Mathematical Foundations

All core modules live under [`trackguard/tracker/`](trackguard/tracker/) and are configured centrally in [`trackguard/config.py`](trackguard/config.py).

### A. Kalman Filter & Low-Confidence NSA (`trackguard/tracker/kalman.py`)
Each object is modeled in image coordinates as an 8-dimensional constant-velocity Gaussian state:

$$\mathbf{x} = \begin{bmatrix} c_x & c_y & w & h & v_x & v_y & v_w & v_h \end{bmatrix}^T \in \mathbb{R}^8$$

Updates project $\mathbf{x}$ via $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$ and update covariance using the **Joseph stabilized form**:

$$\mathbf{K} = \mathbf{P}\mathbf{H}^T(\mathbf{H}\mathbf{P}\mathbf{H}^T + \mathbf{R})^{-1}, \qquad \mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}_{k|k-1}\,(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$$

When `use_nsa_conf = True` (`v2_video()`), detections with confidence $c < 0.50$ (`nsa_conf_threshold = 0.50`) dynamically inflate measurement variance $\mathbf{R}$ inversely with confidence so jittery partial detections pull velocity more gently, while high-confidence (`>= 0.50`) detections keep exact nominal $\mathbf{R}_0$.

### B. Class-Aware Association, HSV Appearance & A6 Veto (`association.py`, `appearance.py`)
High-confidence detections ($c \ge 0.50$, excluding tiny boxes $\le 1\text{ px}$) score against predicted tracks using a weighted composite cost with hard geometric gates and **strict same-class matching** (`enforce_class_match = True`):

$$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{1.25},\, 1.0\right) + 0.10\,s_{ij}$$

- **Dual-Region Clothing-Colour Descriptor:** Crops torso (`15%–50%`) and legs (`50%–90%`, `20%` side trim) into a `72`-D `(8×4 H-S + 4 V)` Bhattacharyya unit vector updated via EMA (`alpha = 0.10`, `v_weight = 0.10`).
- **A6 Stage-1a Crossing-Hijack Veto:** Active tracks in Stage 1a reject appearance-mismatched overlapping boxes whenever Bhattacharyya similarity drops below `stage1a_refuse_thresh = 0.65`, preventing foreground passersby from stealing established IDs.
- **Stage-1b Lost Re-ID:** Applies `0.75` overlap veto (Pass A) and `0.85` wide-radius appearance rescue (`<= 2.0` body heights, Pass B).

### C. Hungarian Assignment & Guarded Lifecycle (`tracker.py`, `track.py`)
Each step uses `scipy.optimize.linear_sum_assignment` cleanly across priority stages (`Stage 1a Active` -> `Stage 1b Coasting/Lost` -> `Stage 2 Tentative` -> `Stage 3b P1 Low-Conf Recovery` -> `Step 4 P4 Duplicate Suppression`). `CONFIRMED` requires `hits >= 2`; missed frames freeze box dimensions (`freeze_size_on_miss = True`), and occluded targets remain recoverable up to **`max_lost_seconds = 4.0s`** before transitioning to `DELETED`.

### D. Fast Camera Motion Compensation (`trackguard/tracker/cmc.py`)
Downscales frames to `640 px`, masks foreground boxes (`+ 6 px` margin), tracks Shi-Tomasi corners via Lucas-Kanade optical flow (`winSize=21x21`, 3 pyramid levels, inlier point caching across frames + conditional single-pass verification in `fast_mode`), fits a 4-DOF partial affine matrix $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}]$ via RANSAC, enforces 7 physical safety fallback gates + a `0.4 px` static-camera deadband, and warps Kalman mean and covariance cleanly prior to matching.

---

## 5. Candidate E Promotion, P1–P4 Development & Configuration Separation

Following held-out 2.0 FRCNN verification, two configuration paths were cleanly separated in [`trackguard/config.py`](trackguard/config.py#L154-L222):

- **`TrackerConfig.v2()` (Frozen FRCNN Benchmark):** Preserves exact Original TrackGuard `2.0` benchmark behavior (`P1–P4` disabled, `A6 = 0.0`, `NSA = False`).
- **`TrackerConfig.v2_candidate()`:** Isolated FRCNN A6 (`0.65`) validation candidate.
- **`TrackerConfig.v2_video()` (Promoted App Default — Candidate E):** Combines **P1** (guarded Stage-3b `[0.20, 0.50)` recovery, `IoU >= 0.40`, `max 3 consecutive`), **P4** (`dup_init_iou_thresh = 0.38`), **A6** (`stage1a_refuse_thresh = 0.65`), **Low-Conf NSA** (`use_nsa_conf = True`, `nsa_conf_threshold = 0.50`), and **Phase 3B class-aware NMS & matching**.
- **Rollback Presets Preserved:** `TrackerConfig.v2_video_a6()` (Candidate B fallback: `140` dev IDSW), `TrackerConfig.v2_video_baseline()` (pre-Phase-5F P1+P4 baseline), and `TrackerConfig()` (`1.0`).

*(P2 and P3 remain disabled by default after P2 regressed MOT17-dev HOTA and P3 caused MOT17-10/nighttime trade-offs when combined.)*

---

## 6. Evaluation Methodology & Experimental Results

### Frozen MOT17 Sequence Split ([`experiments/sequence_split.md`](experiments/sequence_split.md))
`experiments/sequence_split.md` was committed (`dc9bdb3`) **prior to parameter tuning** to enforce zero held-out leakage:
- **Tuning Split:** `MOT17-02-FRCNN` (Still, `600f @ 30 FPS`) and `MOT17-05-FRCNN` (Moving Pan, `837f @ 14 FPS`).
- **Held-Out Test Split:** `MOT17-04-FRCNN` (Still Dense, `1,050f @ 30 FPS`) and `MOT17-11-FRCNN` (Moving Corridor, `900f @ 30 FPS`).
- **YOLOX App-Detector Dev Split (Phases 5A–5D only):** `MOT17-05`, `MOT17-09`, `MOT17-10` (`2,016` frames; never tuned on `04/11`).

> **Strict Separation Notice:** FRCNN results below use official MOT17 `det.txt` detections; YOLOX-Nano results in Table 6B use live app `yolox_nano.onnx` (`conf >= 0.20`). They use different detectors and **must not** be compared directly as equivalent baselines.

### Table 6A — Official MOT17 FRCNN Held-Out Results (`MOT17-04` + `MOT17-11`, Historical 1.0 vs 2.0 `v2()` vs `v2_candidate()`)

*(Verified against [`results/test_comparison.json`](results/test_comparison.json), [`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`](results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json), and [`results/v2/final_candidate_heldout_validation.json`](results/v2/final_candidate_heldout_validation.json))*

#### Required 4-Row Core Moving vs. Still Held-Out Comparison (`1.0` & `2.0`)

| Configuration | Sequence (Camera) | HOTA | IDF1 | MOTA | ID Switches |
|---|---|---:|---:|---:|---:|
| **Baseline 1.0 (`No CMC`)** | `MOT17-04-FRCNN` (Still) | 47.63 | 53.66 | 53.71 | 68 |
| **Baseline 1.0 (`No CMC`)** | `MOT17-11-FRCNN` (Moving) | 39.38 | 41.91 | 56.02 | 74 |
| **Improved 1.0 (`+ CMC`)** | `MOT17-04-FRCNN` (Still) | 47.63 | 53.66 | 53.71 | 68 |
| **Improved 1.0 (`+ CMC`)** | `MOT17-11-FRCNN` (Moving) | 40.60 | 41.36 | 55.98 | 74 |
| **TrackGuard 2.0 (`v2()`)** | `MOT17-04-FRCNN` (Still) | 51.91 | 58.49 | 53.86 | 32 |
| **TrackGuard 2.0 (`v2()`)** | `MOT17-11-FRCNN` (Moving) | 45.59 | 48.95 | 56.55 | 48 |
| **TrackGuard 2.0 + A6 `0.65` (`v2_candidate()`)** | `MOT17-04-FRCNN` (Still) | **53.02** | **60.65** | 53.87 | **29** |
| **TrackGuard 2.0 + A6 `0.65` (`v2_candidate()`)** | `MOT17-11-FRCNN` (Moving) | **52.93** | **57.52** | **56.91** | **31** |

#### Combined Held-Out Summary (`MOT17-04 + MOT17-11`)

| Metric | TrackGuard 1.0 (`+CMC`) | TrackGuard 2.0 (`v2()`) | `2.0` + A6 `0.65` (`v2_candidate()`) |
|---|---:|---:|---:|
| **HOTA** | 46.54 | 50.92 (`+4.38`) | **53.02** (`+6.48 vs 1.0`) |
| **IDF1** | 51.56 | 56.87 (`+5.31`) | **60.11** (`+8.55 vs 1.0`) |
| **MOTA** | 54.08 | 54.31 (`+0.23`) | **54.37** |
| **ID Switches** | 142 | 80 (`-43.7%`) | **60** (`-57.7% vs 1.0`) |
| **Fragmentations** | 181 | **167** | 168 |
| **False Positives (`CLR_FP`)** | 159 | 129 | **121** |
| **False Negatives (`CLR_FN`)** | 25,868 | 25,832 | **25,824** |

### Table 6B — App-Detector `YOLOX-Nano (conf = 0.20)` MOT17-Dev Results (`MOT17-05 + 09 + 10`)

*(Controlled single-session evaluation from [`results/v2/phase5c_low_conf_nsa/phase5c_comparison.json`](results/v2/phase5c_low_conf_nsa/phase5c_comparison.json); `2,016` frames, `216` GT IDs)*

| Preset Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | `trkFPS` | `e2eFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A` (`v2_video_baseline`: P1+P4)** | 30.34 | 29.19 | 31.71 | 38.20 | 33.88 | 175 | 348 | **31.86** | **11.21** |
| **`B` (`v2_video_a6`: A6 `0.65` fallback)** | 31.96 | 29.56 | 34.73 | 41.49 | 34.25 | **140** | **330** | 29.41 | 10.89 |
| **`C` (Unrestricted NSA alone)** | 30.84 | 29.46 | 32.52 | 38.59 | 33.96 | 187 | 359 | 29.49 | 10.90 |
| **`D` (`A6 + unrestricted NSA`)** | 32.95 | 29.58 | **36.91** | 42.25 | 34.30 | 150 | 340 | 28.78 | 10.80 |
| **`E` (Promoted `v2_video()`: `A6 + NSA < 0.50`)** | **32.99** | **29.67** | 36.87 | **42.65** | **34.33** | 144 | 347 | 29.10 | 10.84 |

#### NSA Confidence Threshold Sensitivity (`YOLOX-Nano` MOT17-Dev, `A6 = 0.65` Fixed)

*(Verified against [`results/v2/phase5d_nsa_sensitivity/phase5d_sensitivity.json`](results/v2/phase5d_nsa_sensitivity/phase5d_sensitivity.json))*

| Configuration | HOTA | IDF1 | MOTA | IDSW | Selection Rationale |
|---|---:|---:|---:|---:|---|
| `B`: A6 only (`NSA off`) | 31.96 | 41.49 | 34.25 | **140** | Candidate B fallback (lowest IDSW/Frag) |
| `E`: NSA threshold `0.40` | 32.21 | 42.09 | 34.26 | 144 | Partial gain |
| `E`: NSA threshold `0.45` | 32.97 | **42.66** | 34.30 | 145 | Plateau start |
| **`E`: NSA threshold `0.50`** | **32.99** | 42.65 | **34.33** | 144 | **Selected: stable plateau center matching `min_det_confidence = 0.50`** |
| `E`: NSA threshold `0.55` | 32.99 | 42.65 | 34.33 | 143 | Plateau upper edge |
| `E`: NSA threshold `0.60` | **33.34** | **43.45** | **34.35** | 148 | Higher IDSW (`148`) |

---

## 7. Identity-Switch Evidence

Three GT-verified TrackGuard 2.0 ID-switch cases are documented with side-by-side visuals in [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md):
1. **Case 1 (`MOT17-04-FRCNN`, `v2()`, F36 -> F53, `GT 85`: `ID 19 -> ID 31`):** Stage-1a geometry-only match locked `ID 19` onto overlapping `GT 89` during `GT 85`'s crossing dip ([image](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)). *Improvement effect:* Adding `A6 = 0.65` in `v2_candidate()` & `v2_video()` reduces held-out `MOT17-04` ID switches from `32` to `29`.
2. **Case 2 (`MOT17-11-FRCNN`, `v2()`, F314 -> F338, `GT 14`: `ID 10 -> ID 24`):** Fast CMC tracked cleanly (`0.236 px`), but `GT 14` fell `< 0.50` while a passerby triggered a Stage-1a geometric transfer ([image](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)). *Improvement effect:* `A6 = 0.65` directly blocks clothing-mismatched Stage-1a hijacks, reducing held-out `MOT17-11` ID switches from `48` to `31`.
3. **Case 3 (`MOT17-05-FRCNN`, `v2_video_baseline()` / `P1 + P4`, F305 -> F311, `GT 36`: `ID 22 -> ID 24`):** High-confidence Stage-1a stole `ID 22` onto neighbor `GT 33` at F306 before P1 Stage 3b could execute—directly motivating Candidate E's A6 (`0.65`) promotion ([image](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)). *Improvement effect:* Candidate E's Stage-1a A6 veto suppresses mismatched high-confidence swaps so guarded P1 Stage 3b can retain low-confidence continuity (`dev IDSW 175 -> 144`).

---

## 8. API Documentation

| Endpoint | Method | Status | Description |
|---|---|---|---|
| `/health` | `GET` | `200` | Readiness, version (`2.0.0`), `tracker`, promoted `tracker_mode`, `detector`, `detector_backend` |
| `/track` | `POST` | `202` | Multipart upload (`file`, `mode=cmc\|baseline`, `<= 20s`, `<= 100 MB`) returning `job_id` |
| `/track/{job_id}` | `GET` | `200` | Status, `progress` (`0–100`), `processed_frames`, `metadata`, `tracks[]`, video URLs |
| `/track/{job_id}/video` | `GET` | `200` | Streams annotated H.264 MP4 output (`409` if not completed, `404` if unknown) |
| `/track/{job_id}/input` | `GET` | `200` | Streams original uploaded video for synchronized comparison |
| `/samples` | `GET` | `200` | Lists bundled test clips under `samples/` |
| `/track/sample/{name}` | `POST` | `202` | Launches tracking on a bundled sample clip (`?mode=cmc\|baseline`) |

### Verified `/health` & `/track` Example

```bash
curl http://localhost:8081/health
```
```json
{
  "status": "ready",
  "ready": true,
  "version": "2.0.0",
  "tracker": "TrackGuardTracker",
  "tracker_mode": "v2_video_cmc_appearance_p1_p4_a6_low_nsa",
  "detector": "yolox_nano_onnx",
  "detector_backend": "onnxruntime"
}
```

```bash
curl -X POST http://localhost:8081/track \
  -F "file=@samples/mot17_05_moving_8s.mp4" \
  -F "mode=cmc"
# -> 202 Accepted {"job_id": "...", "status": "queued", ...}

curl http://localhost:8081/track/<job_id>
```
Completed `GET /track/<job_id>` metadata fields emitted by Candidate E (observed on `mot17_05_moving_8s.mp4`, `112` frames):
```json
{
  "status": "completed",
  "progress": 100,
  "metadata": {
    "width": 640,
    "height": 480,
    "fps": 14.0,
    "total_frames": 112,
    "duration_sec": 8.0,
    "processing_fps": 32.25,
    "tracker_mode": "improved_cmc",
    "cmc_enabled": true,
    "cmc_fallbacks": 30,
    "detector_backend": "onnxruntime",
    "total_tracks": 13,
    "stage1a_refuse_thresh": 0.65,
    "use_nsa_conf": true,
    "nsa_conf_threshold": 0.5,
    "low_conf_matched": 71,
    "low_conf_rejected": 345
  }
}
```

---

## 9. Installation, Docker Deployment & Reproducibility

### Requirements
- **Docker Path (Recommended):** Docker Engine + Docker Compose v2 (`>= 4 GB` RAM, CPU-only). First build fetches `python:3.12-slim`, `node:22-alpine`, `nginx:1.27-alpine`, packages, and `yolox_nano.onnx` (`3.66 MB`).
- **Local Dev Path:** Python `3.12+`, Node `22+`, optional `ffmpeg` on `PATH` for browser H.264 transcode fallback.

### One-Command Docker Startup

```bash
git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0-Copy.git trackguard-ai-2.0
cd trackguard-ai-2.0
docker compose up --build -d
```

- **Dashboard URL:** `http://localhost:8081` *(bound to host port `8081` in [`docker-compose.yml`](docker-compose.yml) to avoid port collisions with `1.0` on `8080`)*
- **Health Check:** `curl http://localhost:8081/health`
- **Stop Stack:** `docker compose down`

### Local Development, Tests & Benchmark Reproduction

```bash
# Backend + tracker test suite (49 tests)
pip install -r requirements-dev.txt
pytest -v

# Frontend TypeScript check & production build
cd frontend && npm ci && npx tsc --noEmit && npm run build

# MOT17 FRCNN evaluation (benchmark-only presets)
python scripts/download_mot17.py
python scripts/evaluate_mot17.py --split test

# YOLOX-Nano MOT17-dev evaluation (MOT17-05, 09, 10)
python scripts/eval_yolox_dev.py
```

---

## 10. Known Limitations & Future Work

- **Appearance ambiguity in uniform crowds:** `72`-D HSV histograms lack spatial semantic features, leaving `60` residual ID switches on dense FRCNN held-out sequences (`v2_candidate()`). Lightweight INT8 `OSNet-x0.25` ONNX embeddings are natural future work.
- **Planar 4-DOF CMC vs. 3D parallax:** Global partial affine estimation cannot independently align foreground depth parallax under rapid forward camera travel (`MOT17-11`).
- **Full occlusion beyond `4.0s`:** Tracks exceeding `max_lost_seconds = 4.0s` retire to `archive` and cannot re-link later without a gallery index.
- **Sample endpoint metadata & volatile jobs:** `GET /samples` returns `{ name, size_bytes }` (no sample video thumbnail/duration endpoint), `JobManager` keeps jobs in memory across container restarts (`storage/` retains output MP4 files), and `process_video()` uses nominal frame step `dt = 1.0`.
- **Single-node throughput:** Designed for interactive single-clip analysis (~`15–35 FPS` CPU) rather than 40+ simultaneous real-time RTSP feeds (architectural scaling strategies are detailed in [`docs/scaling_answers.md`](docs/scaling_answers.md)).

---

## 11. Repository Structure & Deliverables

```text
TrackGuard AI 2.0/
├── trackguard/
│   ├── config.py                     # v2(), v2_candidate(), v2_video() [Candidate E], v2_video_a6(), v2_video_baseline()
│   ├── tracker/                      # kalman.py, association.py, appearance.py, cmc.py, geometry.py, track.py, tracker.py
│   ├── detector/yolox_onnx.py        # CPU YOLOX-Nano ONNX detector + per-class NMS
│   ├── video/processor.py            # Video validation, tracking loop, overlay renderer, ffmpeg MP4 transcode
│   └── eval/mot17.py                 # MOT17 TrackEval harness
├── backend/                          # Dockerfile, FastAPI app (main.py, job_manager.py)
├── frontend/                         # React + TS + Vite SPA (TopNav, UploadStudio, ProcessingTracker,
│                                     # VideoResultsStage, AnalyticsWorkbench, IdentityRegistry, TrajectoryViewer, ArchitectureView)
├── gateway/                          # Nginx gateway (host port 8081 -> 80)
├── docs/
│   ├── scaling_answers.md            # Five scaling answers (<= 200 words each)
│   ├── walkthrough_script.md         # 5–8 minute speaking script (TrackGuard 2.0 + Candidate E)
│   ├── SUBMISSION_READINESS_REPORT.md
│   └── research_audit/               # Phase 2–7 engineering, experiment, and UI audit reports
├── evidence/                         # Three GT-verified ID-switch explanations & annotated PNGs
├── experiments/sequence_split.md     # Pre-tuning frozen MOT17 split declaration
├── results/                          # Benchmark & ablation JSON summaries (FRCNN & YOLOX kept separate)
├── samples/                          # Public sample clip (mot17_05_moving_8s.mp4) & invalid_not_a_video.txt
├── scripts/                          # MOT17 downloader, FRCNN & YOLOX evaluators
└── tests/                            # 49 pytest unit, tracker, CMC, NSA, class-aware & API integration tests
```

---

## 12. AI Tools Usage & Attribution

- **AI Assistance Disclosure:** Coding-agent assistants were used interactively during architecture structuring, React/TypeScript frontend refactoring, diagnostic script authoring, and documentation drafting.
- **Independent Verification:** Every tracking modification, preset promotion, API route, and UI behavior was independently verified on CPU via `49` automated `pytest` unit/integration tests, official MOT17 `TrackEval` runs (`FRCNN` held-out & `YOLOX-Nano` dev isolation), TypeScript compilation (`tsc --noEmit`), Vite production builds, secret scanning, and live Playwright browser testing across desktop, laptop, tablet, and mobile viewports.
