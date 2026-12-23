# TrackGuard AI — Motion-Aware Multi-Object Tracking and Identity Preservation System

**RSKD Labs Computer Vision Internship Assessment (CV-2)**

> **Research Question:** Can CPU-friendly global Camera Motion Compensation (CMC) improve identity preservation in multi-object tracking compared with an identical baseline tracker?

---

## 1. Project Overview & Problem Statement

On small autonomous vessels or handheld cameras, platform ego-motion shifts every target in image coordinates—often by more than a target's width between frames at lower frame rates. A tracker that relies purely on uncompensated image-space box overlap loses targets during camera pans and assigns new track IDs, fragmenting situational awareness.

**TrackGuard AI** implements an original, transparent Multi-Object Tracker from scratch (custom Kalman filter, custom gated composite association cost, Hungarian assignment, and full track lifecycle) alongside an optional optical-flow + RANSAC Camera Motion Compensation module, evaluated strictly on MOT17 and served as a containerized CPU-only FastAPI + React + Nginx web product.

---

## 2. One-Command Run & Installation

### Option A: Docker Compose (Recommended — Fresh Clone, CPU-Only)
```bash
git clone <your-private-repo-url> trackguard-ai
cd trackguard-ai
docker compose up --build
```
- **Single Gateway URL:** `http://localhost:8080` (serves the React UI at `/` and proxies `/track`, `/track/{job_id}`, `/health`, `/samples` to FastAPI).
- Uses CPU-only `onnxruntime` + `opencv-python-headless` + `ffmpeg` (auto-fetches `yolox_nano.onnx`, 3.66 MB, during image build).

### Option B: Local Development (Python 3.12 + Node 22)
```bash
pip install -r requirements-dev.txt
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# In a second terminal:
cd frontend && npm install && npm run dev
```

---

## 3. System Architecture

```text
Browser / Client (http://localhost:8080)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ gateway (Nginx :8080 -> :80)                             │
│   /            ──▶ frontend:80 (React + Vite static UI)  │
│   /track*      ──▶ tracker:8000 (FastAPI tracking API)   │
│   /health      ──▶ tracker:8000/health                   │
└──────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ tracker (FastAPI + Uvicorn + ThreadPoolExecutor)         │
│   POST /track         -> validate <=20s clip -> job_id   │
│   GET  /track/{id}    -> progress, video URL, track list │
│   GET  /health        -> version & readiness status      │
│                                                          │
│   Per-Frame Pipeline:                                    │
│     YOLOX-Nano ONNX (CPU) -> CMC (LK Flow + RANSAC)      │
│     -> TrackGuardTracker (Kalman + Cost + Hungarian)     │
│     -> Annotated H.264 MP4 + Trajectory History          │
└──────────────────────────────────────────────────────────┘
```

---

## 4. Technical Approach & Mathematical Foundations

### 4.1 Motion Prediction (`trackguard/tracker/kalman.py`)
Each target maintains an 8-dimensional linear Kalman state in image coordinates:
$$\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$$
With constant-velocity transition $\mathbf{F}(\Delta t)$ and time-aware process noise $\mathbf{Q}(\Delta t)$, prediction $\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}\mathbf{x}_{k-1|k-1}$ propagates position and grows covariance $\mathbf{P}_{k|k-1} = \mathbf{F}\mathbf{P}_{k-1|k-1}\mathbf{F}^T + \mathbf{Q}$ across missed detections. Updates use the Joseph-form covariance update for numerical stability.

### 4.2 Custom Detection-to-Track Association (`trackguard/tracker/association.py`)
We compute a composite pairwise cost matrix between predicted tracks $i$ and filtered detections $j$ ($c \ge 0.50$):
$$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{d_{\text{gate}}}, 1\right) + 0.10\,s_{ij}$$
where $d_{ij} = \|\mathbf{c}_i - \mathbf{c}_j\|_2 / \sqrt{w_i^2 + h_i^2}$ is diagonal-normalized center distance ($d_{\text{gate}} = 1.25$), and $s_{ij}$ measures symmetric width/height mismatch. Hard geometric gates reject pairs failing scale ratio ($\le 2.5$), IoU ($\ge 0.15$) / half-diagonal near-center recovery ($d_{ij} \le 0.625$), or max cost ($\le 0.85$) before solving optimal 1-to-1 matching via `scipy.optimize.linear_sum_assignment`.

### 4.3 Track Lifecycle (`trackguard/tracker/track.py`, `trackguard/tracker/tracker.py`)
- **Two-Stage Matching:** Confirmed tracks match first; remaining detections match tentative tracks so transient false positives cannot steal established occluded IDs.
- **Confirmation & Retention:** New detections start as `TENTATIVE` and promote to `CONFIRMED` after `min_hits_to_confirm = 2`. Unmatched tentative tracks expire after `tentative_max_age = 3` frames; confirmed tracks persist through occlusions up to `max_age = 30` frames (`1.0 s` at 30 FPS) before deletion.

### 4.4 Camera Motion Compensation (`trackguard/tracker/cmc.py`)
- **Version A (Baseline):** `cmc.enabled = False` — pure Kalman + custom association.
- **Version B (Improved):** Downscales grayscale frames to `640 px` width, masks out current foreground detection boxes (`fg_mask_margin = 6`), detects up to 300 Shi-Tomasi corners, tracks them with forward-backward pyramidal Lucas-Kanade optical flow (`fb_error_threshold = 2.5 px`), and fits a 4-DOF partial 2D affine matrix $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}]$ via RANSAC.
- **Safety Fallbacks:** Automatically reverts to identity motion ($\mathbf{A}=\mathbf{I}, \mathbf{t}=\mathbf{0}$) if features `< 12`, RANSAC inliers `< 8` or `< 45%`, median residual `> 4.0 px`, scale outside `[0.85, 1.15]`, rotation `> 8 deg`, translation `> 20%` diagonal, or sub-pixel stationary deadband (`< 0.4 px`, `< 0.05 deg`).
- **Coordinate Warping:** Scales $\mathbf{M}$ cleanly between preview-video resolution and `seqinfo.ini` detection space (`2.0x` on `MOT17-02/04/11`), then transforms predicted centers, box scale ($\sqrt{|\det \mathbf{A}|}$), velocities, and covariance before association.

---

## 5. Dataset & Experimental Split (`experiments/sequence_split.md`)

Evaluated using official MOT17 ground truth and `-FRCNN` detections (`MOT17Labels.zip`, 10 MB), preview `.webm` videos, and official `TrackEval`. The sequence split was **frozen and committed to Git (`dc9bdb3`) before any parameter tuning**:

| Split | Sequence | Camera | `seqinfo.ini` | Preview Video | Frames | FPS | Purpose |
|---|---|---|---|---|---|---|---|
| **Tuning** | `MOT17-02-FRCNN` | Still | `1920x1080` | `960x540` (`2.0x`) | 600 | 30 | Baseline & deadband tuning |
| **Tuning** | `MOT17-05-FRCNN` | Moving | `640x480` | `640x480` (`1.0x`) | 837 | 14 | CMC optical-flow & fallback tuning |
| **Testing** | `MOT17-04-FRCNN` | Still | `1920x1080` | `960x540` (`2.0x`) | 1,050 | 30 | Held-out still evaluation |
| **Testing** | `MOT17-11-FRCNN` | Moving | `1920x1080` | `960x540` (`2.0x`) | 900 | 30 | Held-out moving evaluation |

---

## 6. Official Held-Out Test Results

**Measured on:** `12th Gen Intel Core i7-12650H (10 cores / 16 threads), 16 GB RAM, Windows 11, Python 3.12.5 (CPU-only)`

| VERSION | SEQUENCE | HOTA | IDF1 | MOTA | ID SWITCHES |
|---|---|---:|---:|---:|---:|
| Baseline | still camera (`MOT17-04-FRCNN`) | 47.63 | 53.66 | 53.71 | 68 |
| Baseline | moving camera (`MOT17-11-FRCNN`) | 39.38 | 41.91 | 56.02 | 74 |
| With your improvement | still camera (`MOT17-04-FRCNN`) | 47.63 | 53.66 | 53.71 | 68 |
| With your improvement | moving camera (`MOT17-11-FRCNN`) | 40.60 | 41.36 | 55.98 | 74 |

### Tuning Split Reference & Runtime Cost
- **Tuning moving (`MOT17-05-FRCNN`, lateral camera pan at 14 FPS):** CMC improved `HOTA` (`33.03 -> 35.44`), `IDF1` (`37.34 -> 41.18`), `MOTA` (`46.60 -> 46.96`), and cut `IDSW` (`68 -> 63`).
- **One Decision & What It Cost:** Adding optical-flow RANSAC CMC improved `HOTA` on held-out `MOT17-11-FRCNN` (`39.38 -> 40.60`, `+1.22`) while preserving exact still-camera parity on `MOT17-04-FRCNN` (`1050/1050` frames caught by the `0.4 px` static deadband). However, on `MOT17-11-FRCNN`, tracker-only speed dropped from `332.28 FPS` (`3.0 ms/frame`) to `80.91 FPS` (`12.4 ms/frame`, `8.35 MB` peak Python memory), and `IDF1` dipped slightly (`41.91 -> 41.36`, `-0.55`) with `IDSW` unchanged at `74` because `MOT17-11` is a forward-walking corridor scene where global 2D affine compensation cannot model depth-dependent 3D radial parallax.

![MOT17 Comparison Chart](results/mot17_comparison_chart.png)

### Reproduction Commands
```bash
python scripts/download_mot17.py
python scripts/evaluate_mot17.py --split tuning --mode both --save-json results/tuning_comparison.json
python scripts/evaluate_mot17.py --split test --mode both --save-json results/test_comparison.json
pytest tests/ -v
```

---

## 7. Three Genuine ID-Switch Analyses

Full diagnostic traces are stored in [`results/id_switches/analysis.md`](results/id_switches/analysis.md).

1. **Case 1 — Crossing Pedestrians Without Appearance Cue (`MOT17-02-FRCNN`, Baseline, Frames `144 -> 145`, `GT 62`: `ID 15 -> ID 23`):**
   A newly created nearby track (`ID 23`) overlapped the leftward-shifted `GT 62` detection closer than `ID 15`'s predicted box (`cx=547.14`), causing geometric Hungarian assignment (`association.py`) to swap IDs in 1 frame.
   ![Case 1](results/id_switches/switch_1_mot17_02_crossing.png)

2. **Case 2 — Moving-Camera Kalman Drift Across Missed Detections (`MOT17-05-FRCNN`, Baseline, Frames `13 -> 31`, `GT 117`: `ID 3 -> ID 5`, gap=18):**
   During a 17-frame detection gap while the camera panned left, uncompensated `ID 3` drifted to `cx=535.0` vs. the true detection at `cx=470.5` (`norm_center_dist = 1.73 > max_center_dist_gate=1.25`, `IoU=0`), failing hard gating so `ID 5` claimed the target.
   ![Case 2](results/id_switches/switch_2_mot17_05_camera_drift.png)

3. **Case 3 — Long Occlusion Exceeding `max_age` (`MOT17-11-FRCNN`, CMC, Frames `32 -> 86`, `GT 13`: `ID 9 -> ID 15`, gap=54):**
   Even with accurate CMC (`300/300` inliers, `0.307 px` residual), a 54-frame occlusion exceeded `max_age = 30` (`track.py`), permanently deleting `ID 9` so re-emergence spawned `ID 15`.
   ![Case 3](results/id_switches/switch_3_mot17_11_long_occlusion.png)

---

## 8. API Documentation & Example Usage

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Returns tracker version, detector backend, and readiness |
| `/track` | `POST` | Multipart video upload (`file`, optional `mode=cmc\|baseline`, max `20s`) -> returns `job_id` (`202`) |
| `/track/{job_id}` | `GET` | Returns progress (`0–100%`), metadata, `annotated_video_url`, and confirmed `tracks` with `first_seen`/`last_seen`/`trajectory` |
| `/track/{job_id}/video` | `GET` | Streams the annotated MP4 output |

```bash
curl http://localhost:8080/health
curl -X POST http://localhost:8080/track -F "file=@samples/mot17_05_moving_8s.mp4" -F "mode=cmc"
curl http://localhost:8080/track/<job_id>
```
On the bundled 8-second sample clip (`samples/mot17_05_moving_8s.mp4`, 112 frames), end-to-end CPU detection (`YOLOX-Nano ONNX`) + CMC + tracking + annotation ran at **39.8 FPS** (`2.81s` core processing, `3.66s` total wall time, `6.76 MB` peak Python memory, `15` tracks).

---

## 9. Additional Deliverables, Limitations & AI Disclosure

- **Five Scaling Answers (<=200 words each):** [`docs/scaling_answers.md`](docs/scaling_answers.md)
- **Walkthrough Video Plan & Script (5–8 min):** [`docs/walkthrough_script.md`](docs/walkthrough_script.md)
- **Compliance & Architecture Plan:** [`docs/architecture_and_compliance.md`](docs/architecture_and_compliance.md)
- **Limitations & Future Work:** (1) Purely geometric matching swaps crossing targets with similar motion—adding a lightweight ReID embedding (`OSNet-x0.25`) + lost-track gallery solves Case 1 and Case 3. (2) Global 2D affine CMC underperforms under strong 3D forward parallax (`MOT17-11`)—grid/depth-aware motion fields or homography priors would help. (3) Local Windows host lacked Docker CLI (`0.66 GB` free on `C:`), so container builds (`docker compose up --build`) are structured for standard Docker/Linux hosts or GitHub Codespaces while all Python/React components and tests (`13/13` passing) were verified locally.
- **AI Tool & External Library Disclosure:** Built with AI coding assistance; all tracking, association, CMC, API, and UI code was reviewed, modularized, and verified via unit/integration tests and `TrackEval`. External libraries: `NumPy`, `SciPy` (`linear_sum_assignment`), `OpenCV`, `ONNX Runtime`, `FastAPI`, `Uvicorn`, `React`, `Vite`, `Nginx`, `YOLOX-Nano` ONNX weights, `TrackEval`, and `MOT17` public resources.
