# TrackGuard AI — Requirements Compliance & Architecture Plan

## 1. Requirement-to-Deliverable Matrix (RSKD Labs CV-2)

| Category (Max Points) | Requirement | Planned Deliverable / Location |
|---|---|---|
| **Finished Product (25)** | Single command starts everything (`docker compose up --build`): local API gateway, tracking service, web page | `docker-compose.yml`, `gateway/nginx.conf`, `backend/Dockerfile`, `frontend/Dockerfile` |
| **Finished Product (25)** | Exact required API endpoints: `POST /track`, `GET /track/{job_id}`, `GET /health` | `backend/app/api/routes.py` proxied through `gateway/nginx.conf` |
| **Finished Product (25)** | Works from fresh clone with no manual fixes, includes shareable sample inputs, handles bad input clearly (<= 20s clip limit, corrupt/empty/non-video rejection) | `samples/`, model auto-fetch in `backend/app/detector/`, strict input validation in `backend/app/video/` |
| **Finished Product (25)** | Async non-blocking processing with progress reporting, annotated video playback, track list with first/last seen & history | Background worker pool in `backend/app/services/job_manager.py`, React UI in `frontend/src/` |
| **Tracker (25)** | Custom detection-to-track association logic (no external full tracker like SORT/ByteTrack/BoT-SORT/DeepSORT) | `trackguard/tracker/association.py`, `trackguard/tracker/tracker.py` |
| **Tracker (25)** | Motion prediction (Kalman Filter, `[cx, cy, w, h, vx, vy, vw, vh]` state, uncertainty, time-aware `dt`, missed detections) | `trackguard/tracker/kalman.py` |
| **Tracker (25)** | Track lifecycle (creation, tentative->confirmed, update, occlusion handling, ageing, deletion, persistent IDs) | `trackguard/tracker/track.py`, `trackguard/tracker/tracker.py`, `trackguard/config.py` |
| **Tracker (25)** | Camera Motion Compensation (Version B) using CPU-friendly sparse optical flow / ORB + RANSAC affine/homography + safe fallback | `trackguard/tracker/cmc.py` |
| **Measurement (20)** | Official MOT17 labels (`MOT17Labels.zip`), `-FRCNN` detections, preview `.webm` videos, `TrackEval` | `scripts/download_mot17.py`, `scripts/evaluate_mot17.py` |
| **Measurement (20)** | Sequence split (2 tuning, 2 testing, moving camera in each) documented & committed BEFORE tuning | `experiments/sequence_split.md` |
| **Measurement (20)** | 4-row results table (Baseline still/moving, Improved still/moving) with HOTA, IDF1, MOTA, ID switches + hardware specs & reproduction commands | `README.md`, `results/mot17_benchmark.json` |
| **Measurement (20)** | Three genuine ID-switch investigations with before/after frames, boxes, IDs, root cause, fix ideas | `results/id_switches/` and `README.md` |
| **Walkthrough Video (10)** | 5–8 min screen recording plan & speaking script covering all 5 required points | `docs/walkthrough_script.md` |
| **Scaling Questions (10)** | 5 official scaling answers (<= 200 words each) backed by measured project timings & arithmetic | `docs/scaling_answers.md` |
| **Code & README (10)** | Clean modular architecture, automated unit + integration tests, real Git history, concise ~1-page README + detailed docs | `trackguard/`, `backend/`, `frontend/`, `tests/`, `README.md` |

## 2. System Architecture

```text
+-----------------------------------------------------------------------+
|                         Docker Compose Network                        |
|                                                                       |
|  Browser / Client                                                     |
|         |  http://localhost:8080                                      |
|         v                                                             |
|  +--------------------+                                               |
|  |  gateway (Nginx)   |  Port 8080 -> 80                              |
|  |  /          -----> |  frontend:80 (React + Vite static bundle)     |
|  |  /track*    -----> |  tracker:8000 (FastAPI tracking service)      |
|  |  /health    -----> |  tracker:8000                                 |
|  +--------------------+                                               |
|         |                                                             |
|         v                                                             |
|  +-----------------------------------------------------------------+  |
|  | tracker (FastAPI + Uvicorn + ThreadPoolExecutor)                |  |
|  |  - POST /track -> validate video (<=20s, decodable) -> job_id   |  |
|  |  - GET /track/{job_id} -> status, progress, video URL, tracks   |  |
|  |  - GET /track/{job_id}/video -> annotated H.264/VP8 video       |  |
|  |  - GET /health -> version, ready, detector, tracker_mode        |  |
|  |                                                                 |  |
|  |  Pipeline per frame:                                            |  |
|  |   OpenCV VideoCapture -> ONNX Runtime CPU Detector (YOLOv8n)    |  |
|  |   -> CMC (LK Optical Flow / GFTT + RANSAC Affine)               |  |
|  |   -> Custom TrackGuard Tracker (Kalman + Cost + Hungarian)      |  |
|  |   -> Annotated Video Writer + Track History Store               |  |
|  +-----------------------------------------------------------------+  |
+-----------------------------------------------------------------------+
```

## 3. Core Algorithmic Design

### 3.1 State Representation & Motion Model
Each target state is an 8-dimensional vector in image coordinates:
$$\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$$
where $(c_x, c_y)$ is the bounding-box center, $(w, h)$ are width and height, and $(v_x, v_y, v_w, v_h)$ are their rates of change (pixels/frame, or normalized by `dt` when variable frame intervals are provided).
A constant-velocity linear Kalman filter predicts $\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}\mathbf{x}_{k-1|k-1}$ and covariance $\mathbf{P}_{k|k-1} = \mathbf{F}\mathbf{P}_{k-1|k-1}\mathbf{F}^T + \mathbf{Q}$.

### 3.2 Custom Detection-to-Track Association
We compute a composite pairwise cost matrix $C_{ij}$ between active tracks $i$ and detections $j$:
1. **IoU Cost**: $1 - \text{IoU}(B_i^{\text{pred}}, B_j^{\text{det}})$
2. **Normalized Center Distance**: $d_{ij} = \frac{\|(c_{x,i}, c_{y,i}) - (c_{x,j}, c_{y,j})\|_2}{\sqrt{w_i^2 + h_i^2 + \epsilon}}$
3. **Aspect / Scale Consistency**: $s_{ij} = \left|\log\frac{w_j}{w_i}\right| + \left|\log\frac{h_j}{h_i}\right|$
4. **Hard Gating**: Reject pairs where $\text{IoU} < \tau_{\text{iou}}$ AND normalized center distance $d_{ij} > \tau_{\text{dist}}$, or Mahalanobis/scale ratio exceeds bounds, by assigning an invalid-gate sentinel cost before Hungarian assignment (`scipy.optimize.linear_sum_assignment`), and filtering matched pairs whose cost exceeds the gate threshold.

### 3.3 Camera Motion Compensation (Version B)
Between consecutive frames $I_{t-1}, I_t$:
1. Detect Shi-Tomasi corners (`cv2.goodFeaturesToTrack`) masked *outside* current detection/track bounding boxes so foreground pedestrian motion does not corrupt background motion estimation.
2. Track corners via pyramidal Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) with forward-backward consistency check (or descriptor matching fallback).
3. Estimate a 2D affine transformation $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}] \in \mathbb{R}^{2\times 3}$ using `cv2.estimateAffinePartial2D` with RANSAC.
4. **Reliability & Fallback Gates**: Fall back to identity transform (Version A baseline motion) if:
   - fewer than $N_{\min}$ tracked background keypoints survive,
   - RANSAC inlier ratio is below threshold,
   - estimated translation/scale/rotation exceeds physically plausible inter-frame bounds (e.g., sudden corrupted jump or blur), or
   - median residual error is too high.
5. Transform each track's predicted center $(c_x, c_y)$, box dimensions $(w, h)$ (scaled by $\sqrt{\det(\mathbf{A})}$), and velocity vector $(v_x, v_y)$ into frame $t$'s coordinate system prior to computing the association cost matrix.
