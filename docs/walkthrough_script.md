# TrackGuard AI — Walkthrough Video Plan & Speaking Script (5–8 Minutes)

**Format:** Screen recording with voiceover (no webcam required), uploaded unlisted/accessible without login.
**Target Duration:** ~6 minutes 30 seconds.

---

## Pre-Recording Checklist
- Terminal open in an empty temporary folder (to demonstrate a fresh clone + `docker compose up --build`).
- Browser open at `http://localhost:8080` once Docker Compose starts.
- Sample files ready: `samples/mot17_05_moving_8s.mp4` (normal input) and `samples/invalid_not_a_video.txt` (bad input).
- IDE/editor open to `trackguard/tracker/association.py`, `trackguard/tracker/cmc.py`, `trackguard/tracker/tracker.py`, and `results/id_switches/`.

---

## Segment-by-Segment Script

### 1. Start It (0:00 – 1:15)
- **Screen:** Terminal running `git clone <repo-url> trackguard-demo && cd trackguard-demo && docker compose up --build`. Show `docker-compose.yml` briefly (3 services: `gateway`, `tracker`, `frontend`), wait for healthcheck, then open `http://localhost:8080` and verify `GET /health` pill is green.
- **Script:**
  > "Hi, I'm Saicharan, and this is TrackGuard AI—my submission for RSKD Labs CV-2: a motion-aware multi-object tracking system built from scratch with Camera Motion Compensation. Starting from a fresh clone, one command—`docker compose up --build`—launches three containers: an Nginx API gateway on port 8080, a CPU-only FastAPI tracking service running YOLOX-Nano ONNX, and a React dashboard. Everything runs locally on CPU with zero paid cloud dependencies."

### 2. Use It — Normal & Failing Inputs (1:15 – 2:45)
- **Screen:**
  1. Upload `samples/invalid_not_a_video.txt` (or a >20s video) and click **Run TrackGuard** -> show clear red validation error banner.
  2. Click **Run Sample: mot17_05_moving_8s.mp4** (or upload it) with `Version B: Improved (CMC)` selected -> show non-blocking progress bar (`0% -> 100%`), original vs. annotated video playback, identity registry table (first-seen / last-seen frame & seconds), and click a track row to highlight its trajectory in the 2D SVG viewer.
- **Script:**
  > "First, let's test bad input handling by submitting a non-video text file. The `/track` endpoint validates format, decodability, and the 20-second cap before queuing, immediately returning a clear error message in the UI. Next, let's run the included 8-second moving-camera sample from MOT17-05. While YOLOX-Nano and the tracker run in a background thread pool, `GET /track/{job_id}` reports live progress without blocking the interface. Once complete, we see side-by-side original and annotated playback, runtime throughput, and each confirmed Track ID's first-seen, last-seen, and 2D trajectory history."

### 3. How It Works — Request to Result (2:45 – 4:15)
- **Screen:** Walk through `gateway/nginx.conf` -> `backend/app/main.py` (`POST /track`, `GET /track/{job_id}`, `GET /health`) -> `backend/app/job_manager.py` -> `trackguard/tracker/tracker.py` -> `trackguard/tracker/association.py` -> `trackguard/tracker/cmc.py`.
- **Script:**
  > "Tracing a request end-to-end: the Nginx gateway proxies `/track` and `/health` to FastAPI. `POST /track` validates the clip and enqueues a job in `ThreadPoolExecutor`. Per frame, `YOLOXOnnxDetector` detects targets, then `TrackGuardTracker.step` predicts each track's 8-state Kalman box `[cx, cy, w, h, vx, vy, vw, vh]`. When CMC is enabled, `CameraMotionEstimator` masks out foreground boxes, tracks background Shi-Tomasi corners via forward-backward Lucas-Kanade optical flow, estimates a 4-DOF partial affine transform with RANSAC, and checks strict fallback gates—including a stationary-camera deadband—before warping predicted states. Finally, `build_cost_matrix` combines IoU, normalized center distance, and scale consistency with hard geometric gates before calling `linear_sum_assignment`, confirming tracks over two hits and retaining occluded tracks up to `max_age=30`."

### 4. What You Did — Experiments, Results, AI Usage & Checks (4:15 – 5:45)
- **Screen:** Show `experiments/sequence_split.md` (git commit before tuning), `results/mot17_comparison_chart.png`, the 4-row test results table in `README.md`, and run `pytest tests/ -v`.
- **Script:**
  > "Before tuning any parameter, I committed `experiments/sequence_split.md` keeping `MOT17-02` and `MOT17-05` strictly for tuning and holding out `MOT17-04` (still) and `MOT17-11` (moving) for final TrackEval measurement. On the tuning moving sequence (`MOT17-05`), CMC improved HOTA from 33.03 to 35.44 and IDF1 from 37.34 to 41.18 while cutting ID switches from 68 to 63. On the held-out test set, CMC preserved exact parity on still camera `MOT17-04` (HOTA 47.63, IDF1 53.66, 68 IDSW) thanks to the stationary deadband, and raised HOTA on moving `MOT17-11` from 39.38 to 40.60, though IDF1 dipped slightly (41.91 to 41.36) with 74 ID switches—an honest limitation of 2D global affine compensation under forward 3D corridor parallax. All components were built with AI-assisted coding and verified independently via 13 automated `pytest` unit and integration tests plus official `TrackEval` runs."

### 5. What Still Fails & Next Steps (5:45 – 6:30)
- **Screen:** Show `results/id_switches/switch_1_mot17_02_crossing.png`, `switch_2_mot17_05_camera_drift.png`, and `switch_3_mot17_11_long_occlusion.png`.
- **Script:**
  > "Looking at three genuine ID switches: first, in `MOT17-02`, two crossing pedestrians swap IDs in one frame because geometric cost alone lacks an appearance cue. Second, in `MOT17-05` baseline, an 18-frame missed-detection gap under camera pan caused Kalman prediction drift outside our center-distance gate. Third, in `MOT17-11` even with CMC, a 54-frame occlusion exceeded `max_age=30`, creating a new ID upon re-emergence. Next, I would add a lightweight OSNet ReID embedding to the association cost and lost-track gallery, plus homography/grid-aware local motion compensation for forward ego-motion parallax. Thank you."
