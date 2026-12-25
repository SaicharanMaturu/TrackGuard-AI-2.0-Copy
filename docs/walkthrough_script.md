# TrackGuard AI 2.0 — Walkthrough Video Plan & Speaking Script (5–8 Minutes)

**Format:** Screen recording with voiceover (no webcam required), shared as an unlisted link accessible without login.  
**Target Duration:** ~6 minutes 30 seconds.  
**Recording Status:** Script prepared and verified against current application; video capture is a manual user recording step before final submission.

---

## Pre-Recording Checklist
- Terminal open in a clean temporary folder to demonstrate `git clone` -> `docker compose up --build -d` (or start `uvicorn` + `vite` if demonstrating locally).
- Browser open at `http://localhost:8081` (Docker gateway) once containers report ready.
- Test files ready: `samples/mot17_05_moving_8s.mp4` (normal clip) and `samples/invalid_not_a_video.txt` (invalid format check).
- Editor tabs open to `trackguard/config.py`, `trackguard/tracker/tracker.py`, `trackguard/tracker/cmc.py`, `experiments/sequence_split.md`, and `evidence/id_switch_summary.md`.

---

## Segment-by-Segment Script

### 1. Problem & Startup (`0:00 – 1:15`)
- **Screen:** Show `docker-compose.yml` (`gateway`, `tracker`, `frontend`), run `docker compose up --build -d` (or show running stack health), open `http://localhost:8081`, and point out the live `Connected` `/health` badge and `Candidate E · A6+NSA | YOLOX-Nano · onnxruntime` indicator in `TopNav`.
- **Script:**
  > "Hi, I'm Saicharan, and this is TrackGuard AI 2.0, my submission for RSKD Labs CV-2: 'Keep the ID: tracking from a moving camera.' When a handheld or vessel-mounted camera pans, stationary objects drift in pixel coordinates and detections flicker during occlusion, causing trackers to swap or drop IDs. TrackGuard AI 2.0 solves this with a custom CPU-only multi-object tracker packaged behind an Nginx gateway, FastAPI service, and a React TypeScript dashboard running on port 8081."

### 2. Upload Validation, Modes & Live Run (`1:15 – 2:45`)
- **Screen:**
  1. Drag/select `samples/invalid_not_a_video.txt` -> show `Unsupported file type (.txt)` feedback and disabled **Start Tracking** button.
  2. Click **Remove**, then in **Sample Video Library** select `mot17_05_moving_8s.mp4`, inspect **TRACKGUARD AI 2.0 — CMC ENABLED** (`mode="cmc"`) vs **NO CMC** (`mode="baseline"`) and the Read-Only Candidate E panel (`0.65` A6, `0.50` NSA `<`, `0.20` YOLOX conf), and click **Run Sample**.
  3. Watch `ProcessingTracker` step through `Queued -> Detection & Tracking -> Encoding -> Completed`.
- **Script:**
  > "First let's drop a text file into the Upload Studio. Client validation immediately flags unsupported extensions, empty files, files over 100 MB, or clips above 20 seconds while keeping server-side OpenCV validation authoritative for non-web codecs. Next, let's launch the included 8-second moving-camera sample from MOT17-05 using Candidate E with Camera Motion Compensation enabled. As frames process on CPU in the background thread pool, the pipeline stepper updates live until our H.264 annotated MP4 is ready."

### 3. Video Showcase, Comparison & Analytics (`2:45 – 4:15`)
- **Screen:** Show **Annotated Hero** playback (`Play`, speed `1.5x`), toggle **Side-by-Side Sync** to play Original vs Annotated synchronously, scroll to **Analytics Workbench** (KPI cards, clickable `Object Category Breakdown`, `Multi-Track Presence Timeline` showing observed segments vs gaps), filter/search in **Identity Registry**, click Track `#2` to highlight its X/Y trajectory & **Selected Track Panel**, and mention CSV/JSON + MP4 downloads.
- **Script:**
  > "Here is the annotated output showcasing persistent IDs and trails on pedestrians, cars, and a bicycle. We can toggle Side-by-Side Sync to inspect motion stabilization directly against the original input. Below, the Analytics Workbench summarizes CPU FPS, CMC fallbacks, and P1 low-confidence recoveries, while the Presence Timeline separates genuinely observed detections from occluded gaps. Clicking any row synchronizes the Identity Registry, Zoomable Trajectory Viewer, and per-track coordinate details, and everything exports cleanly to MP4, JSON, or CSV."

### 4. Architecture & Tracking Math (`4:15 – 5:20`)
- **Screen:** Switch TopNav tab to **Pipeline & Engine Architecture**, then quickly walk through `trackguard/config.py`, `kalman.py`, `cmc.py`, `association.py`, and `tracker.py`.
- **Script:**
  > "Switching to Pipeline & Engine Architecture shows live telemetry from `/health` alongside all seven stages of Candidate E. On each frame, YOLOX-Nano detects targets with per-class NMS down to confidence 0.20. Background Shi-Tomasi corners feed fast optical-flow RANSAC CMC with a stationary deadband and seven safety fallbacks before warping our 8-state Joseph Kalman filter. Below confidence 0.50, NSA scaling softens noisy updates. Association combines IoU, normalized center distance, and scale consistency under Hungarian matching with same-class gating, an A6 Stage-1a appearance hijack veto at 0.65 using 72-D HSV torso-legs histograms, 4.0-second occlusion retention, guarded P1 recovery, and P4 duplicate suppression."

### 5. Experiments, Results, ID Switches, AI & Limitations (`5:20 – 6:45`)
- **Screen:** Show `experiments/sequence_split.md`, the separate FRCNN and YOLOX tables in `README.md`, `evidence/id_switch_examples/` (Cases 1–3), and run `pytest -v` (`49 passed`).
- **Script:**
  > "Before any tuning, we locked `experiments/sequence_split.md` holding out `MOT17-04` and `MOT17-11`. Keeping FRCNN benchmarks separate from app-detector YOLOX runs: on frozen MOT17 FRCNN held-out clips, TrackGuard 2.0 raised HOTA from 46.54 to 50.92 and cut ID switches by 43.7% from 142 to 80—and adding the Stage-1a A6 veto further reaches 53.02 HOTA and 60 ID switches. Separately, on MOT17 dev clips under YOLOX-Nano `0.20`, promoting Candidate E lifted HOTA from 30.34 to 32.99 and IDF1 from 38.20 to 42.65. Three remaining ground-truth ID switches documented in `evidence/` highlight crossing steals before A6 and 3D depth parallax on forward camera travel. Development used AI-assisted coding independently verified via 49 passing pytest tests, TrackEval runs, TypeScript/Vite builds, and Playwright E2E checks. Future work includes ONNX ReID embeddings and timestamp-driven dynamic delta-t. Thank you."
