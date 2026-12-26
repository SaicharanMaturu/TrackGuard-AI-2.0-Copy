# TrackGuard AI 2.0 — Final Walkthrough Video Recording Checklist & Script (5–8 Min)

**Target Duration:** ~6 min 30 sec (strictly within the RSKD 5–8 minute requirement)  
**Format:** Screen capture + candidate's own voice (no facecam required), uploaded unlisted (no login required).  
**Status Key:** `[VERIFIED]` checked in Workspace / Docker `:8081`; `[MANUAL]` user action to record & upload.

---

## Pre-Recording Verification Checklist
- `[VERIFIED]` Stack running cleanly at `http://localhost:8081` (`trackguard2-gateway`, `trackguard2-tracker`, `trackguard2-frontend`).
- `[VERIFIED]` Sample inputs ready: `samples/mot17_05_moving_8s.mp4` (`4.20 MB`, 112 frames, 14 FPS) and `samples/invalid_not_a_video.txt`.
- `[VERIFIED]` Automated checks green (`pytest -v` -> 51 passed; `npx tsc --noEmit` -> 0 errors; `npm run build` & fresh clone verified in Phase 13).
- `[ ]` `[MANUAL]` Microphone tested and screen resolution readable (`1920x1080` or `125%` zoom in browser & editor).

---

## Exact Terminal Commands (Have Ready in PowerShell)
```powershell
# 1. Clean fresh clone + one-command startup (demo segment)
mkdir D:\temp\demo_tg -Force | Out-Null
cd D:\temp\demo_tg
git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git trackguard-demo
cd trackguard-demo
docker compose up --build -d
docker compose ps
curl.exe http://localhost:8081/health

# 2. Fast API check & unit tests (if showing CLI)
cd "D:\Documents\TrackGuard AI 2.0"
pytest -q
```
*(Or keep the running `:8081` containers warm if time is tight, showing `git clone` + `docker compose ps` + `docker compose up -d`!)

---

## Shot List & Speaking Script (Covering All 10 Required Items)

| Time | Screen Action | Required Point & Spoken Script Cue |
|---|---|---|
| **0:00 – 1:15** | Terminal showing `git clone -b trackguard-2.0 ...` and `docker compose up --build -d`, `docker compose ps`, `curl http://localhost:8081/health`, then open `http://localhost:8081` (`Connected`, `v2.0.0`) | **1. Fresh Clone & Startup:** Explain the CV-2 moving-camera problem, show single-command Docker Compose orchestration (`gateway`, `tracker`, `frontend`) starting at `http://localhost:8081`. |
| **1:15 – 2:30** | Drop `samples/invalid_not_a_video.txt` -> show validation error; click **Remove**; pick `samples/mot17_05_moving_8s.mp4` -> **Start Tracking** (`mode="cmc"`); watch progress bar `Queued -> Detection & Tracking -> Encoding -> Completed` | **2 & 3. Normal & Invalid Input:** Show clear rejection on `.txt` (`<= 20s`, `<= 100 MB` rules), then run the 8s moving-camera sample live (~3–4s CPU), toggle **Side-by-Side Sync**, point out `first_seen` / `last_seen` in `Identity Registry` and `Trajectory Viewer`. |
| **2:30 – 3:45** | Open `ArchitectureView` tab briefly, then switch to editor: `frontend/src/components/UploadStudio.tsx` -> `gateway/nginx.conf` -> `backend/app/main.py` -> `job_manager.py` -> `processor.py` | **4. Full Request Flow:** Trace browser upload -> Nginx proxy -> FastAPI `POST /track` (`202`) -> `ThreadPoolExecutor` + `job.json` persistence -> `YOLOXOnnxDetector` (`conf >= 0.20`, per-class NMS) -> `TrackGuardTracker.step()` -> `ffmpeg` H.264 output. |
| **3:45 – 4:45** | Open `trackguard/tracker/kalman.py`, `cmc.py`, `association.py`, `appearance.py`, `tracker.py` | **5. Main Tracker Design:** Explain 8-D Joseph Kalman + low-conf `NSA (< 0.50)`, fast LK + 4-DOF RANSAC CMC + 7 fallbacks + static deadband, composite Hungarian matching, `A6` (`0.65`) hijack veto, `4.0s` retention, guarded `P1`, and `P4`. |
| **4:45 – 5:45** | Show `experiments/sequence_split.md` (`dc9bdb3`) and `README.md` Results tables | **6 & 7. Split & Results Table:** Show `dc9bdb3` committed before tuning (`Tuning: 02, 05`; `Held-out: 04, 11`). Read the **4-row CMC ablation (`1.0`: `47.63->47.63` still, `39.38->40.60 HOTA / 41.91->41.36 IDF1` moving)**, then clearly separate **subsequent FRCNN (`v2()` 50.92, `v2_candidate()` 53.02)** vs **`YOLOX-Nano` dev (`Candidate E` `30.34 -> 32.99 HOTA`)** and disclose multi-round `04/11` reuse. |
| **5:45 – 6:30** | Open `evidence/id_switch_summary.md` & the 3 PNGs in `evidence/id_switch_examples/` | **8. Three ID-Switch Cases:** Walk through `MOT17-04 GT 85`, `MOT17-11 GT 14`, and `MOT17-05 GT 36` (before/after boxes, Stage-1a geometry hijack vs crossing, and honest note that aggregate IDSW fell while these 3 targets still switch under `v2_video()`). |
| **6:30 – 7:05** | Show `pytest -q` (`51 passed`) and scroll to bottom of `README.md` | **9 & 10. AI Workflow & Next Steps:** Explain the two development workflows (`Claude + Keep the ID` & `Antigravity + TrackGuard AI`) -> `TrackGuard AI 2.0`, verification (`51` pytest + TrackEval + browser E2E), and what still fails (dark coats, 3D parallax, `416x416` small targets, fixed `dt=1.0` -> future lightweight ONNX ReID + PTS-driven `dt`). |
