# TrackGuard AI 2.0 — Click-by-Click Live Demo & Visual Guide

---

## Part 1 — Visual Presentation Setup (Prepare Before Recording)
- **Display Resolution:** **`1920 x 1080`** (`100%` or `125%` Windows scale).
- **Browser (Chrome / Edge):** Zoom **`110%`**, bookmarks bar hidden (`Ctrl + Shift + B`), single tab at `http://localhost:8081`.
- **PowerShell Terminal:** Font **`15–16 pt`** (`Cascadia Mono` / `Consolas`), dark theme, `cls` clear before starting.
- **VS Code:** Editor font **`15 pt`**, collapse left sidebar (`Ctrl + B`) once tabs are open, turn on Windows **Do Not Disturb**.
- **Audio & Wait Avoidance:** Mute `Desktop Audio`, omit background music, and **pre-start Docker** (`docker compose up --build -d`) before recording so `docker compose up -d` & `ps` run in ~2 seconds live.

### Pre-Opened VS Code Tabs (Left -> Right)
1. `backend/app/main.py` (line 91 `/health`, line 109 `/track`)
2. `backend/app/job_manager.py` (line 137 `_recover_and_cleanup_storage`, line 164 `create_job`)
3. `trackguard/video/processor.py` (~line 194 `process_video`)
4. `trackguard/tracker/kalman.py` (line 50 `predict`, line 88 `_measurement_cov`, line 128 `update`)
5. `trackguard/tracker/cmc.py` (line 78 `estimate`)
6. `trackguard/tracker/association.py` (line 58 `build_cost_matrix`, line 118 `associate_tracks_to_detections`)
7. `trackguard/tracker/tracker.py` (line 119 `step`)
8. `experiments/sequence_split.md`
9. `README.md` (open Markdown Preview `Ctrl + Shift + V`)
10. `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md` (section 2–3)
11. `evidence/id_switch_summary.md` + the 3 PNGs in `evidence/id_switch_examples/`

---

## Part 2 — Exact Click-by-Click Procedure

### `0:00 – 0:35` | Intro & Objective
1. Keep focus cleanly on PowerShell (`cd "D:\Documents\TrackGuard AI 2.0"`) or browser header. Deliver Segment 1 spoken intro cleanly.

### `0:35 – 1:20` | Fresh Clone Reference, Docker Startup & `/health`
1. In **PowerShell**, highlight the repository & run:
   ```powershell
   # Public repo: https://github.com/SaicharanMaturu/TrackGuard-AI-2.0 (branch: trackguard-2.0)
   docker compose up -d
   docker compose ps
   curl.exe http://localhost:8081/health
   ```
2. `Alt + Tab` to **Chrome** (`http://localhost:8081`). Point cursor briefly to `v2.0.0`, `Candidate E · A6+NSA`, `YOLOX-Nano · onnxruntime`, and `Connected`.

### `1:20 – 2:40` | Upload & Run Valid 8s Sample (`mot17_05_moving_8s.mp4`)
1. Scroll slightly to **`2. Sample Video Library`** in `Tracking Workspace` (or click `Upload Video` box and pick `D:\Documents\TrackGuard AI 2.0\samples\mot17_05_moving_8s.mp4`).
2. Confirm **`TRACKGUARD AI 2.0 — CMC ENABLED`** (`mode="cmc"`) is selected on the right.
3. Click **`Start Tracking`** (or **`Run Sample`**).
4. Let the live progress card step through `Queued -> Detection & Tracking -> Encoding -> Completed` (~3–4s on Docker CPU).

### `2:40 – 3:35` | Playback, Track IDs & Identity Registry
1. On `VideoResultsStage`, click **`Play`** inside **`Annotated Hero`** for ~2–3s.
2. Click **`Side-by-Side Sync`** and press **`Play`** briefly (~2–3s) showing original vs annotated frames aligned.
3. Scroll down over KPI cards (`Confirmed Identities: 13`, CPU Throughput, CMC Stabilization, Low-Conf Recovery `P1`) and the Track Presence Timeline.
4. In **`Identity Registry`**, point to **`#1`** (`person`, `F1 -> F112`, `112` hits) and **`#3`** (`person`, `F1 -> F112`), noting `first_seen` and `last_seen`.
5. Click row **`#1`** (or `#15`) -> watch **`Trajectory Viewer`** highlight that track cleanly and show zoom/JSON/CSV controls.

### `3:35 – 4:50` | Architecture & Tracker Source Walkthrough
1. Click **`Pipeline & Engine Architecture`** in `TopNav` (~6s visual overview).
2. `Alt + Tab` to **VS Code**:
   - `main.py` (`@app.post("/track")`) -> `job_manager.py` (JSON persistence + `50`-job FIFO pruning) -> `processor.py` (`YOLOXOnnxDetector` `0.20`, `TrackerConfig.v2_video()`).
   - `kalman.py` (`predict` -> `_measurement_cov` NSA `< 0.50` -> Joseph `update`).
   - `cmc.py` (`estimate`: `goodFeaturesToTrack`, LK optical flow, `estimateAffinePartial2D`, 7 fallbacks, `0.4px` deadband).
   - `association.py` (`build_cost_matrix` `0.65 / 0.25 / 0.10`, `_class_compatibility_mask`, `linear_sum_assignment`).
   - `tracker.py` (`step`: Stage 1a `A6 0.65` -> Stage 1b `4.0s` & `freeze_size` -> Stage 2 -> Stage 3b `P1` -> Step 4 `P4`).

### `4:50 – 5:50` | Benchmarks, Workflow Comparison & 3 ID Switches
1. Click VS Code tab **`experiments/sequence_split.md`** (commit `dc9bdb3`).
2. Click **`README.md` Preview** -> point cleanly at:
   - Official 4-Row FRCNN `1.0` table (`MOT17-04` `47.63 -> 47.63`, `MOT17-11` `39.38 -> 40.60`, IDF1 `41.91 -> 41.36`).
   - Click **`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`** tab (~8s showing **`Claude + Keep the ID`** vs **`Antigravity + TrackGuard AI`** table).
   - Back to **`README.md` Preview** -> **Subsequent Engineering Experiments**: FRCNN `v2()` (`50.92`) & `v2_candidate()` (`53.02`) vs `YOLOX-Nano` dev `Candidate E` (`30.34 -> 32.99`, `175 -> 144` IDSW; not tested on FRCNN `04/11`).
3. Click **`evidence/id_switch_summary.md`** & preview PNGs `case1_mot17_04_gt85_id19_to_31.png`, `case2_mot17_11_gt14_id10_to_24.png`, and `case3_mot17_05_gt36_id22_to_24.png`.

### `5:50 – 6:35` | Invalid Input Handling & Tests
1. `Alt + Tab` to **Chrome** (`Tracking Workspace` — click `Back to Upload` if results are open):
   - Drag/select `D:\Documents\TrackGuard AI 2.0\samples\invalid_not_a_video.txt` -> pause `1.5s` on **`Unsupported file type (.txt)`** -> click **`Remove`**.
2. `Alt + Tab` to **PowerShell** -> run:
   ```powershell
   pytest -q
   ```
   Wait ~6s for **`51 passed, 1 warning`** cleanly on screen.

### `6:35 – 7:10` | AI Workflow Narrative, Limitations & Closing
1. `Alt + Tab` to **VS Code (`README.md` Preview, bottom lines 89–103)**.
2. Summarize **`Claude + Keep the ID`** + **`Antigravity + TrackGuard AI`**, key limitations, and next steps (lightweight ONNX ReID + timestamp `dt`). Stop OBS recording.
