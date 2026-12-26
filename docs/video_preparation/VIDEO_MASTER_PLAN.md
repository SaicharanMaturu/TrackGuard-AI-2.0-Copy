# TrackGuard AI 2.0 — 7-Minute Walkthrough Video Master Plan

**Total Planned Duration:** `7:10` (within RSKD's 5–8 minute requirement)  
**Target Pace:** Simple, clear engineering English (~140–145 words/minute, ~1,000 spoken words across [`COMPLETE_SPEAKING_SCRIPT.md`](COMPLETE_SPEAKING_SCRIPT.md))  
**Repository:** `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0` (`branch: trackguard-2.0`, commit `1164a0a`)

---

## Summary Timeline

| Segment | Time Window | Duration | Focus |
|---|---|---|---|
| **1. Intro & Objective** | `0:00 – 0:35` | `35s` | Moving-camera problem, RSKD CV-2 goal, two-workflow overview |
| **2. Fresh Clone, Docker & `/health`** | `0:35 – 1:20` | `45s` | Public clone command, `docker compose up -d` (`:8081`), `ps`, `/health`, UI badge |
| **3. Upload & Run Valid Sample** | `1:20 – 2:40` | `80s` | Select `samples/mot17_05_moving_8s.mp4`, CMC mode, progress updates |
| **4. Playback, IDs & Identity Registry** | `2:40 – 3:35` | `55s` | `Annotated Hero`, `Side-by-Side Sync`, `#1`/`#3` IDs, `first_seen`/`last_seen`, Trajectory |
| **5. Architecture & Core Tracker Code** | `3:35 – 4:50` | `75s` | Architecture tab, FastAPI/JobManager, Kalman+NSA, Hungarian, CMC, Lifecycle |
| **6. Benchmarks, Workflow Comparison & IDSW** | `4:50 – 5:50` | `60s` | Frozen split, 4-row FRCNN table, `Claude + Keep the ID` vs `Antigravity + TrackGuard AI`, `Candidate E` dev, 3 ID switches |
| **7. Invalid Input & Test Verification** | `5:50 – 6:35` | `45s` | Drop `.txt` file -> clear error, `Remove`, run `pytest -q` (`51 passed`) |
| **8. AI Workflow, Limitations & Closing** | `6:35 – 7:10` | `35s` | Honest workflow attribution, current limits, next improvements, sign-off |

---

## Section-by-Section Execution Blueprint

### 1. Introduction and Project Objective (`0:00 – 0:35`, 35s)
- **Screen:** Clean terminal or browser landing view (`http://localhost:8081`).
- **URL/File:** `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0`
- **Action:** Hold steady on clean desktop title/header while speaking opening intro.
- **What Evaluator Understands:** Why moving cameras break naive IoU tracking and how `TrackGuard AI 2.0` builds custom association + CMC for RSKD CV-2.

### 2. Fresh Clone, Docker Startup & Health (`0:35 – 1:20`, 45s)
- **Screen:** PowerShell -> Chrome (`http://localhost:8081`).
- **Command/URL:** `git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git`, `docker compose up -d`, `docker compose ps`, `curl.exe http://localhost:8081/health`.
- **Action:** Run pre-cached `docker compose up -d`, `docker compose ps`, `curl /health`, then `Alt+Tab` to Chrome showing `Connected` and `v2.0.0`.
- **What Evaluator Understands:** Works reproducibly from the public repo behind Nginx on port `8081` (kept free of `1.0` on `8080`) with no GPU required.

### 3. Upload & Run Sample Video (`1:20 – 2:40`, 80s)
- **Screen:** Chrome `Tracking Workspace` (`UploadStudio` -> `ProcessingTracker`).
- **File:** `samples/mot17_05_moving_8s.mp4` (`8s`, `14 FPS`, `112` frames).
- **Action:** Select `mot17_05_moving_8s.mp4` (upload/picker), confirm `TRACKGUARD AI 2.0 — CMC ENABLED` (`mode="cmc"`), click `Start Tracking`, watch `Queued -> Detection & Tracking -> Encoding -> Completed` (~3–4s on CPU).
- **What Evaluator Understands:** Long tracking work runs asynchronously on background workers with non-blocking progress polling.

### 4. Annotated Playback, IDs & Identity Registry (`2:40 – 3:35`, 55s)
- **Screen:** Chrome `VideoResultsStage` -> `AnalyticsWorkbench` -> `IdentityRegistry` -> `TrajectoryViewer`.
- **Action:** Play `Annotated Hero`, switch to `Side-by-Side Sync` and play briefly; scroll to KPI cards & timeline; point out persistent IDs **`#1`** and **`#3`** (`person`, `F1` to `F112`), click a track row to sync `first_seen`/`last_seen` and Trajectory Viewer zoom.
- **What Evaluator Understands:** Track IDs survive camera panning cleanly, timestamps and `first_seen`/`last_seen` match the clip, and analytics/exports work.

### 5. Architecture, Kalman, Association, CMC & Lifecycle (`3:35 – 4:50`, 75s)
- **Screen:** Chrome `Pipeline & Engine Architecture` tab (briefly) -> VS Code (`main.py`, `job_manager.py`, `processor.py`, `kalman.py`, `cmc.py`, `association.py`, `tracker.py`).
- **Action:** Step smoothly through pre-opened tabs pointing to: `POST /track`, JSON persistence + 50-job pruning, `YOLOX-Nano 0.20`, 8-D Joseph KF + NSA `< 0.50`, 640px LK/RANSAC CMC + 7 fallbacks + `0.4px` deadband, `0.65 IoU + 0.25 dist + 0.10 scale` Hungarian matching, `A6 (0.65)`, `4.0s` retention + `freeze_size`, `P1`, and `P4`.
- **What Evaluator Understands:** You understand the exact math and engineering code paths end-to-end.

### 6. Benchmarks, Two-Workflow Comparison & 3 ID Switches (`4:50 – 5:50`, 60s)
- **Screen:** VS Code: `experiments/sequence_split.md`, `README.md` (Preview), `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`, `evidence/id_switch_summary.md` & PNGs (`case1..3`).
- **Action:** Show split commit `dc9bdb3`; read 4-row FRCNN `1.0` table; summarize comparing **`Claude + Keep the ID`** (`keepid` `5.0s` + `det>=0.95`, e.g. `04: 53.0 / 11: 53.8 HOTA`, vs static `02` regression) vs **`Antigravity + TrackGuard AI`** (`0` static regression, Joseph stability, integrated into `TrackGuard AI 2.0`), separate `v2()` / `v2_candidate()` FRCNN (`04/11` multi-round) from `Candidate E` `YOLOX-Nano` dev (`30.34 -> 32.99 HOTA`, `175 -> 144 IDSW`, not tested on `04/11`), and briefly explain the 3 ID-switch cases honestly.
- **What Evaluator Understands:** Rigorous experimental separation, honest multi-round disclosure, and root-cause clarity on ID switches.

### 7. Invalid Input Handling & Automated Tests (`5:50 – 6:35`, 45s)
- **Screen:** Chrome `Tracking Workspace` -> PowerShell terminal.
- **File/Cmd:** Drop `samples/invalid_not_a_video.txt` -> click `Remove`; run `pytest -q`.
- **Action:** Show instant rejection (`Unsupported file type (.txt)`), mention server `400`/`413` checks (`20s`/`100 MB`), `Alt+Tab` to PowerShell and run `pytest -q` (`51 passed, 1 warning`).
- **What Evaluator Understands:** Robust validation on frontend/backend and automated regression testing.

### 8. AI Workflows, Limitations & Conclusion (`6:35 – 7:10`, 35s)
- **Screen:** VS Code (`README.md` bottom section).
- **Action:** Highlight final section and deliver clear closing summary.
- **What Evaluator Understands:** Candid AI-workflow attribution (`Claude + Keep the ID` + `Antigravity + TrackGuard AI` verified by `pytest`, `TrackEval`, Docker/browser checks), realistic failure modes, and next R&D steps.
