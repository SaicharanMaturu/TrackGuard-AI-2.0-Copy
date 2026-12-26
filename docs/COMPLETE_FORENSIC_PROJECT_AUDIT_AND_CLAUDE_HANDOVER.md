# TrackGuard AI 2.0 — Complete Forensic Project Audit & Technical Handover Report

**Audit Target:** `D:\Documents\TrackGuard AI 2.0` (`branch: trackguard-2.0`, `HEAD: a8950c7`)  
**Remote Repository:** `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git`  
**Protected 1.0 Baseline:** `D:\Documents\Trackguard AI` (`branch: main`, untouched)  
**Assessment Reference:** RSKD Labs Computer Vision Internship Assessment CV-2 (`RSKD_Intern_Task_CV-2.pdf` & `RSKD_Labs_Internship_JDs_Amrita_2027.pdf`)  
**Audit Nature:** Strictly read-only forensic verification. Zero existing source files, configurations, benchmark results, commits, Docker containers, or `TrackGuard AI 1.0` files were modified while creating this report.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Assignment Analysis (RSKD Labs CV-2 & Rubric)](#2-assignment-analysis-rskd-labs-cv-2--rubric)
3. [Repository Structure & Complete File Inventory](#3-repository-structure--complete-file-inventory)
4. [Complete Git Commit History](#4-complete-git-commit-history)
5. [End-to-End System Architecture](#5-end-to-end-system-architecture)
6. [Tracking Algorithm Overview & Config Presets](#6-tracking-algorithm-overview--config-presets)
7. [Detector Audit (`YOLOXOnnxDetector`)](#7-detector-audit-yoloxonnxdetector)
8. [Kalman Filter Mathematical & Code Audit (`BoxKalmanFilter` + NSA)](#8-kalman-filter-mathematical--code-audit-boxkalmanfilter--nsa)
9. [Data Association, Gating & A6 Appearance Veto (`association.py`)](#9-data-association-gating--a6-appearance-veto-associationpy)
10. [Camera Motion Compensation Audit (`CameraMotionEstimator`)](#10-camera-motion-compensation-audit-cameramotionestimator)
11. [Appearance Model Audit (`appearance.py`)](#11-appearance-model-audit-appearancepy)
12. [Track Lifecycle & ID Management Audit (`Track` & `TrackGuardTracker`)](#12-track-lifecycle--id-management-audit-track--trackguardtracker)
13. [Development & Research Experiments Timeline](#13-development--research-experiments-timeline)
14. [Complete Quantitative Benchmark Tables (Strictly Separated Protocols)](#14-complete-quantitative-benchmark-tables-strictly-separated-protocols)
15. [Threshold & Sensitivity Experiments](#15-threshold--sensitivity-experiments)
16. [Dataset, Sequence Split & Scientific Integrity Audit](#16-dataset-sequence-split--scientific-integrity-audit)
17. [Held-Out Validation Analysis (`1.0` vs. `2.0 v2()` vs. `v2_candidate()`)](#17-held-out-validation-analysis-10-vs-20-v2-vs-v2_candidate)
18. [Candidate E (`TrackerConfig.v2_video()`) Held-Out Validation Status](#18-candidate-e-trackerconfigv2_video-held-out-validation-status)
19. [Three GT-Verified ID-Switch Case Studies & Visual Evidence](#19-three-gt-verified-id-switch-case-studies--visual-evidence)
20. [Frontend Application Audit ("Deep Space Precision Observatory")](#20-frontend-application-audit-deep-space-precision-observatory)
21. [Backend & Async Video Processing Pipeline Audit](#21-backend--async-video-processing-pipeline-audit)
22. [REST API Contract Specification & Live Schema Audit](#22-rest-api-contract-specification--live-schema-audit)
23. [Docker Compose, Nginx Gateway & Packaging Audit](#23-docker-compose-nginx-gateway--packaging-audit)
24. [Automated Test Suite & Verification Audit](#24-automated-test-suite--verification-audit)
25. [Performance, Throughput & Resource Profiling Audit](#25-performance-throughput--resource-profiling-audit)
26. [Documentation & Artifact Consistency Audit](#26-documentation--artifact-consistency-audit)
27. [Complete RSKD Assignment Compliance Checklist](#27-complete-rskd-assignment-compliance-checklist)
28. [Remaining Work & Submission Critical Path](#28-remaining-work--submission-critical-path)
29. [Known Architectural Risks, Failure Modes & Limitations](#29-known-architectural-risks-failure-modes--limitations)
30. [Independent Reviewer Technical Handover Package for Claude](#30-independent-reviewer-technical-handover-package-for-claude)
31. [Complete Source File & Evidence Reference Index](#31-complete-source-file--evidence-reference-index)

---

## 1. Executive Summary

**TrackGuard AI 2.0** is a CPU-only multi-object tracking (MOT) system and containerized web analytics platform built from scratch in Python, OpenCV, NumPy, SciPy, FastAPI, ONNX Runtime, React 18, TypeScript, and Nginx for the RSKD Labs CV-2 take-home assessment (*"Keep the ID: tracking from a moving camera"*).

### Core Verified Achievements
1. **Custom From-Scratch Tracker (`trackguard/tracker/`):** Built without any external complete tracker library (`SORT`, `ByteTrack`, `DeepSORT`, `BoT-SORT`). Combines an 8-D linear constant-velocity Joseph-form Kalman filter (`BoxKalmanFilter`), confidence-adaptive NSA noise scaling, sparse pyramidal Lucas-Kanade + RANSAC affine Camera Motion Compensation (`CameraMotionEstimator`), composite geometric cost + `scipy.optimize.linear_sum_assignment` (Hungarian matching), 72-D dual-region HSV Bhattacharyya clothing appearance matching, Stage-1a appearance hijack veto (`A6 = 0.65`), seconds-based occlusion retention (`4.0 s`), guarded P1 Stage-3b `[0.20, 0.50)` recovery, P4 duplicate-birth suppression, and Phase 3B class-compatibility gating.
2. **Quantified MOT17-FRCNN Held-Out Progress (`MOT17-04-FRCNN` + `MOT17-11-FRCNN`, 1,950 frames, 158 GT IDs):**
   - **TrackGuard 1.0 + CMC:** `HOTA 46.54`, `IDF1 51.56`, `MOTA 54.08`, `IDSW 142`, `Frag 181`
   - **TrackGuard 2.0 (`TrackerConfig.v2()`):** `HOTA 50.92` (`+4.38`), `IDF1 56.87` (`+5.31`), `MOTA 54.31` (`+0.23`), `IDSW 80` (`-62 / -43.66%`), `Frag 167` (`-14`)
   - **TrackGuard 2.0 + A6 0.65 (`TrackerConfig.v2_candidate()`):** `HOTA 53.02`, `DetA 49.36`, `AssA 57.04`, `IDF1 60.11`, `MOTA 54.37`, `IDSW 60` (`-57.75% vs 1.0`), `Frag 168`
3. **Quantified App-Detector `YOLOX-Nano` MOT17-Dev Progress (`MOT17-05 + 09 + 10`, `conf = 0.20`, 2,016 frames, 216 GT IDs):**
   - **Original Uploaded-Video Baseline `A` (`v2_video_baseline()`):** `HOTA 30.34`, `IDF1 38.20`, `MOTA 33.88`, `IDSW 175`, `Frag 348`
   - **Candidate `B` (`v2_video_a6()`):** `HOTA 31.96`, `IDF1 41.49`, `MOTA 34.25`, `IDSW 140`, `Frag 330`
   - **Promoted Application Default `E` (`v2_video()`: `A6=0.65` + `NSA < 0.50`):** `HOTA 32.99`, `DetA 29.67`, `AssA 36.87`, `IDF1 42.65`, `MOTA 34.33`, `IDSW 144`, `Frag 347`
4. **Live Application, Automated Tests & Build Health (Re-Verified Current Session):**
   - `pytest -v`: **`49 passed, 1 warning in 6.57s`** across all 8 test modules.
   - `npx tsc --noEmit`: **`0` errors** (`vite build` verified earlier on identical source `43` modules in `721 ms`).
   - Live Docker stack (`docker compose ps` on Docker Engine `29.10.2`): `trackguard2-gateway` (`0.0.0.0:8081->80/tcp`), `trackguard2-tracker` (`Up (healthy)`), `trackguard2-frontend` (`Up`), `GET /health` returning `version="2.0.0"`, `tracker_mode="v2_video_cmc_appearance_p1_p4_a6_low_nsa"`.

### Critical Forensic Nuances & Unresolved Gaps Highlighted Up Front
- **Candidate E Held-Out Validation Gap (Section 18):** Promoted `TrackerConfig.v2_video()` (**Candidate E**: `P1 + P4 + A6 0.65 + NSA < 0.50`) was evaluated under `YOLOX-Nano` on MOT17 **dev** (`05/09/10`) and non-GT video clips (`mot17_05_moving_8s.mp4`, `MOT17-09`), **not** on held-out `MOT17-04`/`11` (whereas `v2()` and `v2_candidate()` were validated on `MOT17-04`/`11` under FRCNN).
- **Walkthrough Video Recording Outstanding (Section 28):** `docs/walkthrough_script.md` is updated for 2.0/Candidate E, but the actual 5–8 minute screen recording (`10` rubric points) must still be recorded by the user.
- **Host Port Divergence (`8081` vs `8080`):** `docker-compose.yml` binds host port `8081:80` intentionally to coexist with TrackGuard 1.0 (`8080:80`).

---

## 2. Assignment Analysis (RSKD Labs CV-2 & Rubric)

Source documents inspected: `D:\Documents\Trackguard AI\RSKD_Intern_Task_CV-2.pdf` (5 pages) and `D:\Documents\Trackguard AI\RSKD_Labs_Internship_JDs_Amrita_2027.pdf` (4 pages).

| Rubric Category | Points | Core Official Requirements | Current Project Mapping & Fidelity |
|---|---:|---|---|
| **Finished Product** | **25** | Single command starts API gateway + tracking service + web page; handle bad inputs (empty/corrupt/non-video/`> 20s`); sample inputs included; exact endpoints `/track`, `/track/{job_id}`, `/health`; async job ID + `0–100%` progress; annotated video playback + track list (`first_seen`, `last_seen`, history); runs from fresh clone | Satisfied (`docker compose up --build -d`, `.dockerignore`, pre-fetched `yolox_nano.onnx`, `samples/`, Nginx `:8081`, React UI). *Nuance:* port is `8081` instead of `8080`. |
| **Tracker** | **25** | Own association logic written directly (no external SORT/DeepSORT/ByteTrack/BoT-SORT package); Kalman filter with motion prediction/uncertainty/missed frames; lifecycle (confirm/age/delete/IDs); moving-camera Version B CMC (optical flow/ORB + RANSAC affine/homography + safe fallback) | Fully satisfied inside `trackguard/tracker/`. Version A (`TrackerConfig()`) and Version B (`CMC`) exist; `2.0` adds fast CMC, HSV re-ID, `freeze_size`, `4.0s` retention, A6, NSA, class-aware matching, P1, P4. |
| **Measurement** | **20** | MOT17 `MOT17Labels.zip` + `-FRCNN` detections + `.webm` preview videos + `TrackEval`; pre-committed split (`2` tuning, `2` testing, moving camera in each); report HOTA, IDF1, MOTA, IDSW; `>= 1` improvement over baseline; 4-row table naming computer; **3 genuine ID-switch analyses** with before/after frames, boxes, IDs, root cause & fix | Satisfied with extensions: split committed pre-tuning (`dc9bdb3`); FRCNN held-out (`1.0 -> 2.0 v2() -> v2_candidate()`); separate `YOLOX-Nano` dev evaluation; 3 GT-verified ID-switch panels in `evidence/`. *Nuance:* `04/11` evaluated across 4 historical rounds. |
| **Walkthrough Video** | **10** | 5–8 min screen capture + voice covering: live Docker run, UI invalid + normal sample, code walkthrough (Kalman/association/CMC/lifecycle), split + table + 3 ID switches + limitations, and AI tool disclosure | **Script ready (`docs/walkthrough_script.md`), video recording NOT yet created.** |
| **Scaling Questions** | **10** | 5 specific scenarios (20->500 targets, 40 streams, uneven/late frames 2–15 FPS, same vessel across 2 cameras with 0.5s clock skew, air-gapped rain field failure) `<= 200` words each | Fully satisfied in `docs/scaling_answers.md` (`Q1=165`, `Q2=158`, `Q3=154`, `Q4=175`, `Q5=175` words). |
| **Code & README** | **10** | Clean modular architecture, real git history, ~1-page+ clear README with API/run/limitations/AI disclosure, automated tests, works from fresh clone | Satisfied (`13` incremental commits, `49/49` tests, `README.md` with AI disclosure, sterile fresh-clone verified at `cae5103`). |
| **Total** | **100** | Take-home submission + 45-min technical review call with live code edit (`RSKD_Labs_Internship_JDs_Amrita_2027.pdf`) | **90 / 100 implemented & verified; remaining 10 points gated on user walkthrough recording.** |

---

## 3. Repository Structure & Complete File Inventory

### Directory Separation (`1.0` vs. `2.0`)
- **`D:\Documents\Trackguard AI` (`1.0`, `main`, HEAD `d0dc1fe` + untracked `results/mot17_13_comparison/`):** Preserved untouched on host port `8080`.
- **`D:\Documents\TrackGuard AI 2.0` (`2.0`, `trackguard-2.0`, HEAD `a8950c7`):** Isolated clone/worktree directory serving Docker on port `8081`.

### Tracked Source, Infrastructure & Test Line Inventory
Verified via Python inspection across `trackguard/`, `backend/`, `frontend/src/`, `tests/`, `scripts/`:

| Subsystem | Files & Exact Line Counts | Role |
|---|---|---|
| **Config & Core** | `trackguard/__init__.py` (`3`), `trackguard/config.py` (`222`), `pyproject.toml` (`9`) | `KalmanConfig`, `AssociationConfig`, `LifecycleConfig`, `CMCConfig`, 6 `TrackerConfig` presets |
| **Tracker Engine** | `trackguard/tracker/kalman.py` (`151`), `association.py` (`345`), `appearance.py` (`142`), `cmc.py` (`317`), `geometry.py` (`135`), `track.py` (`207`), `tracker.py` (`496`), `__init__.py` (`5`) | 8D Joseph+NSA KF, bipartite cost/Hungarian/A6/Stage1b, 72D HSV, Fast LK+RANSAC CMC, Track lifecycle, orchestrator (`1,798` lines) |
| **Detector & Video** | `trackguard/detector/yolox_onnx.py` (`209`), `trackguard/video/processor.py` (`306`) | CPU `YOLOX-Nano` ONNX (`416x416`, `per_class_nms`), video validation, frame loop, MP4 rendering & `ffmpeg` H.264 transcode |
| **Evaluation** | `trackguard/eval/mot17.py` (`270`), `scripts/{download_mot17.py (86), inspect_mot17.py (52), tune_on_split.py (77), evaluate_mot17.py (105), analyze_id_switches.py (209), extract_id_switch_evidence.py (145), plot_results.py (118), eval_yolox_dev.py (850), eval_phase5d_nsa_sweep.py (190), eval_phase5e_app_integration.py (243)}` | MOT17 loaders, FRCNN TrackEval runner, YOLOX dev cached evaluator (blocks `04`/`11`), NSA sweep, Phase 5E app integration |
| **Backend API** | `backend/app/main.py` (`225`), `backend/app/job_manager.py` (`158`), `__init__.py` (`1`) | FastAPI REST API + 2-worker `ThreadPoolExecutor` job queue |
| **Frontend SPA** | `frontend/src/{App.tsx (397), main.tsx (10), types.ts (74), vite-env.d.ts (1), index.css (~2,540), utils/trackUtils.ts (54)}`, `frontend/src/components/{TopNav.tsx (247), UploadStudio.tsx (837), ProcessingTracker.tsx (241), VideoResultsStage.tsx (598), AnalyticsWorkbench.tsx (211), AnalyticsCharts.tsx (183), IdentityRegistry.tsx (411), TrajectoryViewer.tsx (355), SelectedTrackPanel.tsx (161), ArchitectureView.tsx (291), Icons.tsx (862)}` | "Deep Space Precision Observatory" React 18 + TS UI (`5,292` TS/TSX lines, zero external UI packages) |
| **Tests** | `tests/{test_api_and_video.py (258), test_class_aware.py (177), test_cmc.py (137), test_eval_yolox_dev.py (117), test_low_conf_association.py (140), test_low_conf_guard.py (193), test_tracker.py (275), test_v2_improvements.py (471)}` | `49` automated pytest unit + integration tests (`1,768` lines) |
| **Docker & Nginx** | `docker-compose.yml` (`37`), `.dockerignore` (`43`), `.gitignore` (`48`), `backend/Dockerfile` (`34`), `frontend/Dockerfile` (`13`), `gateway/Dockerfile` (`3`), `gateway/nginx.conf` (`37`), `frontend/nginx.conf` (`9`), `requirements.txt` (`7`), `requirements-dev.txt` (`4`) | 3-container CPU stack behind single-origin Nginx on port `8081` |
| **Evidence & Docs** | `README.md` (`364`), `experiments/sequence_split.md` (`19`), `evidence/id_switch_summary.md` (`75`) + `3` PNGs, `docs/{architecture_and_compliance.md, scaling_answers.md, walkthrough_script.md, v1_vs_v2_comparison.md, advanced_identity_improvement_report.md, final_candidate_heldout_validation.md, FINAL_VERIFICATION_REPORT.md, final_readiness_report.md, SUBMISSION_READINESS_REPORT.md}` + `22` files in `docs/research_audit/`, plus root `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md` & `TRACKGUARD_AI_COMPLETE_REVIEW.md` | Assignment deliverables, forensic & phase audit trail, legacy `1.0` reports (`results/` holds `19` JSON/MD experiment artifacts) |

---

## 4. Complete Git Commit History

Verified via `git log --reverse`: **13 commits** on `trackguard-2.0` spanning `1.0` creation through `2.0` finalization:

| Commit | Date | Scope & Milestone Significance |
|---|---|---|
| `dc9bdb3` | 2026-12-23 | **Phase 1:** Initialized `.gitignore`, `docs/architecture_and_compliance.md`, `trackguard/config.py`, `scripts/download_mot17.py`, `inspect_mot17.py`, and **committed frozen MOT17 split (`experiments/sequence_split.md`) prior to any tuning**. |
| `3dc54d3` | 2026-12-23 | **Phase 2:** Implemented custom 1.0 baseline tracker (`kalman.py`, `geometry.py`, `association.py`, `track.py`, `tracker.py`), `mot17.py`, `evaluate_mot17.py`, `test_tracker.py`. |
| `fe492b4` | 2026-12-23 | **Phase 4:** Implemented optical-flow RANSAC CMC (`cmc.py`), tuning on `02+05` (`tune_on_split.py`, `results/tuning_comparison.json`), `test_cmc.py`, froze parameters. |
| `0bb4dfb` | 2026-12-23 | **Phase 5:** Executed single-shot held-out `MOT17-04`/`11` test (`results/test_comparison.json`), documented 3 initial ID switches (`results/id_switches/`). |
| `a167075` | 2026-12-23 | **Phase 6–7:** Built FastAPI backend (`main.py`, `job_manager.py`), `YOLOXOnnxDetector`, `processor.py`, React v1 dashboard, 3 Dockerfiles, Nginx gateway (`docker-compose.yml`), `samples/`, `test_api_and_video.py`. |
| `28a13ce` | 2026-12-23 | **Phase 8:** Completed 1.0 `README.md`, `docs/scaling_answers.md`, and 1.0 `docs/walkthrough_script.md`. |
| `d0dc1fe` | 2026-12-23 | Kept task PDFs untracked (`*.pdf` in `.gitignore`), added `results/tuning_baseline.json` & `sys.path` fix in `evaluate_mot17.py`. *(Base for TrackGuard 1.0 verification.)* |
| `7b1e389` | 2026-12-23 | **1.0 Docker Audit:** Added `docs/FINAL_VERIFICATION_REPORT.md` proving 1.0 WSL2 + D: Docker + `:8080` stack. *(Branch divergence point for `trackguard-2.0`.)* |
| `56190da` | 2026-12-23 | **TrackGuard 2.0 Core:** Recorded low-conf/IoU/guard ablations + held-out guard rejection (`results/low_conf_*`, `results/heldout_guard_c3_unlim/`), documented the comparison between `Claude + Keep the ID` and `Antigravity + TrackGuard AI` ([`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`](../WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md), originally added in `56190da`), implemented 2.0 (`fast_mode` CMC, `freeze_size_on_miss`, `appearance.py` 72-D HSV, `max_lost_seconds=4.0`), validated Step A–D + `heldout_1_0_vs_2_0.json`. |
| `ae06ce2` | 2026-12-24 | **2.0 Configuration Separation & A6:** Port `:8081`, added `v2_video()` (`P1+P4`), developed 17-variant `adv_identity_ablation.json`, added `v2_candidate()` (`stage1a_refuse_thresh=0.65`), held-out validated A6 (`final_candidate_heldout_validation.json`: `53.02` HOTA), created `evidence/id_switch_examples/` + `TRACKGUARD_AI_COMPLETE_REVIEW.md`. |
| `cae5103` | 2026-12-26 | **Finalization Mega-Commit (73 files, +17,158/-964):** Phase 3A fixes (`cmc.py` `reset()`, `.dockerignore`, `npm ci`), Phase 3B class-aware NMS & association (`test_class_aware.py`), Phase 5A–5F `YOLOX-Nano` harness + NSA `<0.50` implementation + Candidate E promotion into `v2_video()` (`/health` mode string updated), Phase 7 full frontend redesign (11 modular components), `docs/research_audit/*`, `.gitignore` expansion, synchronized `README.md` + `walkthrough_script.md`. |
| `8ceacc6` | 2026-12-26 | Added `docs/SUBMISSION_READINESS_REPORT.md` documenting clean E2E Docker `:8081` + sterile fresh-clone verification at `cae5103`. |
| `a8950c7` | 2026-12-26 | Recorded live Docker `:8081` verification (`job_id=3a62a53caab4`) and ID-switch remediation notes across `README.md`, `SUBMISSION_READINESS_REPORT.md`, `evidence/id_switch_summary.md`. |

---

## 5. End-to-End System Architecture

```text
Browser / HTTP Client (http://localhost:8081)
   │
   ▼
gateway (nginx:1.27-alpine, 0.0.0.0:8081 -> :80, client_max_body_size 110M)
   ├── /                      ─▶ frontend:80 (React 18 + Vite static SPA, try_files SPA fallback)
   ├── /health                ─▶ tracker:8000/health
   ├── /samples               ─▶ tracker:8000/samples
   ├── /track, /track/*       ─▶ tracker:8000 (proxy_read_timeout 180s, proxy_buffering off)
   └── /docs, /openapi.json   ─▶ tracker:8000
                                    │
                                    ▼
                        tracker (uvicorn backend.app.main:app :8000)
                           ├── Startup: YOLOXOnnxDetector(MODEL_PATH, conf_threshold=0.20)
                           ├── JobManager (ThreadPoolExecutor max_workers=2, RAM _jobs dict)
                           └── Worker: trackguard.video.processor.process_video()
                                ├── validate_video_file() (ext, non-empty, frames>0, <=20.25s)
                                ├── Per frame (0..N-1):
                                │     1. YOLOXOnnxDetector.detect() [416x416, per_class_nms]
                                │     2. TrackGuardTracker.step(frame_dt_sec=1/fps, coord_scale=(1,1))
                                │        a. Extract 72-D HSV hists for conf >= 0.50 detections
                                │        b. Kalman predict (dt=1.0)
                                │        c. Fast CMC LK Flow + RANSAC affine -> warp track state/cov
                                │        d. Stage 1a (active tsu<=1 + A6 veto 0.65 + same-class + NSA)
                                │        e. Stage 1b (coasting tsu>1: Pass A veto 0.75 + Pass B re-ID 0.85)
                                │        f. Stage 2 (tentative tracks)
                                │        g. Stage 3b P1 ([0.20,0.50), IoU>=0.40, consec<3, NSA)
                                │        h. Step 4 P4 (spawn tentative only if IoU<0.38 or !(sim>=0.85&ioa>=0.80))
                                │        i. Age out tracks (> max_lost_seconds=4.0s or tentative_max_age=3)
                                │     3. Render boxes/trails/HUD to temp MP4
                                └── _transcode_browser_mp4() via ffmpeg (libx264 crf 23 +faststart)
```

- **Benchmark vs. Application Isolation:** MOT17 evaluation scripts (`evaluate_mot17.py`, `eval_yolox_dev.py`) call `TrackGuardTracker.step()` directly on `det.txt` or cached `YOLOX-Nano` detections without invoking FastAPI or `process_video()`.

---

## 6. Tracking Algorithm Overview & Config Presets

Every tunable parameter lives in `trackguard/config.py` (`1–222`) across four `@dataclass(frozen=True)` blocks (`KalmanConfig`, `AssociationConfig`, `LifecycleConfig`, `CMCConfig`) wrapped by `TrackerConfig` with 6 classmethod/default presets:

| Preset | Version Field | `cmc` (`enabled` / `fast`) | `appearance` (`enable` / `stage1a` / `v_wt`) | `lifecycle` (`freeze` / `max_lost_s` / `damp`) | `low_conf` (`P1` / `guard` / `P4`) | `kalman.use_nsa_conf` (`thresh`) | Primary Role |
|---|---|---|---|---|---|---|---|
| **`TrackerConfig()`** | `1.0.0` | `False / False` | `False / 0.0 / 0.15` | `False / None / None` | `False / False / 0.0` | `False (0.50)` | Preserved 1.0 baseline (add `CMCConfig(enabled=True)` for 1.0+CMC) |
| **`TrackerConfig.v2()`** | `2.0.0` | `True / True` | `True / 0.0 / 0.10` | `True / 4.0 / None` | `False / False / 0.0` | `False (0.50)` | Frozen 2.0 MOT17-FRCNN benchmark baseline |
| **`TrackerConfig.v2_candidate()`** | `2.0.0` | `True / True` | `True / 0.65 / 0.10` | `True / 4.0 / None` | `False / False / 0.0` | `False (0.50)` | Validated FRCNN A6 research candidate (`53.02 HOTA`) |
| **`TrackerConfig.v2_video_baseline()`** | `2.0.0` | `True / True` | `True / 0.0 / 0.10` | `True / 4.0 / None` | `True / True(c<3) / 0.38` | `False (0.50)` | Preserved Candidate A rollback (`P1+P4` only) |
| **`TrackerConfig.v2_video_a6()`** | `2.0.0` | `True / True` | `True / 0.65 / 0.10` | `True / 4.0 / None` | `True / True(c<3) / 0.38` | `False (0.50)` | Preserved Candidate B low-IDSW fallback |
| **`TrackerConfig.v2_video()`** *(Active App Default)* | `2.0.0` | `True / True` | `True / 0.65 / 0.10` | `True / 4.0 / None` | `True / True(c<3) / 0.38` | **`True (0.50)`** | **Promoted Candidate E default used by `/track`** |

Shared invariance across all presets:
- `AssociationConfig.enforce_class_match = True` (`association.py`, `tracker.py`).
- `KalmanConfig` base weights: `std_weight_position=0.05`, `std_weight_velocity=0.00625`, `std_weight_meas=0.05`, `min_position_std=1.0`, `min_velocity_std=0.25`, `min_meas_std=1.0`.
- `AssociationConfig` geometry weights & gates: `0.65 IoU + 0.25 norm_dist + 0.10 scale`, `min_iou_gate=0.15`, `max_center_dist_gate=1.25`, `max_scale_ratio_gate=2.5`, `max_cost_gate=0.85`, `min_det_confidence=0.50`, `low_det_confidence=0.20`, `low_pass_min_iou=0.40`.

---

## 7. Detector Audit (`YOLOXOnnxDetector`)

File: `trackguard/detector/yolox_onnx.py` (`1–209`). Used exclusively for uploaded/sample videos and Phase 5 `YOLOX-Nano` MOT17-dev benchmarking (not MOT17 FRCNN runs).

1. **Model & Runtime:** Downloads `yolox_nano.onnx` (`3.66 MB` quantized/compact COCO ONNX weights) if missing (`DEFAULT_MODEL_PATH = models/yolox_nano.onnx`). Uses ONNX Runtime `InferenceSession(..., intra_op_num_threads=4, providers=["CPUExecutionProvider"])`, with automatic fallback to OpenCV `cv2.dnn.readNetFromONNX`.
2. **Input Preprocessing (`_preprocess`, lines `135–147`):** Letterbox-resizes BGR frame into `(416, 416)` canvas padded with `114` (`scale = min(ih/fh, iw/fw)`), NCHW `float32` BGR `[0, 255]`.
3. **Decoding & Filtering (`detect`, lines `149–209`):** Decodes `(N, 85)` anchor grids across strides `(8, 16, 32)`, takes `cls_ids = argmax(cls_scores)`, multiplies `score = obj_conf * cls_conf`, filters to `TRACKABLE_COCO_CLASSES` (`0:person, 1:bicycle, 2:car, 3:motorcycle, 5:bus, 6:train, 7:truck, 8:boat`) and `scores >= conf_threshold` (`0.20` in `backend/app/main.py:55`, vs dataclass default `0.35`), unscales and clips `[x1, y1, w, h]` (`>= 1.0`).
4. **Per-Class NMS (Phase 3B, `per_class_nms`, lines `34–64`):** Executes `cv2.dnn.NMSBoxes` independently per unique `class_id` at `nms_threshold=0.45`, sorting survivors globally by `(-score, idx)`.
   - *Verified improvement:* On `mot17_05_moving_8s.mp4`, switching from class-agnostic NMS/matching increased confirmed identities cleanly from `11` to `13` (`8` persons, `4` cars, `1` bicycle) without suppressing cyclists or riders.
   - *Known limitation:* Because `cls_ids = argmax(cls_scores)` happens before NMS, two overlapping classes landing on the exact same anchor cell retain only the max-probability class; additionally, `cv2.dnn.Net` fallback (if ORT failed) would share one session across 2 worker threads without a mutex.

---

## 8. Kalman Filter Mathematical & Code Audit (`BoxKalmanFilter` + NSA)

File: `trackguard/tracker/kalman.py` (`1–151`).

- **State & Observation Model:**
  - State: $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T \in \mathbb{R}^8$
  - Transition: $\mathbf{F}(\Delta t) = \begin{bmatrix} \mathbf{I}_4 & \Delta t \mathbf{I}_4 \\ \mathbf{0}_4 & \mathbf{I}_4 \end{bmatrix}$, Observation: $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4] \in \mathbb{R}^{4 \times 8}$.
  - Initialization (`initiate`, lines `25–48`): zero velocities; $\sigma_{\text{pos}} = \max(2 w_{\text{pos}} \cdot d, 1.0)$ for `[cx, cy, w, h]`; $\sigma_{\text{vel}} = \max(10 w_{\text{vel}} \cdot \max(w, h), 0.25)$ for linear velocity.
  - Prediction (`predict`, lines `50–86`): computes process covariance $\mathbf{Q}(\Delta t)$ from `[w, h]`, propagates $\hat{\mathbf{x}} = \mathbf{F}\mathbf{x}$ with width/height floor `>= 4.0`, and $\hat{\mathbf{P}} = \mathbf{F}\mathbf{P}\mathbf{F}^T + \mathbf{Q}$.
  - **Audit note on `dt`:** Both `process_video()` (`processor.py:249`) and `mot17.py:146` pass `dt=1.0` nominal frame steps into `tracker.step()`, while passing `frame_dt_sec = 1.0 / fps` only to `lost_seconds` and velocity damping. Under constant-FPS clips (`14` or `30` FPS) this cancels in frame-velocity units, but irregular-FPS streams (`2–15 FPS`) would require `dt` proportional to elapsed timestamp delta.
- **Measurement Covariance & Confidence-Adaptive NSA (`_measurement_cov`, lines `88–117`):**
  - Base measurement covariance: $\mathbf{R}_0 = \text{diag}(\max(0.05 w, 1.0)^2,\ \max(0.05 h, 1.0)^2,\ \max(0.05 w, 1.0)^2,\ \max(0.05 h, 1.0)^2)$.
  - When `use_nsa_conf=True` and `confidence is not None` and (`nsa_conf_threshold is None` or `conf_val < nsa_conf_threshold`):
    - Non-finite/negative safety: `NaN` or `< 0.0` $\mapsto$ `nsa_conf_min (0.05)`; `+inf` $\mapsto 1.0$. Clipped $c = \text{clip}(\text{conf}, 0.05, 1.0)$.
    - Scaling factor: $\lambda(c) = \max(1.0 + 4.0 \cdot (1.0 - c)^2,\ 10^{-4}) \implies \mathbf{R} = \lambda(c)\mathbf{R}_0$.
      At $c \ge 0.50$ (`nsa_conf_threshold = 0.50`), Candidate E leaves $\mathbf{R} = \mathbf{R}_0$ (identical to baseline); at $c = 0.20$, $\lambda(0.20) = 3.56\times$, softening Kalman gain on noisy low-confidence boxes.
- **Joseph-Form Update (`update`, lines `128–151`):** Solves $\mathbf{K} = \mathbf{P}\mathbf{H}^T \mathbf{S}^{-1}$ via `np.linalg.solve` (avoiding explicit matrix inversion), updates state with dimension clamp `>= 4.0`, and computes $\mathbf{P}^+ = (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}(\mathbf{I}-\mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$, followed by explicit symmetrization $\frac{1}{2}(\mathbf{P}^+ + \mathbf{P}^{+T})$. Verified positive definite in `test_tracker.py:196–203`.

---

## 9. Data Association, Gating & A6 Appearance Veto (`association.py`)

File: `trackguard/tracker/association.py` (`1–345`).

### Composite Cost & Hard Geometric/Class Gates (`build_cost_matrix`, lines `58–115`)
For predicted track boxes $\mathbf{B}_i^{\text{pred}}$ and detection boxes $\mathbf{B}_j^{\text{det}}$:
1. Pairwise IoU (`geometry.py:68–92`), track-diagonal-normalized center distance $d_{ij} = \frac{\|\Delta \mathbf{c}_{ij}\|_2}{\sqrt{w_i^2 + h_i^2}}$ (`geometry.py:94–111`), and symmetric scale mismatch `scale_cost` $= 1 - \frac{1}{2}\left(\frac{\min(w_i,w_j)}{\max(w_i,w_j)} + \frac{\min(h_i,h_j)}{\max(h_i,h_j)}\right)$ (`geometry.py:114–135`).
2. Raw composite cost:
   $$C_{ij} = 0.65 (1 - \text{IoU}_{ij}) + 0.25 \min\left(\frac{d_{ij}}{1.25},\ 1.0\right) + 0.10 \cdot \text{scale\_cost}_{ij}$$
3. Hard admissibility mask (`valid_mask`):
   - `class_ok`: `_class_compatibility_mask` (`(t_cls < 0) | (d_cls < 0) | (t_cls == d_cls)`) when `enforce_class_match=True`.
   - `scale_ok`: $\max(w_i/w_j, w_j/w_i, h_i/h_j, h_j/h_i) \le 2.5$.
   - `iou_ok | near_center_ok`: either $(\text{IoU}_{ij} \ge \text{min\_iou} \land d_{ij} \le 1.25)$ or (unless `strict_iou_only=True`) $d_{ij} \le 0.625$.
   - `cost_ok`: $C_{ij} \le 0.85$.
   - Rejected entries receive sentinel `INVALID_COST = 1e6`; `scipy.optimize.linear_sum_assignment` solves optimal 1-to-1 assignment, then post-filters `< 0.5 * INVALID_COST` and `<= 0.85`.

### Cascade Priority & Stage-1a A6 Veto (`tracker.py:196–391`, `association.py:118–345`)
1. **Stage 1a (Active Confirmed, `time_since_update <= 1`):** Geometric Hungarian assignment vs `conf >= 0.50` detections. If `enable_appearance and stage1a_refuse_thresh > 0.0` (`0.65` in `v2_candidate()` & Candidate E `v2_video()`), pairs with valid HSV similarity `< 0.65` are vetoed to `1e6` **prior to assignment**, blocking abrupt cross-outfit crossing steals while leaving geometric cost unperturbed for compatible pairs (`>99.5%` of same-ID MOT17 pairs sit above `0.65`).
2. **Stage 1b (`associate_lost_tracks`, Coasting Confirmed `time_since_update > 1`):** Matched against detections unmatched by Stage 1a:
   - *Pass A:* Geometric cost matrix + HSV similarity veto (`< 0.75` default; optional strong-IoU recency grace/soft penalty unused in production because `appearance_recency_sec=0.0`, `appearance_pass_a_weight=0.0`).
   - *Pass B:* Wide-radius re-ID rescue for still-unmatched lost tracks/dets within growing reach $\min(0.5 + 0.5 \cdot \text{lost\_s},\ 2.0)$ body heights, height ratio $\le 1.35$, `class_ok`, and HSV similarity $\ge 0.85$, minimizing $(1 - \text{sim}) + 0.05 \cdot d_{\text{norm}}$.
3. **Stage 2 (`tentative_tracks`):** Remaining high-confidence detections matched geometrically against `TENTATIVE` tracks (no appearance veto).
4. **Stage 3b (`P1` Guarded Low-Confidence Pass, enabled in `v2_video*`):** Remaining unmatched confirmed tracks meeting `consecutive_low_conf_updates < 3` (if guard enabled) match against `[0.20, 0.50)` detections using `strict_iou_only=True`, `min_iou_override=0.40`, `enforce_class_match=True`, **and `reset_time_since_update=False`**. Low-confidence detections never match tentative tracks and never initialize new tracks.

---

## 10. Camera Motion Compensation Audit (`CameraMotionEstimator`)

File: `trackguard/tracker/cmc.py` (`1–317`).

1. **Resolution Normalization & Foreground Masking (`_prepare_gray_and_mask`, lines `29–70`):** Downscales wide frames to `process_width = 640`, converts to grayscale, and zeroes out bounding-box masks for foreground detections padded by `fg_mask_margin = 6 px` (`total_sx = (fw/proc_w) * coord_scale[0]`). Relaxes mask if `< 8%` background pixels remain.
   - *Audit note:* `tracker.py:173` passes `fg_boxes = [d.bbox_tlwh for d in filtered_dets]` (`>= 0.50`), so coasting tracks or `< 0.50` pedestrians are not masked during CMC corner selection.
2. **Feature Selection & Fast-Mode Point Reuse (`estimate`, lines `108–145`):** In 2.0 `fast_mode=True`, reuses surviving background RANSAC inliers from the prior frame up to `10` frames (`_frames_since_reseed < 10`) as long as `>= max(12, 0.45 * 300) = 135` points remain inside `prev_mask`; otherwise re-seeds up to `300` Shi-Tomasi corners (`cv2.goodFeaturesToTrack`).
3. **Optical Flow & Adaptive Backward Skip (`lines 152–241`):** Runs forward pyramidal LK (`winSize=(21, 21)`, `maxLevel=3`), runs `cv2.estimateAffinePartial2D(..., RANSAC, threshold=3.0)` on forward points first. When `fast_mode=True` and forward RANSAC achieves `num_inliers >= 8`, `inlier_ratio >= 0.70`, and `median_residual <= 1.5 px`, it skips the backward LK pass (`used_backward_flow = False`), saving ~`50%` of optical-flow compute; otherwise runs full bidirectional LK (`fb_error <= 2.5 px`) + RANSAC.
4. **7 Physical Safety Fallbacks + Static Deadband (`lines 142–294`):** Falls back cleanly to identity `[[1,0,0],[0,1,0]]` on: `missing_frame`, `initial_frame`, `insufficient_features` (`< 12`), `optical_flow_failed` / `backward_flow_failed` / `insufficient_consistent_matches`, `ransac_failed`, `low_inlier_support` (`< 8` inliers or `< 0.45` ratio), `high_reprojection_residual` (`> 4.0 px`), `degenerate_determinant` / `scale_out_of_bounds` (`[0.85, 1.15]`), `rotation_out_of_bounds` (`> 8.0 deg`), `translation_out_of_bounds` (`> 0.20 * proc_diag`), or `static_camera_deadband` (`trans < 0.4 px` & `rot < 0.05 deg` & `|scale - 1| < 0.002`).
5. **State Warping (`Track.apply_camera_motion`, `track.py:91–122`):** Rescales `affine_proc` to tracker coordinate space and transforms predicted centers, `[vx, vy]` via `2x2` linear matrix `A`, `[w, h, vw, vh]` by clamped isotropic scale `clip(sqrt(|det(A)|), 0.75, 1.35)`, and full `8x8` covariance $\mathbf{P} \leftarrow \mathbf{R}_8 \mathbf{P} \mathbf{R}_8^T$.
6. **Phase 3A Engineering Fix:** Duplicate shadowed `reset()` was removed cleanly (`cmc.py:23–27` now resets all 4 state fields `_prev_gray`, `_prev_mask`, `_prev_pts`, `_frames_since_reseed`).

---

## 11. Appearance Model Audit (`appearance.py`)

File: `trackguard/tracker/appearance.py` (`1–142`).

- **Descriptor Structure:** Dual-region vertical body split (excluding top `15%` head and bottom `10%` feet, trimming `20%` left/right edges to minimize background leak):
  - Upper body (torso): `[0.15, 0.50]` box height $\times$ `[0.20, 0.80]` width.
  - Lower body (legs): `[0.50, 0.90]` box height $\times$ `[0.20, 0.80]` width.
- **Channel Quantization:** `8` Hue bins $\times$ `4` Saturation bins (`32-D` L1-normalized, weighted `1 - v_weight`) concatenated with `4` Value bins (L1-normalized, weighted `v_weight = 0.10` in 2.0 presets vs `0.15` module default) $\rightarrow 36$-D per region, $72$-D total. Element-wise $\sqrt{\cdot}$ + L2 unit normalization maps Euclidean dot product directly to the exact **Bhattacharyya similarity coefficient** $\in [0, 1]$.
- **Temporal Template Update (`track.py:150–153`):** High-confidence matches (`not is_low_conf`) update `Track.appearance_hist` via L2-renormalized EMA (`alpha = 0.10`). Low-confidence Stage-3b matches deliberately **do not** contaminate the appearance template.
- **Verified Strengths & Limitations:**
  - *Strengths:* Sub-millisecond per crop, zero neural network overhead, strong outlier separation when outfits contrast (`Stage 1a` distribution across `14,665` dev matches: median `0.964–0.982`, `p01 = 0.712–0.810`, only `0.45%` `< 0.65`).
  - *Limitations:* (1) Poor separation among dark jackets/jeans in crowds (`sim > 0.85`), causing Pass B false matches (`46/70` dev Pass B transitions wrong) and leaving `60` residual `A6` held-out ID switches; (2) `tracker.py:155` extracts histograms for *every* `filtered_dets` box on every frame even when no coasting track exists and `stage1a_refuse_thresh == 0.0` (costing ~`2.8 s` on dense 28k-box `MOT17-04`).

---

## 12. Track Lifecycle & ID Management Audit (`Track` & `TrackGuardTracker`)

Files: `trackguard/tracker/track.py` (`1–207`) and `trackguard/tracker/tracker.py` (`1–496`).

1. **Confirmation (`min_hits_to_confirm = 2`):** A new track begins at `TrackState.TENTATIVE` on unmatched high-confidence (`>= 0.50`) detections (no output emitted until `hits >= 2`). Upon confirmation, subsequent frames emit active confirmed tracks (`time_since_update == 0` when updated on current step).
   - *Active Emission Condition (`tracker.py:448–457`):* Returns tracks where `t.is_confirmed and not t.is_deleted and (t.time_since_update == 0 or t.track_id in matched_low_track_ids)`. Thus P1-rescued tracks (`reset_time_since_update=False`) remain visible on frame $t$ while still aging cleanly if high-confidence detections fail to return within `max_lost_seconds`.
2. **Step-4 Duplicate Birth Suppression (`P4`, `tracker.py:393–440`):** When `dup_init_iou_thresh > 0.0` (`0.38` in `v2_video*`), an unmatched high-conf detection is suppressed (no new tentative ID spawned) if its highest-IoU same-class confirmed track (`time_since_update == 0`) has `IoU >= 0.38` **and fails an appearance-distinct check**: it suppresses unless `(valid_sim & (sim < 0.85) & (ioa < 0.80))`. Cross-class neighbors (`person` on `bicycle`) are exempt (`enforce_class_match=True`).
3. **Missed-Frame Handling (`Track.mark_missed`, `track.py:178–207`):**
   - When `freeze_size_on_miss=True`, zeroes `mean[6] = mean[7] = 0.0` (`vw, vh`) to prevent occluded box collapse/expansion.
   - Optional P3 velocity damping (`velocity_damp_tau_sec`) exists in code (`exp(-dt_sec / tau)`) but stays **disabled (`None`)** across all production presets because `MOT17-05` (`14 FPS`) linear pedestrians suffered from damping.
   - Tentative tracks expire after `time_since_update > 3` frames; confirmed tracks expire when `lost_seconds > 4.0 + 1e-6` (`max_lost_seconds=4.0` in 2.0, else `time_since_update > 30` in 1.0). Deleted tracks remain preserved in `tracker.archive` (never reused IDs, `_next_id` strictly monotonic).

---

## 13. Development & Research Experiments Timeline

| Phase | Question / Hypothesis Tested | Outcome & Architectural Decision | Key Artifact |
|---|---|---|---|
| **1–5 (1.0)** | Does optical-flow RANSAC CMC improve moving-camera MOT17 vs uncompensated Kalman+IoU? | **Yes on moving scenes:** `MOT17-05` HOTA `+2.41` (`33.03->35.44`), `MOT17-13` `+0.66`, `MOT17-11` `+1.22` (`39.38->40.60`), zero static `02/04` regression. Frozen as `1.0.0`. | `results/tuning_comparison.json`, `test_comparison.json`, `Trackguard AI/results/mot17_13_comparison/` |
| **Low-Conf (1.0)** | Can ByteTrack-style `[0.20, 0.50)` Stage-3b (`IoU >= 0.40`, `guard c<=3`) improve MOT17-FRCNN? | **Rejected on FRCNN:** Helped dev `05/09`, but held-out `MOT17-11` regressed (`HOTA 40.60->40.06, IDSW 74->78, FP 129->167`). Kept disabled in `1.0` & `v2()`. | `results/low_conf_*`, `results/heldout_guard_c3_unlim/heldout_results.json` |
| **2.0 Step A–D** | Can `fast_mode` CMC, `freeze_size`, HSV appearance (`Stage 1b`), and `4.0s` retention beat `1.0`? | **Strong synergy:** Active/coasting split + HSV + `4s` + freeze lifted dev HOTA `39.30->44.72`, `IDF1 44.25->53.14`, `IDSW 248->182`; held-out `50.92` HOTA / `80` IDSW. | `results/v2/step_{a,bd,c}*/`, `heldout_1_0_vs_2_0.json` |
| **9-Way `P1–P4`** | Street Pexels clip showed disappearing & duplicate IDs under `YOLOX-Nano`. Test P1–P4 individually & together on MOT17 dev. | **`P1+P4` separated for `v2_video()` (`A`):** P2 (`pass_a_weight`) hurt dev (`-0.50 HOTA`); P3 helped `10` (`+2.27`) but hurt `05` (`-0.99`). Kept `P1+P4` strictly for uploaded video (`v2_video()`), `P2/P3` off. | `results/v2/dev_p1_p4_validation/dev_orig_vs_p1_p4.json` |
| **17-Var `A1–A9`** | `63.8%` (`120/188`) of `v2()` dev IDSW were Stage-1a active crossing hijacks ignoring `det_hists`. Test soft costs vs hard vetoes. | **`A6` (`stage1a_refuse_thresh=0.65`) won:** Dev HOTA `44.72->46.63`, IDF1 `53.14->55.57`; held-out `v2_candidate()` jumped `50.92->53.02` HOTA, `60` IDSW (`-25%` vs `2.0`). | `results/v2/adv_identity_ablation.json`, `final_candidate_heldout_validation.json` |
| **Phase 3A–3B** | Fix shadowed `cmc.reset()`, Docker reproducibility, and cross-class steals (`person` vs `bicycle`/`car`). | **Zero MOT17 regression (`21/21` byte-exact parity), multi-class `per_class_nms` + `enforce_class_match=True` verified (`13` vs `11` tracks on sample). | `docs/research_audit/PHASE_3{A,B}*.md`, `PHASE_3B_FINAL_VERIFICATION.md` |
| **Phase 5A–5F (`YOLOX-Nano`)** | Evaluate actual `YOLOX-Nano conf=0.20` on MOT17-dev and test `A6` + confidence-adaptive `NSA Kalman` (`<0.50`). | **Candidate `E` (`A6 0.65 + NSA<0.50`) promoted to `v2_video()`:** Dev HOTA `30.34->32.99`, IDF1 `38.20->42.65`, IDSW `175->144`. `v2_video_a6()` (`140 IDSW`) & `v2_video_baseline()` retained as rollbacks. | `results/v2/phase5{a,b,c,d,e}*/`, `PHASE_5F_CANDIDATE_E_PROMOTION.md` |

---

## 14. Complete Quantitative Benchmark Tables (Strictly Separated Protocols)

> **Protocol Separation Rule:** Never compare `FRCNN` numbers (`min_det_confidence=0.50` pre-computed detections) against `YOLOX-Nano` (`416x416`, `conf=0.20`) numbers as same-detector baselines.

### Table 14A — MOT17-FRCNN Held-Out Test Split (`MOT17-04-FRCNN` + `MOT17-11-FRCNN`, 1,950 frames, 158 GT IDs)

Sources: `results/test_comparison.json`, `results/heldout_guard_c3_unlim/heldout_results.json`, `results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`, `results/v2/final_candidate_heldout_validation.json`.

| Version / Preset | Sequence | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Trk FPS | E2E FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0 Baseline` (No CMC) | `MOT17-04` (Still) | 47.63 | — | — | 53.66 | 53.71 | 68 | — | — | — | 87.70* | 69.21* |
| `1.0 Baseline` (No CMC) | `MOT17-11` (Moving) | 39.38 | — | — | 41.91 | 56.02 | 74 | — | — | — | 332.28* | 218.81* |
| `1.0 Baseline` (No CMC) | **Combined (`04+11`)** | 46.36 | — | — | 51.66 | 54.09 | 142 | — | — | — | — | — |
| `1.0 + CMC` | `MOT17-04` (Still) | 47.63 | — | — | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | 32.52 | 28.83 |
| `1.0 + CMC` | `MOT17-11` (Moving) | 40.60 | — | — | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 | 51.16 |
| `1.0 + CMC` | **Combined (`04+11`)** | 46.54 | 49.03 | 44.26 | 51.56 | 54.08 | 142 | 181 | 159 | 25,868 | **40.53** | **36.10** |
| `1.0 + Guard c3_unlim` *(Rejected)* | **Combined (`04+11`)** | 46.48 | — | — | 51.50 | 54.27 | 149 | 193 | 209 | 25,704 | 24.95 | 22.12 |
| `2.0` (`TrackerConfig.v2()`) | `MOT17-04` (Still) | 51.91 | 48.74 | 55.41 | 58.49 | 53.86 | 32 | **104** | **17** | 21,892 | 29.91 | 27.06 |
| `2.0` (`TrackerConfig.v2()`) | `MOT17-11` (Moving) | 45.59 | 52.79 | 39.38 | 48.95 | 56.55 | 48 | **63** | 112 | 3,940 | 60.03 | 53.56 |
| `2.0` (`TrackerConfig.v2()`) | **Combined (`04+11`)** | 50.92 | **49.41** | 52.56 | 56.87 | 54.31 | 80 | **167** | 129 | 25,832 | 38.93 | 35.07 |
| **`2.0 + A6 0.65` (`v2_candidate()`)** | `MOT17-04` (Still) | **53.02** | 48.59 | **57.97** | **60.65** | **53.87** | **29** | 105 | 18 | 21,892 | 22.71 | 20.68 |
| **`2.0 + A6 0.65` (`v2_candidate()`)** | `MOT17-11` (Moving) | **52.93** | **53.23** | **52.66** | **57.52** | **56.91** | **31** | **63** | **103** | **3,932** | **75.69** | **66.16** |
| **`2.0 + A6 0.65` (`v2_candidate()`)** | **Combined (`04+11`)** | **53.02** | 49.36 | **57.04** | **60.11** | **54.37** | **60** | 168 | **121** | **25,824** | 33.55 | 30.29 |

*\*`1.0 Baseline` timings come from `test_comparison.json`; `1.0 + CMC` vs `2.0` paired timings come from `heldout_1_0_vs_2_0.json`; `v2_candidate()` timings come from `final_candidate_heldout_validation.json` (where paired `Baseline_v2` experienced transient laptop thermal throttling `14.54` FPS on `04`). Accuracy metrics matched 100% across all runs.*

### Table 14B — MOT17-FRCNN Development Ablation (`MOT17-05 + MOT17-09 + MOT17-10`, 2,016 frames, 216 GT IDs)

Sources: `results/low_conf_*/*.json`, `results/v2/step_*/*.json`, `results/v2/dev_p1_p4_validation/dev_orig_vs_p1_p4.json`, `results/v2/adv_identity_ablation.json`.

| Stage / Variant | Key Configuration Difference | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1.0 No-CMC` | Baseline without CMC | 38.18 | 42.89 | 50.55 | 285 | **423** | 756 | 11,362 | Reference |
| `TG_1_0_cmc` | `1.0` + bidirectional CMC | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 | 1.0 Dev Ref |
| `TG_2_0_fast_cmc` | Step A: `fast_mode=True` CMC | 40.12 | 45.32 | 51.11 | 240 | 443 | 710 | 11,311 | Kept in 2.0 |
| `TG_B_freeze` | Step B: `freeze_size_on_miss=True` (`1s`) | 39.23 | 43.92 | 51.15 | 237 | 442 | 715 | 11,301 | Synergy |
| `TG_D_3s` / `TG_BD_3s` | `3.0s` loss retention alone / `+ freeze` | 39.82 / 39.96 | 44.89 / 44.47 | 50.96 / 51.18 | 256 / 248 | 449 / 447 | 732 / 722 | 11,311 / 11,275 | Needs appearance |
| `TG_split_only` | Active (`<=1`) vs Coasting (`>1`) split | 42.74 | 48.87 | 51.29 | 208 | 432 | 691 | 11,319 | Key driver |
| `TG_C_app_only` (`v=0.15`) | Split + Stage-1b HSV (`1.0s` life) | 42.79 | 50.25 | 51.41 | 203 | 436 | **662** | 11,322 | Strong |
| **`0_Orig_2_0` (`v2()`)** | **Step A+B+C (`v=0.10`)+D (`4.0s`)** | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | **Frozen 2.0 FRCNN** |
| `TrackGuard_2_0_P1_P4` *(9-way `P1–P4`)* | `v2()` + `P1+P2+P3+P4` combined | 44.17 | 51.56 | **51.67** | 204 | 448 | 787 | **11,130** | Rejected (`P2` hurt) |
| `A5_S1a_VetoOnly_060` | `v2()` + Stage-1a A6 veto `0.60` | 46.14 | 54.89 | 51.56 | **170** | 428 | 671 | 11,309 | Runner-up (`-12 IDSW`) |
| **`A6_S1a_VetoOnly_065` (`v2_candidate()`)** | **`v2()` + Stage-1a A6 veto `0.65`** | **46.63** | **55.57** | 51.58 | 173 | **424** | 665 | 11,307 | **Dev & Held-Out Winner** |

*(1.0 Tuning `MOT17-02+05` & Comparison `MOT17-13`: `02+05` went `31.89->32.63 HOTA`, `IDSW 156->151` (`MOT17-05 33.03->35.44`); comparison-only `MOT17-13` went `44.51->45.17 HOTA`, `IDF1 51.53->52.34`, `IDSW 196->190`.)*

### Table 14C — App-Detector `YOLOX-Nano` (`conf = 0.20`, `416x416`) MOT17-Dev (`MOT17-05 + 09 + 10`)

Source: `results/v2/phase5c_low_conf_nsa/phase5c_comparison.json` (shared detector cache `116.624 s` = `17.29 FPS`; GT IDs = `216`, GT pedestrian boxes = `25,081`).

| Variant | Preset / Config | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Trk FPS | E2E FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `v2_video_baseline()` (`P1+P4`, A6 off, NSA off) | 30.34 | 29.19 | 31.71 | 38.20 | 33.88 | 175 | 348 | 1,039 | 15,369 | **31.86** | **11.21** |
| **`B_v2_video_a6`** | `v2_video_a6()` (`P1+P4 + A6 0.65`) | 31.96 | 29.56 | 34.73 | 41.49 | 34.25 | **140** | **330** | 1,025 | 15,327 | 29.41 | 10.89 |
| **`C_v2_video_nsa`** | Unrestricted NSA (`threshold=None`, A6 off) | 30.84 | 29.46 | 32.52 | 38.59 | 33.96 | 187 | 359 | 1,028 | 15,349 | 29.49 | 10.90 |
| **`D_v2_video_a6_nsa`** | `A6 0.65` + unrestricted NSA (`None`) | 32.95 | 29.58 | **36.91** | 42.25 | 34.30 | 150 | 340 | **1,013** | 15,314 | 28.78 | 10.80 |
| **`E_v2_video_a6_low_nsa`** | **`v2_video()` Promoted (`A6 0.65 + NSA < 0.50`)** | **32.99** | **29.67** | 36.87 | **42.65** | **34.33** | 144 | 347 | 1,016 | **15,310** | 29.10 | 10.84 |

Per-sequence `A -> B -> E` highlights (`YOLOX-Nano conf=0.20`):
- **`MOT17-05` (`14 FPS` pan):** `HOTA 33.32 -> 34.39 -> 35.28`, `IDF1 42.76 -> 44.40 -> 46.14`, `IDSW 83 -> 71 -> 74`.
- **`MOT17-09` (Static):** `HOTA 39.72 -> 40.90 -> 40.95`, `IDF1 49.49 -> 54.08 -> 54.26`, `MOTA 51.76 -> 52.53 -> 52.79`.
- **`MOT17-10` (Night moving):** `HOTA 22.86 -> 25.35 -> 27.20`, `IDF1 29.02 -> 32.78 -> 34.04`, `IDSW 35 -> 22 -> 21`. (Standalone detector `IoU >= 0.50` recall `@0.20` was only `31.55%` on dark small-target `MOT17-10` vs `60.71%` / `63.59%` on `05`/`09`.)

### Table 14D — Application-Pipeline Clip Telemetry (Non-GT `process_video()`)

Source: `results/v2/phase5e_app_integration/phase5e_app_results.json` and live Docker `:8081` run (`job_id=3a62a53caab4`). *(Runtime telemetry only; no MOT17 GT applies to `samples/mot17_05_moving_8s.mp4` `112f` or multi-class runs without `gt.txt`.)*

| Clip / Execution Context | Variant | Processing FPS (Time) | Confirmed IDs | Mean Span Complete % | Gaps (`>1f` / Frames) | `low_conf` Matched / Rej | Peak Py RAM |
|---|---|---|---|---:|---|---:|---:|
| `mot17_05_moving_8s.mp4` (`112f`, Host) | `A` / `B` / **`E`** | `26.68` / `26.72` / **`26.05 FPS`** (`4.30s`) | `13` (`8 ped, 4 car, 1 bike`) | `74.05%` | `22 / 209f` | `71 / 345` | `6.74 MB` |
| `mot17_05_moving_8s.mp4` (**Live Docker `:8081` E2E**) | **`E` (`v2_video()`)** | **`32.25 FPS` (`3.47s`)** | **`13` (`8 ped, 4 car, 1 bike`)** | `3.84s` avg (`38.7` hits/ID) | `82/112` CMC OK (`30` fb) | **`71 / 345`** | `—` |
| `MOT17-09-FRCNN-raw.webm` (`525f`, Host App) | `A` / `B` / **`E`** | `27.92` / `27.97` / **`28.72 FPS`** (`18.28s`) | `26` / `29` / **`27`** | `76.45%` / `79.11%` / **`80.71%`** | `76 (1095f)` / `80 (1078f)` / **`73 (1063f)`** | `215 / 1,676` (`E`) | **`9.62 MB`** |

### Table 14E — Workflow Provenance Separation (`Claude + Keep the ID` vs. `Antigravity + TrackGuard AI`)

Confirmed in `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md` and `TRACKGUARD_EXPERIMENT_HISTORY_AND_RESULTS.md`: earlier audit prompts referenced metrics (`MOT17-13 IDSW 63->41`, `MOT17-02 16->17`, `MOT17-11 12->9`, `MOT17-04 26->28`, `YOLOX dev IDSW 112->95`, `version 1.2.0`) belonging to the separate **`Claude + Keep the ID`** workflow (`keepid`), **NOT** `Antigravity + TrackGuard AI`. None of those `keepid` metrics are conflated with TrackGuard AI `2.0` benchmarks.

---

## 15. Threshold & Sensitivity Experiments

All sensitivity sweeps below ran strictly on development splits (`MOT17-05/09/10`, 2,016 frames):

1. **Low-Confidence Floor Sweep (`low_pass_min_iou=0.25`, `results/low_conf_experiment/low_conf_ablation.json`):**
   - `CMC + 0.15`: `HOTA 39.72`, `IDF1 44.47`, `IDSW 250`, `CLR_FP 873`
   - `CMC + 0.20`: `HOTA 39.88`, `IDF1 44.85`, `IDSW 253`, `CLR_FP 840` *(selected `low_det_confidence = 0.20`)*
   - `CMC + 0.25`: `HOTA 39.22`, `IDF1 44.01`, `IDSW 264`, `CLR_FP 821`
2. **Stage-3b IoU Gate Sweep (`low_det_confidence=0.20`, `results/low_conf_iou_ablation/iou_ablation.json`):**
   - `0.25 -> 0.35 -> 0.40`: `HOTA 39.88 -> 39.96 -> 40.25`, `IDF1 44.85 -> 45.13 -> 45.67`, `CLR_FP 840 -> 818 -> 816`, zero tracks spawned (`created=0`). Selected **`0.40`**.
3. **Stage-3b Guard Sweep (`results/low_conf_guard_ablation/guard_ablation.json`):**
   - Tested `(max_consec, max_age_high)` = `(2,0)`, `(3,0)`, `(2,5)`, `(3,8)`. Hard age bounds `5/8` choked `MOT17-10` occlusions (`HOTA 39.73/40.08`). `(3, unlimited)` (`HOTA 40.20`, `IDF1 45.31`, `MOTA 51.13`, `IDSW 253`) killed `MOT17-10 Track 28` ghost survival while keeping `05/09` wins; subsequently rejected on held-out FRCNN (`46.54 -> 46.48`) but adopted for `v2_video()` where detector gaps are frequent.
4. **Stage-1a A6 Appearance Veto Sweep (`results/v2/adv_identity_ablation.json`, FRCNN dev):**
   - `0.50 -> 0.55 -> 0.60 -> 0.65 -> 0.70`: `HOTA 44.84 -> 45.06 -> 46.14 -> 46.63 -> 45.81`; `IDF1 52.92 -> 53.62 -> 54.89 -> 55.57 -> 55.04`; `IDSW 183 -> 180 -> 170 -> 173 -> 181`. Inverted-U peak squarely at **`0.65` (`A6`)** (`0.60` `A5` lowest IDSW `170`, `0.70` `A9` over-vetoed `MOT17-10`).
5. **Phase 5D NSA Threshold Sensitivity (`results/v2/phase5d_nsa_sensitivity/phase5d_sensitivity.json`, `YOLOX-Nano` + `A6=0.65`):**
   - `NSA off (B)`: `HOTA 31.96`, `IDF1 41.49`, `IDSW 140`, `Frag 330`
   - `0.40`: `HOTA 32.21`, `IDF1 42.09`, `IDSW 144`
   - `0.45`: `HOTA 32.97`, `IDF1 42.66`, `IDSW 145`
   - **`0.50` (`E`)**: `HOTA 32.99`, `DetA 29.67`, `AssA 36.87`, `IDF1 42.65`, `MOTA 34.33`, `IDSW 144`, `Frag 347`
   - `0.55`: `HOTA 32.99`, `IDF1 42.65`, `MOTA 34.33`, `IDSW 143`, `Frag 345`
   - `0.60`: `HOTA 33.34`, `IDF1 43.45`, `MOTA 34.35`, `IDSW 148` *(crossing above `min_det_confidence=0.50` degraded both daytime sequences' IDSW)*.
   - **Plateau Finding:** `[0.45, 0.55]` is remarkably stable (`32.97–32.99 HOTA`); **`0.50`** aligns non-arbitrarily with `AssociationConfig.min_det_confidence = 0.50`.

---

## 16. Dataset, Sequence Split & Scientific Integrity Audit

- **Source:** Official `MOT17/train` release (`MOT17Labels.zip` + `-FRCNN-raw.webm` preview videos) scored locally with `third_party/TrackEval`. All `coord_scale` mappings are exact (`(1.0, 1.0)` on `640x480` `MOT17-05`; `(2.0, 2.0)` on `960x540` webms vs `1920x1080` GT for `02, 04, 09, 10, 11, 13`).
- **Pre-Tuning Commitment (`experiments/sequence_split.md`, committed in `dc9bdb3`):**
  - *Original 1.0 Tuning (`1,437` frames):* `MOT17-02-FRCNN` (Still, 30 FPS) + `MOT17-05-FRCNN` (Moving pan, 14 FPS).
  - *Original Frozen Test (`1,950` frames):* `MOT17-04-FRCNN` (Still crowd, 30 FPS, 83 GT IDs) + `MOT17-11-FRCNN` (Moving corridor, 30 FPS, 75 GT IDs).
  - *Extended Development Set (`2,016` frames):* `MOT17-05-FRCNN`, `MOT17-09-FRCNN` (Static, 30 FPS), `MOT17-10-FRCNN` (Moving night, 30 FPS) — keeping `04/11` excluded from parameter sweeps.
  - *Comparison-Only:* `MOT17-13-FRCNN` (`750` frames, bus top-deck camera, executed once in `1.0`).
- **Honest Contamination & Leakage Audit (verified from `TRACKGUARD_SCIENTIFIC_INTEGRITY_AUDIT.md`):**
  - **What stayed strictly clean:** Zero numeric hyperparameters were ever fitted or swept on `MOT17-04` or `MOT17-11`, and the negative `guard_c3_unlim` result was reported honestly without re-tuning.
  - **Where indirect structural feedback occurred:** `MOT17-04` and `MOT17-11` were executed **4 times** across project milestones (`1.0`, `guard_c3_unlim`, `2.0`, `A6`), and failure inspection after Round 1 (`MOT17-11 GT 13` 54-frame gap) and Round 3 (`MOT17-04 GT 85` and `MOT17-11 GT 14` Stage-1a swaps) helped motivate extending retention to `4.0s` and adding Stage-1a appearance vetoing (`A6`). Consequently, **`MOT17-04` and `MOT17-11` are partially exposed legacy validation-test sequences, not untouched blind test data**. Truly unbiased generalization claims would require unseen MOTChallenge `test` server submission, `MOT20`, or `DanceTrack`.

---

## 17. Held-Out Validation Analysis (`1.0` vs. `2.0 v2()` vs. `v2_candidate()`)

Across `MOT17-04-FRCNN` + `MOT17-11-FRCNN` (`1,950` frames, `56,993` GT boxes, `158` GT IDs):
- **`1.0` $\rightarrow$ `2.0 v2()`:** `HOTA 46.54 -> 50.92` (`+9.41%`), `IDF1 51.56 -> 56.87` (`+10.30%`), `AssA 44.26 -> 52.56` (`+18.75%`), `MOTA 54.08 -> 54.31` (`+0.43%`), `IDSW 142 -> 80` (`-43.66%`), `Frag 181 -> 167` (`-7.73%`), `FP 159 -> 129` (`-18.87%`), `FN 25,868 -> 25,832` (`-0.14%`). Fast CMC sped up moving `MOT17-11` (`56.87 -> 60.03` Trk FPS), while dense 28k-box HSV extraction slightly slowed static `MOT17-04` (`32.52 -> 29.91` Trk FPS).
- **`2.0 v2()` $\rightarrow$ `2.0 v2_candidate()` (`A6 = 0.65`):** `HOTA 50.92 -> 53.02` (`+4.12%`), `AssA 52.56 -> 57.04` (`+8.52%`), `IDF1 56.87 -> 60.11` (`+5.70%`), `MOTA 54.31 -> 54.37`, `IDSW 80 -> 60` (`-25.00%`; `-57.75%` vs `1.0`), `Frag 167 -> 168` (`+1`), `FP 129 -> 121`, `FN 25,832 -> 25,824`. Moving `MOT17-11` surged `+7.34 HOTA` (`45.59 -> 52.93`) and `+8.57 IDF1` (`48.95 -> 57.52`), reducing switches `48 -> 31` (`-35.42%`).

---

## 18. Candidate E (`TrackerConfig.v2_video()`) Held-Out Validation Status

> **Explicit Forensic Disclosure:** **Candidate E (`TrackerConfig.v2_video()`: `P1 + P4 + A6 0.65 + NSA < 0.50`) has NEVER been evaluated on held-out `MOT17-04-FRCNN` or `MOT17-11-FRCNN` (neither under `-FRCNN` detections nor under `YOLOX-Nano`).**

1. **Direct Filesystem Proof:** Scanning every non-cache JSON under `results/` confirms that the only runs on `MOT17-04-FRCNN` and `MOT17-11-FRCNN` are:
   - `results/test_comparison.json` (`1.0 Baseline` vs `1.0 CMC`)
   - `results/heldout_guard_c3_unlim/heldout_results.json` (`1.0 CMC` vs `1.0 + Guard c3_unlim`)
   - `results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json` (`1.0 CMC` vs `2.0 v2()`)
   - `results/v2/final_candidate_heldout_validation.json` (`2.0 v2()` vs `v2_candidate()`)
2. **Why `scripts/eval_yolox_dev.py` Blocks Held-Out Sequences:** `validate_dev_sequences()` explicitly raises `ValueError` for any sequence outside `MOT17-05`, `09`, and `10`. This was deliberate in Phases 5A–5F to avoid overfitting or re-exposing `MOT17-04`/`11` during `YOLOX-Nano` + NSA threshold selection.
3. **Implication for Reviewers:**
   - What IS directly benchmarked for **Candidate E (`v2_video()`)**: `MOT17-05 + 09 + 10` under `YOLOX-Nano conf=0.20` (`32.99 HOTA`, `42.65 IDF1`, `34.33 MOTA`, `144 IDSW`) + Phase 5D NSA `[0.40..0.60]` plateau + Phase 5E application telemetry on `mot17_05_moving_8s.mp4` and `MOT17-09-FRCNN-raw.webm` (`80.71%` span completeness) + live Docker `:8081` smoke test.
   - What is **extrapolated/inferred unless tested separately**: how Candidate E performs specifically on held-out `MOT17-04` and `MOT17-11` with `YOLOX-Nano`, especially given that `P1` (`guard_c3_unlim`) historically regressed `-0.54 HOTA` on `MOT17-11-FRCNN` (though `-FRCNN` detections differ from `YOLOX-Nano` detections). **Never represent `53.02 HOTA / 60 IDSW` (`v2_candidate()` FRCNN) or `50.92 HOTA` (`v2()` FRCNN) as Candidate E (`v2_video()`) numbers.**

---

## 19. Three GT-Verified ID-Switch Case Studies & Visual Evidence

Source: `evidence/id_switch_summary.md` (`1–75`) and visually verified PNGs in `evidence/id_switch_examples/` (yellow = GT, green = ID before switch, red = ID after switch).

| Case | Sequence & Config | GT & Switch | Gap & Status | Exact Root Cause Verified | Remediation Effect |
|---|---|---|---|---|---|
| **Case 1** (`case1_mot17_04_gt85_id19_to_31.png`) | `MOT17-04-FRCNN` (Still, `v2()`) | `GT 85`: `ID 19` (`F36`) $\rightarrow$ `ID 31` (`F53`) | `17f` (`0.57s < 4.0s`, **active switch**) | `ID 19` overlapped `GT 89` during `GT 85`'s crossing dip (`IoU 0.19->0.13`); Stage 1a pure geometry kept `ID 19` (`tsu=0`) on `GT 89` (`IoU 0.89`), never triggering Stage-1b appearance check. | `A6 = 0.65` cuts `MOT17-04` IDSW `32 -> 29` (`v2_candidate()`). |
| **Case 2** (`case2_mot17_11_gt14_id10_to_24.png`) | `MOT17-11-FRCNN` (Moving, `v2()`) | `GT 14` (white shirt): `ID 10` (`F314`) $\rightarrow$ `ID 24` (`F338`) | `24f` (`0.80s < 4.0s`, **active switch**) | Fast CMC worked (`180` inliers, `0.236 px`), but `GT 14` dropped `< 0.50` while dark-clothed `GT 25` crossed; Stage 1a transferred `ID 10` to `GT 25` (`IoU 0.94`), leaving `GT 14` (`app_sim=0.902`) to birth `ID 24`. | `A6 = 0.65` blocks contrasting white->dark Stage-1a transfer, cutting `MOT17-11` IDSW `48 -> 31` (`-35.4%`). |
| **Case 3** (`case3_mot17_05_gt36_id22_to_24.png`) | `MOT17-05-FRCNN` (Moving, `v2_video_baseline()` / `6_P1_plus_P4`) | `GT 36` (pink/white): `ID 22` (`F305`) $\rightarrow$ `ID 24` (`F311`) | `6f` (`0.43s`, `lost_seconds == 0.0`, **active switch**) | At `F306`, `GT 36` had an accurate `0.79`-IoU detection in `[0.20, 0.50)`, **but** Stage 1a runs before Stage 3b (`P1`), letting neighbor `GT 33` (`>= 0.50`, `IoU 0.82`) hijack `ID 22` before `P1` executed. | Directly motivated promoting `A6 = 0.65` into Candidate E (`v2_video()`), cutting `YOLOX-Nano` dev IDSW `175 -> 144`. |

- *Non-GT Application Observation (`evidence/id_switch_summary.md:73–75`):* On `pexels_13s.mp4` (`401f`, `30 FPS`, `YOLOX-Nano`), `P1+P4` cut short tracks `<10 hits` `7 -> 1`, gaps `126 -> 73`, and eliminated `6/10` visual handoffs (4 remained during `> 1.5–4.0s` full occlusions / velocity drift without P3).
- *Historical 1.0 Panels:* Also preserved in `results/id_switches/` (`MOT17-02 GT 62`, `MOT17-05 GT 117`, `MOT17-11 GT 13`).

---

## 20. Frontend Application Audit ("Deep Space Precision Observatory")

Built cleanly in React 18.3.1 + TypeScript 5.6.3 + Vite 5.4.11 (`frontend/package.json`) with **zero** third-party UI/chart/icon libraries (`11` custom components + `Icons.tsx` `862` lines + CSS custom properties in `index.css` `#060a13`, `#0c1322`, `#121c30`, `#1a2740`, `#0ea5e9`, `#22d3ee`).
- **Workspace Routing & Live Health (`TopNav.tsx`, `ArchitectureView.tsx`):** Sticky top bar switching between `Tracking Workspace` and `Pipeline & Engine Architecture` (showing all 7 Candidate E stages + live `/health` JSON telemetry + `mode="cmc"|"baseline"` notes), collapsing into a mobile drawer `<= 960 px`.
- **Upload Studio (`UploadStudio.tsx`):** Drag-and-drop & keyboard upload (`.mp4,.webm,.avi,.mov,.mkv,.m4v`, `<= 100 MB`, client duration check `<= 20.25s`), codec-tolerant non-blocking `metadata_unavailable` warning when browser can't preview AVI/HEVC, `GET /samples` card grid with retry/run-immediate, CMC vs No-CMC cards, and **read-only** Candidate E display (`A6=0.65`, `NSA<0.50`, `YOLOX 0.20`) with zero banned P1–P4 user toggles.
- **Async Progress (`ProcessingTracker.tsx`, `App.tsx`):** Non-overlapping recursive `500 ms` `setTimeout` polling across `Queued -> Detection & Tracking -> Encoding -> Completed` with wall-clock elapsed timer.
- **Results Showcase (`VideoResultsStage.tsx`):** `Annotated Hero` default + optional loop-free `Side-by-Side Sync` comparison (`syncingRef` + `0.18s` drift tolerance), `0.5x–2x` speed, scrub bar, fullscreen, and MP4 blob download (`trackguard_{job_id}_{mode}.mp4`).
- **Analytics & Sync (`AnalyticsWorkbench.tsx`, `AnalyticsCharts.tsx`, `IdentityRegistry.tsx`, `TrajectoryViewer.tsx`, `SelectedTrackPanel.tsx`):** 6 KPI cards (`Confirmed Identities`, `CPU Throughput`, `Processed Frames`, `Average Track Span`, `CMC Stabilization`, `Low-Conf Recovery`), clickable `CategoryBreakdownChart`, gap-accurate `TrackPresenceTimeline` (using `getObservedFrameIntervals()` from `trackUtils.ts` so missed gaps appear dashed rather than solid), 7-column sortable/searchable `IdentityRegistry` with client **JSON/CSV export**, 1x–4x zoomable/pannable SVG `TrajectoryViewer`, and synchronized `SelectedTrackPanel` displaying net displacement & path length in px.
- **Verified Frontend Nuances:** `App.tsx` holds `job`, `selectedTrackId`, `classFilter`, and `searchQuery` cleanly; notice `UploadStudio` `mode="baseline"` still correctly describes both `mode="cmc"` and `mode="baseline"` as running Candidate E (`CMC ENABLED` vs `NO CMC`). `tsc --noEmit` returned `0` errors in this session.

---

## 21. Backend & Async Video Processing Pipeline Audit

Files: `backend/app/main.py` (`1–225`), `backend/app/job_manager.py` (`1–158`), `trackguard/video/processor.py` (`1–306`).

1. **Startup & Upload Guards (`main.py`):** Pre-initializes `JobManager` + `YOLOXOnnxDetector(MODEL_PATH, conf_threshold=0.20)` during FastAPI lifespan (`_init_services`). Enforces `MAX_UPLOAD_BYTES = 100 * 1024 * 1024` during streamed chunk writes (`HTTP 413` + immediate unlink), plus `mode in {"cmc", "baseline"}` (`HTTP 400`).
2. **Authoritative Server Validation (`validate_video_file`, `processor.py:42–96`):** Checks extension against `ALLOWED_VIDEO_EXTENSIONS`, `size > 0`, `cv2.VideoCapture.isOpened()`, decodes at least frame 1, falls back to manual frame counting if metadata `frame_count <= 0`, and enforces `duration_sec <= 20.25`. Rejections trigger `HTTP 400` with detailed message and temp upload deletion.
3. **Worker Execution (`JobManager`, `processor.py:194–306`):** `ThreadPoolExecutor(max_workers=2)` updates `TrackJob` fields under `threading.Lock` (`1% -> 95% -> 97% encoding -> 100% completed`), setting `tracker_cfg = tracker_config or TrackerConfig.v2_video()` with `cmc.enabled = use_cmc`. Writes annotated overlays to `_raw.mp4`, then attempts `_transcode_browser_mp4()` via `ffmpeg -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -movflags +faststart` (`180s` timeout, clean fallback to raw `.mp4` if `ffmpeg` absent on Windows host).
4. **Verified Backend Caveats:**
   - `_jobs` is volatile in-process RAM (`backend/app/job_manager.py:55`); container restarts lose job lookup metadata (`GET /track/{id}` -> `404`), and `backend/storage/{uploads,outputs}/` have no TTL/FIFO cleanup.
   - `validate_video_file` trusts `CAP_PROP_FRAME_COUNT` when `> 0`; malformed container headers underreporting frame count could bypass pre-check.
   - Only `tracker.step(..., dt=1.0)` is used (variable-FPS timestamps are not fed as Kalman `dt`, though `frame_dt_sec = 1.0/fps` drives `lost_seconds`).

---

## 22. REST API Contract Specification & Live Schema Audit

Live response verified from `http://localhost:8081/health` in this session:
```json
{"status":"ready","ready":true,"version":"2.0.0","tracker":"TrackGuardTracker","tracker_mode":"v2_video_cmc_appearance_p1_p4_a6_low_nsa","detector":"yolox_nano_onnx","detector_backend":"onnxruntime"}
```

| Endpoint | Method | Request | Response / Codes | Verified Live Behavior |
|---|---|---|---|---|
| `/health` | `GET` | — | `200` (`503` if `!ready`), exact JSON above | Verified on `:8081` & `pytest` |
| `/track` | `POST` | Multipart `file` + `mode` (`cmc` \| `baseline`) | `202` (`TrackJob`), `400`, `413`, `422` | Verified invalid `400` + valid `202` |
| `/track/{job_id}` | `GET` | Path `job_id` | `200` (`status`, `progress`, `processed_frames`, `total_frames`, `created_at`, `completed_at`, `original_video_url`, `annotated_video_url`, `metadata`, `tracks[]`), `404` | Verified live (`job_id=3a62a53caab4`: `stage1a_refuse_thresh=0.65`, `use_nsa_conf=true`, `nsa_conf_threshold=0.5`, `low_conf_matched=71`, `low_conf_rejected=345`, `13` tracks) |
| `/track/{job_id}/video` | `GET` | Path `job_id` | `200 video/mp4` (`ftyp` H.264), `404`, `409` if incomplete | Verified `1,147,188 B` MP4 in Docker `:8081` |
| `/track/{job_id}/input` | `GET` | Path `job_id` | `200 video/*`, `404` | Verified original stream for Side-by-Side |
| `/samples` | `GET` | — | `200` `{ "samples": [{ "name", "size_bytes" }] }` | Lists `mot17_05_moving_8s.mp4` (`4,201,473 B`) |
| `/track/sample/{name}` | `POST` | Query `mode` (`cmc` \| `baseline`) | `202` (`TrackJob`), `400`, `404` | Verified E2E launch & completion |

---

## 23. Docker Compose, Nginx Gateway & Packaging Audit

- **Orchestration (`docker-compose.yml`):** Defines 3 CPU-only services (`tracker`, `frontend`, `gateway`) with container names `trackguard2-{tracker,frontend,gateway}` and `restart: unless-stopped`. `gateway` depends on `tracker: condition: service_healthy` (curl healthcheck every `15s`, `start_period=15s`) and `frontend: service_started`, publishing **`0.0.0.0:8081->80/tcp`**.
- **Build Hygiene (`.dockerignore` + `Dockerfile`s):** Excludes `.git/`, `data/`, `third_party/`, `models/`, `results/`, `docs/`, `tests/`, `frontend/node_modules/`, shrinking tracker context to ~`43–56 kB`; `backend/Dockerfile` (`python:3.12-slim`) installs `ffmpeg`, `libglib2.0-0`, `libgomp1`, `curl`, `requirements.txt`, and pre-fetches `/app/models/yolox_nano.onnx` at image build time (zero runtime internet dependency); `frontend/Dockerfile` uses `node:22-alpine` + `npm ci --no-audit --no-fund` + `npm run build`, served via `nginx:1.27-alpine`.
- **Nginx Gateway (`gateway/nginx.conf`):** `client_max_body_size 110M`, `/track` `proxy_read_timeout 180s` & `proxy_buffering off`, routing `/`, `/health`, `/track`, `/samples`, `/docs` cleanly on a single origin.
- **Current Verified Live Stack:** Checked `docker compose ps` in this session: all 3 `trackguard2-*` containers `Up` (`tracker` `healthy`).

---

## 24. Automated Test Suite & Verification Audit

Verified directly via `pytest -v` in this session: **`49 passed, 1 warning in 6.57s`** (`StarletteDeprecationWarning` from `fastapi/testclient.py` external dependency; `0` failed, `0` skipped).

| Test File | Tests | Scope Verified |
|---|---:|---|
| `tests/test_tracker.py` | **9** | Geometry round-trips, center distances, time-aware KF, gating & Hungarian, confirmation/deletion, tentative fast expiry, NSA covariance scaling + non-finite stability (`NaN, ±inf, <0`), NSA threshold `0.50` boundary, preset opt-in flags (`use_nsa_conf=True` in `v2_video()` only) |
| `tests/test_cmc.py` | **5** | Synthetic affine shift + `coord_scale`, featureless frame fallback, excessive-jump fallback, pan ID preservation, Phase 3A `cmc.reset()` clearing all 4 cached buffers |
| `tests/test_low_conf_association.py` | **5** | Stage-3b strict IoU reconnect, zero new tracks created, tentative isolation, one-to-one exclusion, disabled parity |
| `tests/test_low_conf_guard.py` | **5** | `max_consecutive` cap + `reset_time_since_update=False`, high-conf reset, expiration at `max_age`, recency window cutoff, disabled guard parity |
| `tests/test_v2_improvements.py` | **10** | Fast CMC reuse/skip, `freeze_size_on_miss`, seconds-based `max_lost_seconds` across FPS, HSV clothing veto/rescue, preset isolation (`TrackerConfig()` = `1.0`), `P2` tiebreak, guarded low-conf `v2`, `P3` damping, `P4` duplicate suppression without blocking new people, `A6` Stage-1a crossing hijack veto |
| `tests/test_class_aware.py` | **5** | `per_class_nms`, `YOLOXOnnxDetector` empty/overlapping classes, cross-class rejection across `1a/1b/3b`, concurrent `person`+`bicycle` tracking without P4 suppression, MOT17 `class_id=1` parity |
| `tests/test_eval_yolox_dev.py` | **4** | `eval_yolox_dev.py` blocking `MOT17-04`/`11`, preset isolation, box scaling/clipping, distractor-excluded detector evaluation math |
| `tests/test_api_and_video.py` | **6** | `/health`, `400` validation rejections (empty, `.txt`, corrupt, `25s`), real sample E2E (`mot17_05_moving_8s.mp4`), default `process_video` uses Candidate E `v2_video()`, explicit `tracker_config` rollback (`v2_video_baseline`/`v2_video_a6`), `.dockerignore`/`npm ci`/Nginx routing |

- *Test Coverage Gaps Remaining:* `> 100 MB` HTTP `413` streaming rejection (inspected only), forged-header frame-count bypasses, `ffmpeg` binary timeout fallback path, and concurrent 2-worker stress load remain untested in automated `pytest`.

---

## 25. Performance, Throughput & Resource Profiling Audit

- **CPU Throughput Overview:**
  - `MOT17-FRCNN` Held-Out (`heldout_1_0_vs_2_0.json`): TrackGuard `2.0 v2()` ran at **`38.93` Tracker FPS (`35.07` E2E FPS)** combined (`29.91 FPS` on 28k-det `MOT17-04` vs `60.03 FPS` on `MOT17-11`).
  - `v2_candidate()` (`A6 = 0.65`): adds only one `[N_active x M]` matrix dot product over already-extracted `det_hists` (`< 0.1 ms/frame`); measured `33.55` Trk / `30.29` E2E FPS (`22.71` on `04`, `75.69` on `11`).
  - `YOLOX-Nano` MOT17-Dev (`phase5c_comparison.json`): Detector (`17.29 FPS`, `116.62s` for `2,016` frames) dominates Candidate E runtime; Tracker `29.10 FPS` $\implies$ combined **`10.84` E2E FPS** (at `1920x1080` GT / `960x540` `09/10` + `640x480` `05`, extracting 72D HSV crops on sequence frames).
  - Live `mot17_05_moving_8s.mp4` (`640x480`, `112` frames, Docker `:8081` Candidate E): **`32.25 FPS` (`3.47 s` end-to-end including MP4 transcode)**; `MOT17-09` `525f` host app clip: **`28.72 FPS`** (`9.62 MB` peak Python traced memory via `tracemalloc`).
- **Key Bottlenecks Observed:** (1) `YOLOXOnnxDetector` single-frame CPU ONNX runtime (~`42–70 ms/frame`); (2) unconditional HSV histogram cropping (`tracker.py:155`) across every high-conf box on dense crowds (`MOT17-04`); (3) dense quadratic `O(NM)` matrix builds & `O(N^3)` Hungarian overhead above `~200–500` targets.

---

## 26. Documentation & Artifact Consistency Audit

| Document / Artifact | Current Alignment Status | Specific Forensic Observations |
|---|---|---|
| `README.md` | **Synchronized & Accurate** | Accurately documents Candidate E (`v2_video()`), `49` tests, `:8081`, separate FRCNN (`50.92` / `53.02`) & YOLOX-dev (`32.99`) tables, Phase 3B, ID-switch summary links, and AI attribution (§12). |
| `docs/scaling_answers.md` | **Verified Compliant** | Word counts `165 / 158 / 154 / 175 / 175 <= 200`, accurately distinguishes `2.0` capabilities vs proposed multi-camera work. |
| `docs/walkthrough_script.md` | **Synchronized (Video Pending)** | Updated for `:8081`, Candidate E, `49` tests, Phase 7 UI, separated FRCNN vs YOLOX metrics, `evidence/`. |
| `evidence/id_switch_summary.md` | **Verified Accurate** | Explicitly labels Cases 1–3 (`v2()` / `v2_video_baseline()`), remediation notes (`a8950c7`), and non-GT Section 4 status cleanly. |
| `experiments/sequence_split.md` | **Verified Frozen Since `dc9bdb3`** | Never edited since initial commit. |
| `docs/SUBMISSION_READINESS_REPORT.md`, `final_readiness_report.md` | **Synchronized** | Reflect `cae5103` & `a8950c7` live Docker E2E & sterile fresh-clone pass. |
| `docs/FINAL_VERIFICATION_REPORT.md` | **Archived `1.0` History (Labeled)** | Explicitly carries `Historical 1.0 Archive` header notice pointing to `SUBMISSION_READINESS_REPORT.md` (`:8081`). |
| `docs/research_audit/` & Root Legacy Reviews | **Minor Internal Staleness Flag** | Earlier Phase 2–4 & `TRACKGUARD_*` audit files (`TRACKGUARD_MASTER_HANDOVER.md`, `TRACKGUARD_CURRENT_ARCHITECTURE.md`, `PHASE_6_*.md`) were frozen as historical milestone snapshots *before* Phase 5/7 completion; likewise root [`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`](../WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md) (originally added in `56190da` and updated to document `Claude + Keep the ID` vs. `Antigravity + TrackGuard AI`) & `TRACKGUARD_AI_COMPLETE_REVIEW.md` (`ae06ce2`) pre-date Phase 3/5/7 (`README.md` / `PHASE_5F` / `PHASE_7_FINAL` are the current authoritative snapshots). Also note `results/v2/dev_p1_p4_validation/` has subfolder `TrackGuard_2_0_P1_P4` which actually ran `P1+P2+P3+P4` (`44.17`), not `P1+P4` (`44.72`). |

---

## 27. Complete RSKD Assignment Compliance Checklist

| Check | Status | Proof Source |
|---|---|---|
| Single-command `docker compose up --build` (gateway + backend + frontend) | **PASS** | `docker-compose.yml` (`:8081`), live `docker compose ps` (`trackguard2-*` Up/healthy) |
| Exact API routes `/track`, `/track/{job_id}`, `/health` (+ `/video`, `/samples`) | **PASS** | `backend/app/main.py`, live `:8081/health`, `pytest` (`test_api_and_video.py`) |
| Invalid input handling (`<= 20s`, empty, corrupt, non-video, `<= 100 MB`) | **PASS** | `validate_video_file()`, `UploadStudio.tsx`, `test_invalid_video_inputs_return_clear_errors` |
| Bundled sample clips + fresh-clone no-manual-fix execution | **PASS** | `samples/mot17_05_moving_8s.mp4`, sterile `D:\temp\tg_fresh_clone` check (`49/49` pytest + `vite build`) |
| Custom from-scratch tracker + Kalman + association + lifecycle + Version B CMC | **PASS** | `trackguard/tracker/{kalman,association,cmc,appearance,geometry,track,tracker}.py` |
| Pre-committed MOT17 split (`2` tuning, `2` test, moving camera in each) | **PASS** | `experiments/sequence_split.md` (`dc9bdb3`, before tuning `fe492b4`) |
| TrackEval HOTA, IDF1, MOTA, IDSW + 4-row table + computer specs | **PASS** | `README.md`, `results/test_comparison.json`, `heldout_1_0_vs_2_0.json`, `final_candidate_heldout_validation.json` |
| 3 genuine ID-switch analyses with before/after visuals & root causes | **PASS** | `evidence/id_switch_summary.md` + 3 PNGs in `evidence/id_switch_examples/` |
| 5 scaling answers (`<= 200` words each) | **PASS** | `docs/scaling_answers.md` (`165 / 158 / 154 / 175 / 175` words) |
| Automated unit + integration tests + real Git history + AI disclosure | **PASS** | `49/49 passed in 6.57s`, `13` commits (`dc9bdb3`->`a8950c7`), `README.md` §12 |
| **5–8 minute recorded walkthrough video + public/unlisted share link** | **PENDING USER ACTION** | Script ready in `docs/walkthrough_script.md`; recording does not yet exist on disk (`10` pts) |
| *Optional Submission Question:* Candidate E held-out run & `8081` vs `8080` host port | **DISCLOSED** | Intentionally documented (`v2_video()` has MOT17-dev YOLOX `05/09/10` eval, no held-out `04/11`; port `8081` matches `README.md`) |

---

## 28. Remaining Work & Submission Critical Path

1. **[Mandatory — 10 Rubric Points] Record & Upload 5–8 Minute Walkthrough Video:** Follow `docs/walkthrough_script.md` (`~6:30` script covering `docker compose up`, invalid/sample upload on `:8081`, playback/analytics, tracker source code, separated FRCNN + YOLOX tables, `evidence/` 3 switches, AI attribution, and limitations) and attach unlisted shareable link to the RSKD form.
2. **[Verified After Audit] Public GitHub Access & Default Branch (`trackguard-2.0`):** `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git` is `public` with `default_branch: trackguard-2.0` (renamed from the earlier `TrackGuard-AI-2.0-Copy` mirror), so both `git clone https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git` and `git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git` land directly on TrackGuard AI 2.0 rather than `main` (`1.0`).
3. **[Intentional Decision] Submission Host Port (`8081` vs `8080`):** Currently `docker-compose.yml`, `README.md`, and `walkthrough_script.md` consistently state `http://localhost:8081` to coexist with `TrackGuard 1.0` on `:8080`. Safe if clearly noted; mention both `:8081` (for coexistence) cleanly during walkthrough.
4. **[Deferred Post-Submission / Review Call Prep] Held-Out Confirmation of `v2_video()` & Engineering Hardening:** Be ready in the 45-min review call (per `RSKD_Labs_Internship_JDs_Amrita_2027.pdf`) to explain why Candidate E has MOT17-dev `YOLOX-Nano` metrics rather than MOT17-held-out numbers, and be prepared to live-code improvements (e.g., `job.json` persistence, dynamic `dt`, selective ONNX ReID, or spatial grid matching).

---

## 29. Known Architectural Risks, Failure Modes & Limitations

1. **Similar-Clothing Crowds (`60` Residual `A6` Held-Out IDSW):** Dual-region 72-D HSV histograms lack spatial semantic discriminative power when multiple pedestrians wear dark coats (`sim > 0.85`). Stage-1b `Pass B` showed `46/70` wrong transitions on dev sequences for this reason.
2. **Global 4-DOF Planar Affine CMC vs. 3D Depth Parallax (`MOT17-11`):** Partial affine `(tx, ty, theta, s)` cannot model radial depth-dependent foreground parallax during forward walking, nor are coasting/un-detected pedestrians masked out of Shi-Tomasi selection (`tracker.py:173`).
3. **Nominal `dt = 1.0` in Kalman Prediction (`processor.py:249`):** `BoxKalmanFilter` assumes constant inter-frame interval `dt=1.0`, under-predicting movement across variable/dropped frames (`2–15 FPS` erratic feeds) even though `lost_seconds` scales correctly with `1/fps`.
4. **In-Memory `JobManager` Volatility & Unbounded Storage (`job_manager.py:55`):** Container restart clears `_jobs` (`GET /track/{id}` returns `404`), while `backend/storage/{uploads,outputs}/` retain `.mp4` files with no automated pruning.
5. **`YOLOX-Nano 416x416` Small-Target Ceiling (`MOT17-10` Recall `31.55%`):** Ultra-light CPU `YOLOX-Nano` misses dark/small distant targets in night/dense crowds, limiting raw `DetA` (`17.95` on `MOT17-10`) relative to heavy two-stage FRCNN detections.
6. **Multi-Round Held-Out Exposure (`MOT17-04/11`):** Four milestone runs + diagnostic inspection reduce strict blindness of `04/11`.
7. **Missing Direct `v2_video()` Held-Out Validation:** Candidate E combines `P1 + P4 + A6 + NSA<0.50`, whereas `P1` regressed `-0.54 HOTA` on `MOT17-11-FRCNN` earlier (`results/heldout_guard_c3_unlim`). Whether `A6 + NSA` fully offsets `P1`'s false-positive risk on unseen sequences under `YOLOX-Nano` remains inferred from `MOT17-dev` (`05/09/10`) rather than directly measured on held-out sequences.
8. **Legacy Snapshot Clutter in Root/`docs/research_audit/`:** Having older `1.0` / pre-Phase-5 / pre-Phase-7 review docs alongside updated docs risks confusing a fast reader who opens `TRACKGUARD_AI_COMPLETE_REVIEW.md` or `TRACKGUARD_CURRENT_ARCHITECTURE.md` instead of `README.md` or this forensic handover.

---

## 30. Independent Reviewer Technical Handover Package for Claude

**For Claude (Independent Technical Reviewer):** Below is a self-contained executive briefing so you can audit TrackGuard AI 2.0 critically without seeing prior chat sessions:

- **What System Exists:** A custom, CPU-only multi-object tracker (`trackguard/tracker/`) packaged inside a 3-container Docker Compose app (`nginx:1.27` gateway `:8081` $\rightarrow$ `FastAPI` `/track` backend with `YOLOX-Nano` ONNX `@ 0.20` + `React 18/TS` Phase 7 UI).
- **Important Naming/Preset Traps to Avoid:**
  - `TrackerConfig()` = `1.0` baseline (no CMC unless `CMCConfig(enabled=True)`).
  - `TrackerConfig.v2()` = **MOT17-FRCNN benchmark baseline** (`50.92` held-out HOTA, `80` IDSW). Does **NOT** run P1, P4, A6, or NSA.
  - `TrackerConfig.v2_candidate()` = **`v2()` + `A6 (stage1a_refuse_thresh=0.65)`** (`53.02` held-out HOTA, `60` IDSW under FRCNN). Still **NOT** Candidate E.
  - `TrackerConfig.v2_video()` = **Promoted Application Default ("Candidate E")** used by `/track`: `P1` guarded low-conf `[0.20, 0.50)` (`IoU>=0.40, consec<3, reset_tsu=False`) + `P4` Step-4 dup suppression (`dup_iou=0.38`) + `A6 (0.65)` + `NSA (< 0.50)` + `fast CMC` + `HSV` + `freeze_size` + `4.0s` loss retention + Phase 3B `enforce_class_match=True`. Benchmarked on MOT17-dev `YOLOX-Nano` (`32.99 HOTA / 42.65 IDF1 / 144 IDSW`), **NOT** held-out `MOT17-04/11`.
  - Keep `Claude + Keep the ID` metrics (`IDSW 63->41`, `112->95`, `v1.1.0`) separated in `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md` — those belong to the `keepid` workflow, not `trackguard`.

### 15 Critical Evaluation & Challenge Questions for Claude to Answer

1. **Scientific Validity of Candidate E Promotion Without Held-Out Validation:** Candidate E (`v2_video()`) combines `P1+P4+A6+NSA<0.50` based on `YOLOX-Nano` MOT17-dev (`05/09/10`), yet earlier guarded `P1` (`guard_c3_unlim`) regressed `-0.54 HOTA` on held-out `MOT17-11-FRCNN`. How high is the risk that `P1` still adds false positives/switches on unseen moving-camera `YOLOX-Nano` clips despite `A6+NSA`, and should a single blind `YOLOX-Nano` evaluation be run on `MOT17-04/11` or an external dataset (`DanceTrack`/`MOT20`)?
2. **Threshold Selection Bias Across 4 Held-Out Rounds:** `MOT17-04` and `11` saw 4 milestone runs (`1.0`, `guard_c3`, `v2()`, `v2_candidate()`), plus `MOT17-04 GT 85` and `MOT17-11 GT 14` failure case studies before selecting `A6` (`0.65`). How severely does indirect structural feedback compromise the "held-out" status of `53.02` HOTA?
3. **Hard Stage-1a Veto (`0.65`) vs. Calibrated Hybrid Cost + Mahalanobis Gating:** Why did `A6` hard veto (`0.65`) beat `A1` (`0.25` soft penalty) on `MOT17-dev`, yet still cause `+26 FN` on dark `MOT17-10`? What exact algorithmic fix (e.g., adaptive low-light V-channel invariance, `IoU`-conditioned veto floor, or Kalman Mahalanobis distance gating) eliminates that night-scene FN bump?
4. **Stage-1b `Pass B` Precision Paradox:** Diagnostic logging showed `Pass B` produced `46` wrong vs `24` right transitions on FRCNN dev, yet disabling or tightening `Pass B` (`B1/B2`) still reduced dev `HOTA` (`44.72 -> 44.38`) because of `MOT17-10`. How should TrackGuard redesign `Pass B` (e.g., velocity consistency + selective ONNX ReID + appearance margin) instead of either keeping noisy HSV rescue or deleting `Pass B`?
5. **Consequences of Hardcoding `dt = 1.0` While Scaling `lost_seconds` Separately:** `BoxKalmanFilter.predict(..., dt=1.0)` ignores variable inter-frame timestamps while `mark_missed` damps/expires on real `1/fps` seconds. Under dropped frames (`2–15 FPS` RTSP), what failure modes appear in innovation gating and process covariance `Q`?
6. **Is `use_nsa_conf` Worth `+17` Fragmentations (`330 -> 347`) vs Candidate `B`?** Candidate E raises `HOTA` `+1.03` (`31.96 -> 32.99`) and `IDF1` `+1.16` over Candidate B (`A6`-only), at the cost of `+4 IDSW` (`140 -> 144`) and `+17 Frag` (`330 -> 347`, largely on static `MOT17-09`). Critically evaluate whether E is genuinely superior to B for real video applications or if `B` has cleaner identity stability.
7. **Unmasked Lost/Low-Conf Foreground in CMC (`tracker.py:173`):** CMC only masks detections `>= 0.50`. In crowded corridors where half the pedestrians are coasting or in `[0.20, 0.50)`, can unmasked foreground pedestrians pull Shi-Tomasi RANSAC toward their motion?
8. **Per-Frame Dual-Region Histogram Cost (`appearance.py` vs `tracker.py:155`):** Extracting `72-D` HSV crops for every detection on every frame slowed `MOT17-04` Tracker FPS (`32.52 -> 29.91`). How cleanly can lazy caching/on-demand extraction (triggered only on overlapping gates or Stage-1b recovery) eliminate this overhead?
9. **`P4` Duplicate Suppression Edge Case (`dup_init_iou_thresh=0.38`):** Inspect `tracker.py:418–439` — if a genuine newly-entering pedestrian wears similar dark clothing (`sim >= 0.85`) and steps partially behind an active confirmed track (`IoU >= 0.38`), does `P4` permanently delay their birth until they separate (`IoU < 0.38`), hurting early recall?
10. **Velocity Drift Under Occlusion (`P3` Disabled):** P3 helped stationary/night `MOT17-10` (`+2.27 HOTA`) while hurting linear `14 FPS` panning `MOT17-05` (`-0.99 HOTA`). How would OC-SORT style Observation-Centric Re-Update (ORU) or piecewise damping resolve `05` vs `10` without hurting linear motion?
11. **In-Memory `JobManager` & Unbounded Storage Risk for Production Demo:** Evaluate whether `backend/app/job_manager.py` lacking disk metadata persistence and storage pruning poses a realistic failure risk during RSKD reviewer testing or 45-minute live evaluation.
12. **Container Port (`8081` vs `8080`) & Git Branch (`trackguard-2.0` vs `main`) Risk:** Assess whether an external grader running `git clone <url>` without `-b trackguard-2.0` or opening `:8080` instead of `:8081` could hit stale state or a dead port unless explicitly mitigated.
13. **Class-Aware `YOLOX` Single-Anchor Limitation:** Inspect `yolox_onnx.py:170–175` — `argmax(cls_scores)` drops secondary class confidence before `per_class_nms`. In `MOT` mixed-traffic scenes (rider + bike / child + stroller), does top-1 per anchor hurt multi-class recall?
14. **Readiness for the 45-Minute Live Code-Edit Review Call:** Which exact module(s) (`kalman.py`, `association.py`, `cmc.py`, `tracker.py`) and what likely live-edit interview prompts (e.g., Mahalanobis gate, lazy HSV, `dt` propagation, selective ReID interface) should the candidate rehearse implementing cleanly under 15 minutes?
15. **Overall Competitive Grading Estimate (`100`-Point RSKD Rubric):** Excluding the unrecorded walkthrough video (`0/10` today $\rightarrow$ up to `10/10` once recorded), give an objective score breakdown across `Finished Product (25)`, `Tracker (25)`, `Measurement (20)`, `Scaling (10)`, and `Code & README (10)` with specific point-risk deductions if any.

---

## 31. Complete Source File & Evidence Reference Index

- **Tracker & Core Config:** `trackguard/config.py`, `trackguard/tracker/kalman.py`, `trackguard/tracker/association.py`, `trackguard/tracker/appearance.py`, `trackguard/tracker/cmc.py`, `trackguard/tracker/geometry.py`, `trackguard/tracker/track.py`, `trackguard/tracker/tracker.py`
- **Detector, Video & Evaluation:** `trackguard/detector/yolox_onnx.py`, `trackguard/video/processor.py`, `trackguard/eval/mot17.py`, `scripts/download_mot17.py`, `scripts/evaluate_mot17.py`, `scripts/eval_yolox_dev.py`, `scripts/eval_phase5d_nsa_sweep.py`, `scripts/eval_phase5e_app_integration.py`, `scripts/analyze_id_switches.py`, `scripts/extract_id_switch_evidence.py`, `scripts/tune_on_split.py`
- **Backend, Gateway & Deployment:** `backend/app/main.py`, `backend/app/job_manager.py`, `backend/Dockerfile`, `frontend/Dockerfile`, `gateway/Dockerfile`, `gateway/nginx.conf`, `frontend/nginx.conf`, `docker-compose.yml`, `.dockerignore`, `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`
- **Frontend SPA:** `frontend/package.json`, `frontend/index.html`, `frontend/src/{App.tsx, types.ts, index.css, utils/trackUtils.ts}`, `frontend/src/components/{TopNav, UploadStudio, ProcessingTracker, VideoResultsStage, AnalyticsWorkbench, AnalyticsCharts, IdentityRegistry, TrajectoryViewer, SelectedTrackPanel, ArchitectureView, Icons}.tsx`
- **Tests (`49` Passed):** `tests/{test_api_and_video, test_class_aware, test_cmc, test_eval_yolox_dev, test_low_conf_association, test_low_conf_guard, test_tracker, test_v2_improvements}.py`
- **Experiments, Splits & Evidence:** `experiments/sequence_split.md`, `evidence/id_switch_summary.md`, `evidence/id_switch_examples/case{1..3}*.png`, `results/test_comparison.json`, `results/tuning_{baseline,comparison}.json`, `results/low_conf_{experiment,iou_ablation,guard_ablation}/*.json`, `results/heldout_guard_c3_unlim/heldout_results.json`, `results/v2/{step_a_cmc,step_bd_lifecycle,step_c_and_combined,dev_p1_p4_validation,heldout_1_0_vs_2_0,phase5a_yolox_baseline,phase5b_a6_nsa,phase5c_low_conf_nsa,phase5d_nsa_sensitivity,phase5e_app_integration}/*.json`, `results/v2/adv_identity_ablation.json`, `results/v2/final_candidate_heldout_validation.json`
- **Documentation & Phase Audits:** `README.md`, `docs/{scaling_answers.md, walkthrough_script.md, v1_vs_v2_comparison.md, advanced_identity_improvement_report.md, final_candidate_heldout_validation.md, SUBMISSION_READINESS_REPORT.md, final_readiness_report.md, FINAL_VERIFICATION_REPORT.md}`, `docs/research_audit/{PHASE_2..PHASE_7_FINAL}*.md`, `docs/research_audit/TRACKGUARD_*.md`
