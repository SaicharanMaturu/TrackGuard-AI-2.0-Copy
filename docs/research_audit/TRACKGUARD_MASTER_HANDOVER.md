# TrackGuard AI 2.0 — Master Technical Handover for Independent AI Reviewers

> **REQUIRED INSTRUCTION FOR ALL FUTURE AI REVIEWERS (CLAUDE / GEMINI / CHATGPT):**  
> **"Do not assume the existing implementation is optimal. Independently inspect the described architecture, challenge weak design decisions, identify measurable improvement opportunities, and propose experiments that can establish whether the proposed changes actually work."**

---

## 1. Executive Context & Repository Identity

- **Project:** TrackGuard AI 2.0 (*Motion-Aware Multi-Object Tracking and Identity Preservation System*) — RSKD Labs CV-2 Take-Home Assessment (*"Keep the ID: tracking from a moving camera"*).
- **Local Workspace:** `D:\Documents\TrackGuard AI 2.0` (historical audit snapshot anchored on branch `trackguard-2.0` @ `ae06ce2`; public remote is `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git` with default branch `trackguard-2.0`). Separate preserved 1.0 baseline lives on `main` @ `7b1e389` in `D:\Documents\Trackguard AI`.
- **Execution Constraint:** 100% **CPU-only** (no PyTorch or CUDA in runtime Docker; `onnxruntime`, `opencv-python-headless`, `scipy`, `numpy`, `fastapi`, React+TS).
- **Verification State:** `pytest -v` = **`34 passed, 1 warning in 24.59s`** (re-verified during this audit). All source files, JSON results, and documentation inside `docs/research_audit/` form a complete self-contained picture.

### Accompanying Audit Documents (`docs/research_audit/`)
1. [TRACKGUARD_COMPLETE_PROJECT_HISTORY.md](TRACKGUARD_COMPLETE_PROJECT_HISTORY.md) — Git commits `dc9bdb3` through `ae06ce2`, algorithm evolution, rejected ideas, bug fixes.
2. [TRACKGUARD_CURRENT_ARCHITECTURE.md](TRACKGUARD_CURRENT_ARCHITECTURE.md) — Exact modules, math, state machines, config presets, FastAPI/React/Docker stack.
3. [TRACKGUARD_EXPERIMENT_HISTORY_AND_RESULTS.md](TRACKGUARD_EXPERIMENT_HISTORY_AND_RESULTS.md) — Complete separated tables (MOT17-FRCNN benchmark, Dev ablations, Non-GT YOLOX video runs) + explicit separation from `Claude + Keep the ID` workflow numbers.
4. [TRACKGUARD_ID_SWITCH_FAILURE_ANALYSIS.md](TRACKGUARD_ID_SWITCH_FAILURE_ANALYSIS.md) — Verified case studies (`MOT17-04 GT 85`, `MOT17-11 GT 14`, `MOT17-05 GT 36`) and `188`-switch root-cause distribution.
5. [TRACKGUARD_SCIENTIFIC_INTEGRITY_AUDIT.md](TRACKGUARD_SCIENTIFIC_INTEGRITY_AUDIT.md) — Split timeline, 4-round held-out exposure critique, reproducibility, and future evaluation protocol.
6. [TRACKGUARD_RESEARCH_IMPROVEMENT_OPPORTUNITIES.md](TRACKGUARD_RESEARCH_IMPROVEMENT_OPPORTUNITIES.md) — Deep MOT critique, verified literature citations, and 3-tier prioritized engineering/research roadmap.
7. [TRACKGUARD_RSKD_ASSIGNMENT_READINESS.md](TRACKGUARD_RSKD_ASSIGNMENT_READINESS.md) — Live-demo bugs/risks and RSKD checklist.

---

## 2. Quick-Reference Architecture & Preset Matrix (`trackguard/config.py`)

| Preset | Purpose | Core Pipeline | Key Config Values |
|---|---|---|---|
| **`TrackerConfig()`** | 1.0 parity (default class) | 8-D Joseph KF + Composite Geo Cost + Hungarian | `min_conf=0.50`, `min_hits=2`, `max_age=30`f, CMC=`False`, App=`False` |
| **`TrackerConfig.v2()`** | **Frozen 2.0 MOT17 Benchmark** | `1.0` + `fast_mode` CMC + `freeze_size` + `4.0s` retention + `Stage 1a/1b` HSV (`72-D`) | `cmc.fast_mode=True`, `max_lost_seconds=4.0`, `v_weight=0.10`, `refuse=0.75`, `accept=0.85` |
| **`TrackerConfig.v2_video()`** | **Live API (`process_video()`)** | `v2()` + **`P1`** (guarded Stage `3b` `[0.20, 0.50)` IoU `>=0.40`, `<3` consec, no `tsu` reset) + **`P4`** (Step-4 dup suppress `IoU>=0.38`) | Used with `YOLOXOnnxDetector(conf_threshold=0.20)` in `backend/app/main.py` |
| **`TrackerConfig.v2_candidate()`** | **Strongest Held-Out Variant (`A6`, opt-in)** | `v2()` + **Stage-1a appearance mismatch veto** (`stage1a_refuse_thresh = 0.65`) | Disabled by default (`0.0`); promoted only pending explicit sign-off |

---

## 3. Verified Headline Metrics (Direct from Disk Artifacts)

- **MOT17 Held-Out (`MOT17-04-FRCNN + MOT17-11-FRCNN`, `1,950` frames, `158` GT IDs):**
  - **TrackGuard 1.0 CMC:** `HOTA = 46.54`, `IDF1 = 51.56`, `MOTA = 54.08`, `IDSW = 142`, `Frag = 181`, `FP = 159`, `FN = 25,868`, `Tracker FPS = 40.53` (`heldout_1_0_vs_2_0.json`).
  - **TrackGuard 2.0 (`v2()`):** **`HOTA = 50.92 (+4.38)`**, **`IDF1 = 56.87 (+5.31)`**, `MOTA = 54.31 (+0.23)`, **`IDSW = 80 (-43.7%)`**, `Frag = 167`, `FP = 129`, `FN = 25,832`, `Tracker FPS = 38.93` (`heldout_1_0_vs_2_0.json`).
  - **TrackGuard 2.0 `A6` Candidate (`v2_candidate()`):** **`HOTA = 53.02 (+2.10 vs 2.0)`**, `DetA = 49.36`, **`AssA = 57.04`**, **`IDF1 = 60.11`**, `MOTA = 54.37`, **`IDSW = 60 (-25% vs 2.0)`**, `Frag = 168`, `FP = 121`, `FN = 25,824` (`final_candidate_heldout_validation.json`).
- **MOT17 Development (`MOT17-05 + 09 + 10`, `2,016` frames, `216` GT IDs):**
  - `Orig_2_0` (`44.72` HOTA, `53.14` IDF1, `182` IDSW) vs `A5 (0.60)` (`46.14 / 54.89 / 170`) vs **`A6 (0.65)` (`46.63 / 55.57 / 173`)**.
  - Rejected: `P2` (`44.22` HOTA, `-1.61` IDF1), `B1/B2` (`44.38` HOTA), `D1–D3` velocity damping (hurt 14 FPS `MOT17-05`), `E1` EMA gating (`44.72`, `190` IDSW), `A1` soft app (`44.71` HOTA, `52.91` IDF1), 1.0 `guard_c3_unlim` (regressed on held-out `MOT17-11`).
- **Critical Warning on Separated Workflow Metrics:** Numbers such as *Video 13 IDSW 63->41*, *Video 02 IDSW 16->17*, *Video 11 IDSW 12->9*, *Video 04 IDSW 26->28*, and *Product detector IDSW 112->95* belong to the **`Claude + Keep the ID`** workflow (`det_score_min=0.95` on MOT17; `0.40` on YOLOX) — **NOT** `Antigravity + TrackGuard AI`!

---

## 4. Known Weaknesses, Defects & Incomplete Deliverables

1. **Identity & Association Bottlenecks:** `72-D` HSV appearance fails when crossing people wear similarly dark clothes (`60` remaining IDSW in `A6`), and `v2_video()` (`P1+P4`) leaves `stage1a_refuse_thresh = 0.0`, permitting Stage-1a high-conf priority steals over Stage-3b `P1` low-conf boxes (`Case 3: MOT17-05 GT 36`).
2. **Untested `YOLOX-Nano` Ground-Truth Performance:** `v2_video()` (`P1+P4`) was validated on `YOLOX-Nano` only qualitatively (`pexels_13s.mp4`, no GT), never measured with `TrackEval` on MOT17 using `YOLOX-Nano`.
3. **Engineering Gaps:** `trackguard/tracker/cmc.py` has a duplicate shadowed `reset()` method; `JobManager` lacks disk `job.json` persistence and storage cleanup; `yolox_onnx.py` + `tracker.py` run class-agnostic NMS/association across 8 COCO classes; `docker-compose.yml` uses port `8081:80` while `docs/walkthrough_script.md` is stale (`8080` + `1.0` details) and the walkthrough video itself is unrecorded.
4. **Test-Set Exposure:** `MOT17-04` and `MOT17-11` have been evaluated across four cumulative development rounds; further improvements require pristine unseen datasets (e.g., DanceTrack, MOT20, or MOT17 `test` server).

---

## 5. Five High-Value Questions for Independent AI Researchers

To push TrackGuard AI substantially further without overfitting or sacrificing CPU real-time throughput, independent researchers should investigate these five core questions:

1. **Selective CNN Re-ID vs. Low-Light Robustness:** Can a selective, conflict-triggered lightweight CNN Re-ID (`OSNet-x0.25` ONNX run only on ambiguous overlapping tracks, Stage-1b lost recoveries, and sparse gallery refreshes) eliminate `>= 30%` of the remaining `60` similarly dressed held-out ID switches and `Pass B` lookalike errors (`46/70` dev errors) while sustaining `>= 20–25 FPS` on CPU?
2. **Unified Priority & Uncertainty-Aware Association:** Why must `Stage 1a` (`>= 0.50` high-conf) blindly outrank `Stage 3b` (`[0.20, 0.50)` low-conf) before verifying outfit or motion compatibility (`Case 3: MOT17-05 GT 36`), and can **NSA Kalman** confidence scaling (`R_k ~ 1 - conf`) + **Mahalanobis gating** + **A6 appearance veto (`0.65`)** unify high- and low-confidence matching without causing `MOT17-10` FP inflation or `14 FPS` overfitting?
3. **Observation-Centric Motion Recovery Across Frame Rates:** Since constant-velocity coasting drifts during long stops/turns while exponential damping (`P3` / `D1–D3`) damages linear `14 FPS` trajectories (`MOT17-05`), does **OC-SORT-style** observation-centric momentum (`OCM`) and virtual trajectory re-update (`ORU`) paired with true timestamp `dt` capture nonlinear pedestrian crossings *without* hurting linear moving-camera tracking?
4. **Regional / Perspective CMC Under Forward 3D Parallax:** On forward-moving corridor scenes (`MOT17-11`) where background walls and near-camera shoppers exhibit distinct depth parallax (`AssA` stays much lower than still `MOT17-04` before `A6`), does switching from a single global 4-DOF partial affine to a Jacobian-guarded 8-DOF homography or 2x2 local motion grid reduce foreground prediction drift, or do depth discontinuities make regional optical flow too unstable?
5. **Ground-Truth Benchmarking of the Live `YOLOX-Nano` Product Pipeline (`v2_video()`):** Does `TrackerConfig.v2_video()` (`P1 + P4`, `A6` off) actually maximize `HOTA`/`IDF1` when fed real CPU `YOLOX-Nano` detections (`conf >= 0.20`) on MOT17-dev and unseen DanceTrack/MOT20 clips — or does enabling `stage1a_refuse_thresh` (`0.60–0.65`) and NSA Kalman noise scaling outperform `P1 + P4` under real detector noise?
