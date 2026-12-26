# TrackGuard AI 2.0

Custom CPU-only multi-object tracker and FastAPI + React web analytics platform built to preserve object identities under moving cameras and multi-second occlusions.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square)
![Runtime](https://img.shields.io/badge/Execution-CPU--Only%20%7C%20ONNX%20Runtime-0ea5e9?style=flat-square)
![Detector](https://img.shields.io/badge/Detector-YOLOX--Nano-22d3ee?style=flat-square)
![Tests](https://img.shields.io/badge/pytest-51%20Passing-10b981?style=flat-square)

- **Moving-Camera Compensation (`CMC`):** Background-masked Shi-Tomasi + Lucas-Kanade optical flow and 4-DOF RANSAC partial affine warping (`7` safety fallbacks, `0.4 px` static deadband).
- **Custom Identity Preservation:** 8-D Joseph-form Kalman filter (`freeze_size_on_miss`, `4.0 s` retention), 72-D HSV clothing matching, `A6 (0.65)` crossing veto, guarded `[0.20, 0.50)` recovery (`P1`), and low-confidence `NSA` scaling (`< 0.50`).
- **One-Command Web Stack (`:8081`):** Nginx gateway + FastAPI async job pipeline (`jobs/` persistence, `<= 50` jobs) + class-aware `YOLOX-Nano` + React analytics workspace (Hero/Side-by-Side MP4 playback, identity timeline, SVG trajectories, CSV/JSON export).
- **Strict Empirical Discipline:** Pre-committed `-FRCNN` split separated cleanly from `YOLOX-Nano` dev ablations, rejected variants, and multi-workflow comparisons.

**Contents:** [Architecture](#architecture) · [Quick Start](#quick-start) · [API & Input Validation](#api--input-validation) · [Benchmark Results](#benchmark-results) · [Three ID-Switch Investigations](#three-id-switch-investigations) · [2-Second Occlusion & Limitations](#2-second-occlusion--limitations) · [AI Workflows, Credits & Docs](#ai-workflows-credits--docs)

---

## Architecture

```text
Browser (http://localhost:8081)
  └─▶ gateway (nginx :8081->:80)
        ├─▶ /                       ─▶ frontend (React 18 + TS SPA)
        └─▶ /health,/track,/samples ─▶ tracker (FastAPI + 2-worker ThreadPoolExecutor)
              ├─▶ YOLOXOnnxDetector (416x416, conf=0.20, per-class NMS, 8 COCO classes)
              └─▶ TrackGuardTracker (v2_video() Candidate E):
                    1. BoxKalmanFilter.predict() + CMC fast affine warp (when enabled)
                    2. Stage 1a active (0.65 IoU + 0.25 dist + 0.10 scale + A6 0.65 veto + NSA <0.50)
                    3. Stage 1b coasting (4.0s retention: Pass A 0.75 veto + Pass B 0.85 rescue)
                    4. Stage 2 tentative -> Stage 3b P1 [0.20,0.50) -> Step 4 P4 dup filter
```

- **Custom Tracking vs. Libraries:** All motion prediction, covariance updates, CMC geometry, HSV embeddings, cost gating, Hungarian solving (`scipy.optimize.linear_sum_assignment`), and lifecycle rules live directly in [`trackguard/tracker/`](trackguard/tracker) without external tracker wrappers (`SORT`, `DeepSORT`, `ByteTrack`, `BoT-SORT`). Third-party [`YOLOX-Nano`](trackguard/detector/yolox_onnx.py), OpenCV, NumPy/SciPy, ONNX Runtime, FastAPI, and React provide detection and serving.
- **Preset Separation ([`trackguard/config.py`](trackguard/config.py)):**
  - `TrackerConfig()` preserves `1.0` behavior; `v2()` holds the frozen MOT17-FRCNN `2.0` baseline; `v2_candidate()` enables `A6 (0.65)` for FRCNN validation.
  - `v2_video()` runs promoted **Candidate E** (`P1 + P4 + A6 0.65 + NSA <0.50`) on uploaded videos (explicit rollbacks: `v2_video_a6()`, `v2_video_baseline()`). Deep architecture specs: [`PHASE_5F_CANDIDATE_E_PROMOTION.md`](docs/research_audit/PHASE_5F_CANDIDATE_E_PROMOTION.md) and [`PHASE_7_FINAL_COMPLETE_UI_IMPLEMENTATION.md`](docs/research_audit/PHASE_7_FINAL_COMPLETE_UI_IMPLEMENTATION.md).

---

## Quick Start

**Prerequisites:** Docker Desktop / Docker Engine with Compose (CPU-only; `yolox_nano.onnx` is pre-baked in `backend/Dockerfile` so runtime works offline). [`docker-compose.yml`](docker-compose.yml) binds host port `8081` so `2.0` runs without colliding with `1.0` on `8080`.

```bash
git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0.git
cd TrackGuard-AI-2.0
docker compose up --build -d
```

- **UI:** `http://localhost:8081` · **OpenAPI Docs:** `http://localhost:8081/docs` · **Stop:** `docker compose down`
- **Local Verification (`Python 3.12+` / `Node 20+`):** `pytest -q` and `cd frontend && npm ci && npx tsc --noEmit && npm run build`.

---

## API & Input Validation

| Method & Route | Request | Response / Behavior |
|---|---|---|
| `GET /health` | — | `200` (`503` if unready): `ready`, `version: "2.0.0"`, `tracker: "TrackGuardTracker"`, `tracker_mode: "v2_video_cmc_appearance_p1_p4_a6_low_nsa"`, `detector_backend` |
| `POST /track` | Multipart `file` + `mode` (`cmc` or `baseline`) | Validates upload and queues background task (`202` `{job_id}`); returns `400`/`413`/`422` on invalid input |
| `GET /track/{job_id}` | Path `job_id` | Polls `status`, `progress` (`0–100`), `metadata`, `original_video_url`, `annotated_video_url`, and `tracks[]` (`first_seen_frame`/`sec`, `last_seen_frame`/`sec`, `trajectory[]`) |

Supporting routes proxy on the same origin: `GET /track/{job_id}/video` (H.264 MP4), `GET /track/{job_id}/input`, `GET /samples`, and `POST /track/sample/{name}?mode=cmc`. Detailed schemas live in [`/docs`](http://localhost:8081/docs), [`backend/app/main.py`](backend/app/main.py), and [`COMPLETE_FORENSIC_PROJECT_AUDIT_AND_CLAUDE_HANDOVER.md`](docs/COMPLETE_FORENSIC_PROJECT_AUDIT_AND_CLAUDE_HANDOVER.md).

```bash
curl -s http://localhost:8081/health
JOB_ID=$(curl -s -F "file=@samples/mot17_05_moving_8s.mp4" -F "mode=cmc" http://localhost:8081/track | python -c "import sys,json; print(json.load(sys.stdin)['job_id'])")
curl -s http://localhost:8081/track/$JOB_ID
```

- **Strict Validation Limits:** [`validate_video_file`](trackguard/video/processor.py) enforces the **20 s max clip duration** (`<= 20.25 s`, `HTTP 400`), non-empty decodable frames, and extensions (`.mp4`, `.webm`, `.avi`, `.mov`, `.mkv`, `.m4v`), distinct from the streaming **100 MB upload size cap** (`HTTP 413` in [`main.py`](backend/app/main.py); Nginx body limit `110M`).
- **Bundled Samples:** [`samples/mot17_05_moving_8s.mp4`](samples/mot17_05_moving_8s.mp4) (8 s, `112`-frame moving-camera sample) and [`samples/invalid_not_a_video.txt`](samples/invalid_not_a_video.txt) (invalid-input test).

---

## Benchmark Results

**Methodology & Hardware:** Evaluated via `third_party/TrackEval` against official `MOT17Labels` ground truth on the split frozen prior to tuning in [`experiments/sequence_split.md`](experiments/sequence_split.md) (commit `dc9bdb3`: tuning `MOT17-02/05`, held-out `MOT17-04/11`, dev `MOT17-05/09/10`; reproduce with [`evaluate_mot17.py`](scripts/evaluate_mot17.py) and [`eval_yolox_dev.py`](scripts/eval_yolox_dev.py)). Machine: `Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 CPUs), Python 3.12.5` (CPU-only).

### Official Single-Variable FRCNN Held-Out Table (TrackGuard 1.0: No CMC vs. +CMC)

| VERSION | SEQUENCE | HOTA | IDF1 | MOTA | ID SWITCHES |
|---|---|---:|---:|---:|---:|
| Baseline (No CMC) | `MOT17-04-FRCNN` (Still) | 47.63 | 53.66 | 53.71 | 68 |
| Baseline (No CMC) | `MOT17-11-FRCNN` (Moving) | 39.38 | 41.91 | 56.02 | 74 |
| Improved (+CMC) | `MOT17-04-FRCNN` (Still) | 47.63 | 53.66 | 53.71 | 68 |
| Improved (+CMC) | `MOT17-11-FRCNN` (Moving) | 40.60 | 41.36 | 55.98 | 74 |

Combined `04+11`: `46.36 -> 46.54` HOTA (`+0.18`), `51.66 -> 51.56` IDF1, `54.09 -> 54.08` MOTA, `142` IDSW ([`results/test_comparison.json`](results/test_comparison.json)). On `MOT17-11`, planar CMC improved HOTA (`+1.22`) while `IDF1` dipped `-0.55` due to 3D radial parallax. During `1.0` tuning on `02+05`, CMC gained `31.89 -> 32.63` HOTA (`MOT17-05`: `33.03 -> 35.44`, IDSW `68 -> 63`; `MOT17-02` deadband `598/600` frames; [`tuning_comparison.json`](results/tuning_comparison.json)).

![TrackGuard AI 1.0 Baseline vs CMC Chart](results/mot17_comparison_chart.png)

### TrackGuard 2.0 Held-Out FRCNN Progression (`MOT17-04 + 11` — Multi-Round Validation)

| Config (`FRCNN Detections >= 0.50`) | HOTA | IDF1 | MOTA | IDSW | Frag | Trk FPS | Notes & Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| `1.0 + CMC` ([`test_comparison.json`](results/test_comparison.json)) | 46.54 | 51.56 | 54.08 | 142 | 181 | 40.53 | Reference `1.0` baseline |
| `1.0 + guard_c3_unlim` ([`REPORT.md`](results/heldout_guard_c3_unlim/REPORT.md)) | 46.48 | 51.50 | 54.27 | 149 | 193 | 24.95 | **Rejected:** regressed `MOT17-11` (`40.60->40.06` HOTA, `74->78` IDSW) |
| `2.0` Baseline `v2()` ([`v1_vs_v2_comparison.md`](docs/v1_vs_v2_comparison.md)) | 50.92 | 56.87 | 54.31 | 80 | **167** | 38.93 | Fast CMC + HSV + `freeze_size` + `4.0 s` loss |
| `2.0 A6 (0.65)` `v2_candidate()` ([`heldout_validation`](docs/final_candidate_heldout_validation.md)) | **53.02** | **60.11** | **54.37** | **60** | 168 | 33.55 | Opt-in FRCNN research (`MOT17-11` `45.59->52.93` HOTA, `48->31` IDSW) |

*Disclosure:* `MOT17-04` and `MOT17-11` ran across these 4 milestone rounds (`> 1` evaluation), so `2.0` FRCNN scores reflect multi-round validation rather than untouched blind testing.

### `YOLOX-Nano` MOT17-Dev Ablations (`MOT17-05 + 09 + 10`, `conf = 0.20` — App Detector Protocol)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | Trk / E2E FPS | Role & Trade-Off |
|---|---:|---:|---:|---:|---:|---:|---|
| `A` `v2_video_baseline()` (`P1 + P4`) | 30.34 | 38.20 | 33.88 | 175 | 348 | 31.86 / 11.21 | Uploaded-video baseline |
| `C` Unrestricted `NSA` (`PHASE_5C`) | 30.84 | 38.59 | 33.96 | 187 | 359 | 29.49 / 10.90 | **Rejected:** `+12` IDSW (`175->187`), hurt `MOT17-05` MOTA |
| `B` `v2_video_a6()` (`A6 0.65`, NSA off) | 31.96 | 41.49 | 34.25 | **140** | **330** | 29.41 / 10.89 | Preserved fallback preset (lowest IDSW & Frag) |
| **`E` `v2_video()` (`A6 0.65` + `NSA < 0.50`)** | **32.99** | **42.65** | **34.33** | 144 | 347 | 29.10 / 10.84 | **Promoted app default** ([`PHASE_5C`](docs/research_audit/PHASE_5C_LOW_CONFIDENCE_NSA.md), [`PHASE_5F`](docs/research_audit/PHASE_5F_CANDIDATE_E_PROMOTION.md)) |

**Strict Protocol Boundary:** `TrackerConfig.v2_video()` (`Candidate E`) has *not* been evaluated on held-out `MOT17-04/11`; never compare FRCNN scores, `YOLOX-Nano` scores, or [`Claude + Keep the ID`](WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md) results directly.

---

## Three ID-Switch Investigations

All three documented examples are GT-verified active switches (`gap < 4.0 s`), not post-deletion re-entries ([`evidence/id_switch_summary.md`](evidence/id_switch_summary.md); `1.0` archive in [`results/id_switches/analysis.md`](results/id_switches/analysis.md)):

| Case | Sequence & Target | Frames / IDs | Root Cause & Current Fix Status | Evidence |
|---|---|---|---|---|
| 1 | `MOT17-04` (`GT 85`, Still, `v2()`) | `F36->F53` (`19 -> 31`) | Crossing dip (`IoU 0.13`) let Stage 1a lock geometrically onto `GT 89` (`IoU 0.89`) without HSV checking; `A6` cuts `04` IDSW `32->29` (diagnostic `v2_video()` re-run still switches on `GT 85`). | [Panel 1](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png) |
| 2 | `MOT17-11` (`GT 14`, Moving, `v2()`) | `F314->F338` (`10 -> 24`) | CMC stayed healthy (`180` inliers), but `<0.50` dip behind dark-coat passerby hijacked `ID 10` (`IoU 0.94`); `A6` cuts `11` IDSW `48->31` (`GT 14` still switches in diagnostic `v2_video()` re-run). | [Panel 2](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png) |
| 3 | `MOT17-05` (`GT 36`, Moving, `v2_video_baseline()`) | `F305->F311` (`22 -> 24`) | Stage 1a matched neighbor `GT 33` (`IoU 0.82`) before P1 checked `[0.20, 0.50)` (`IoU 0.79`); motivated `A6` in `Candidate E` (`175->144` dev IDSW, though `GT 36` still switches). | [Panel 3](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png) |

---

## 2-Second Occlusion & Limitations

- **During a ~2 s Occlusion (`max_lost_seconds = 4.0 s`):** Confirmed tracks step Kalman prediction and apply `CMC` coordinate/covariance warping while `freeze_size_on_miss=True` zeroes `vw, vh` so box dimensions do not drift. Under `v2_video()`, `[0.20, 0.50)` boxes can bridge via `Stage 3b (P1)` (`IoU >= 0.40`, `<= 3` consecutive steps with inflated `NSA` `R`, without resetting `time_since_update`). When `>= 0.50` detections return within `4.0 s`, `Stage 1b` attempts `Pass A` (`HSV sim >= 0.75`) then `Pass B` (`sim >= 0.85` wider gate), preserving IDs in many crossings though lookalikes or prolonged hides can still swap; absences `> 4.0 s` retire the track and assign a new ID.
- **Limitations & Next Steps:** (1) 72-D HSV cannot separate crowds wearing dark coats; (2) 4-DOF planar affine CMC cannot remove 3D depth parallax (`MOT17-11`); (3) `YOLOX-Nano` `416x416` misses small nighttime pedestrians (`MOT17-10`); (4) occlusions `> 4.0 s` cannot recover; (5) [`processor.py`](trackguard/video/processor.py) steps Kalman at fixed `dt = 1.0`. Next: lightweight CPU ONNX ReID embeddings + true frame-timestamp `dt`.

---

## AI Workflows, Credits & Docs

- **Development Narrative & AI Disclosure:** Built by Saicharan Maturu across two AI-assisted workflows — **Workflow A (`Claude + Keep the ID`)** and **Workflow B (`Antigravity + TrackGuard AI`)** ([comparison doc](WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md)). Insights on seconds-based retention, size freezing, and appearance gating were integrated into `TrackGuard AI 2.0`, with all behavior verified independently via `pytest`, `TrackEval`, Docker deployments, and live UI tests.
- **Credits:** [`YOLOX-Nano`](https://github.com/Megvii-BaseDetection/YOLOX), [`MOT17`](https://motchallenge.net/), [`TrackEval`](https://github.com/JonathonLuiten/TrackEval), OpenCV, NumPy, SciPy, ONNX Runtime, FastAPI, React, and Vite.
- **Project Documentation:** [`docs/scaling_answers.md`](docs/scaling_answers.md) (5 scaling Q&As `<= 200` words) · [`docs/walkthrough_script.md`](docs/walkthrough_script.md) & [`VIDEO_MASTER_PLAN.md`](docs/video_preparation/VIDEO_MASTER_PLAN.md) *(script/demo plan ready; walkthrough video recording pending)* · [`TRACKGUARD_EXPERIMENT_HISTORY_AND_RESULTS.md`](docs/research_audit/TRACKGUARD_EXPERIMENT_HISTORY_AND_RESULTS.md) · [`docs/SUBMISSION_READINESS_REPORT.md`](docs/SUBMISSION_READINESS_REPORT.md)
