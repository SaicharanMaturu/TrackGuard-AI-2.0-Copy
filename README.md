# TrackGuard AI 2.0 — Motion-Aware Multi-Object Tracking

**RSKD Labs CV-2 Assessment ("Keep the ID: tracking from a moving camera").** Custom CPU multi-object tracker (`BoxKalmanFilter` + low-conf NSA, composite Hungarian matching, fast RANSAC CMC, class-aware gating, Stage-1a `A6` appearance veto) served via FastAPI, React, Nginx, and Docker Compose (`http://localhost:8081`).

---

## Capabilities
- **Custom Tracking Engine ([`trackguard/tracker/`](trackguard/tracker/)):** 8-D `[cx, cy, w, h, vx, vy, vw, vh]` Joseph Kalman filter, weighted composite cost (`0.65 IoU + 0.25 norm_dist + 0.10 scale`), fast masked LK optical-flow 4-DOF CMC with 7 safety fallbacks, same-class gating, `72`-D HSV torso/legs re-ID, `4.0s` retention, `P1` guarded `[0.20, 0.50)` recovery, `P4` duplicate birth suppression, `A6` (`0.65`) Stage-1a hijack veto, and low-conf `NSA (< 0.50)`.
- **Web Platform ([`frontend/`](frontend/), [`backend/`](backend/)):** Non-blocking async upload (`<= 20s`, `<= 100 MB`), live progress polling, annotated H.264 hero & side-by-side video playback, `first_seen`/`last_seen` Identity Registry (JSON/CSV export), Track Presence Timeline, and zoomable Trajectory Viewer.

---

## Architecture
```text
Browser (:8081) ─▶ gateway (Nginx) ─┬─ /            ─▶ frontend (React 18 + TS)
                                    └─ /health,/track,/samples ─▶ tracker (FastAPI, 2 workers)
  POST /track (validate <=20s/100MB) ─▶ YOLOX-Nano ONNX (CPU, per-class NMS >=0.20)
  ─▶ BoxKalmanFilter + Fast CMC ─▶ TrackGuardTracker (v2_video Candidate E) ─▶ ffmpeg H.264 MP4
  (Job metadata persisted in STORAGE_DIR/jobs/*.json; FIFO pruned >50 jobs)
```

---

## Prerequisites & One-Command Setup
- **Docker (Recommended):** Docker Engine + Docker Compose v2 (`>= 4 GB` RAM, CPU-only; builds offline `yolox_nano.onnx`).
- **Local Dev:** Python `3.12+`, Node `22+`, optional `ffmpeg` on `PATH`.

```bash
git clone -b trackguard-2.0 https://github.com/SaicharanMaturu/TrackGuard-AI-2.0-Copy.git trackguard-ai-2.0
cd trackguard-ai-2.0
docker compose up --build -d
```
- **Web App:** `http://localhost:8081` *(port `8081` avoids colliding with TrackGuard `1.0` on `:8080`)* · **Stop:** `docker compose down`

---

## API Endpoints & Example
| Route | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Readiness (`200`), version `2.0.0`, `tracker_mode`, `detector_backend` |
| `/track` | `POST` | Upload clip (`file`, `mode=cmc\|baseline`, `<= 20s`, `<= 100 MB`) -> `202` `job_id` |
| `/track/{job_id}` | `GET` | Progress (`0–100`), `metadata`, `tracks[]` (`first_seen_*`, `last_seen_*`), URLs |
| `/track/{job_id}/video`, `/input` | `GET` | Stream annotated H.264 MP4 or original upload |
| `/samples`, `/track/sample/{name}` | `GET`/`POST` | List or run bundled `samples/mot17_05_moving_8s.mp4` |

```bash
curl http://localhost:8081/health
curl -X POST http://localhost:8081/track -F "file=@samples/mot17_05_moving_8s.mp4" -F "mode=cmc"
curl http://localhost:8081/track/<job_id>
```

---

## Official MOT17 Results Table (Single-Variable Primary Ablation)
Measured on **`Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 CPUs), Python 3.12.5`** using official FRCNN `det.txt` ([`results/test_comparison.json`](results/test_comparison.json)). Split ([`experiments/sequence_split.md`](experiments/sequence_split.md)) was frozen at commit `dc9bdb3` before tuning (`Tuning: 02, 05`; `Held-out: 04, 11`).

| VERSION | SEQUENCE | HOTA | IDF1 | MOTA | ID SWITCHES |
|---|---|---:|---:|---:|---:|
| Baseline (`No CMC`, 1.0) | Still camera (`MOT17-04-FRCNN`) | 47.63 | 53.66 | 53.71 | 68 |
| Baseline (`No CMC`, 1.0) | Moving camera (`MOT17-11-FRCNN`) | 39.38 | 41.91 | 56.02 | 74 |
| With CMC improvement (1.0) | Still camera (`MOT17-04-FRCNN`) | 47.63 | 53.66 | 53.71 | 68 |
| With CMC improvement (1.0) | Moving camera (`MOT17-11-FRCNN`) | 40.60 | 41.36 | 55.98 | 74 |

*Combined `1.0`: `46.36 -> 46.54 HOTA`, `51.66 -> 51.56 IDF1`, `142 IDSW`. Reported fairly: static deadband preserved `MOT17-04` identically; moving `MOT17-11` gained `+1.22` HOTA with `-0.55` IDF1 from 3D forward parallax, whereas planar panning `MOT17-05` tuning gained `33.03 -> 35.44 HOTA`, `68 -> 63 IDSW` ([`tuning_comparison.json`](results/tuning_comparison.json)).*

---

## Subsequent Engineering Experiments (Strictly Separated)
1. **Multi-Round FRCNN Iterations (`MOT17-04 + 11` — NOT blind tests; reused after `1.0`):**
   - `TrackerConfig.v2()` (Fast CMC + `4.0s` retention + `freeze_size` + `72`-D HSV): **`50.92 HOTA | 56.87 IDF1 | 54.31 MOTA | 80 IDSW`** ([heldout_1_0_vs_2_0.json](results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json)).
   - `TrackerConfig.v2_candidate()` (`v2()` + `A6` Stage-1a `0.65` veto): **`53.02 HOTA | 60.11 IDF1 | 54.37 MOTA | 60 IDSW`** ([final_candidate_heldout_validation.json](results/v2/final_candidate_heldout_validation.json)).
   - *Note:* Production app preset **`TrackerConfig.v2_video()` (Candidate E)** has **not** been evaluated on FRCNN `MOT17-04/11`.
2. **Application Detector `YOLOX-Nano (conf = 0.20)` on MOT17-Dev (`05, 09, 10`, [`phase5c_comparison.json`](results/v2/phase5c_low_conf_nsa/phase5c_comparison.json)):**
   - `A` (`v2_video_baseline`: `P1 + P4`): `30.34 HOTA | 38.20 IDF1 | 33.88 MOTA | 175 IDSW | 31.86 trkFPS`
   - `B` (`v2_video_a6`: `+ A6 0.65` fallback): `31.96 HOTA | 41.49 IDF1 | 34.25 MOTA | 140 IDSW | 29.41 trkFPS`
   - **`E` (Promoted `v2_video()`: `+ A6 + NSA < 0.50`):** **`32.99 HOTA | 42.65 IDF1 | 34.33 MOTA | 144 IDSW | 29.10 trkFPS`** (`10.84` det+trk FPS)

---

## Three ID-Switch Case Studies ([`evidence/id_switch_summary.md`](evidence/id_switch_summary.md))
1. **Case 1 (`MOT17-04`, `v2()`, `GT 85`, `F36 -> F53`: `ID 19 -> 31`):** Stage-1a geometry-only match locked `ID 19` onto overlapping `GT 89` ([img](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)).
2. **Case 2 (`MOT17-11`, `v2()`, `GT 14`, `F314 -> F338`: `ID 10 -> 24`):** Passing shopper took over `ID 10` despite `0.236 px` CMC ([img](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)).
3. **Case 3 (`MOT17-05`, `v2_video_baseline()`, `GT 36`, `F305 -> F311`: `ID 22 -> 24`):** High-conf neighbor stole `ID 22` in Stage 1a before `P1` Stage 3b ran ([img](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)).
*Note:* While `A6` cut aggregate IDSW (`04: 32->29`, `11: 48->31` in `v2_candidate()`; `YOLOX-dev: 175->144` in `v2_video()`), diagnostic `v2_video()` re-checks show these specific 3 targets still switch (`GT 85: 19->31`, `GT 14: 10->25`, `GT 36: 22->24 FRCNN` & `45->46 YOLOX`).

---

## Design Decisions, Limitations & Tests
- **Key Decisions & Costs:** Selected `A6` (`0.65`) + `NSA < 0.50` (`+2.65` HOTA / `-31` IDSW on YOLOX-dev at `-2.76` trkFPS vs `P1+P4`), left `P2` & `P3` off (`P3` regressed `14 FPS` `MOT17-05`), and added file-backed `job.json` + 50-job FIFO cleanup (no DB/Redis).
- **What Still Fails:** Uniform dark coats defeat `72`-D HSV histograms; 2D planar CMC cannot separate strong 3D forward parallax (`MOT17-11`); tracks lost `> 4.0s` retire permanently; `YOLOX-Nano` `416x416` misses small pedestrians (`60.71%` recall on `MOT17-05`); `process_video()` uses nominal `dt = 1.0` Kalman steps (detailed in [`docs/scaling_answers.md`](docs/scaling_answers.md)).
- **Verify Locally:**
```bash
pytest -v                                                    # 51 backend, tracker, CMC, NSA, class-aware & persistence tests
cd frontend && npm ci && npx tsc --noEmit && npm run build   # TypeScript + production bundle
```
- **Documentation & Archive:** [`docs/scaling_answers.md`](docs/scaling_answers.md), [`docs/FINAL_VIDEO_CHECKLIST.md`](docs/FINAL_VIDEO_CHECKLIST.md), [`docs/TECHNICAL_REVIEW_PREPARATION.md`](docs/TECHNICAL_REVIEW_PREPARATION.md), [`docs/FINAL_SUBMISSION_AUDIT.md`](docs/FINAL_SUBMISSION_AUDIT.md), [`docs/research_audit/`](docs/research_audit/).

---

## AI Tools, External References & Credits
- **AI Tools:** Coding-agent assistants helped structure code, React UI, diagnostics, and documentation; every tracker/API change and metric was independently verified via `pytest`, `TrackEval`, `tsc`/`vite build`, and live Docker + browser E2E testing.
- **External Inspiration:** Conceptual mechanisms from `ArisettiSaiSindhu/keep-the-id` (box-size freeze on miss, seconds-based retention, dual-region HSV restricted to lost tracks, fast optical-flow CMC idea) were studied and attributed in [`FRIEND_TRACKER_TECHNICAL_COMPARISON.md`](FRIEND_TRACKER_TECHNICAL_COMPARISON.md); all TrackGuard code (Joseph Kalman, NSA, 4-DOF CMC + 7 safety gates, A6 veto, P1/P4, class-aware association) was independently written or adapted.
- **Data & Model Credits:** Pretrained `YOLOX-Nano` ONNX (`Megvii-BaseDetection/YOLOX`), `MOT17` dataset & FRCNN detections (`motchallenge.net`), and `TrackEval` (`JonathonLuiten/TrackEval`).
