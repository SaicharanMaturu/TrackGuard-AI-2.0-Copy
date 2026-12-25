# TrackGuard AI 2.0 — Product Engineering Audit & RSKD Compliance Checklist

---

## 1. Engineering & Deployment Audit (Live Demo Risk Assessment)

Verified by reading `backend/app/main.py`, `job_manager.py`, `yolox_onnx.py`, `processor.py`, `frontend/src/App.tsx`, `frontend/Dockerfile`, `backend/Dockerfile`, `gateway/nginx.conf`, `docker-compose.yml`, and running `pytest -v` (`34 passed, 1 warning in 24.59s`).

### Verified Strengths
- **Non-blocking async pipeline:** FastAPI + `ThreadPoolExecutor(max_workers=2)` updates `0->100%` progress smoothly without blocking `/health` or UI polling (`500 ms`).
- **Browser-safe H.264 output:** `_transcode_browser_mp4()` (`libx264`, `yuv420p`, `+faststart`) ensures `<video>` playback across Chrome/Edge/Firefox inside Docker.
- **CPU-only packaging:** `backend/Dockerfile` pre-bakes `yolox_nano.onnx` (`3.66 MB`), `onnxruntime` CPU provider, and `ffmpeg` — zero GPU or external DB required.
- **Clean frontend & error UX:** Rejects invalid extensions, empty files, corrupted headers, `> 20s` duration, and bad `mode` cleanly (`400`/`422`), never exposes internal P1–P4 switches.

### Concrete Engineering Risks & Code Defects Identified
| Severity | Component & Location | Exact Finding | Live Demo / Evaluator Impact |
|---|---|---|---|
| **Medium** | `docker-compose.yml:31` & `docs/walkthrough_script.md:10,19` | `trackguard-2.0` binds host port **`8081:80`** (to coexist alongside 1.0 on `8080`), while `README.md` documents `8081` accurately, **but** untouched `docs/walkthrough_script.md` still references `http://localhost:8080`, `max_age=30`, and `13 tests`. | Reviewer opening `http://localhost:8080` after cloning `trackguard-2.0` will hit connection refused (unless they read `README.md` line 59/411 for `8081` or hit a local 1.0 container!). |
| **Medium** | `backend/app/job_manager.py:55-58` | `_jobs` state lives only in process RAM; container restart clears all `job_id`s (`GET /track/{job_id}` returns `404`), and `uploads/` + `outputs/` never expire/clean up. | Restarting containers breaks polling/links for previous jobs; repeated uploads accumulate disk usage. |
| **Medium** | `trackguard/detector/yolox_onnx.py:157` & `tracker.py` | `cv2.dnn.NMSBoxes` runs class-agnostically across 8 classes, and `TrackGuardTracker.step()` never enforces `det.class_id == track.class_id`. Also single `YOLOXOnnxDetector` shared across `max_workers=2` threads would race if `onnxruntime` failed and `cv2.dnn` fallback ran. | In mixed street traffic, an occluded `person` box can match onto a `bicycle`/`car`; rare `cv2.dnn` concurrent requests could fail. |
| **Low-Med** | `frontend/src/App.tsx:233-235` & `processor.py:203-207` | UI dropdown offers `Version A: Baseline (Kalman + Custom Assoc)`, which sends `mode=baseline` -> `use_cmc=False` inside `TrackerConfig.v2_video()` — leaving HSV appearance, 4s retention, `freeze_size`, P1, and P4 still enabled. | Technically `mode=baseline` in 2.0 compares **2.0 No-CMC vs 2.0 + CMC**, NOT Version 1.0 Baseline (`TrackerConfig()`). |
| **Low** | `trackguard/tracker/cmc.py:23-32` | Duplicate `def reset(self)` definition shadows the first method, omitting `self._prev_pts = None` and `self._frames_since_reseed = 0`. | Harmless in single-video instances (because `_prev_gray is None` resets them next frame), but broken invariant immediately after `reset()`. |
| **Low** | `frontend/Dockerfile:4-5` | Copies only `package.json` (not `package-lock.json`) and runs `npm install` instead of `npm ci`. | Slightly slower / less reproducible npm installs on fresh clones. |
| **Low** | `.dockerignore` absent (`TrackGuard AI 2.0`) | No `.dockerignore` file exists (`COPY` directives in `backend/Dockerfile` are selective, mitigating actual tar bloat). | If a developer adds `.venv/` inside root, `docker compose build` daemon still scans the build context folder. |
| **Low** | `trackguard/video/processor.py:81-93` | `validate_video_file` trusts `CAP_PROP_FRAME_COUNT` whenever `> 0`, only counting decoded frames manually when `<= 0`. | Malformed MP4 with forged header `frame_count=100` but `2000` real frames could bypass the `20s` pre-check (though rare). |

---

## 2. RSKD Labs CV-2 Assignment Compliance Checklist

| Assessment Requirement | Status in `TrackGuard AI 2.0` (`trackguard-2.0`) | Verified Evidence & Audit Notes |
|---|---|---|
| **Custom detection-to-track association (no SORT/DeepSORT/ByteTrack/BoT-SORT wrapper)** | **Complete and verified** | Independent implementations in `kalman.py`, `association.py`, `cmc.py`, `appearance.py`, `track.py`, `tracker.py`. |
| **Moving-camera tracking (CMC)** | **Complete and verified** | `CameraMotionEstimator` in `cmc.py` (`fast_mode` in 2.0, 7 safety gates, deadband, `coord_scale`); synthetic + MOT17 moving-camera gains verified. |
| **MOT17 `-FRCNN` evaluation via `TrackEval`** | **Complete and verified** | `trackguard/eval/mot17.py`, `scripts/evaluate_mot17.py`, `results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`, `results/v2/final_candidate_heldout_validation.json`. |
| **Tuning & held-out sequence split committed before tuning** | **Complete and verified** | `experiments/sequence_split.md` committed in `dc9bdb3` before tuning (`fe492b4`). *(Note: see Integrity Audit regarding 4-round reuse of `04/11`.)* |
| **Report HOTA, IDF1, MOTA, and ID switches** | **Complete and verified** | Reported cleanly in `README.md`, `results/v2/*.json`, `docs/v1_vs_v2_comparison.md`, and `docs/final_candidate_heldout_validation.md`. |
| **At least one measured improvement over baseline** | **Complete and verified** | 1.0 Baseline->CMC on moving `MOT17-05` (`33.03 -> 35.44` HOTA) & `MOT17-13` (`44.51 -> 45.17`); **2.0 vs 1.0 on held-out `04+11`** (`46.54 -> 50.92` HOTA, `IDSW 142 -> 80`); `A6` candidate (`53.02` HOTA, `60` IDSW). |
| **Three genuine ID-switch examples (with visuals & root cause)** | **Complete and verified** | `evidence/id_switch_summary.md` + 3 side-by-side PNG panels (`MOT17-04 GT 85`, `MOT17-11 GT 14`, `MOT17-05 GT 36`), all confirmed active switches (`< 4.0s`) via visual inspection. Legacy 1.0 examples also in `results/id_switches/`. |
| **Video upload up to 20s + bad input rejection** | **Complete and verified** | `validate_video_file` (`MAX_VIDEO_DURATION_SEC = 20.0`, extension/empty/corrupt/size guards) tested in `tests/test_api_and_video.py`. |
| **Job ID & async progress polling (`0–100%`)** | **Complete and verified** | `JobManager` (`202` + `job_id`, background thread pool, `GET /track/{job_id}`). |
| **Annotated video output + Track list (`first_seen`, `last_seen`, history)** | **Complete and verified** | H.264 MP4 streamed via `/track/{job_id}/video` + Identity Registry table & `TrajectoryViewer` SVG in React UI. |
| **Required API endpoints (`/track`, `/track/{job_id}`, `/health`)** | **Complete and verified** | Verified via `pytest` (`34/34` passed after last commit) and live Docker checks (`e15177afeacf`). |
| **Docker Compose & CPU-only deployment** | **Implemented & verified (`8081` caveat)** | Works cleanly via `docker compose up --build -d` on CPU (`8081:80`). *Caveat:* confirm whether final submission should restore port `8080:80` in `docker-compose.yml`. |
| **Automated tests (`pytest`)** | **Complete and verified** | **`34 passed, 1 warning in 24.59s`** executed read-only during this audit (`test_tracker`, `test_cmc`, `test_low_conf_*`, `test_v2_improvements`, `test_api_and_video`). |
| **README + architecture & AI usage disclosure** | **Complete and verified** | Comprehensive engineering `README.md` (`trackguard-2.0`); AI assistance documented in `docs/walkthrough_script.md` & repo notes (`TRACKGUARD_AI_COMPLETE_REVIEW.md` notes scope — check if explicit AI disclosure paragraph should also appear in root `README.md`!). |
| **5 Scaling Questions (<= 200 words each)** | **Complete and verified** | `docs/scaling_answers.md` answers all 5 questions concisely using measured timings (`29.91` vs `60.03` FPS, `32.14` FPS video); verified word counts: `165, 158, 154, 175, 175` words (`<= 200`). |
| **5–8 Minute Walkthrough Video Recording** | **Partially complete (Script exists; Video missing)** | `docs/walkthrough_script.md` exists **but is stale** (written for `1.0` on `:8080` & `max_age=30`), and the actual recorded video (`MP4`/unlisted URL) must still be recorded by the author. |
| **Fresh-clone Docker build test on clean folder** | **Implemented but not verified in clean clone** | Verified inside `D:\Documents\TrackGuard AI 2.0` (`ae06ce2` matches origin); a separate sterile `git clone` Docker build test was not run. |
