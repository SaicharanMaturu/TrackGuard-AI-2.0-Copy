# TrackGuard AI 2.0 — Phase 6: Final Stabilization and RSKD Submission-Readiness Audit

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, uncommitted working changes cleanly layered over commit `ae06ce2`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Audit Nature:** Comprehensive **read-only** stabilization & RSKD Labs CV-2 submission audit. Zero source files, presets, results, splits, or TrackGuard `1.0` files were modified during Phase 6.

---

## 1. Current Verified Architecture and Configuration

### 1.1 Active Promoted Application Configuration (`Candidate E`)
Confirmed in [`trackguard/config.py`](../../trackguard/config.py#L173-L214), [`trackguard/video/processor.py`](../../trackguard/video/processor.py#L194-L305), and [`backend/app/main.py`](../../backend/app/main.py#L46-L101):
- **Detector (`YOLOXOnnxDetector`):** `models/yolox_nano.onnx`, `416x416`, ONNX Runtime `CPUExecutionProvider` (OpenCV DNN fallback), `conf_threshold = 0.20`, `nms_threshold = 0.45`, **Phase 3B per-class NMS** across `TRACKABLE_COCO_CLASSES` (`person, bicycle, car, motorcycle, bus, train, truck, boat`).
- **Uploaded-Video Tracker (`TrackerConfig.v2_video()` -> Promoted Candidate E):**
  - 8-D linear Kalman (`BoxKalmanFilter`, Joseph covariance update, `kalman.py`) with **confidence-adaptive NSA scaling enabled** (`use_nsa_conf = True`, `nsa_conf_threshold = 0.50`, `nsa_conf_min = 0.05`, `nsa_noise_floor = 1.0`, `nsa_noise_scale = 4.0`).
  - **Stage-1a appearance veto enabled** (`stage1a_refuse_thresh = 0.65`) + Stage-1b `Pass A` (`0.75`) / `Pass B` (`0.85`) 72-D dual-region HSV matching (`v_weight = 0.10`).
  - **Class-compatible gating enabled** (`enforce_class_match = True`, `association.py`) across all matching stages (`1a`, `1b`, `2`, `3b`, and Step-4 birth suppression).
  - **P1 guarded low-confidence recovery** (`enable_low_conf_pass = True`, `[0.20, 0.50)`, `low_pass_min_iou = 0.40`, `low_pass_max_consecutive = 3`) + **P4 Step-4 duplicate suppression** (`dup_init_iou_thresh = 0.38`, `dup_init_sim_thresh = 0.85`, `dup_init_ioa_thresh = 0.80`).
  - **P2 and P3 remain disabled** (`appearance_pass_a_weight = 0.0`, `velocity_damp_after_sec = None`).
  - **CMC & Lifecycle:** Fast LK optical flow + RANSAC partial affine (`fast_mode = True`, clean single `reset()`, static deadband `0.4 px`), `freeze_size_on_miss = True`, `max_lost_seconds = 4.0`.
- **Preserved Benchmark & Rollback Presets (`config.py`):**
  - `TrackerConfig()` (`1.0.0` baseline) — **unchanged**.
  - `TrackerConfig.v2()` (`2.0.0` frozen FRCNN benchmark baseline) — **unchanged**.
  - `TrackerConfig.v2_candidate()` (FRCNN A6 `0.65` research candidate) — **unchanged**.
  - `TrackerConfig.v2_video_a6()` (Candidate B fallback: A6 `0.65`, NSA `False`) — **preserved**.
  - `TrackerConfig.v2_video_baseline()` (Original P1+P4 baseline A: A6 `0.0`, NSA `False`) — **preserved**.
  - `process_video(..., tracker_config=...)` supports isolated overrides cleanly while keeping default API jobs on `TrackerConfig.v2_video()`.

### 1.2 Web Stack & Endpoints
- **`gateway` (`gateway/nginx.conf`, `:8081 -> :80`):** Proxies `/health`, `/track`, `/samples`, `/docs` -> `tracker:8000`, and `/` -> `frontend:80`.
- **`tracker` (`backend/app/`):** Exposes `GET /health` (`tracker_mode = "v2_video_cmc_appearance_p1_p4_a6_low_nsa"`, `version = "2.0.0"`), `POST /track` (`<= 20s`, `<= 100 MB`), `POST /track/sample/{name}`, `GET /track/{job_id}`, `GET /track/{job_id}/video` (H.264 `libx264` MP4 via `ffmpeg` in Docker), `GET /track/{job_id}/input`, and `GET /samples`.
- **`frontend` (`frontend/src/App.tsx`, `types.ts`, `TrajectoryViewer.tsx`):** Drag-and-drop / sample trigger, `CMC` vs `Baseline` toggle, live `500 ms` progress bar, side-by-side original vs. annotated MP4 playback, Identity Registry table (`track_id`, `class_name`, `first_seen`, `last_seen`, `total_hits`, span bars), and interactive 2D SVG trajectory viewer.

---

## 2. Test and Docker Verification Status

*(Verified in Phase 5F with zero subsequent source edits.)*

| Verification Suite | Scope | Status | Observed Evidence |
|---|---|---|---|
| **Complete `pytest` Suite** | API, override hook, class-aware NMS/matching, CMC, NSA Kalman thresholds/stability, low-conf pass & guard, `v2` suite (`8` files) | **PASS** | **`49 passed, 1 warning in 32.70s`** (`StarletteDeprecationWarning` for external `httpx`/`starlette.testclient`). |
| **FRCNN & Rollback Parity (`SHA-256`)** | `MOT17-05-FRCNN` via `v2()` FRCNN, `v2_video_baseline()` YOLOX, `v2_video_a6()` YOLOX | **PASS** | `v2_FRCNN_parity: True`, `v2_video_baseline_parity: True`, `v2_video_a6_parity: True`. |
| **Docker Rebuild & Live `:8081` Smoke Test** | Engine `29.10.2`, `.dockerignore` (`43.36 kB` tracker context), `npm ci` frontend, `ffmpeg` H.264 MP4 | **PASS** | `GET /` `200`, `/health` reported `v2_video_cmc_appearance_p1_p4_a6_low_nsa`, `POST /track/sample/mot17_05_moving_8s.mp4?mode=cmc` (`job_id=89cbe9148728`) finished `112` frames @ `26.34 FPS`, confirmed `stage1a_refuse_thresh: 0.65`, `use_nsa_conf: true`, `nsa_conf_threshold: 0.5`, `13` tracks (`['bicycle', 'car', 'person']`), valid `1,147,188`-byte MP4; TrackGuard `1.0` containers untouched. |
| **Host Clean TS/Frontend Build (`Phase 3A`)** | `frontend/npm ci`, `npx tsc --noEmit`, `npm run build` | **PASS (Phase 3A)** | `frontend/` source was not modified after Phase 3A. |
| **Sterile Fresh-Clone Docker Test** | `git clone` into empty clean directory -> `docker compose up --build -d` | **REQUIRES VERIFICATION** | Not yet executed after Phase 3A/3B/5F changes (and uncommitted edits are not yet committed to Git). |

---

## 3. Assignment Deliverables Checklist

| Deliverable (RSKD CV-2 Rubric) | Classification | Verified Current Status & Evidence |
|---|---|---|
| **One-command Docker startup (`docker compose up --build`)** | **Requires Verification (Post-Commit)** | Works locally in working tree on port **`8081:80`** (`trackguard2-*` healthy); **needs:** (a) committing Phase 3A–5F files so fresh clones include them, (b) confirming `8081` vs `8080` submission port choice, and (c) running one sterile `git clone` build test. |
| **README instructions & API documentation** | **Incomplete (Stale Docs)** | Comprehensive structure exists in [`README.md`](../../README.md), **but** Sections `2, 4, 5, 8, 10, 11` omit Candidate E (`A6 0.65` + `NSA < 0.50`) promotion, Phase 3B per-class NMS/association, `/health` `tracker_mode` (`v2_video_cmc_appearance_p1_p4_a6_low_nsa`), `49` test count (currently says `33`), and YOLOX-Nano Phase 5 dev benchmarks. |
| **Required results table (HOTA, IDF1, MOTA, ID switches)** | **Incomplete (Benchmark Done; README Sync Needed)** | Held-out FRCNN table in [`README.md`](../../README.md#L267-L287) (`1.0` `46.54 HOTA` vs `2.0` `50.92 HOTA`, `IDSW 142 -> 80`) matches `heldout_1_0_vs_2_0.json` cleanly, and `A6` FRCNN held-out (`53.02 HOTA`, `60 IDSW`) exists in [`docs/final_candidate_heldout_validation.md`](../final_candidate_heldout_validation.md). **However**, Phase 5A–5E `YOLOX-Nano` dev results (`30.34 -> 32.99` HOTA, `IDSW 175 -> 144`) are not yet summarized separately in `README.md`. |
| **Dataset split documentation** | **Complete** | [`experiments/sequence_split.md`](../../experiments/sequence_split.md) defines `02/05` tuning vs `04/11` held-out (committed pre-tuning in `dc9bdb3`); dev sequences (`05/09/10`) are documented in `docs/research_audit/`. |
| **Three ID-switch explanations with before/after evidence** | **Complete (Needs Minor Clarification Note)** | [`evidence/id_switch_summary.md`](../../evidence/id_switch_summary.md) + `3` high-res annotated PNGs in `evidence/id_switch_examples/` verify Cases 1–3 cleanly (`GT 85`, `GT 14`, `GT 36`). Clarify that Case 3 describes `v2_video_baseline()` (`pre-Phase-5F P1+P4`) prior to promoting A6 `0.65`. |
| **5–8 minute walkthrough script & recording** | **Incomplete (Script Stale; Video Missing)** | [`docs/walkthrough_script.md`](../walkthrough_script.md) is stuck on **TrackGuard `1.0`** (`:8080`, `max_age=30`, `33.03 -> 35.44`, `13` tests, legacy `results/id_switches/` paths). **No recorded video exists yet (`10` grading points outstanding).** |
| **Five scaling questions and answers (`<= 200` words each)** | **Complete** | [`docs/scaling_answers.md`](../scaling_answers.md) covers Q1–Q5 using measured FPS (`29.91` vs `60.03`). Verified word counts directly: **`Q1: 173`, `Q2: 164`, `Q3: 160`, `Q4: 183`, `Q5: 182` words** (all `<= 200`!). |
| **Reproducible experiment commands** | **Incomplete (Script Docs Missing in README)** | FRCNN evaluator commands exist; [`scripts/eval_yolox_dev.py`](../../scripts/eval_yolox_dev.py) and [`scripts/eval_phase5d_nsa_sweep.py`](../../scripts/eval_phase5d_nsa_sweep.py) are self-contained and verified, but should be documented in `README.md` alongside preset rollback usage. |
| **AI-tool usage and attribution documentation** | **Incomplete (Missing from Root `README.md`)** | Only briefly mentioned in stale [`docs/walkthrough_script.md:38`](../walkthrough_script.md#L38) and internal `TRACKGUARD_AI_COMPLETE_REVIEW.md` — **absent from root `README.md`**. |

---

## 4. Documentation Inconsistencies Inventory

| Document & Lines | Stale / Mismatched Content | Current Ground-Truth Implementation / Required Fix |
|---|---|---|
| [`README.md`](../../README.md) (`L47, L55, L91, L155, L212-239, L436, L455, L463`) | Describes `v2_video()` as `P1 + P4 only`, Stage 1a without appearance check, and `kalman.py` without confidence-adaptive noise. | Update clearly to explain **Promoted Candidate E** (`P1 + P4 + A6 stage1a_refuse_thresh=0.65 + NSA conf < 0.50`), **Phase 3B per-class NMS & association**, and preserved rollback aliases `v2_video_a6()` (Candidate B) & `v2_video_baseline()`. |
| [`README.md`](../../README.md) (`L335-387`) | Shows `/health` `tracker_mode: "v2_video_cmc_appearance_p1_p4"`, `/track` excerpt with `total_tracks: 11`, no `stage1a_refuse_thresh`/`use_nsa_conf` fields. | Update `/health` & `/track` example outputs using actual Phase 5F Docker evidence (`tracker_mode: "v2_video_cmc_appearance_p1_p4_a6_low_nsa"`, `total_tracks: 13`, classes `bicycle, car, person`, `stage1a_refuse_thresh: 0.65`, `use_nsa_conf: true`). |
| [`README.md`](../../README.md) (`L483`, & missing section) | Claims `33 pytest` tests; lacks AI usage disclosure section; lacks Phase 5 `YOLOX-Nano` dev metric table (`separated` from FRCNN!). | Update to **`49 pytest` tests**, add an explicit **AI Tool Usage & Attribution** section, and add a **clearly separated** `YOLOX-Nano` MOT17-dev table (`30.34 -> 32.99 HOTA`, `IDSW 175 -> 144`) while preserving FRCNN held-out tables verbatim. |
| [`docs/walkthrough_script.md`](../walkthrough_script.md) (`L1-43`) | Entirely TrackGuard `1.0` (`http://localhost:8080`, `max_age=30`, `MOT17-05 33.03->35.44`, `13 pytest`, `results/id_switches/*.png`). | Rewrite end-to-end for TrackGuard `2.0` + Candidate E (`:8081` or chosen port, `4.0s` retention, HSV + A6 + NSA `<0.50`, class-aware live multi-class demo, `46.54 -> 50.92` held-out FRCNN + `30.34 -> 32.99` YOLOX dev, `49` tests, `evidence/id_switch_examples/`). |
| [`docs/final_readiness_report.md`](../final_readiness_report.md) (`L13, L33, L45-48`) | Claims `.dockerignore` does not exist (`L45`), `total_tracks: 11` (`L13`), pre-`ae06ce2` uncommitted file list (`L46-48`). | Archive or refresh after stabilization commit to match `.dockerignore` (`43.36 kB` context), `49` tests, and promoted Candidate E (`13` sample tracks). |
| [`docs/FINAL_VERIFICATION_REPORT.md`](../FINAL_VERIFICATION_REPORT.md) (`L1-99`) | Copy of TrackGuard `1.0` report (`D:\Documents\Trackguard AI`, `:8080`, `1.0.0`, `13` tests). | Label explicitly as archived `1.0` verification report (or replace with clean `2.0` final verification report). |
| [`frontend/src/App.tsx`](../../frontend/src/App.tsx) (`L233-234`) | Dropdown labels `mode="baseline"` as `"Version A: Baseline (Kalman + Custom Assoc)"`, even though `mode=baseline` in 2.0 runs `v2_video()` with only `cmc.enabled=False` (keeping P1, P4, A6, NSA, appearance, and `freeze_size` active). | Clarify dropdown label to `"No-CMC Mode (TrackGuard 2.0 without CMC)"` vs `"Improved Mode (TrackGuard 2.0 + CMC)"` without adding any `P1–P4/A6/NSA` knobs. |
| [`evidence/id_switch_summary.md`](../../evidence/id_switch_summary.md) (`L48-63`) & [`README.md`](../../README.md#L304-L306) | Labels Case 3 as `TrackerConfig.v2_video()`. | Clarify as **pre-Phase-5F `v2_video_baseline()` (`P1 + P4`)** (Case 3 directly motivated promoting A6 `0.65` in Phase 5F). |
| [`.gitignore`](../../.gitignore) (`L42-45`) | Ignores `results/low_conf_iou_ablation/diagnostics/*.mp4`, leaving **`109.06 MB`** of Phase 5E `.mp4` clips + `yolox_detections_cache.json` + `_repro_tmp/` untracked/unignored inside `results/v2/phase5*/`. | Add `results/**/*.mp4`, `results/**/yolox_detections_cache.json`, and `results/**/_repro_tmp/` to `.gitignore` so clean commits keep only compact result JSONs (`~10–50 KB`) and never stage `~125 MB` of rendered MP4s/caches. |

---

## 5. ID-Switch Evidence Status Verification

Inspected [`evidence/id_switch_summary.md`](../../evidence/id_switch_summary.md) and verified PNG files on disk under `evidence/id_switch_examples/` and `results/id_switches/`:

| Case | Sequence & Config | GT ID & Trackers | Frame Gap | Visual File Present & Verified | Root Cause Accuracy Check |
|---|---|---|---|---|---|
| **Case 1** | `MOT17-04-FRCNN` (Held-Out Still, `TrackerConfig.v2()`) | `GT 85`: `ID 19` (`F36`) → `ID 31` (`F53`) | `17f` (`0.57 s < 4.0 s`) | [`case1_mot17_04_gt85_id19_to_31.png`](../../evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png) (`1,319,976 B`) | **Verified accurate.** `ID 19` stayed active (`tsu=0`) via Stage 1a geometry and grabbed overlapping `GT 89` (`IoU=0.89`), skipping Stage-1b appearance check; `ID 19` never expired. |
| **Case 2** | `MOT17-11-FRCNN` (Held-Out Moving, `TrackerConfig.v2()`) | `GT 14`: `ID 10` (`F314`) → `ID 24` (`F338`) | `24f` (`0.80 s < 4.0 s`) | [`case2_mot17_11_gt14_id10_to_24.png`](../../evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png) (`1,416,678 B`) | **Verified accurate.** Fast CMC tracked cleanly (`180` inliers, `0.236 px`), but `GT 14` fell `< 0.50` at F315 while crossing dark-clothed `GT 25`; Stage 1a geometry shifted `ID 10` onto `GT 25` (`IoU=0.94`). |
| **Case 3** | `MOT17-05-FRCNN` (Dev Moving, `v2_video_baseline()` / `6_P1_plus_P4`) | `GT 36`: `ID 22` (`F305`) → `ID 24` (`F311`) | `6f` (`0.43 s < 4.0 s`) | [`case3_mot17_05_gt36_id22_to_24.png`](../../evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png) (`919,946 B`) | **Verified genuine active switch (`lost_seconds == 0.0`), minor label update needed.** `GT 36` dipped into `[0.20, 0.50)` at F306 (`IoU=0.79`), but Stage 1a grabbed neighbor `GT 33` (`IoU=0.82`) before P1 Stage 3b ran. *(Clarify `v2_video_baseline()` so readers see this occurred prior to Phase 5F's Stage-1a A6 promotion.)* |

---

## 6. Missing Submission Requirements

1. **Recorded 5–8 Minute Walkthrough Video (`10` RSKD grading points):** Script (`docs/walkthrough_script.md`) is out of date (`1.0`), and the video itself must be recorded & hosted/uploaded after documentation alignment.
2. **Documentation & Attribution Sync (`README.md`, `docs/`):** Add explicit AI-tool usage disclosure in `README.md`, update `README.md` + `docs/walkthrough_script.md` + `docs/final_readiness_report.md` for Candidate E (`v2_video()`), Phase 3B class awareness, `49` tests, and separate FRCNN vs `YOLOX-Nano` dev tables.
3. **Git Hygiene & `.gitignore` Protection + Clean Commit:** Exclude `~125 MB` of rendered Phase 5 `.mp4` videos (`109.06 MB`), `yolox_detections_cache.json`, and `_repro_tmp/` in `.gitignore`, verify zero secrets, and commit stabilized code/docs cleanly on branch `trackguard-2.0`.
4. **Sterile Fresh-Clone `docker compose up --build -d` Smoke Verification:** Verify that cloning the committed snapshot into a clean empty folder builds and runs `/health`, `/` UI, invalid upload, and valid tracking without relying on untracked local state.
5. **Confirm Submission Host Port (`8081` vs `8080`):** Currently `docker-compose.yml` uses `8081:80` to coexist with local `1.0` (`8080:80`). Either confirm `8081` consistently everywhere (including `walkthrough_script.md`) OR switch `docker-compose.yml` + docs cleanly to `8080` for standalone reviewer cloning.

---

## 7. Exact Remaining Work in Priority Order

*(Strict operational & documentation stabilization sequence — zero algorithm/parameter tuning recommended before submission.)*

1. **Priority 1 — `.gitignore` Safety & Minimal Code Clarifications:**
   - Update `.gitignore` to ignore `results/**/*.mp4`, `results/**/yolox_detections_cache.json`, and `results/**/_repro_tmp/`.
   - Clarify dropdown wording in [`frontend/src/App.tsx:233-234`](../../frontend/src/App.tsx#L233-L234) (`No-CMC Mode` vs `Improved CMC`).
   - *(Optional Engineering Polish if desired before final commit — check with user):* Add lightweight `JobManager` JSON persistence + FIFO cap (`<= 50` jobs) in [`backend/app/job_manager.py`](../../backend/app/job_manager.py) and full-stream duration fallback check in `validate_video_file` (`processor.py`).
2. **Priority 2 — Documentation Synchronization (`README.md` & `docs/`):**
   - Update [`README.md`](../../README.md) with Candidate E (`stage1a_refuse_thresh=0.65`, `use_nsa_conf=True`, `threshold=0.50`), rollback options (`v2_video_a6()`, `v2_video_baseline()`), Phase 3B per-class NMS/gating, updated `/health` & `/track` JSON examples, **`49` tests**, **AI Tool Usage & Attribution section**, and clearly separated **`YOLOX-Nano` Phase 5 dev table** alongside untouched **FRCNN held-out tables**.
   - Rewrite [`docs/walkthrough_script.md`](../walkthrough_script.md) to match `2.0` + Candidate E, `:8081` (or `8080`), `49` tests, and `evidence/id_switch_examples/`.
   - Clarify `v2_video_baseline()` on Case 3 in [`evidence/id_switch_summary.md`](../../evidence/id_switch_summary.md) and update [`docs/final_readiness_report.md`](../final_readiness_report.md) + archive-label [`docs/FINAL_VERIFICATION_REPORT.md`](../FINAL_VERIFICATION_REPORT.md).
3. **Priority 3 — Re-verify Tests, Clean Commit & Sterile Fresh-Clone Docker Test:**
   - Run full `pytest -v` (`49+` tests) and secret scan; commit clean staged files on `trackguard-2.0` without including `.mp4`/cache/raw `trackeval/` dumps.
   - Clone committed branch `trackguard-2.0` into a fresh temporary folder and run `docker compose up --build -d` + `/health` + `/track` live smoke test cleanly.
4. **Priority 4 — Record & Submit Walkthrough Video (User Action):**
   - Record the 5–8 minute screen capture with voiceover following the synced `docs/walkthrough_script.md` and submit privately as instructed.

---

## 8. Risks and Limitations

1. **MOT17 Exposure & Generalization Ceiling:** All `7` GT-labeled `MOT17Labels/train/` FRCNN sequences (`02, 04, 05, 09, 10, 11, 13`) have prior historical exposure (`04` and `11` had 4 prior benchmark rounds + diagnostics). Phase 5 `YOLOX-Nano` results (`30.34 -> 32.99` HOTA on `05+09+10`) prove clear development gains under the app detector, **but cannot claim untouched independent MOT17 test validation**. *(Any truly unseen benchmark claim would require external datasets like DanceTrack/MOT20 or MOTChallenge test-server evaluation.)*
2. **Appearance Ambiguity in Dark/Similar Clothing (`60` residual `A6` held-out IDSW):** 72-D HSV histograms lack spatial CNN structure; heavy dark-coat crowds still trigger geometric swaps when `sim >= 0.65`.
3. **Global 4-DOF CMC vs. 3D Depth Parallax (`MOT17-11`) & Fixed `dt = 1.0`:** Pure planar partial affine cannot separate foreground/background radial parallax, and `processor.py` still assumes uniform frame pacing (`dt = 1.0` in Kalman predict).
4. **Volatile In-Memory `JobManager` (`job_manager.py:55-158`):** Container restarts clear job lookup state (`404`), and uploaded/output `.mp4` files accumulate unbounded on disk unless `JobManager` persistence + FIFO eviction (`<= 50` jobs) is added.
5. **Large Untracked Binary Risk:** Leaving `results/v2/phase5e_app_integration/*.mp4` (`109.06 MB`) unignored creates accidental repo-bloat risk during `git add`.

---

## Closing Assessment: Submission-Readiness Verdict

**Verdict: MECHANICALLY & SCIENTIFICALLY SOLID (`TrackGuard AI 2.0 + Candidate E`), CONDITIONALLY READY PENDING STABILIZATION & VIDEO RECORDING.**

- **Tracker, API, Frontend & Tests (`75–80%` already complete and verified):** The custom MOT engine, Phase 3A/3B fixes, Phase 5A–5F evidence-backed Candidate E promotion, rollback presets, `49/49` `pytest` pass, and live `:8081` Docker build + video smoke test all work cleanly with zero historical benchmark corruption and TrackGuard `1.0` preserved intact.
- **Not Yet Submission-Ready As-Is Until Priorities 1–4 Close:** Submitting today without fixing `.gitignore` (`109 MB` MP4s), updating stale `README.md` / `walkthrough_script.md` (`1.0` text), adding root `README.md` AI attribution, verifying a sterile committed `git clone`, and recording the `5–8 minute` walkthrough video (`10` grading points) would cause preventable rubric deductions and documentation contradictions. Fixing those targeted items makes the entire RSKD Labs CV-2 package coherent, reproducible, and submission-ready.
