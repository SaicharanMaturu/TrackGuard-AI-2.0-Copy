# TrackGuard AI 2.0 — Phase 5F: Controlled Promotion of Candidate E Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Promoted Configuration:** Candidate **E** (`v2_video()` = `P1 + P4 + A6 (0.65) + NSA (< 0.50)`), backed by Phase 5A–5E MOT17-dev GT (`32.99 HOTA / 42.65 IDF1 / 34.33 MOTA / 144 IDSW`) and application integration validation (`80.71%` crowd span completeness, `~26–29 FPS`, `~6.7–9.6 MB` heap).  
**Rollback & Fallback Preserved:** Both the original baseline (`TrackerConfig.v2_video_baseline()`) and Candidate **B** fallback (`TrackerConfig.v2_video_a6()`, `140 IDSW / 330 Frag`) remain intact and directly selectable.

---

## 1. Exact Configuration & Integration Changes

| File | Exact Change Applied | Preserved Items |
|---|---|---|
| [`trackguard/config.py`](../../trackguard/config.py#L173-L214) | Added `TrackerConfig.v2_video_baseline()` (exact pre-Phase-5F `P1 + P4` baseline), added `TrackerConfig.v2_video_a6()` (Candidate B fallback: `stage1a_refuse_thresh = 0.65`, NSA off), and promoted Candidate E into `TrackerConfig.v2_video()` (`v2_video_a6()` + `kalman.use_nsa_conf = True`, `nsa_conf_threshold = 0.50`). | `TrackerConfig()`, `TrackerConfig.v2()`, `TrackerConfig.v2_candidate()`, detector `conf_threshold = 0.20`, all CMC & lifecycle settings unchanged. |
| [`backend/app/main.py`](../../backend/app/main.py#L93-L101) | Updated `GET /health` field `"tracker_mode"` to `"v2_video_cmc_appearance_p1_p4_a6_low_nsa"` while keeping `"version": "2.0.0"` (`_V2_VERSION`) unchanged. | `/track`, `/track/sample/{sample_name}`, `/track/{job_id}` continue calling default `process_video()` -> promoted `v2_video()`. |
| [`scripts/eval_yolox_dev.py`](../../scripts/eval_yolox_dev.py#L56-L115), [`eval_phase5d_nsa_sweep.py`](../../scripts/eval_phase5d_nsa_sweep.py#L38-L41), [`eval_phase5e_app_integration.py`](../../scripts/eval_phase5e_app_integration.py#L49-L59) | Anchored explicit baseline construction (`A`, `B`, `C`, `D`, `E`) to `TrackerConfig.v2_video_baseline()` and `v2_video_a6()` so experimental harness IDs remain permanently independent and reproducible. | Existing Phase 5A–5E output files/caches are untouched. |
| [`tests/`](../../tests/) (`test_api_and_video.py`, `test_tracker.py`, `test_eval_yolox_dev.py`, `test_v2_improvements.py`) | Updated preset & `/health` assertions for promoted `v2_video()`, added checks for `/track` metadata reporting Candidate E settings (`0.65`, `True`, `0.50`), and tested explicit rollback via `tracker_config=v2_video_baseline()` and `v2_video_a6()`. | Class-aware, CMC, low-conf pass, low-conf guard, and `v2()` / `1.0` parity assertions remain intact. |

---

## 2. Before-and-After Preset Comparison

| Preset Method | Intended Scope | `stage1a_refuse_thresh` (A6) | `kalman.use_nsa_conf` | `nsa_conf_threshold` | `enable_low_conf_pass` (`P1`) | `dup_init_iou_thresh` (`P4`) | Status After Phase 5F |
|---|---|---:|---:|---:|---:|---:|---|
| **`TrackerConfig()`** | TrackGuard `1.0` baseline | `0.0` | `False` | `0.50` *(inactive)* | `False` | `0.0` | **Unchanged** |
| **`TrackerConfig.v2()`** | TrackGuard `2.0` FRCNN benchmark | `0.0` | `False` | `0.50` *(inactive)* | `False` | `0.0` | **Unchanged** |
| **`TrackerConfig.v2_candidate()`** | TrackGuard `2.0` FRCNN A6 candidate | `0.65` | `False` | `0.50` *(inactive)* | `False` | `0.0` | **Unchanged** |
| **`TrackerConfig.v2_video_baseline()`** | Old video baseline **A** *(rollback)* | `0.0` | `False` | `0.50` *(inactive)* | `True` (`[0.20, 0.50)`, `c<=3`) | `0.38` | **New alias preserving old `v2_video()`** |
| **`TrackerConfig.v2_video_a6()`** | Candidate **B** *(low-IDSW fallback)* | `0.65` | `False` | `0.50` *(inactive)* | `True` | `0.38` | **Preserved as fallback preset** |
| **`TrackerConfig.v2_video()` (Before)** | Previous uploaded-video default | `0.0` | `False` | `0.50` *(inactive)* | `True` | `0.38` | Replaced by Candidate **E** |
| **`TrackerConfig.v2_video()` (After)** | **Promoted uploaded-video default (E)** | **`0.65`** | **`True`** | **`0.50`** | `True` | `0.38` | **Active app default (`/track`)** |

---

## 3. Regression & Parity Verification Results

| Check | Command / Scope | Observed Result |
|---|---|---|
| **Complete `pytest` Suite** | `pytest -v -c "D:\Documents\TrackGuard AI 2.0\pyproject.toml" "D:\Documents\TrackGuard AI 2.0\tests"` | **PASS — `49 passed, 1 warning in 32.70s`** (`StarletteDeprecationWarning` for `httpx`; covers API, video override, class-aware, CMC, NSA Kalman, low-conf guard, and v2 suite). |
| **FRCNN `v2()` Benchmark Parity (`SHA-256`)** | `MOT17-05-FRCNN` via `run_tracker_on_sequence(TrackerConfig.v2())` vs. saved `Orig_TrackGuard_2_0` `.txt` | **PASS — `v2_FRCNN_parity: True`**. |
| **Rollback `v2_video_baseline()` Parity (`SHA-256`)** | `MOT17-05-FRCNN` (`YOLOX` cached) vs. Phase 5C `A_v2_video_baseline` | **PASS — `v2_video_baseline_parity: True`**. |
| **Fallback `v2_video_a6()` Parity (`SHA-256`)** | `MOT17-05-FRCNN` (`YOLOX` cached) vs. Phase 5C `B_v2_video_a6` | **PASS — `v2_video_a6_parity: True`**. |
| **In-Process Override Test (`process_video`)** | `test_process_video_accepts_non_default_tracker_config_override` | **PASS** — `v2_video_baseline()` (`0.0 / False`) and `v2_video_a6()` (`0.65 / False`) override cleanly when passed as `tracker_config=...`. |

---

## 4. Docker Rebuild & Live `:8081` Verification

Rebuilt images with Docker Engine **`29.10.2`** (`docker compose build` — `trackguardai20-tracker` build context `43.36 kB`, `frontend` & `gateway` built cleanly), started all 3 containers on `:8081` (`trackguard2-tracker` healthy, `trackguard2-frontend`, `trackguard2-gateway`) while `TrackGuard 1.0` containers (`trackguard-gateway`, `trackguard-tracker`, `trackguard-frontend`) remained untouched, ran live smoke checks, and cleanly ran `docker compose down`:

| Live Endpoint / Check | Result | Observed Evidence |
|---|---|---|
| **`GET http://localhost:8081/`** | **PASS** | `HTTP 200`, `447` bytes (React UI served via Nginx gateway). |
| **`GET http://localhost:8081/health`** | **PASS** | `{"status": "ready", "ready": true, "version": "2.0.0", "tracker": "TrackGuardTracker", "tracker_mode": "v2_video_cmc_appearance_p1_p4_a6_low_nsa", "detector": "yolox_nano_onnx", "detector_backend": "onnxruntime"}`. |
| **`POST /track/sample/mot17_05_moving_8s.mp4?mode=cmc`** | **PASS** | Accepted `HTTP 202` (`job_id=89cbe9148728`); completed `112` frames in `4.25 s` (**`26.34 FPS`**), `cmc_fallbacks=30`. |
| **Applied Candidate E Metadata Verification (`GET /track/{id}`)** | **PASS** | Verified `"stage1a_refuse_thresh": 0.65`, `"use_nsa_conf": true`, `"nsa_conf_threshold": 0.5`, `"low_conf_matched": 71`, `"low_conf_rejected": 345`, `total_tracks: 13`, classes `['bicycle', 'car', 'person']`. |
| **`GET /track/{id}/video`** | **PASS** | `HTTP 200`, `Content-Type: video/mp4`, **`1,147,188` bytes**, valid ISO MP4 `ftyp` header (`ffmpeg libx264` inside Docker). |

---

## 5. Rollback Procedure

1. **Instant Rollback to Candidate B (`A6` only — `140 IDSW / 330 Frag`):**
   - For isolated video runs: call `process_video(..., tracker_config=TrackerConfig.v2_video_a6())`.
   - For global app default rollback: replace `TrackerConfig.v2_video()` body in [`trackguard/config.py`](../../trackguard/config.py#L202-L214) with `return cls.v2_video_a6()`, update `/health` `"tracker_mode"` in [`backend/app/main.py`](../../backend/app/main.py#L98) to `"v2_video_cmc_appearance_p1_p4_a6"`, and run `docker compose build`.
2. **Full Rollback to Original `v2_video` Baseline (`A` — `P1 + P4` only):**
   - Call `process_video(..., tracker_config=TrackerConfig.v2_video_baseline())`, or set `TrackerConfig.v2_video()` body to `return cls.v2_video_baseline()` and `/health` `"tracker_mode"` to `"v2_video_cmc_appearance_p1_p4"`.

---

## 6. Historical Preservation & Limitations Checklist

- **Historical Benchmarks & Splits Untouched:** Checked `git diff --name-only -- experiments/ results/ docs/scaling_answers.md docs/v1_vs_v2_comparison.md docs/final_candidate_heldout_validation.md` (**empty** — zero modifications to frozen MOT17 splits or historical JSON/evaluation metrics).
- **Held-Out Discipline Respected:** `MOT17-04` and `MOT17-11` were **not** used during Phases 5A–5F.
- **TrackGuard AI `1.0` Untouched:** Verified `git -C "D:\Documents\Trackguard AI" diff --name-only` is empty and 1.0 containers were left intact.
- **Minor Environment Limitations Noted:**
  - Direct FastAPI `TestClient` / Docker stack uses `v2_video()` exclusively; selecting `v2_video_a6()` or `v2_video_baseline()` dynamically without editing `config.py` is exposed via `process_video(..., tracker_config=...)` rather than a new public UI toggle (preserving clean UX per Phase 2/3 specs).
  - Running `pytest` triggers `StarletteDeprecationWarning` (`httpx` / `starlette.testclient`, external package warning).
