# TrackGuard AI 2.0 — Phase 3B Final Regression Verification Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, post-Phase-3A & Phase-3B edits)  
**Overall Result:** **PASS** — **21 / 21** saved MOT17 FRCNN sequence outputs match byte-for-byte (`SHA-256` exact), **`41 / 41`** `pytest` tests pass, zero historical metrics/splits were overwritten, and live rebuilt Docker smoke tests passed on `http://localhost:8081`.

---

## 1. Byte-Exact Parity Check Across Saved MOT17 FRCNN Person Outputs

Every comparison ran fresh tracking using `trackguard.eval.mot17.run_tracker_on_sequence()` into an isolated temporary folder (`tempfile.TemporaryDirectory`) and compared raw `.txt` bytes (`SHA-256`) against pre-Phase-3B reference outputs on disk.

### 1A. Development Sequences (`MOT17-05`, `MOT17-09`, `MOT17-10`)
| Config Suite | Reference Artifact Directory | `MOT17-05-FRCNN` (`3486`–`3544` lines) | `MOT17-09-FRCNN` (`2917`–`2950` lines) | `MOT17-10-FRCNN` (`8695`–`8885` lines) | Status |
|---|---|---|---|---|---|
| **`TrackerConfig.v2()`** (`Orig_TrackGuard_2_0`) | `results/v2/dev_p1_p4_validation/.../Orig_TrackGuard_2_0/data/` | `exact=True` (`3486`L, `7a74dacb1ea33fda`) | `exact=True` (`2920`L, `e09b444c0f519d58`) | `exact=True` (`8695`L, `5e3786af58bd5fdf`) | **PASS** |
| **`TrackerConfig.v2_video()`** (`P1+P4` Preset) | `scratch/mot17_dev_9way/.../6_P1_plus_P4/data/` *(Note 1)* | `exact=True` (`3543`L, `ba2998a60dad03ef`) | `exact=True` (`2950`L, `065d2de3fad2df72`) | `exact=True` (`8885`L, `d48d5b4759072f0f`) | **PASS** |
| **TrackGuard `1.0` CMC** | `results/v2/step_a_cmc/.../TG_1_0_cmc/data/` | `exact=True` (`3495`L, `16995b25b2111adc`) | `exact=True` (`2917`L, `56978e9c2354ea2e`) | `exact=True` (`8707`L, `65329c3216312556`) | **PASS** |
| **TrackGuard `1.0` Fast CMC** (`2.0` Step A) | `results/v2/step_a_cmc/.../TG_2_0_fast_cmc/data/` | `exact=True` (`3496`L, `af9797c1132edcfc`) | `exact=True` (`2917`L, `83eb41f3c2fc3144`) | `exact=True` (`8707`L, `dfcc09c5eab026d9`) | **PASS** |
| **TrackGuard `1.0` Guard `c3_unlim`** | `results/low_conf_guard_ablation/.../TrackGuard_cmc_guard_c3_unlim/data/` | `exact=True` (`3544`L, `4ae3dc4728dc9c1a`) | `exact=True` (`2949`L, `2be9b50548511451`) | `exact=True` (`8852`L, `f07992a189579856`) | **PASS** |

*Note 1 (Important Audit Clarification):* Inside `results/v2/dev_p1_p4_validation/`, the folder named `TrackGuard_2_0_P1_P4` actually stores the earlier combined **P1–P4** (`P1+P2+P3+P4`, `HOTA = 44.17`) validation run (`dev_orig_vs_p1_p4.json` confirms `appearance_pass_a_weight=0.15`, `velocity_damp_tau_sec=0.75`), whereas the adopted uploaded-video preset `TrackerConfig.v2_video()` enables **P1 + P4 only** (`44.72` HOTA), whose saved baseline matches `6_P1_plus_P4` byte-for-byte.

### 1B. Held-Out Regression Checks (`MOT17-04`, `MOT17-11` — Regression Check Only, Zero Tuning)
| Config Suite | Reference Artifact Directory | `MOT17-04-FRCNN` | `MOT17-11-FRCNN` | Status |
|---|---|---|---|---|
| **TrackGuard `1.0` CMC** | `results/v2/heldout_1_0_vs_2_0/.../TrackGuard_1_0/data/` | `exact=True` (`27735`L, `41e61607b4e26c28`) | `exact=True` (`5614`L, `09c78ce6606c31dd`) | **PASS** |
| **TrackGuard `2.0` (`v2()`)** | `results/v2/heldout_1_0_vs_2_0/.../TrackGuard_2_0/data/` | `exact=True` (`27747`L, `f54fc1905e4c415c`) | `exact=True` (`5608`L, `1345eeecf4f021bd`) | **PASS** |
| **A6 Candidate (`v2_candidate()`)** | `D:\temp\trackguard_final_heldout\...\Candidate_v2_S1a_065\data\` | `exact=True` (`27748`L, `f902d5c5a9d5b87e`) | `exact=True` (`5607`L, `295e775f52a8f17f`) | **PASS** |

*Summary:* `21 / 21` evaluated MOT17 sequences matched pre-Phase-3B bytes `100%` (`EVERY_CHECK_EXACT_MATCH=True`).

---

## 2. Class-Aware Behavior & Complete `pytest` Suite Verification

Ran `pytest -v` in `D:\Documents\TrackGuard AI 2.0`:
- **Result:** **`41 passed, 1 warning in 10.43s`** (`StarletteDeprecationWarning` for `httpx`).
- **Multi-class tests verified (`tests/test_class_aware.py`):**
  - `test_per_class_nms_suppresses_same_class_and_keeps_cross_class` — PASS
  - `test_yolox_detect_uses_per_class_nms_and_handles_empty` — PASS
  - `test_cross_class_rejection_and_same_class_matching_across_stages` — PASS (`Stage 1a`, `Stage 1b Pass A/B`, and `Stage 3b` all reject overlapping cross-class detections)
  - `test_multiple_classes_track_concurrently_without_step4_suppression` — PASS (rider `person=0` and overlapping `bicycle=1` track concurrently in `v2_video()` with `class_id` exported in summaries)
  - `test_empty_detections_and_existing_person_regression_parity` — PASS
- All `36` prior tests across `test_api_and_video.py`, `test_cmc.py`, `test_low_conf_association.py`, `test_low_conf_guard.py`, `test_tracker.py`, and `test_v2_improvements.py` passed.

---

## 3. Historical Data & Split Integrity Check

- `git diff -- experiments/ results/`: **Empty** — zero historical benchmark JSONs, TrackEval outputs, ID-switch analyses, or `experiments/sequence_split.md` modified.
- Configurations verified unchanged: `TrackerConfig()` (`1.0.0`), `TrackerConfig.v2()` (`2.0.0` benchmark baseline), `TrackerConfig.v2_video()` (`P1 + P4`), and `TrackerConfig.v2_candidate()` (`A6`, still `stage1a_refuse_thresh = 0.0` disabled in default presets).
- `TrackGuard AI 1.0` (`D:\Documents\Trackguard AI`): untouched (`git diff --name-only` empty).

---

## 4. Live Docker Rebuild & Smoke Test (`http://localhost:8081`)

Rebuilt all 3 containers cleanly with the updated Phase 3A + 3B code, cleared an older stopped `trackguard2-*` container-name collision cleanly without touching 1.0 containers, started the stack (`docker compose up -d`), tested live HTTP/video endpoints, and ran clean teardown (`docker compose down`):

| Smoke Test Step | Result | Observed Evidence |
|---|---|---|
| **`docker compose build` (Engine `29.10.2`)** | **PASS** | All 3 images built (`trackguardai20-tracker` context `69.83 kB`, baked `/app/models/yolox_nano.onnx`; `trackguardai20-frontend` via `npm ci` + `tsc && vite build`; `trackguardai20-gateway`). |
| **`GET /` (React UI via Gateway `:8081`)** | **PASS** | `HTTP 200`, `449` bytes. |
| **`GET /health`** | **PASS** | `{"status":"ready","ready":true,"version":"2.0.0","tracker":"TrackGuardTracker","tracker_mode":"v2_video_cmc_appearance_p1_p4","detector":"yolox_nano_onnx","detector_backend":"onnxruntime"}` |
| **`POST /track` (Invalid `.txt` upload)** | **PASS** | Rejected cleanly with `HTTP 400`. |
| **`POST /track/sample/mot17_05_moving_8s.mp4?mode=cmc`** | **PASS** | Returned `HTTP 202` (`job_id=ce240f903f3a`), completed at `100%` in `3.25s` (`34.47 FPS`, `112` frames, `30` CMC fallbacks). |
| **Multi-class Live Output Verification (`GET /track/{job_id}`)** | **PASS** | Returned `13` confirmed tracks across **three classes** (`['bicycle', 'car', 'person']`), `all_have_class_id: True` (up from `11` tracks pre-Phase-3B when class-agnostic NMS/association merged/suppressed overlapping street objects!). |
| **`GET /track/{job_id}/video`** | **PASS** | Returned `video/mp4`, `1,147,133` bytes with valid `ftyp` H.264 MP4 container header. |

---

## 5. Readiness Decision for Next Phase

**GREEN / CLEARED FOR NEXT PHASE (`P1-C` / Phase 2 Algorithm Research):**  
Phase 3A engineering hygiene and Phase 3B class-aware detection & association are fully verified with zero MOT17 FRCNN regression across `21/21` reference runs, `41/41` passing tests, and verified live multi-class Docker execution.
