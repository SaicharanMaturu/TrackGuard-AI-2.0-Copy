# TrackGuard AI 2.0 — Phase 5E: Final Candidate Selection and Application Integration Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Evaluation Script:** [`scripts/eval_phase5e_app_integration.py`](../../scripts/eval_phase5e_app_integration.py)  
**Result Artifact:** [`results/v2/phase5e_app_integration/phase5e_app_results.json`](../../results/v2/phase5e_app_integration/phase5e_app_results.json)  
**Default Protection Status:** `TrackerConfig.v2_video()` remains **unchanged** (`stage1a_refuse_thresh = 0.0`, `use_nsa_conf = False`). FastAPI `/health`, `/track`, and default sample execution still use original `v2_video()`. Neither candidate has been promoted yet.

---

## 1. Application Pipeline Inspection & Non-Default Integration Mechanism

### 1.1 Findings Before Modification
- [`backend/app/main.py`](../../backend/app/main.py) initializes `YOLOXOnnxDetector(model_path=MODEL_PATH, conf_threshold=0.20)` and exposes `/health` (`tracker_mode = "v2_video_cmc_appearance_p1_p4"`, `version = "2.0.0"`), `POST /track`, `POST /track/sample/{sample_name}`, `GET /track/{job_id}`, and `GET /track/{job_id}/video`.
- [`backend/app/job_manager.py`](../../backend/app/job_manager.py) delegates every video job to [`trackguard/video/processor.py`](../../trackguard/video/processor.py) `process_video(...)`.
- Previously, `process_video()` hardcoded `base_v2 = TrackerConfig.v2_video()`, giving no caller-level mechanism to test candidate `B` or `E` through the real end-to-end app pipeline without modifying default presets.

### 1.2 Safe Non-Default Override Hook (`trackguard/video/processor.py`)
1. Added optional keyword parameter **`tracker_config: TrackerConfig | None = None`** to [`process_video()`](../../trackguard/video/processor.py#L194-L209):
   - When `tracker_config is None` *(all API routes and existing callers)*, `base_v2 = TrackerConfig.v2_video()`.
   - When explicitly supplied *(candidate testing)*, `process_video()` applies `tracker_config` with only `cmc.enabled = use_cmc`, preserving all A6 and NSA settings cleanly.
2. Exported explicit verification fields inside `result["metadata"]` ([`processor.py`](../../trackguard/video/processor.py#L294-L305)): `stage1a_refuse_thresh`, `use_nsa_conf`, `nsa_conf_threshold`, `low_conf_matched`, `low_conf_rejected`.
3. Added regression unit test `test_process_video_accepts_non_default_tracker_config_override` in [`tests/test_api_and_video.py`](../../tests/test_api_and_video.py#L179-L220), confirming both override wiring and unchanged defaults.

---

## 2. Verification of Unchanged Defaults & Test Suite

| Verification Check | Outcome | Evidence |
|---|---|---|
| **Full `pytest` Suite** | **PASS** | `pytest -v -c "D:\Documents\TrackGuard AI 2.0\pyproject.toml" "D:\Documents\TrackGuard AI 2.0\tests"` → **`49 passed, 1 warning in 6.56s`**. |
| **Default FastAPI `/health`** | **PASS** | Verified `{"status":"ready","ready":true,"version":"2.0.0","tracker":"TrackGuardTracker","tracker_mode":"v2_video_cmc_appearance_p1_p4","detector":"yolox_nano_onnx","detector_backend":"onnxruntime"}` and `detector.conf_threshold == 0.20`. |
| **Default `POST /track/sample/mot17_05_moving_8s.mp4?mode=cmc`** | **PASS** | Ran `job_id=bf7df52b4547` (`112` frames @ `36.25 FPS`), confirming metadata reports `stage1a_refuse_thresh: 0.0`, `use_nsa_conf: false`, `total_tracks: 13`, `low_conf_matched: 71`, `low_conf_rejected: 345`. |
| **Preset `TrackerConfig.v2_video()` Snapshot** | **PASS** | Confirmed unchanged in JSON dump (`stage1a_refuse_thresh: 0.0`, `use_nsa_conf: false`, `nsa_conf_threshold: 0.5`, `dup_init_iou_thresh: 0.38`, `enable_low_conf_pass: true`, `enable_low_conf_guard: true`). |

---

## 3. Candidate Comparison Summary: `B` vs. `E`

### 3.1 MOT17-Dev Ground-Truth TrackEval Basis (Phases 5C–5D, `YOLOX-Nano conf=0.20`, `MOT17-05 + 09 + 10`)
*(Reported cleanly as ground-truth development metrics; separate from Section 3.2 application clip telemetry.)*

| Candidate | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` | `e2eFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A` (Current Default `v2_video`)** | `30.34` | `29.19` | `31.71` | `38.20` | `33.88` | `175` | `348` | `1,039` | `15,369` | `31.86` | `11.21` |
| **`B` (`A6 0.65` only)** | `31.96` | `29.56` | `34.73` | `41.49` | `34.25` | **`140`** | **`330`** | `1,025` | `15,327` | `29.41` | `10.89` |
| **`E` (`A6 0.65 + NSA < 0.50`)** | **`32.99`** | **`29.67`** | **`36.87`** | **`42.65`** | **`34.33`** | `144` | `347` | **`1,016`** | **`15,310`** | `29.10` | `10.84` |

### 3.2 Application-Level Video Pipeline Results (`process_video()` + `YOLOX-Nano conf=0.20` + MP4 Export)
*(Disclaimer: Application tests verify runtime validity, speed, memory, and trajectory continuity telemetry on sample inputs; they are not ground-truth TrackEval benchmarks.)*

#### Sample 1 — `samples/mot17_05_moving_8s.mp4` (`112` frames @ `14 FPS`, `640x480`, `8.0s`, moving multi-class street)
| Metric | `A_default_v2_video` | `B_a6_only` | `E_a6_low_nsa_050` |
|---|---:|---:|---:|
| **Config Applied (`stage1a / use_nsa / thresh`)** | `0.0 / False / 0.5` | `0.65 / False / 0.5` | `0.65 / True / 0.5` |
| **MP4 Output Valid (`ftyp`, `112/112` frames, non-black)** | **PASS** (`4,185,927 B`) | **PASS** (`4,185,927 B`) | **PASS** (`4,193,855 B`) |
| **Processing Time / Speed** | `4.20 s` / `26.68 FPS` | `4.19 s` / `26.72 FPS` | `4.30 s` / `26.05 FPS` |
| **Peak Python Traced Memory (`tracemalloc`)** | `6.74 MB` | `6.74 MB` | `6.74 MB` |
| **Confirmed Tracks (`class_counts`)** | `13` (`8 ped, 4 car, 1 bike`) | `13` (`8 ped, 4 car, 1 bike`) | `13` (`8 ped, 4 car, 1 bike`) |
| **Short Tracks (`<= 3` hits) / Max Hits** | `0` / `112` | `0` / `112` | `0` / `112` |
| **Visible Track-Frames / Span Completeness** | `503` / `74.05%` | `503` / `74.05%` | `503` / `74.05%` |
| **Gap Events (`>1` frame) / Gap Frames / `low_conf`** | `22` / `209f` / `71 m / 345 r` | `22` / `209f` / `71 m / 345 r` | `22` / `209f` / `71 m / 345 r` |

#### Sample 2 — `MOT17-09-FRCNN-raw.webm` (`525` frames @ `30 FPS`, `960x540`, `17.5s`, dense stationary walkway)
| Metric | `A_default_v2_video` | `B_a6_only` | `E_a6_low_nsa_050` |
|---|---:|---:|---:|
| **Config Applied (`stage1a / use_nsa / thresh`)** | `0.0 / False / 0.5` | `0.65 / False / 0.5` | `0.65 / True / 0.5` |
| **MP4 Output Valid (`ftyp`, `525/525` frames, non-black)** | **PASS** (`33,941,600 B`) | **PASS** (`33,904,900 B`) | **PASS** (`33,929,631 B`) |
| **Processing Time / Speed** | `18.80 s` / `27.92 FPS` | `18.77 s` / `27.97 FPS` | **`18.28 s` / `28.72 FPS`** |
| **Peak Python Traced Memory (`tracemalloc`)** | `9.73 MB` | `9.64 MB` | **`9.62 MB`** |
| **Confirmed Tracks (`class_counts`)** | `26` (`26 person`) | `29` (`29 person`) | `27` (`27 person`) |
| **Short Tracks (`<= 3` hits) / Mean / Median Hits** | `0` / `123.88` / `87` | `1` / `111.90` / `85` | `1` / `119.96` / **`104`** |
| **Visible Track-Frames / Span Completeness** | `3,221` / `76.45%` | `3,245` / `79.11%` | `3,239` / **`80.71%`** |
| **Gap Events (`>1` frame) / Gap Frames / `low_conf`** | `76` / `1,095f` / `199 m / 1,692 r` | `80` / `1,078f` / `221 m / 1,670 r` | **`73` / `1,063f`** / `215 m / 1,676 r` |

*(Note: All `MOT17-09` frames used `cmc_fallbacks=525` because the camera is static under deadband; `MOT17-05` recorded `cmc_fallbacks=30/112` across all three runs.)*

---

## 4. Operational, Continuity & Implementation Findings

1. **Identity Continuity & Fragmentation on Dense Crowd Application Video (`17.5s` clip):**
   - Both **`B`** and **`E`** substantially improve trajectory completeness over default **`A`** (`76.45% -> 79.11% B -> 80.71% E`) by preventing Stage-1a appearance-mismatched steals.
   - Comparing **`E` vs. `B`** directly on the dense `525`-frame crowd: **`E` generated fewer total confirmed IDs (`27` vs `29`, closer to scene occupancy), a much longer median trajectory (`104` hits vs `85`), fewer track gap events (`73` vs `80` and even fewer than `A`'s `76`), fewer lost-frame gaps (`1,063f` vs `1,078f`), and higher span completeness (`80.71%` vs `79.11%`)**. Damping low-confidence (`< 0.50`) Stage-3b box noise prevented partial `[0.20, 0.50)` updates from jerking Kalman boxes away from upcoming high-confidence detections.
2. **Runtime & Resource Usage:**
   - Across both sample videos, **`E`** matches **`B`** and **`A`** on end-to-end throughput (`26.05 FPS` on `mot17_05_moving_8s`, `28.72 FPS` on `mot17_09_static_17_5s`) and memory (`6.74 MB` and `9.62 MB` peak traced Python heap — zero memory penalty).
3. **Observed Implementation Notes / Environment Behavior:**
   - On Windows hosts lacking `ffmpeg` / matching `libopenh264` on `PATH`, OpenCV `VideoWriter` emits a harmless warning trying `avc1` before cleanly falling back to `mp4v` ([`processor.py:217-222`](../../trackguard/video/processor.py#L217-L222)). All generated `.mp4` files pass OpenCV decode and header validation, and inside the Docker image `ffmpeg` transcodes cleanly to `libx264` browser MP4.
   - `psutil` was not installed in the host Python environment (`process_rss_mb: null`), so RAM was verified precisely via Python `tracemalloc` (`6.74–9.62 MB`).

---

## 5. Final Candidate Recommendation (Awaiting Approval Before Default Change)

**Recommended Final Candidate for Uploaded-Video Application (`TrackerConfig.v2_video()`):**
### **`E` (`E_a6_low_nsa_050`: `stage1a_refuse_thresh = 0.65` + `use_nsa_conf = True` with `nsa_conf_threshold = 0.50`)**

**Justification:**
1. **Superior Combined MOT17-Dev Performance Under Identical `YOLOX-Nano conf=0.20`:** Compared to `B` (`A6` alone), **`E`** gains **`+1.03 HOTA` (`32.99` vs `31.96`)**, **`+1.16 IDF1` (`42.65` vs `41.49`)**, **`+2.14 AssA` (`36.87` vs `34.73`)**, **`+0.08 MOTA`**, **`-9 CLR_FP`**, and **`-17 CLR_FN`**, while outperforming the current `v2_video()` default (`A`) by **`+2.65 HOTA`**, **`+4.45 IDF1`**, and **`-31 IDSW` (`175 -> 144`)**.
2. **Threshold Stability (`0.45–0.55` Plateau):** Phase 5D showed `[0.45, 0.55]` forms a stable performance plateau (`32.97–32.99 HOTA`, `42.65–42.66 IDF1`), with `0.50` aligning directly with `min_det_confidence = 0.50` without needing fractional threshold tuning.
3. **Cleaner Application Video Continuity & Zero Speed/RAM Penalty:** On real multi-class (`mot17_05_moving_8s.mp4`) and dense pedestrian (`525`-frame walkway) application pipelines, **`E`** matches `A`/`B` at `~26–29 FPS` and `~6.7–9.6 MB` Python heap while achieving lower fragmentation than `B` (`27` vs `29` tracks), fewer gap events (`73` vs `80`), higher median track length (`104` vs `85` hits), and best completeness (`80.71%`).
4. **Separation of Presets Preserved:** Promoting **`E`** into `TrackerConfig.v2_video()` leaves `TrackerConfig()` (`1.0`), `TrackerConfig.v2()` (benchmark baseline), and `TrackerConfig.v2_candidate()` (`FRCNN A6`) completely intact.

*No default presets have been changed yet. Stopping here for your approval before updating `TrackerConfig.v2_video()` and Docker `/health` metadata.*
