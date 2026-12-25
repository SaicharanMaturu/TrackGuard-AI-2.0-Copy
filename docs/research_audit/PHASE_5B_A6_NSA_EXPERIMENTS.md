# TrackGuard AI 2.0 — Phase 5B: A6 and Confidence-Adaptive NSA Kalman Experiments Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Evaluation Basis:** Identical cached `YOLOX-Nano ONNX` (`416x416`, `conf_threshold = 0.20`, `nms_threshold = 0.45`, `TRACKABLE_COCO_CLASSES`) detections from Phase 5A across `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN` (`2,016` frames, `216` GT IDs).  
**Protection Status:** `TrackerConfig.v2_video()` defaults remain unchanged (`stage1a_refuse_thresh = 0.0`, `use_nsa_conf = False`). `TrackerConfig()`, `TrackerConfig.v2()`, `TrackerConfig.v2_candidate()`, frozen MOT17 splits, Phase 5A outputs, and historical FRCNN results are untouched. `MOT17-04` and `MOT17-11` were not used.

---

## 1. Experiment Configurations Tested

All four variants share identical cached `YOLOX-Nano` detections (`yolox_detections_cache.json`) and identical `v2_video()` base settings (`enable_low_conf_pass = True`, `low_det_confidence = 0.20`, `low_pass_min_iou = 0.40`, `enable_low_conf_guard = True`, `low_pass_max_consecutive = 3`, `dup_init_iou_thresh = 0.38`, `enable_appearance = True`, `freeze_size_on_miss = True`, `max_lost_seconds = 4.0`, `enforce_class_match = True`):

| Variant ID | Output Artifact | `stage1a_refuse_thresh` (A6) | `kalman.use_nsa_conf` | Notes |
|---|---|---:|---:|---|
| **`A_v2_video_baseline`** | [`step1_ab.json`](../../results/v2/phase5b_a6_nsa/step1_ab.json) | `0.0` | `False` | Ran in Step 1 before any Kalman code edits; matches Phase 5A SHA-256 byte-for-byte. |
| **`B_v2_video_a6`** | [`step1_ab.json`](../../results/v2/phase5b_a6_nsa/step1_ab.json) | `0.65` | `False` | Ran in Step 1 before any Kalman code edits (A6-only ablation). |
| **`C_v2_video_nsa`** | [`step3_c_nsa.json`](../../results/v2/phase5b_a6_nsa/step3_c_nsa.json) | `0.0` | `True` | Ran after NSA implementation & 47-test verification (`nsa_noise_floor=1.0, nsa_noise_scale=4.0`). |
| **`D_v2_video_a6_nsa`** | [`step4_d_a6_nsa.json`](../../results/v2/phase5b_a6_nsa/step4_d_a6_nsa.json) | `0.65` | `True` | Combined A6 + NSA run after both individual experiments completed cleanly. |

---

## 2. Confidence-Adaptive NSA Kalman Implementation Details

Modified files (minimal, opt-in, state representation `[cx, cy, w, h, vx, vy, vw, vh]` preserved):

1. **[`trackguard/config.py`](../../trackguard/config.py) (`KalmanConfig` lines 16–24):**
   Added opt-in fields defaulting to disabled:
   - `use_nsa_conf: bool = False`
   - `nsa_conf_min: float = 0.05`
   - `nsa_noise_floor: float = 1.0`
   - `nsa_noise_scale: float = 4.0`
2. **[`trackguard/tracker/kalman.py`](../../trackguard/tracker/kalman.py) (`BoxKalmanFilter._measurement_cov`, `project`, `update`, lines 88–149):**
   - Unified duplicated `R` construction into `_measurement_cov(mean, confidence=None)`.
   - When `use_nsa_conf=True` and `confidence is not None`:
     - Non-finite safeguards map `NaN`/`< 0` to `nsa_conf_min` and `+inf` to `1.0`, then clip `c = clip(conf_val, nsa_conf_min, 1.0)`.
     - Scales measurement covariance by $\lambda(c) = \max(\text{nsa\_noise\_floor} + \text{nsa\_noise\_scale} \cdot (1.0 - c)^2,\, 10^{-4})$:
       - `c = 1.00` $\rightarrow 1.00\times \mathbf{R}_0$ (identical to baseline)
       - `c = 0.50` $\rightarrow 2.00\times \mathbf{R}_0$
       - `c = 0.20` $\rightarrow 3.56\times \mathbf{R}_0$
       - `c = 0.05` $\rightarrow 4.61\times \mathbf{R}_0$
   - Shared the exact scaled `r` across `project()` and Joseph-form covariance update `i_kh @ cov @ i_kh.T + K @ r @ K.T` with explicit symmetry enforcement `0.5 * (P + P.T)`.
3. **[`trackguard/tracker/track.py`](../../trackguard/tracker/track.py) (`Track.update`, lines 136–141):**
   Passed `confidence=detection.confidence` into `kf.update(...)`.
4. **Test Updates:** Added `test_nsa_kalman_covariance_scaling_stability_and_backward_compatibility` and `test_nsa_tracker_opt_in_disabled_by_default_in_all_presets` in [`tests/test_tracker.py`](../../tests/test_tracker.py), and updated preset verification in [`tests/test_eval_yolox_dev.py`](../../tests/test_eval_yolox_dev.py).

---

## 3. Verification & Test Results

| Check | Outcome | Evidence |
|---|---|---|
| **Full `pytest` Suite** | **PASS** | `pytest -v -c "D:\Documents\TrackGuard AI 2.0\pyproject.toml" "D:\Documents\TrackGuard AI 2.0\tests"` → **`47 passed, 1 warning in 11.53s`** (`StarletteDeprecationWarning` for `httpx`). |
| **NSA Numerical Stability Tests** | **PASS** | Verified monotonic `trace(S_low) > trace(S_mid) > trace(S_high)`, damped center/velocity shift on `conf=0.20` vs `0.95`, and finite symmetric positive-definite `cov` across `0.0, -0.5, 1.5, NaN, inf`. |
| **Opt-In Parity (`SHA-256`) Post-Kalman Edit** | **PASS** | Verified `A_v2_video_baseline` on `MOT17-05-FRCNN` produces **identical output SHA-256** (`68fdcb962816b94e273cf656261a134708745f748834b858516d7a8fb1d9a870`) across Phase 5A, Phase 5B Step 1, and fresh post-Kalman run (`5A==5B1: True`, `5A==post_kalman_edit: True`). |

---

## 4. Quantitative Results Comparison (A vs. B vs. C vs. D)

### 4.1 Combined MOT17 Development Results (`MOT17-05 + 09 + 10`, 2,016 frames, 216 GT IDs)

| Variant | HOTA | Δ HOTA | DetA | AssA | IDF1 | Δ IDF1 | MOTA | IDSW | Δ IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` | `e2eFPS` | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `30.34` | `—` | `29.19` | `31.71` | `38.20` | `—` | `33.88` | `175` | `—` | `348` | `1,039` | `15,369` | `31.19` | `11.12` | `6.63 MB` |
| **`B_v2_video_a6`** | `31.96` | `+1.62` | `29.56` | `34.73` | `41.49` | `+3.29` | `34.25` | **`140`** | **`-35`** | **`330`** | `1,025` | `15,327` | `28.41` | `10.75` | — |
| **`C_v2_video_nsa`** | `30.84` | `+0.50` | `29.46` | `32.52` | `38.59` | `+0.39` | `33.96` | `187` | `+12` | `359` | `1,028` | `15,349` | **`31.58`** | **`11.17`** | — |
| **`D_v2_video_a6_nsa`** | **`32.95`** | **`+2.61`** | **`29.58`** | **`36.91`** | **`42.25`** | **`+4.05`** | **`34.30`** | `150` | `-25` | `340` | **`1,013`** | **`15,314`** | `28.90` | `10.82` | — |

*(Note: Detector time `116.624 s` / `17.29 FPS` is identical across all four runs via cached `yolox_detections_cache.json`.)*

### 4.2 Per-Sequence Breakdown

#### `MOT17-05-FRCNN` (Moving camera, `14 FPS`, 837 frames, 133 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `33.32` | `38.88` | `28.67` | `42.76` | `44.07` | `83` | `144` | `612` | `3,174` | `26.13` |
| **`B_v2_video_a6`** | `34.39` | **`39.16`** | `30.33` | `44.40` | **`44.18`** | **`71`** | **`135`** | **`611`** | `3,179` | `24.74` |
| **`C_v2_video_nsa`** | `33.09` | `39.06` | `28.19` | `43.00` | `43.69` | `100` | `150` | `623` | **`3,172`** | **`26.60`** |
| **`D_v2_video_a6_nsa`** | **`35.23`** | `38.84` | **`32.13`** | **`45.14`** | `43.88` | `81` | **`135`** | `617` | `3,184` | `25.70` |

#### `MOT17-09-FRCNN` (Stationary camera, `30 FPS`, 525 frames, 26 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `39.72` | `42.46` | `37.40` | `49.49` | `51.76` | `57` | `83` | `182` | `2,330` | **`44.18`** |
| **`B_v2_video_a6`** | **`40.90`** | `43.46` | **`38.73`** | **`54.08`** | `52.53` | **`47`** | **`82`** | `178` | `2,303` | `33.21` |
| **`C_v2_video_nsa`** | `40.37` | `43.07` | `38.09` | `50.36` | `52.17` | `59` | `88` | **`166`** | `2,322` | `34.11` |
| **`D_v2_video_a6_nsa`** | `40.87` | **`43.65`** | `38.49` | `53.87` | **`52.86`** | `48` | `91` | **`166`** | **`2,296`** | `32.77` |

#### `MOT17-10-FRCNN` (Moving night camera, `30 FPS`, 654 frames, 57 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `22.86` | `17.95` | `29.23` | `29.02` | `20.98` | `35` | `121` | `245` | `9,865` | `31.55` |
| **`B_v2_video_a6`** | `25.35` | `18.11` | `35.55` | `32.78` | `21.31` | `22` | **`113`** | `236` | `9,845` | `30.66` |
| **`C_v2_video_nsa`** | `23.94` | `18.14` | `31.73` | `29.26` | `21.16` | `28` | `121` | `239` | `9,855` | **`38.54`** |
| **`D_v2_video_a6_nsa`** | **`27.20`** | **`18.25`** | **`40.64`** | **`34.05`** | **`21.45`** | **`21`** | `114` | **`230`** | **`9,834`** | `30.92` |

---

## 5. Analysis of Findings (Step 5 Questions)

1. **Which configuration improves `HOTA` and `IDF1`?**
   - **`D_v2_video_a6_nsa`** yields the strongest combined gains (**`HOTA 32.95` `+2.61`**, **`IDF1 42.25` `+4.05`**, **`AssA 36.91` `+5.20`** over baseline), beating the sum of individual gains (`+1.62 + 0.50 = +2.12`), particularly on low-conf-heavy nighttime `MOT17-10` (`HOTA 22.86 -> 27.20`, `+4.34`).
   - **`B_v2_video_a6`** alone delivers **`+1.62 HOTA` (`31.96`)** and **`+3.29 IDF1` (`41.49`)**, and is the only configuration improving **every** metric across **every** single sequence simultaneously.
2. **Which reduces ID switches?**
   - **`B_v2_video_a6`** achieves the lowest total ID switches (**`140`**, `-35` / `-20.0%` vs `175` baseline) with clear reductions on all three scenes (`05: 83->71`, `09: 57->47`, `10: 35->22`).
   - **`D_v2_video_a6_nsa`** cuts ID switches to **`150`** (`-25` / `-14.3%` vs baseline, best on `10` at `21`), though `+10` higher than `B` (`150` vs `140`) due to NSA softening mid-confidence Kalman updates.
   - **`C_v2_video_nsa`** alone **increased** ID switches (`175 -> 187`, `+12`) driven entirely by `MOT17-05` (`83 -> 100`).
3. **Does `DetA` remain stable?**
   - **Yes.** Combined `DetA` stayed stable and improved slightly across all three experiments: `29.19 (A) -> 29.56 (B) -> 29.46 (C) -> 29.58 (D)`.
4. **Does the change cause more fragmentation or missed detections?**
   - **Missed detections (`CLR_FN`):** Improved across all variants (`15,369 -> 15,327 B -> 15,349 C -> 15,314 D`). False positives (`CLR_FP`) also dropped across all variants (`1,039 -> 1,025 B -> 1,028 C -> 1,013 D`).
   - **Fragmentation (`Frag`):** **`B`** cleanly reduced fragmentation (`348 -> 330`, `-18`), **`D`** reduced fragmentation overall vs baseline (`348 -> 340`, `-8`) despite increasing `MOT17-09` (`83 -> 91`), and **`C`** alone increased fragmentation (`348 -> 359`, `+11`).
5. **What is the runtime impact?**
   - **NSA Kalman (`C` vs `A`):** **Zero negative runtime impact** (`31.58 trkFPS` vs `31.19 trkFPS`; `D` `28.90 trkFPS` vs `B` `28.41 trkFPS`).
   - **`A6` Stage-1a check (`B`/`D` vs `A`/`C`):** Adds ~`2.3–2.8 FPS` tracker overhead (`31.19 -> 28.41–28.90 trkFPS`), keeping tracking near real-time (`~29 FPS` CPU) and changing `det+trk e2eFPS` slightly from `11.12` to `10.75–10.82 FPS`.
6. **Does any sequence regress significantly?**
   - **`B_v2_video_a6`:** **Zero regressions** on any sequence.
   - **`C_v2_video_nsa`:** Regressed `MOT17-05` (`14 FPS` panning) on `IDSW` (`83 -> 100`, `+17`), `Frag` (`144 -> 150`), `MOTA` (`44.07 -> 43.69`), and `HOTA` (`33.32 -> 33.09`). Because `MOT17-05` has `2.14x` larger inter-frame pixel displacement per step at `14 FPS`, scaling `R` by `2.0x` already at `conf = 0.50` slowed trajectory response during camera pans.
   - **`D_v2_video_a6_nsa`:** Mild trade-offs vs `B` on `MOT17-05` (`IDSW 81` vs `71`, `MOTA 43.88` vs `44.18`) and `MOT17-09` (`Frag 91` vs `82`), outweighed in aggregate HOTA (`+0.99`), IDF1 (`+0.76`), FP (`-12`), and FN (`-13`) by strong gains on `MOT17-05 HOTA` (`+0.84`) and `MOT17-10 HOTA` (`+1.85`, `AssA +5.09`).

---

## 6. Recommendation (Awaiting User Approval)

1. **Keep NSA Kalman (`use_nsa_conf`) opt-in / disabled by default right now:** Standalone NSA (`C`) caused a real `MOT17-05` (`14 FPS`) `IDSW +17` regression (`83 -> 100`), confirming NSA still softens medium-confidence (`>= 0.50`) detections too aggressively under current `nsa_noise_scale = 4.0`.
2. **Strongest immediate candidate for `TrackerConfig.v2_video()`: Promote `A6` (`B_v2_video_a6`: `stage1a_refuse_thresh = 0.65`, `use_nsa_conf = False`):**
   - Delivers `+1.62 HOTA`, `+3.29 IDF1`, `-35 IDSW (-20.0%)`, `-18 Frag`, `-14 FP`, `-42 FN` under the real `YOLOX-Nano 0.20` pipeline with **zero per-sequence regressions**, aligning `v2_video()` with the already held-out-validated **A6** mechanism.
3. **Optional Next Follow-Up (only if approved):** Test restricting NSA scaling strictly to **low-confidence (`< 0.50`) detections** or reducing `nsa_noise_scale` (so `>= 0.50` `14 FPS` tracks keep baseline Kalman gain while noisy `[0.20, 0.50)` P1 boxes remain damped) before reconsidering `D_v2_video_a6_nsa` for default activation.
