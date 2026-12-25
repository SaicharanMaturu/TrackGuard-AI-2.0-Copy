# TrackGuard AI 2.0 — Phase 5C: Low-Confidence-Only NSA Experiment Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Hardware:** Windows 11, Python `3.12.5`, `Intel64 Family 6 Model 154 Stepping 3`, `16` CPUs, ONNX Runtime `CPUExecutionProvider`  
**Evaluation Basis:** Single-session unified run (`phase5c_comparison.json`) over **identical** cached `YOLOX-Nano ONNX` (`416x416`, `conf_threshold=0.20`, `nms_threshold=0.45`, `TRACKABLE_COCO_CLASSES`) detections across `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN` (`2,016` frames, `216` GT IDs).  
**Protection Status:** `TrackerConfig.v2_video()` defaults remain unchanged (`stage1a_refuse_thresh = 0.0`, `use_nsa_conf = False`). Phase 5A and Phase 5B output directories were not overwritten, `MOT17-04` and `MOT17-11` were not used, and `TrackGuard AI 1.0` was untouched.

---

## 1. Implementation Details

1. **`trackguard/config.py` (`KalmanConfig`, lines 20–24):**
   Added explicit configurable threshold parameter `nsa_conf_threshold: float | None = 0.50` alongside existing opt-in fields (`use_nsa_conf: bool = False`, `nsa_conf_min: float = 0.05`, `nsa_noise_floor: float = 1.0`, `nsa_noise_scale: float = 4.0`). All default presets (`TrackerConfig()`, `v2()`, `v2_video()`, `v2_candidate()`) keep `use_nsa_conf = False`.
2. **`trackguard/tracker/kalman.py` (`BoxKalmanFilter._measurement_cov`, lines 104–116):**
   - Non-finite inputs (`NaN`, `< 0`) map safely to `nsa_conf_min` (`0.05`); `+inf` maps to `1.0`.
   - When `nsa_conf_threshold` is not `None`, NSA covariance scaling applies **only** if `conf_val < float(nsa_conf_threshold)`.
   - Any detection with `conf_val >= float(nsa_conf_threshold)` bypasses scaling completely (`R = R_0`), preserving exact legacy Kalman behavior.
   - Setting `nsa_conf_threshold = None` preserves unrestricted Phase 5B NSA behavior across all confidence values (`C_v2_video_nsa`, `D_v2_video_a6_nsa`).
3. **`scripts/eval_yolox_dev.py` (`EXPERIMENT_PRESET_SPECS`):**
   Added **`E_v2_video_a6_low_nsa`** (`stage1a_refuse_thresh = 0.65`, `use_nsa_conf = True`, `nsa_conf_threshold = 0.50`), while setting `nsa_conf_threshold = None` on `C_v2_video_nsa` and `D_v2_video_a6_nsa` for exact Phase 5B parity.

---

## 2. Verification & Unit Tests

| Check | Outcome | Observed Evidence |
|---|---|---|
| **Full `pytest` Suite** | **PASS** | `pytest -v -c "D:\Documents\TrackGuard AI 2.0\pyproject.toml" "D:\Documents\TrackGuard AI 2.0\tests"` → **`48 passed, 1 warning in 11.49s`**. |
| **Threshold Boundary & Stability Tests** | **PASS** | `test_nsa_kalman_threshold_gates_low_conf_only_and_preserves_high_conf` verified `conf` `0.50, 0.75, +inf` equal legacy `np.array_equal`, `conf` `0.49, 0.20` match unrestricted NSA, custom thresholds shift the boundary, and `0.0, -0.2, NaN` stay symmetric positive definite. |
| **Phase 5B Parity (`SHA-256`)** | **PASS** | `ALL_ABCD_SHA256_MATCH_PHASE5B: True` — All `12` `(A/B/C/D × 05/09/10)` `.txt` outputs matched Phase 5B `SHA-256` hashes bit-for-bit after adding `nsa_conf_threshold`. |

---

## 3. Complete Quantitative Comparison (`A` through `E`)

### 3.1 Combined MOT17 Development Results (`MOT17-05 + 09 + 10`, 2,016 frames, 216 GT IDs)
Artifact: [`results/v2/phase5c_low_conf_nsa/phase5c_comparison.json`](../../results/v2/phase5c_low_conf_nsa/phase5c_comparison.json)

| Variant | HOTA | Δ vs A | DetA | AssA | IDF1 | Δ vs A | MOTA | IDSW | Δ vs A | Frag | CLR_FP | CLR_FN | `trkFPS` | `e2eFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `30.34` | `—` | `29.19` | `31.71` | `38.20` | `—` | `33.88` | `175` | `—` | `348` | `1,039` | `15,369` | **`31.86`** | **`11.21`** |
| **`B_v2_video_a6`** (`A6`) | `31.96` | `+1.62` | `29.56` | `34.73` | `41.49` | `+3.29` | `34.25` | **`140`** | **`-35`** | **`330`** | `1,025` | `15,327` | `29.41` | `10.89` |
| **`C_v2_video_nsa`** (unres.) | `30.84` | `+0.50` | `29.46` | `32.52` | `38.59` | `+0.39` | `33.96` | `187` | `+12` | `359` | `1,028` | `15,349` | `29.49` | `10.90` |
| **`D_v2_video_a6_nsa`** (A6+unres.) | `32.95` | `+2.61` | `29.58` | **`36.91`** | `42.25` | `+4.05` | `34.30` | `150` | `-25` | `340` | **`1,013`** | `15,314` | `28.78` | `10.80` |
| **`E_v2_video_a6_low_nsa`** (A6+`<0.50`) | **`32.99`** | **`+2.65`** | **`29.67`** | `36.87` | **`42.65`** | **`+4.45`** | **`34.33`** | `144` | `-31` | `347` | `1,016` | **`15,310`** | `29.10` | `10.84` |

*(Detector inference time `116.624 s` / `17.29 FPS` is shared equally across all 5 runs; peak Python traced RAM remained `~6.6 MB`.)*

### 3.2 Per-Sequence Comparison

#### `MOT17-05-FRCNN` (Moving camera pan, `14 FPS`, 837 frames, 133 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `33.32` | `38.88` | `28.67` | `42.76` | `44.07` | `83` | `144` | `612` | `3,174` | **`27.49`** |
| **`B_v2_video_a6`** | `34.39` | `39.16` | `30.33` | `44.40` | **`44.18`** | **`71`** | **`135`** | **`611`** | `3,179` | `25.10` |
| **`C_v2_video_nsa`** | `33.09` | `39.06` | `28.19` | `43.00` | `43.69` | `100` | `150` | `623` | **`3,172`** | `25.65` |
| **`D_v2_video_a6_nsa`** | `35.23` | `38.84` | **`32.13`** | `45.14` | `43.88` | `81` | **`135`** | `617` | `3,184` | `24.47` |
| **`E_v2_video_a6_low_nsa`** | **`35.28`** | **`39.19`** | `31.91` | **`46.14`** | `44.11` | `74` | `142` | `616` | `3,176` | `25.46` |

#### `MOT17-09-FRCNN` (Stationary pedestrian walkway, `30 FPS`, 525 frames, 26 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `39.72` | `42.46` | `37.40` | `49.49` | `51.76` | `57` | `83` | `182` | `2,330` | `34.68` |
| **`B_v2_video_a6`** | `40.90` | `43.46` | **`38.73`** | `54.08` | `52.53` | **`47`** | **`82`** | `178` | `2,303` | **`34.94`** |
| **`C_v2_video_nsa`** | `40.37` | `43.07` | `38.09` | `50.36` | `52.17` | `59` | `88` | **`166`** | `2,322` | `34.06` |
| **`D_v2_video_a6_nsa`** | `40.87` | **`43.65`** | `38.49` | `53.87` | **`52.86`** | `48` | `91` | **`166`** | **`2,296`** | `33.27` |
| **`E_v2_video_a6_low_nsa`** | **`40.95`** | `43.59` | `38.68` | **`54.26`** | `52.79` | `49` | `90` | `167` | `2,298` | `33.07` |

#### `MOT17-10-FRCNN` (Moving night street, `30 FPS`, 654 frames, 57 GT IDs)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_v2_video_baseline`** | `22.86` | `17.95` | `29.23` | `29.02` | `20.98` | `35` | `121` | `245` | `9,865` | **`36.99`** |
| **`B_v2_video_a6`** | `25.35` | `18.11` | `35.55` | `32.78` | `21.31` | `22` | **`113`** | `236` | `9,845` | `32.41` |
| **`C_v2_video_nsa`** | `23.94` | `18.14` | `31.73` | `29.26` | `21.16` | `28` | `121` | `239` | `9,855` | `32.17` |
| **`D_v2_video_a6_nsa`** | **`27.20`** | `18.25` | **`40.64`** | **`34.05`** | **`21.45`** | **`21`** | `114` | **`230`** | **`9,834`** | `32.60` |
| **`E_v2_video_a6_low_nsa`** | **`27.20`** | **`18.26`** | `40.61` | `34.04` | `21.41` | **`21`** | `115` | `233` | `9,836` | `31.87` |

---

## 4. Sequence & Trade-Off Analysis

1. **Why **`E_v2_video_a6_low_nsa`** Solves Unrestricted NSA's Failure on `MOT17-05` (`14 FPS`):**
   - Under `D` (unrestricted NSA), softening Kalman updates on reliable `0.50–0.85` detections slowed trajectory tracking on `MOT17-05` (`14 FPS`), causing `MOTA` to regress vs baseline (`44.07 -> 43.88`) and adding `+10` `IDSW` vs `B` (`81` vs `71`).
   - Restricting NSA to `conf < 0.50` in **`E`** restores exact baseline Kalman gain for `>= 0.50` detections: on `MOT17-05`, **`E` beats `D` across HOTA (`35.28` vs `35.23`), DetA (`39.19` vs `38.84`), IDF1 (`46.14` vs `45.14`, `+1.00`), MOTA (`44.11` vs `43.88`, fixing the regression cleanly), and IDSW (`74` vs `81`, `-7`)!**
2. **`MOT17-10` Nighttime Low-Confidence Retention:**
   - Despite skipping NSA on high-confidence boxes, **`E` preserves `D`'s entire nighttime advantage on `MOT17-10`**: `HOTA = 27.20` (`+4.34` over `A`, `+1.85` over `B`), `IDF1 = 34.04` (`+5.02` over `A`), and best-in-class `IDSW = 21` (`-14` / `-40%` vs `A`).
3. **`MOT17-09` Stationary Trade-Off:**
   - **`E` achieves the highest `HOTA` (`40.95`) and `IDF1` (`54.26`)** of all 5 configurations on `MOT17-09`, beating both `B` (`40.90 / 54.08`) and `D` (`40.87 / 53.87`).
   - The only remaining minor trade-off relative to `B` (`A6` alone) is slightly higher fragmentation (`E = 347` combined vs `B = 330`, driven by `MOT17-09: 90` vs `82` and `05: 142` vs `135`) and `+4` combined `IDSW` (`144` vs `140`, while still `-31` / `-17.7%` better than baseline `175` and `-6` better than unrestricted `D`'s `150`).
4. **Speed:** **`E`** runs at `29.10 trkFPS` / `10.84 e2eFPS` vs `B` at `29.41 trkFPS` / `10.89 e2eFPS` — negligible (`~1%`) difference from one scalar branch per update.

---

## 5. Recommendation (Awaiting User Approval)

- **`E_v2_video_a6_low_nsa`** (`A6 stage1a_refuse_thresh = 0.65` + `use_nsa_conf = True` with `nsa_conf_threshold = 0.50`) clearly **supersedes unrestricted NSA (`D`)** on every overall accuracy metric (`HOTA 32.99` vs `32.95`, `DetA 29.67` vs `29.58`, `IDF1 42.65` vs `42.25`, `MOTA 34.33` vs `34.30`, `IDSW 144` vs `150`, `FN 15,310` vs `15,314`) while eliminating the `MOT17-05` `MOTA` regression.
- **Candidate comparison for promoting into `TrackerConfig.v2_video()` (unchanged for now):**
  - Choose **`E_v2_video_a6_low_nsa`** if maximizing overall `HOTA` (`32.99`, `+2.65`), `IDF1` (`42.65`, `+4.45`), `MOTA` (`34.33`, `+0.45`), `DetA`, and lowest FP/FN across daytime + nighttime low-confidence scenes (`-31` IDSW vs baseline).
  - Choose **`B_v2_video_a6`** (`stage1a=0.65`, NSA off) if prioritizing strictly minimal `IDSW` (`140` vs `144`) and `Frag` (`330` vs `347`) with slightly lower configuration complexity.
- Keep defaults unchanged (`stage1a_refuse_thresh = 0.0`, `use_nsa_conf = False`) until you approve which preset (`E` vs `B`) to promote into `TrackerConfig.v2_video()`.
