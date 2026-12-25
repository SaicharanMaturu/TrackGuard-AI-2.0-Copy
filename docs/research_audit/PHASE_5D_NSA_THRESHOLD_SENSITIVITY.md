# TrackGuard AI 2.0 — Phase 5D: NSA Confidence Threshold Sensitivity Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI `1.0`, `main`, untouched)  
**Experiment Script:** [`scripts/eval_phase5d_nsa_sweep.py`](../../scripts/eval_phase5d_nsa_sweep.py)  
**Result Artifact:** [`results/v2/phase5d_nsa_sensitivity/phase5d_sensitivity.json`](../../results/v2/phase5d_nsa_sensitivity/phase5d_sensitivity.json)  
**Hardware:** Windows 11, Python `3.12.5`, `Intel64 Family 6 Model 154 Stepping 3`, `16` logical CPUs, ONNX Runtime `CPUExecutionProvider`  
**Protection Status:** Zero source changes to `trackguard/`, default `TrackerConfig` presets unchanged (`use_nsa_conf = False`, `stage1a_refuse_thresh = 0.0`), Phase 5A/5B/5C outputs preserved, `MOT17-04` and `MOT17-11` untouched, and `TrackGuard AI 1.0` untouched.

---

## 1. Experiment Design & Controls

All variants were evaluated in a single continuous run over identical cached `YOLOX-Nano ONNX` detections (`yolox_detections_cache.json`, `conf_threshold = 0.20`, `nms_threshold = 0.45`, `416x416`, `TRACKABLE_COCO_CLASSES`) across `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN` (`2,016` frames, `216` GT IDs):

- **Shared A6 Setting:** `stage1a_refuse_thresh = 0.65` (with `v2_video()` P1+P4 parameters held constant across every variant).
- **Varied Parameter (`KalmanConfig`):**
  - `B_a6_only`: `use_nsa_conf = False` (A6-only reference)
  - `E_nsa_040`: `use_nsa_conf = True`, `nsa_conf_threshold = 0.40`
  - `E_nsa_045`: `use_nsa_conf = True`, `nsa_conf_threshold = 0.45`
  - `E_nsa_050`: `use_nsa_conf = True`, `nsa_conf_threshold = 0.50`
  - `E_nsa_055`: `use_nsa_conf = True`, `nsa_conf_threshold = 0.55`
  - `E_nsa_060`: `use_nsa_conf = True`, `nsa_conf_threshold = 0.60`
- **Historical Context (Phase 5C Reference, same cached detections):** `A_v2_video_baseline` = `30.34 HOTA / 38.20 IDF1 / 33.88 MOTA / 175 IDSW / 348 Frag`; unrestricted `D_v2_video_a6_nsa` = `32.95 HOTA / 42.25 IDF1 / 34.30 MOTA / 150 IDSW / 340 Frag`.

---

## 2. Verification & Reproducibility Checks

| Check | Scope | Outcome & Evidence |
|---|---|---|
| **Full `pytest` Suite** | `TrackGuard AI 2.0` (`48` tests) | **PASS** — `48 passed, 1 warning in 11.21s`. |
| **Phase 5C `SHA-256` Parity (`B_a6_only`)** | `MOT17-05`, `09`, `10` | **PASS** — `{'MOT17-05-FRCNN': True, 'MOT17-09-FRCNN': True, 'MOT17-10-FRCNN': True}`. |
| **Phase 5C `SHA-256` Parity (`E_nsa_050`)** | `MOT17-05`, `09`, `10` | **PASS** — `{'MOT17-05-FRCNN': True, 'MOT17-09-FRCNN': True, 'MOT17-10-FRCNN': True}`. |
| **Repeat Determinism (`SHA-256`)** | `E_nsa_045`, `050`, `055` (`MOT17-05`) | **PASS** — `{'E_nsa_045': True, 'E_nsa_050': True, 'E_nsa_055': True}`. |

---

## 3. Complete Metrics Comparison

### 3.1 Combined MOT17 Development Results (`MOT17-05 + 09 + 10`)

| Variant | NSA Threshold | HOTA | Δ vs B | DetA | AssA | IDF1 | Δ vs B | MOTA | IDSW | Δ vs B | Frag | CLR_FP | CLR_FN | `trkFPS` | `e2eFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_a6_only`** | `off` | `31.96` | `—` | `29.56` | `34.73` | `41.49` | `—` | `34.25` | **`140`** | `—` | **`330`** | `1,025` | `15,327` | **`32.65`** | **`11.30`** |
| **`E_nsa_040`** | `0.40` | `32.21` | `+0.25` | `29.63` | `35.19` | `42.09` | `+0.60` | `34.26` | `144` | `+4` | `343` | `1,021` | `15,322` | `29.84` | `10.95` |
| **`E_nsa_045`** | `0.45` | `32.97` | `+1.01` | **`29.70`** | `36.79` | `42.66` | `+1.17` | `34.30` | `145` | `+5` | `347` | `1,018` | `15,315` | `31.25` | `11.13` |
| **`E_nsa_050`** | `0.50` | `32.99` | `+1.03` | `29.67` | `36.87` | `42.65` | `+1.16` | `34.33` | `144` | `+4` | `347` | `1,016` | `15,310` | `29.24` | `10.86` |
| **`E_nsa_055`** | `0.55` | `32.99` | `+1.03` | `29.66` | `36.88` | `42.65` | `+1.16` | `34.33` | `143` | `+3` | `345` | `1,016` | `15,311` | `32.17` | `11.24` |
| **`E_nsa_060`** | `0.60` | **`33.34`** | **`+1.38`** | `29.66` | **`37.67`** | **`43.45`** | **`+1.96`** | **`34.35`** | `148` | `+8` | `347` | **`1,009`** | **`15,308`** | `30.86` | `11.08` |

*(Detector inference time `116.624 s` / `17.29 FPS` is identical across all runs; peak traced Python memory remained `~6.6 MB`.)*

### 3.2 Per-Sequence Breakdown

#### `MOT17-05-FRCNN` (`14 FPS`, panning street, 837 frames)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_a6_only`** | `34.39` | `39.16` | `30.33` | `44.40` | `44.18` | **`71`** | **`135`** | `611` | `3,179` | **`32.71`** |
| **`E_nsa_040`** | `35.28` | `39.18` | `31.92` | `46.12` | `43.95` | `73` | `140` | `622` | `3,182` | `27.18` |
| **`E_nsa_045`** | `35.30` | **`39.19`** | `31.94` | `46.12` | `44.05` | `74` | `142` | `618` | `3,178` | `27.83` |
| **`E_nsa_050`** | `35.28` | **`39.19`** | `31.91` | `46.14` | `44.11` | `74` | `142` | `616` | `3,176` | `26.49` |
| **`E_nsa_055`** | `35.29` | **`39.19`** | `31.92` | `46.16` | `44.09` | `74` | `142` | `616` | `3,177` | `25.78` |
| **`E_nsa_060`** | **`36.50`** | `39.10` | **`34.26`** | **`48.66`** | **`44.27`** | `76` | `141` | **`608`** | **`3,171`** | `27.67` |

#### `MOT17-09-FRCNN` (`30 FPS`, stationary camera, 525 frames)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_a6_only`** | `40.90` | `43.46` | **`38.73`** | `54.08` | `52.53` | **`47`** | **`82`** | `178` | `2,303` | `34.37` |
| **`E_nsa_040`** | `40.84` | `43.72` | `38.37` | `54.33` | `52.68` | `50` | `90` | `169` | `2,301` | `33.23` |
| **`E_nsa_045`** | `40.84` | **`43.75`** | `38.36` | `54.33` | `52.68` | `50` | `90` | `169` | `2,301` | **`38.23`** |
| **`E_nsa_050`** | **`40.95`** | `43.59` | `38.68` | `54.26` | `52.79` | `49` | `90` | **`167`** | **`2,298`** | `32.41` |
| **`E_nsa_055`** | `40.94` | `43.57` | `38.70` | `54.26` | **`52.81`** | `48` | `89` | **`167`** | **`2,298`** | `33.96` |
| **`E_nsa_060`** | `40.86` | **`43.75`** | `38.39` | **`54.36`** | `52.73` | `51` | `90` | **`167`** | `2,299` | `34.40` |

#### `MOT17-10-FRCNN` (`30 FPS`, moving night camera, 654 frames)
| Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | `trkFPS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_a6_only`** | `25.35` | `18.11` | `35.55` | `32.78` | `21.31` | `22` | **`113`** | `236` | `9,845` | `31.32` |
| **`E_nsa_040`** | `25.32` | `18.14` | `35.43` | `32.77` | `21.41` | **`21`** | **`113`** | **`230`** | `9,839` | `31.19` |
| **`E_nsa_045`** | **`27.20`** | **`18.26`** | **`40.63`** | **`34.04`** | **`21.43`** | **`21`** | `115` | `231` | **`9,836`** | `31.61` |
| **`E_nsa_050`** | **`27.20`** | **`18.26`** | `40.61` | **`34.04`** | `21.41` | **`21`** | `115` | `233` | **`9,836`** | `30.91` |
| **`E_nsa_055`** | `27.19` | **`18.26`** | `40.61` | **`34.04`** | `21.41` | **`21`** | `114` | `233` | **`9,836`** | **`44.34`** |
| **`E_nsa_060`** | `27.19` | `18.25` | `40.60` | `34.02` | `21.39` | **`21`** | `116` | `234` | `9,838` | `32.99` |

---

## 4. Multi-Metric Analysis

1. **Broad Stability Across `[0.45, 0.55]` (`Plateau Effect`):**
   - Between `0.45`, `0.50`, and `0.55`, combined accuracy is nearly invariant: `HOTA` sits tightly at **`32.97–32.99`** (`+1.01` to `+1.03` over `B_a6_only`), `IDF1` at **`42.65–42.66`** (`+1.16` to `+1.17`), `MOTA` at **`34.30–34.33`**, `IDSW` at **`143–145`**, and `Frag` at **`345–347`**.
   - At `0.40`, damping drops off too early: `[0.40, 0.50)` Stage-3b recovery boxes on `MOT17-10` lose NSA protection, leaving `MOT17-10` flat at `25.32 HOTA` (identical to `B_a6_only`'s `25.35` and losing `1.88 HOTA` compared to `0.45–0.55`'s `27.19–27.20`).
2. **Sequence Trade-Offs & Why Single-Metric Selection at `0.60` Would Be Flawed:**
   - Although **`0.60`** reaches the highest single HOTA (`33.34`) and IDF1 (`43.45`) driven by `MOT17-05` (`+1.22` HOTA and `+2.52` IDF1 over `0.50`), it causes **rising ID switches across both daytime scenes** (`MOT17-05 IDSW: 74 -> 76`; `MOT17-09 IDSW: 49 -> 51`; `MOT17-09 HOTA: 40.95 -> 40.86`; `MOT17-10 Frag: 115 -> 116`), pushing combined `IDSW` up to `148` (`+8` vs `B_a6_only` `140` and trending toward unrestricted `D`'s `150`).
   - Mechanistically, `0.60` crosses above `AssociationConfig.min_det_confidence = 0.50`, applying measurement-noise inflation to active Stage-1/2 high-confidence detections — the exact boundary regime where unrestricted NSA degraded `MOT17-05`.
3. **Why `0.50` Is Better Supported Than `0.55`:**
   - Compared to `0.50`, **`0.55`** shows identical `HOTA` (`32.99`), `IDF1` (`42.65`), `MOTA` (`34.33`), and `CLR_FP` (`1,016`), differing by only `1` fewer IDSW (`143` vs `144`), `2` fewer Frag (`345` vs `347`), and `+1` FN (`15,311` vs `15,310`). That `1`-switch shift is too tiny to justify fitting an arbitrary `0.55` cutoff to 3 MOT17 dev clips when `0.50` aligns **cleanly and without tuning** with the tracker's existing `min_det_confidence = 0.50` boundary between Stage-1/2 high-confidence detections and Stage-3b `[0.20, 0.50)` recoveries.
4. **Honest Comparison vs. `B_a6_only`:**
   - All thresholds `[0.45, 0.60]` consistently trade a small increase in fragmentation (`330 -> 345–347`) and `+3–8` ID switches (`140 -> 143–148`, almost entirely on stationary `MOT17-09` `82 -> 89–90`) in exchange for `+1.0` to `+1.4` combined `HOTA`, `+1.2` to `+2.0` `IDF1`, `+0.05–0.10` `MOTA`, and lower `FP`/`FN` (`-9` to `-16` FP, `-12` to `-19` FN). Note that compared to the original `A_v2_video_baseline` (`30.34 HOTA / 38.20 IDF1 / 175 IDSW / 348 Frag`), **`0.50` improves every single metric (`+2.65 HOTA`, `+4.45 IDF1`, `+0.45 MOTA`, `-31 IDSW`, `-1 Frag`, `-23 FP`, `-59 FN`)**.
5. **Runtime:** Tracker FPS across `0.40–0.60` stays within `29.24–32.17 FPS` (`10.86–11.24 e2eFPS`), essentially unchanged from `B_a6_only` (`32.65 trkFPS`, `11.30 e2eFPS`).

---

## 5. Recommendation (Awaiting User Approval)

- **Recommended NSA confidence threshold:** **`0.50`** (`KalmanConfig.nsa_conf_threshold = 0.50`).
  - The gain is stable across the `0.45–0.55` plateau (`32.97–32.99 HOTA`, `42.65–42.66 IDF1`, `34.30–34.33 MOTA`), `0.40` loses the nighttime `MOT17-10` benefit, `0.60` worsens `IDSW` across `05` and `09`, and `0.55` does not deliver enough improvement over `0.50` to justify departing from the exact architectural `min_det_confidence = 0.50` boundary.
- **No default change made yet:** Both **`B_v2_video_a6`** (`stage1a=0.65`, NSA off — lowest `140` IDSW / `330` Frag) and **`E_v2_video_a6_low_nsa`** (`stage1a=0.65` + `NSA < 0.50` — best balanced plateau at `32.99 HOTA / 42.65 IDF1 / 34.33 MOTA / 144 IDSW`) remain opt-in while awaiting your approval on which to promote into `TrackerConfig.v2_video()`.
