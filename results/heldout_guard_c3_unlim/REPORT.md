# Final Frozen Held-Out Test Evaluation (`MOT17-04-FRCNN` & `MOT17-11-FRCNN`)

## 1. Frozen Protocol & Evaluated Configurations

- **Evaluated sequences (held-out test split ONLY):**
  - `MOT17-04-FRCNN` (1,050 frames, static elevated street camera, 83 GT IDs)
  - `MOT17-11-FRCNN` (900 frames, forward-moving camera, 75 GT IDs)
  - **Combined:** 1,950 frames, 158 GT IDs.
- **Compared variants (both with `CMCConfig(enabled=True)`):**
  1. **Original CMC Baseline (`TrackGuard_cmc_baseline`):** `enable_low_conf_pass = False` (all other `AssociationConfig`, `KalmanConfig`, `LifecycleConfig`, and `CMCConfig` parameters at defaults).
  2. **Guarded Candidate (`TrackGuard_cmc_guard_c3_unlim`):**
     - `enable_low_conf_pass = True`
     - `low_det_confidence = 0.20`
     - `low_pass_min_iou = 0.40`
     - `enable_low_conf_guard = True`
     - `low_pass_max_consecutive = 3`
     - `low_pass_max_age_since_high = 0` (no hard age-since-high cutoff; `time_since_update` is not reset on Stage `3b` matches)
- **Strict experimental rules:** Parameters were frozen prior to running; no tuning was performed on `MOT17-04` or `MOT17-11`; prior benchmark files (`results/test_comparison.json`, `results/low_conf_*`) were untouched.
- **Hardware:** Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5, CPU-only execution.

**Reproduction command:**
```bash
python -u results/heldout_guard_c3_unlim/run_heldout_eval.py
```
Raw output: `results/heldout_guard_c3_unlim/heldout_results.json`.

---

## 2. Verification of Original Baseline Parity

Comparing freshly evaluated `TrackGuard_cmc_baseline` against the recorded original `TrackGuard_cmc_test` in `results/test_comparison.json`:
- `MOT17-04-FRCNN`: `HOTA=47.63`, `IDF1=53.66`, `MOTA=53.71`, `IDSW=68` — **EXACT MATCH (`True`)**
- `MOT17-11-FRCNN`: `HOTA=40.60`, `IDF1=41.36`, `MOTA=55.98`, `IDSW=74` — **EXACT MATCH (`True`)**
- `COMBINED_SEQ`: `HOTA=46.54`, `IDF1=51.56`, `MOTA=54.08`, `IDSW=142` — **EXACT MATCH (`True`)**

---

## 3. Held-Out Evaluation Results

### Combined Held-Out Split (`MOT17-04 + MOT17-11`, 1,950 frames, 158 GT IDs)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total FPS) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cmc_baseline`** | **46.54** | **51.56** | 54.08 | **142** | **181** | **159** | 25,868 | 134 | 23.24 (20.63) | 0 / 0 / **0** |
| `cmc_guard_c3_unlim` | 46.48 | 51.50 | **54.27** | 149 | 193 | 209 | **25,704** | 133 | **24.95** (22.12) | 212 / 191 / **0** |
| **Delta (`guard - base`)** | **-0.06** | **-0.06** | **+0.19** | **+7** | **+12** | **+50** | **-164** | -1 | — | — |

### Per-Sequence Breakdown

#### `MOT17-04-FRCNN` (Static camera, 1,050 frames, 83 GT IDs)
| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 47.63 | 53.66 | 53.71 | **68** | **111** | **30** | 21,917 | 83 | 19.08 (16.91) | 0 / 0 / **0** |
| `cmc_guard_c3_unlim` | **47.65** | **53.67** | **53.94** | 71 | 120 | 42 | **21,794** | 83 | 19.20 (17.00) | 135 / 104 / **0** |
| **Delta** | **+0.02** | **+0.01** | **+0.23** | **+3** | **+9** | **+12** | **-123** | 0 | — | — |

#### `MOT17-11-FRCNN` (Moving camera, 900 frames, 75 GT IDs)
| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cmc_baseline`** | **40.60** | **41.36** | **55.98** | **74** | **70** | **129** | 3,951 | 51 | 31.20 (27.78) | 0 / 0 / **0** |
| `cmc_guard_c3_unlim` | 40.06 | 41.02 | 55.97 | 78 | 73 | 167 | **3,910** | 50 | 38.34 (34.13) | 77 / 87 / **0** |
| **Delta** | **-0.54** | **-0.34** | **-0.01** | **+4** | **+3** | **+38** | **-41** | -1 | — | — |

---

## 4. Generalization Assessment

**`cmc_guard_c3_unlim` does NOT generalize to both held-out test sequences.**

- On **`MOT17-04-FRCNN`** (static camera), recall improved (`CLR_FN -123`), giving a small `MOTA` gain (`+0.23`), while `HOTA` (`+0.02`) and `IDF1` (`+0.01`) were effectively flat and `IDSW` (`+3`), `Frag` (`+9`), and `CLR_FP` (`+12`) worsened slightly.
- On **`MOT17-11-FRCNN`** (moving camera — the core target scenario), the candidate **regressed across HOTA (`-0.54`), IDF1 (`-0.34`), MOTA (`-0.01`), ID switches (`+4`), fragmentations (`+3`), and false positives (`+38`)**. Under moving-camera occlusion in a busy corridor, accepting `[0.20, 0.50)` FRCNN boxes even with a `0.40` IoU gate and `max_consecutive = 3` guard added `+38` false-positive detections while failing to preserve long-range identity (`IDF1` & `HOTA` down).
- Across the **combined** held-out split, `HOTA` (`46.54 -> 46.48`), `IDF1` (`51.56 -> 51.50`), `IDSW` (`142 -> 149`), `Frag` (`181 -> 193`), and `CLR_FP` (`159 -> 209`) all regressed relative to `cmc_baseline`.
- **Conclusion:** Keep `enable_low_conf_pass = False` (the original CMC baseline) as TrackGuard AI's production/submitted tracking configuration, leaving the guarded low-confidence pass strictly as a documented, disabled-by-default experimental finding.
