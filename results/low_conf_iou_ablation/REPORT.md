# Second-Pass Low-Confidence IoU Gate Ablation (`low_det_confidence = 0.20`, CMC Enabled)

## 1. Experiment Scope and Controls

- **Objective:** Evaluate whether raising `low_pass_min_iou` (`0.25` -> `0.35` -> `0.40`) reduces false positives, ID switches, and fragmentations on noisy sequences (`MOT17-10-FRCNN`) while preserving occluded-track recovery.
- **Fixed parameters:**
  - `cmc.enabled = True` (all default CMC, Kalman, lifecycle, and Stage 1/2 high-confidence association parameters unchanged)
  - `min_det_confidence = 0.50`
  - `low_det_confidence = 0.20` (for all second-pass variants)
  - `strict_iou_only = True` in Stage `3b`
- **Varied parameter:**
  - `cmc_baseline`: `enable_low_conf_pass = False` (reference without second pass)
  - `cmc_low_0.20_iou_0.25`: `enable_low_conf_pass = True`, `low_pass_min_iou = 0.25` (existing candidate reference)
  - `cmc_low_0.20_iou_0.35`: `enable_low_conf_pass = True`, `low_pass_min_iou = 0.35`
  - `cmc_low_0.20_iou_0.40`: `enable_low_conf_pass = True`, `low_pass_min_iou = 0.40`
- **Sequences evaluated (development only):** `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, `MOT17-10-FRCNN` (2,016 frames total, 216 GT IDs).
- **Protected / excluded sequences:** `MOT17-04-FRCNN`, `MOT17-11-FRCNN`, `MOT17-02-FRCNN`, and `MOT17-13-FRCNN` were untouched. Default config in `trackguard/config.py` and prior report artifacts in `results/low_conf_experiment/` were left unchanged.
- **Hardware:** Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5, CPU-only execution.

**Reproduction command:**
```bash
python -u results/low_conf_iou_ablation/run_iou_ablation.py
```

Raw results: `results/low_conf_iou_ablation/iou_ablation.json`.

---

## 2. Combined Results (`MOT17-05 + MOT17-09 + MOT17-10`)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Time) | Total FPS (Time) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` (`False`) | 39.30 | 44.25 | 51.02 | **248** | **444** | **717** | 11,320 | 154 | 28.46 (70.83s)* | 26.03 (77.46s)* | 0 / 0 / **0** |
| `cmc_low_0.20_iou_0.25` | 39.88 | 44.85 | 51.05 | 253 | 452 | 840 | 11,185 | 158 | 53.58 (37.63s)* | 49.16 (41.01s)* | 266 / 341 / **0** |
| `cmc_low_0.20_iou_0.35` | 39.96 | 45.13 | **51.15** | 250 | 447 | 818 | **11,184** | 162 | 72.67 (27.74s) | 66.32 (30.40s) | 246 / 361 / **0** |
| **`cmc_low_0.20_iou_0.40`** | **40.25** | **45.67** | 51.12 | 254 | 447 | 816 | 11,189 | 162 | **74.26** (27.15s) | **67.56** (29.84s) | 238 / 369 / **0** |

*\*Timing note: `cmc_baseline` and the first sequence of `iou_0.25` experienced transient host background CPU contention early in the script execution; in the prior uncontended `low_conf_ablation.json` run, `cmc_baseline` measured `67.21` tracker FPS (`61.04` total FPS) and `cmc_low_0.20_iou_0.25` measured `68.50` tracker FPS (`62.05` total FPS). Tracking outputs (`res.txt`) and metrics are deterministic and identical across runs.*

---

## 3. Per-Sequence Results

### MOT17-05-FRCNN (837 frames, 133 GT IDs, moving camera)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 35.44 | 41.18 | 46.96 | 63 | 97 | **90** | 3,516 | 51 | 31.55 (30.13) | 0 / 0 / 0 |
| `cmc_low_0.20_iou_0.25` | 36.35 | 42.59 | 47.69 | 55 | 92 | 98 | **3,465** | 54 | 41.80 (39.44) | 63 / 50 / **0** |
| **`cmc_low_0.20_iou_0.35`** | 36.71 | **42.90** | **47.75** | **53** | **90** | 94 | 3,467 | 56 | 74.62 (70.94) | 60 / 53 / **0** |
| `cmc_low_0.20_iou_0.40` | **36.76** | 42.80 | 47.55 | 59 | 91 | 96 | 3,473 | 56 | 78.41 (74.14) | 55 / 58 / **0** |

### MOT17-09-FRCNN (525 frames, 26 GT IDs, static camera)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 45.53 | 50.35 | 54.05 | 19 | 40 | **10** | 2,418 | 24 | 34.27 (29.95) | 0 / 0 / 0 |
| `cmc_low_0.20_iou_0.25` | **46.18** | **51.08** | **54.59** | **16** | **38** | 13 | **2,389** | 24 | 84.28 (74.42) | 32 / 16 / **0** |
| `cmc_low_0.20_iou_0.35` | **46.18** | **51.08** | **54.59** | **16** | **38** | 13 | **2,389** | 24 | 88.52 (78.10) | 31 / 17 / **0** |
| `cmc_low_0.20_iou_0.40` | **46.18** | **51.08** | **54.59** | **16** | **38** | 13 | **2,389** | 24 | 88.95 (78.45) | 31 / 17 / **0** |

### MOT17-10-FRCNN (654 frames, 57 GT IDs, moving night camera)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Pred IDs | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 38.32 | 43.38 | **51.95** | **166** | **307** | **617** | 5,386 | 79 | 22.56 (20.34) | 0 / 0 / 0 |
| `cmc_low_0.20_iou_0.25` | 38.73 | 43.52 | 51.38 | 182 | 322 | 729 | 5,331 | 80 | 57.51 (51.35) | 171 / 275 / **0** |
| `cmc_low_0.20_iou_0.35` | 38.71 | 43.90 | 51.55 | 181 | 319 | 711 | 5,328 | 82 | 61.73 (55.06) | 155 / 291 / **0** |
| **`cmc_low_0.20_iou_0.40`** | **39.25** | **44.97** | 51.61 | 179 | 318 | 707 | **5,327** | 82 | 61.85 (55.16) | 152 / 294 / **0** |

---

## 4. Key Findings

1. **Zero low-confidence track creation preserved:** `low_conf_stats.created_tracks == 0` in every variant and sequence.
2. **Tighter IoU (`0.35` and `0.40`) materially improved the `0.25` second-pass candidate:**
   - Moving from `0.25 -> 0.40` raised combined **`HOTA` from `39.88` to `40.25` (`+0.37` over `0.25`, `+0.95` over `cmc_baseline`)** and combined **`IDF1` from `44.85` to `45.67` (`+0.82` over `0.25`, `+1.42` over `cmc_baseline`)**, while slightly improving `MOTA` (`51.05 -> 51.12`), `Frag` (`452 -> 447`), and `CLR_FP` (`840 -> 816`) at virtually unchanged `CLR_FN` (`11,185 -> 11,189`).
3. **Effect on `MOT17-10-FRCNN`:**
   - Raising `low_pass_min_iou` from `0.25` to `0.40` filtered out `19` low-confidence matches (`171 -> 152`) without losing true detections (`CLR_FN` even edged better: `5,331 -> 5,327`), cutting `CLR_FP` by `22` (`729 -> 707`), `IDSW` by `3` (`182 -> 179`), `Frag` by `4` (`322 -> 318`), and boosting `MOT17-10` `IDF1` (`43.52 -> 44.97`, **`+1.45`**) and `HOTA` (`38.73 -> 39.25`, **`+0.52`**).
   - Relative to `cmc_baseline` on `MOT17-10`, `iou = 0.40` still carries higher `CLR_FP` (`707` vs `617`, `+90`), `IDSW` (`179` vs `166`, `+13`), and `Frag` (`318` vs `307`, `+11`), and lower `MOTA` (`51.61` vs `51.95`, `-0.34`).
4. **Trade-off between `0.35` and `0.40`:**
   - **`0.40`** wins clearly on combined **`HOTA` (`40.25` vs `39.96`)**, **`IDF1` (`45.67` vs `45.13`)**, lowest `CLR_FP` (`816` vs `818`), and `MOT17-10` accuracy (`HOTA 39.25`, `IDF1 44.97`, `MOTA 51.61`).
   - **`0.35`** wins slightly on **`MOT17-05`** (`IDF1 42.90`, `MOTA 47.75`, `IDSW 53`, `Frag 90`) and combined `MOTA` (`51.15` vs `51.12`) and combined `IDSW` (`250` vs `254`).
   - **`MOT17-09`** is invariant across `0.25 / 0.35 / 0.40`.
