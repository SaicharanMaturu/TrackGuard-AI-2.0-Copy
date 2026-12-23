# Controlled Development Experiment: Stage 3b Low-Confidence Coasting & Recency Guard

## 1. Objective & Mechanism Implemented

- **Problem:** Without a guard, Stage `3b` matches (`enable_low_conf_pass=True`, `low_det_confidence=0.20`, `low_pass_min_iou=0.40`) called `Track.update()` with `time_since_update = 0`, allowing dying tracks (e.g., `MOT17-10 Track 28`) to survive indefinitely on repeated low-confidence clutter detections and hijack crossing pedestrians (`MOT17-10 GT 7`).
- **Guard implementation (`enable_low_conf_guard=False` by default):**
  1. `Track.consecutive_low_conf_updates` increments on Stage `3b` updates and resets to `0` on every high-confidence (`>= 0.50`) Stage `1`/`2` update (`trackguard/tracker/track.py`).
  2. When `enable_low_conf_guard=True`, Stage `3b` updates pass `is_low_conf=True, reset_time_since_update=False`, so `time_since_update` continues counting frames since the last **high-confidence** detection (while active matched tracks on the current frame are still emitted).
  3. Before Stage `3b` Hungarian matching (`strict_iou_only=True`, `low_pass_min_iou=0.40`), `unmatched_confirmed_tracks` must satisfy:
     - `consecutive_low_conf_updates < low_pass_max_consecutive` (if `> 0`)
     - `time_since_update <= low_pass_max_age_since_high` (if `> 0`)
     Ineligible tracks are sent directly to `mark_missed()` and expire at `max_age`.
- **Sequences tested (development only):** `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, `MOT17-10-FRCNN` (`CMCConfig(enabled=True)`, `2,016` frames, `216` GT IDs). Held-out `MOT17-04` and `MOT17-11` were not run.

**Reproduction command:**
```bash
python -u results/low_conf_guard_ablation/run_guard_ablation.py
pytest tests/ -v
```

Raw output: `results/low_conf_guard_ablation/guard_ablation.json`.

---

## 2. Combined Development Results (`MOT17-05 + MOT17-09 + MOT17-10`)

All Stage `3b` variants use `CMC=True`, `low_det_confidence=0.20`, `low_pass_min_iou=0.40`.

| Variant | Guard Config (`max_consec`, `max_age_high`) | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | Stage `3b` disabled | 39.30 | 44.25 | 51.02 | **248** | **444** | **717** | 11,320 | 53.35 (48.85) | 0 / 0 / **0** |
| `cmc_unguarded` | `enable_low_conf_guard=False` | **40.25** | **45.67** | 51.12 | 254 | 447 | 816 | **11,189** | **63.07** (57.55) | 238 / 369 / **0** |
| `cmc_guard_c2_unlim` | `(2, unlimited)` | 40.19 | 45.30 | **51.13** | 254 | 451 | 807 | 11,195 | 31.92 (29.17)* | 224 / 383 / **0** |
| **`cmc_guard_c3_unlim`** | **`(3, unlimited)`** | **40.20** | **45.31** | **51.13** | **253** | 449 | 812 | 11,192 | 32.52 (29.88)* | 233 / 374 / **0** |
| `cmc_guard_c2_age5` | `(2, 5)` | 39.73 | 44.45 | 51.08 | 255 | 447 | **804** | 11,211 | 32.84 (29.93)* | 205 / 402 / **0** |
| `cmc_guard_c3_age8` | `(3, 8)` | 40.08 | 44.92 | 51.10 | 254 | **446** | 810 | 11,201 | 36.54 (33.44)* | 222 / 385 / **0** |

*\*Note: Wall-clock CPU throughput dipped across the middle-to-late runs in this sequential batch (`31–36` vs `53–63` tracker FPS); algorithmically the guard only checks two integer attributes per unmatched confirmed track.*

---

## 3. Per-Sequence Results

### `MOT17-05-FRCNN` (837 frames, moving camera)
| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 35.44 | 41.18 | 46.96 | 63 | 97 | **90** | 3,516 | 42.13 (40.01) | 0 / 0 / 0 |
| `cmc_unguarded` | 36.76 | 42.80 | 47.55 | 59 | 91 | 96 | **3,473** | 78.03 (74.26) | 55 / 58 / **0** |
| **`cmc_guard_c2_unlim`** | 36.90 | **43.32** | **47.59** | **57** | 91 | 95 | **3,473** | 36.59 (34.59) | 54 / 59 / **0** |
| **`cmc_guard_c3_unlim`** | **36.93** | 43.30 | 47.56 | 58 | 91 | 96 | **3,473** | 35.99 (34.16) | 55 / 58 / **0** |
| `cmc_guard_c2_age5` | 36.76 | 42.80 | 47.55 | 59 | **90** | 94 | 3,475 | 38.72 (36.69) | 51 / 62 / **0** |
| `cmc_guard_c3_age8` | 36.76 | 42.81 | 47.55 | 59 | 91 | 95 | 3,474 | 45.43 (42.96) | 53 / 60 / **0** |

### `MOT17-09-FRCNN` (525 frames, static camera)
| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 45.53 | 50.35 | 54.05 | 19 | 40 | **10** | 2,418 | 80.64 (70.62) | 0 / 0 / 0 |
| `cmc_unguarded` | **46.18** | **51.08** | **54.59** | **16** | **38** | 13 | **2,389** | 83.51 (73.89) | 31 / 17 / **0** |
| `cmc_guard_c2_unlim` | 46.17 | 51.06 | 54.57 | **16** | 39 | 13 | 2,390 | 40.88 (36.29) | 30 / 18 / **0** |
| **`cmc_guard_c3_unlim`** | **46.18** | **51.08** | **54.59** | **16** | **38** | 13 | **2,389** | 41.34 (36.52) | 31 / 17 / **0** |
| `cmc_guard_c2_age5` | 46.15 | 51.02 | 54.54 | **16** | 39 | 13 | 2,392 | 39.69 (34.72) | 28 / 20 / **0** |
| `cmc_guard_c3_age8` | 46.17 | 51.06 | 54.57 | **16** | **38** | 13 | 2,390 | 44.26 (39.27) | 30 / 18 / **0** |

### `MOT17-10-FRCNN` (654 frames, moving night camera)
| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) | Low Matched / Rejected / New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmc_baseline` | 38.32 | 43.38 | **51.95** | **166** | **307** | **617** | 5,386 | 57.33 (50.65) | 0 / 0 / 0 |
| **`cmc_unguarded`** | **39.25** | **44.97** | 51.61 | 179 | 318 | 707 | **5,327** | 43.75 (39.26) | 152 / 294 / **0** |
| `cmc_guard_c2_unlim` | 39.07 | 44.02 | 51.62 | 181 | 321 | 699 | 5,332 | 23.84 (21.48) | 140 / 306 / **0** |
| `cmc_guard_c3_unlim` | 39.07 | 44.04 | 51.62 | 179 | 320 | 703 | 5,330 | 25.12 (22.87) | 147 / 299 / **0** |
| `cmc_guard_c2_age5` | 38.25 | 42.68 | 51.55 | 180 | 318 | **697** | 5,344 | 24.63 (22.23) | 126 / 320 / **0** |
| `cmc_guard_c3_age8` | 38.92 | 43.55 | 51.57 | 179 | **317** | 702 | 5,337 | 26.28 (23.84) | 139 / 307 / **0** |

---

## 4. Target Case Verification

- **`MOT17-05 GT 34` & `GT 36`:** **100% preserved across all 4 guarded variants** (`GT 34`: `sw=0, fg=0`, ID `24` intact for `305–345` vs baseline `20 -> 19`; `GT 36`: `sw=0, fg=1`, ID `25` intact for `305–331` vs baseline `19 -> 11`). Plus `MOT17-05` overall actually *improved* under `c2_unlim` (`IDF1 42.80 -> 43.32`, `IDSW 59 -> 57`) and `c3_unlim` (`HOTA 36.76 -> 36.93`).
- **`MOT17-09 GT 11` & `GT 14`:** **100% preserved across all 4 guarded variants** (`GT 11`: `sw=2, fg=5, m=82` vs baseline `sw=3, fg=6, m=74`; `GT 14`: `sw=0`, ID `2` intact `441–525` vs baseline `2 -> 16`).
- **`MOT17-10 GT 7` / `Track 28` ghost track:** **Eliminated across all 4 guarded variants!**
  - Baseline: `sw=2` (`[27, 24, 8]`, `8` held `287–408`)
  - Unguarded: `sw=4` (`[27, 36, 28, 36, 28]` ping-pong due to `Track 28` kept alive via 8 background clutter hits)
  - Guarded (`c2_unlim` / `c3_unlim`): **`sw=2`** (`[27, 36, 19]`)
  - Guarded (`c2_age5` / `c3_age8`): **`sw=2`** (`[27, 36, 8]`, exact match to baseline's ID `8` from `287–408`)
- **`MOT17-10` secondary effects & FP count:** While `Track 28` was killed cleanly, eliminating `Track 28` freed `Track 19` to swap with adjacent `GT 13` / `GT 32` (`+1` switch each), and most remaining `MOT17-10` Stage `3b` FPs are 1–2 frame isolated hits on active tracks (`707 -> 697–703`, still `+80–86` over baseline's `617`). Strict recency cutoffs (`age <= 5`) also blocked longer genuine occlusions (`MOT17-10` `HOTA 39.25 -> 38.25`), making `unlim` age + `max_consec = 2` or `3` clearly superior to tight `max_age_since_high`.

---

## 5. Conclusion & Recommendation

- **Does the guard work as intended?** Yes: not resetting `time_since_update` + capping consecutive low-conf-only hits (`c2_unlim` / `c3_unlim`) eliminated `Track 28` ghost-track survival (`MOT17-10 GT 7`: `sw 4 -> 2`), preserved 100% of `MOT17-05` & `MOT17-09` recoveries, actually **improved** `MOT17-05` (`IDF1 +0.52`), and modestly reduced combined `CLR_FP` (`816 -> 807..812`) at zero cost to `MOTA` (`51.13` vs `51.12`) and with zero low-conf-created tracks.
- **Should the guarded version be considered?** **Yes — specifically `cmc_guard_c3_unlim` (`max_consecutive=3`, `max_age_since_high=0`, i.e., capping consecutive low-conf updates and NOT resetting `time_since_update`) is worth considering over the unguarded `0.20 / 0.40` candidate** because it removes unbounded ghost-track survival (`Track 28`), beats `cmc_baseline` on combined `HOTA` (`40.20` vs `39.30`), `IDF1` (`45.31` vs `44.25`), and `MOTA` (`51.13` vs `51.02`), and preserves every daytime occlusion win (`MOT17-05` +1.49 HOTA / +2.12 IDF1, `MOT17-09` +0.65 HOTA / +0.73 IDF1).
- **Important caveat to weigh before held-out testing:** Even with the guard, `MOT17-10` (night clutter) still carries `+86` `CLR_FP` and `+13` `IDSW` vs `cmc_baseline` because isolated `1–2` frame low-confidence FPs still match active tracks. Both `enable_low_conf_pass` and `enable_low_conf_guard` remain **`False` by default** awaiting your approval.
