# TrackGuard AI 1.0 vs. TrackGuard AI 2.0 — Held-Out MOT17 Comparison

**Primary data sources inspected (read-only):**
- [`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`](../results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json) *(Note: stored in the `heldout_1_0_vs_2_0/` subfolder; there is no file at `results/v2/heldout_1_0_vs_2_0.json`.)*
- [`results/v2/heldout_1_0_vs_2_0/trackeval/results/TrackGuard_1_0/pedestrian_summary.txt`](../results/v2/heldout_1_0_vs_2_0/trackeval/results/TrackGuard_1_0/pedestrian_summary.txt)
- [`results/v2/heldout_1_0_vs_2_0/trackeval/results/TrackGuard_2_0/pedestrian_summary.txt`](../results/v2/heldout_1_0_vs_2_0/trackeval/results/TrackGuard_2_0/pedestrian_summary.txt)
- [`results/test_comparison.json`](../results/test_comparison.json) (verifies exact accuracy parity of `TrackGuard_1_0` against the original 1.0 CMC held-out run)

---

## 1. Combined Held-Out Comparison Table (`MOT17-04-FRCNN` + `MOT17-11-FRCNN`)

Evaluated across `1,950` total frames (`158` ground-truth pedestrian IDs, `56,993` GT boxes) on Windows 11, 16-CPU Intel processor, Python `3.12.5` (CPU-only):

| Metric | TrackGuard 1.0 | TrackGuard 2.0 | Absolute Change | Percentage Change |
|---|---:|---:|---:|---:|
| **HOTA** (higher is better) | 46.54 | **50.92** | **+4.38** | **+9.41%** |
| **IDF1** (higher is better) | 51.56 | **56.87** | **+5.31** | **+10.30%** |
| **MOTA** (higher is better) | 54.08 | **54.31** | **+0.23** | **+0.43%** |
| **ID switches (`IDSW`)** (lower is better) | 142 | **80** | **-62** | **-43.66%** |
| **Fragmentations (`Frag`)** (lower is better) | 181 | **167** | **-14** | **-7.73%** |
| **False positives (`CLR_FP`)** (lower is better) | 159 | **129** | **-30** | **-18.87%** |
| **False negatives (`CLR_FN`)** (lower is better) | 25,868 | **25,832** | **-36** | **-0.14%** |
| **Tracker FPS** (`frames / tracker_only_time_sec`) | **40.53** | 38.93 | -1.60 | -3.95% |
| **End-to-end FPS** (`frames / total_time_sec`) | **36.10** | 35.07 | -1.03 | -2.85% |

*Additional TrackEval sub-metrics from `pedestrian_summary.txt`:*
- Association Accuracy (`AssA`): `44.263 -> 52.562` (`+8.30`, `+18.75%`)
- Detection Accuracy (`DetA`): `49.028 -> 49.411` (`+0.38`, `+0.78%`)

---

## 2. Per-Sequence Held-Out Breakdown

| Sequence | Metric | TrackGuard 1.0 | TrackGuard 2.0 | Abs. Change | % Change |
|---|---|---:|---:|---:|---:|
| `MOT17-04-FRCNN` *(Still, 1,050 frames)* | HOTA | 47.63 | **51.91** | +4.28 | +8.99% |
| | IDF1 | 53.66 | **58.49** | +4.83 | +9.00% |
| | MOTA | 53.71 | **53.86** | +0.15 | +0.28% |
| | IDSW | 68 | **32** | -36 | -52.94% |
| | Frag | 111 | **104** | -7 | -6.31% |
| | CLR_FP | 30 | **17** | -13 | -43.33% |
| | CLR_FN | 21,917 | **21,892** | -25 | -0.11% |
| | Tracker FPS | **32.52** | 29.91 | -2.61 | -8.03% |
| | End-to-End FPS | **28.83** | 27.06 | -1.77 | -6.14% |
| `MOT17-11-FRCNN` *(Moving, 900 frames)* | HOTA | 40.60 | **45.59** | +4.99 | +12.29% |
| | IDF1 | 41.36 | **48.95** | +7.59 | +18.35% |
| | MOTA | 55.98 | **56.55** | +0.57 | +1.02% |
| | IDSW | 74 | **48** | -26 | -35.14% |
| | Frag | 70 | **63** | -7 | -10.00% |
| | CLR_FP | 129 | **112** | -17 | -13.18% |
| | CLR_FN | 3,951 | **3,940** | -11 | -0.28% |
| | Tracker FPS | 56.87 | **60.03** | +3.16 | +5.56% |
| | End-to-End FPS | 51.16 | **53.56** | +2.40 | +4.69% |

---

## 3. Plain-Language Interpretation

- **Which version performed better overall?**  
  **TrackGuard 2.0 performed clearly better overall.** It improved every tracking accuracy metric (`HOTA`, `IDF1`, `MOTA`) and reduced every error count (`IDSW`, `Frag`, `CLR_FP`, `CLR_FN`) on **both** the still sequence (`MOT17-04`) and the moving sequence (`MOT17-11`), with only a small speed trade-off overall.

- **Did identity consistency improve?**  
  **Yes, substantially.** Total ID switches dropped from `142` to `80` (`-43.66%`), `IDF1` rose from `51.56` to `56.87` (`+10.30%`), `AssA` jumped from `44.26` to `52.56` (`+18.75%`), and fragmentations fell from `181` to `167` (`-7.73%`). Separating active vs. coasting tracks, freezing box dimensions during misses, extending occlusion retention to `4.0 s`, and matching lost tracks by upper/lower clothing colour kept existing IDs intact across occlusions.

- **Did detection accuracy improve?**  
  **Only marginally (`+0.38` `DetA`, `-36` `CLR_FN`), because both trackers receive the exact same detector inputs.** Both runs used identical pre-computed FRCNN `det.txt` detections filtered at `min_det_confidence = 0.50`. The small gains in false positives (`159 -> 129`, `-18.87%`) and false negatives (`25,868 -> 25,832`, `-0.14%`) come from cleaner track confirmation/re-association rather than stronger object detection.

- **Did processing speed improve?**  
  **Mixed — faster on moving video, slower on dense still crowds, slightly slower combined.**
  - On moving `MOT17-11` (`6,007` detections), TrackGuard 2.0's `fast_mode` CMC (reusing corner points and skipping `896` backward optical-flow passes) made it **faster** (`56.87 -> 60.03` Tracker FPS, `+5.56%`; `51.16 -> 53.56` End-to-End FPS, `+4.69%`).
  - On dense static `MOT17-04` (`28,406` detections), extracting 72-D HSV histograms for crowded boxes cost extra CPU time (`32.52 -> 29.91` Tracker FPS, `-8.03%`).
  - Combined across both sequences, TrackGuard 2.0 was slightly slower (`40.53 -> 38.93` Tracker FPS, `-3.95%`; `36.10 -> 35.07` End-to-End FPS, `-2.85%`), still well above `30 FPS` real-time on CPU.

- **What are the remaining weaknesses?**
  1. `80` ID switches (`32` on `04`, `48` on `11`) and `167` fragmentations remain—primarily because active `Stage 1a` matches still ignore clothing appearance when people cross closely, and complete occlusions longer than `4.0 s` retire the track.
  2. `25,832` false negatives persist (`DetRe = 50.48%`, mostly small/crowded misses in `MOT17-04`) because `2.0` (`TrackerConfig.v2()`) keeps `min_det_confidence = 0.50` fixed and cannot recover undetected targets.
  3. Dense scenes with many boxes slow down slightly due to per-frame HSV histogram extraction (`-8.03%` Tracker FPS on `MOT17-04`), and global 2D affine CMC still cannot model depth-dependent 3D parallax (`MOT17-11`).

---

## 4. Comparability & Settings Verification

Verified directly inside `heldout_1_0_vs_2_0.json` and `pedestrian_summary.txt`:
- **Same held-out sequences:** Both runs evaluated strictly on `["MOT17-04-FRCNN", "MOT17-11-FRCNN"]` (`coord_scale = [2.0, 2.0]`, `1,950` frames, `GT_Dets = 56,993`, `GT_IDs = 158`).
- **Identical shared baseline settings:** Same `KalmanConfig` (`0.05 / 0.00625 / 0.05`), same `AssociationConfig` geometric weights (`0.65 / 0.25 / 0.10`), gates (`0.15 / 1.25 / 2.5 / 0.85`), `min_det_confidence = 0.50`, `enable_low_conf_pass = false`, same `CMCConfig` thresholds (`enabled = true`, `max_corners = 300`, `process_width = 640`, `static_deadband_px = 0.4`), and `1,050/1,050` static deadband frames on `MOT17-04`.
- **Exact TrackGuard 2.0 deltas:** Only the four intended 2.0 additions changed (`enable_appearance: false -> true`, `appearance_v_weight: 0.15 -> 0.10`, `freeze_size_on_miss: false -> true`, `max_lost_seconds: null -> 4.0`, `cmc.fast_mode: false -> true`).
- **Runtime comparability note:** Both `TrackGuard_1_0` and `TrackGuard_2_0` FPS timings reported above were executed in the same paired run (`heldout_1_0_vs_2_0.json`, matching `results/test_comparison.json` accuracy metrics 100%). The older standalone run in `results/test_comparison.json` measured higher `1.0` FPS (`49.37` on `04`, `80.91` on `11`) under an earlier process/CPU state and is **not** mixed into the paired `1.0 vs. 2.0` runtime comparison above. No user-uploaded video benchmarks exist for `1.0` vs. `2.0` on MOT17 ground truth, so video-upload (`v2_video`) comparisons are outside this held-out MOT17 table.
