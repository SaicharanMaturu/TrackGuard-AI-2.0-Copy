# TrackGuard AI 2.0 — Development, Ablation & Held-Out Comparison Report

**Branch:** `trackguard-2.0` (isolated from `main` @ `7b1e389`, TrackGuard AI 1.0 untouched)  
**Hardware:** Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5, CPU-only execution.

---

## 1. Summary of Implemented Improvements (All Opt-In / 1.0 Parity Preserved)

1. **A. Faster Camera Motion Estimation (`CMCConfig.fast_mode=True`, `trackguard/tracker/cmc.py`):**
   - *Profiling discovery:* Benchmarking OpenCV 4.10 Python revealed `cv2.calcOpticalFlowPyrLK` rejects `cv2.buildOpticalFlowPyramid` tuple/list inputs directly, and `cv2.goodFeaturesToTrack(..., blockSize=7)` consumed `~9.35 ms/frame` vs `~2.46 ms/frame` for `calcOpticalFlowPyrLK`.
   - *Solution:* Reuses surviving background RANSAC inlier corners across frames (re-seeding via `goodFeaturesToTrack` every 10 frames or when usable background corners fall below `45%` of `max_corners`) and skips the backward `calcOpticalFlowPyrLK` pass when forward RANSAC consensus already reaches `inlier_ratio >= 0.70` and `median_residual <= 1.5 px` (falling back to bidirectional FB verification whenever forward consensus is weak). Preserves all 7 safety gates and `static_deadband_px = 0.4`.
2. **B. Freeze Bounding-Box Size Velocities on Miss (`LifecycleConfig.freeze_size_on_miss=True`, `trackguard/tracker/track.py`):**
   - Zeroes `mean[6] = 0.0` (`vw`) and `mean[7] = 0.0` (`vh`) in `Track.mark_missed()` so occluded tracks maintain stable dimensions instead of drifting/collapsing.
3. **C. Clothing-Colour HSV Appearance Matching (`trackguard/tracker/appearance.py`, `association.py`, `tracker.py`, `track.py`):**
   - Dual-region `72`-D unit-L2 Bhattacharyya embedding: torso (`0.15–0.50` height) & legs (`0.50–0.90` height) within `[0.20, 0.80]` box width (`8×4` `H×S` + `4`-bin `V` weighted softly at `v_weight=0.10`–`0.15` to resist lighting shifts), updated via L2-renormalized EMA (`alpha=0.10`).
   - Used **only** for coasting/lost confirmed tracks (`Stage 1b`: `time_since_update > 1`) after active frame-to-frame confirmed tracks (`Stage 1a`: `time_since_update <= 1`) have first pick:
     - *Overlap veto:* Rejects geometric matches when `similarity < appearance_refuse_thresh` (`0.75`).
     - *Wide-radius rescue:* Re-connects returning targets within `min(0.5 + 0.5 * lost_s, 2.0)` body heights and `< 1.35×` height ratio when `similarity >= appearance_accept_thresh` (`0.85`), breaking ties by closest spatial prediction.
4. **D. Seconds-Based Longer Occlusion Recovery (`LifecycleConfig.max_lost_seconds=4.0`, `track.py`, `tracker.py`, `mot17.py`, `processor.py`):**
   - Tracks `lost_seconds` via `frame_dt_sec = 1.0 / fps` separately from `BoxKalmanFilter`'s `dt=1.0` step math so `14 FPS` (`MOT17-05`), `30 FPS` (`04/09/10/11`), and variable-FPS clips behave uniformly in real seconds.

Frozen preset: `TrackerConfig.v2()` in `trackguard/config.py` (`CMCConfig(enabled=True, fast_mode=True)`, `LifecycleConfig(freeze_size_on_miss=True, max_lost_seconds=4.0)`, `AssociationConfig(enable_appearance=True, appearance_v_weight=0.10, appearance_refuse_thresh=0.75, appearance_accept_thresh=0.85)`). Default `TrackerConfig()` remains 1.0.

---

## 2. Step-by-Step Development Sequence Ablation (`MOT17-05 + MOT17-09 + MOT17-10`, 2,016 frames)

| Experiment Stage | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Combined) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TG_1_0_cmc` (TrackGuard 1.0 Baseline + CMC)** | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 | 28.11 – 55.24* |
| **Step A (`TG_2_0_fast_cmc`)** | 40.12 | 45.32 | 51.11 | 240 | 443 | 710 | 11,311 | 35.58 (`+26.6%` vs `28.11`; `3×` on `10`, `1.95×` on `09`) |
| **Step B (`TG_B_freeze`, `max_age=30`)** | 39.23 | 43.92 | 51.15 | 237 | 442 | 715 | 11,301 | 56.69 |
| **Step D (`TG_D_2s`, 2.0 s retention)** | 39.89 | 44.99 | 51.01 | 247 | 449 | 726 | 11,313 | 53.77 |
| **Step D (`TG_D_3s`, 3.0 s retention)** | 39.82 | 44.89 | 50.96 | 256 | 449 | 732 | 11,311 | 55.25 |
| **Step B+D (`TG_BD_3s`, without appearance)** | 39.96 | 44.47 | 51.18 | 248 | 447 | 722 | 11,275 | 53.90 |
| **Active/Coasting Split Only (`TG_split_only`)** | 42.74 | 48.87 | 51.29 | 208 | **432** | 691 | 11,319 | 54.11 |
| **Step C (`TG_C_app_only`, `v=0.15`, 1.0 life)** | 42.79 | 50.25 | 51.41 | 203 | 436 | 662 | 11,322 | 43.74 |
| **Step C (`TG_C_app_v05`, `v=0.05`, 1.0 life)** | 42.97 | 50.53 | 51.44 | 201 | 436 | **660** | 11,318 | 34.43 |
| **Combined A+B+C+D (`TG_ABCD_3s`)** | 44.62 | 52.78 | 51.56 | 184 | 434 | 673 | **11,291** | 22.96 |
| **Combined A+B+C+D (`TG_ABCD_4s` = Frozen 2.0)** | **44.72** | **53.14** | **51.59** | **182** | 436 | 669 | **11,291** | 19.13* |

*\*Note: Wall-clock laptop FPS varied between background batch runs (`TG_1_0_cmc` measured `28.11`, `55.24`, and `53.77` FPS across three runs); within `step_a_cmc.json`, `fast_mode=True` lifted `MOT17-09` `49.84 -> 97.12` FPS and `MOT17-10` `20.84 -> 62.75` FPS, while `appearance` extraction adds overhead on high-box-count frames.*

---

## 3. Final Frozen Held-Out Comparison (`MOT17-04-FRCNN` & `MOT17-11-FRCNN`)

`TrackGuard_1_0` parity verified **exact (`True` on `04`, `11`, `COMBINED_SEQ`)** against `results/test_comparison.json`.

### Combined Held-Out Split (`MOT17-04 + MOT17-11`, 1,950 frames, 158 GT IDs)

| Metric | TrackGuard AI 1.0 | TrackGuard AI 2.0 | Difference |
|---|---:|---:|---:|
| **HOTA** | 46.54 | **50.92** | **+4.38** |
| **IDF1** | 51.56 | **56.87** | **+5.31** |
| **MOTA** | 54.08 | **54.31** | **+0.23** |
| **ID switches** | 142 | **80** | **-62 (-43.7%)** |
| **Fragmentations** | 181 | **167** | **-14** |
| **False positives (`CLR_FP`)** | 159 | **129** | **-30** |
| **False negatives (`CLR_FN`)** | 25,868 | **25,832** | **-36** |
| **Tracker FPS** | **40.53** | 38.93 | -1.60 (-3.9%) |
| **End-to-end Runner FPS** | **36.10** | 35.07 | -1.03 (-2.9%) |

### Per-Sequence Held-Out Breakdown

| Sequence | Version | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-04-FRCNN` (Still) | TrackGuard AI 1.0 | 47.63 | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | **32.52** (28.83) |
| `MOT17-04-FRCNN` (Still) | **TrackGuard AI 2.0** | **51.91** | **58.49** | **53.86** | **32** | **104** | **17** | **21,892** | 29.91 (27.06) |
| `MOT17-11-FRCNN` (Moving) | TrackGuard AI 1.0 | 40.60 | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 (51.16) |
| `MOT17-11-FRCNN` (Moving) | **TrackGuard AI 2.0** | **45.59** | **48.95** | **56.55** | **48** | **63** | **112** | **3,940** | **60.03** (53.56) |

---

## 4. Critical Engineering Conclusions

1. **Which improvements helped most:**
   - **Active-before-coasting split + `LOST`-only HSV appearance matching** delivered the largest identity jump (`IDSW 248 -> 201`, `IDF1 +6.28` on dev), stopping stale coasting tracks from stealing visible detections and allowing crossing/occluded targets to be vetoed or rescued by upper/lower-body colours.
   - **Combining `freeze_size_on_miss` + `4.0 s` `max_lost_seconds` + `LOST`-only HSV appearance (`TG_ABCD_4s`)** unlocked massive synergy: without appearance, `freeze + 3s` caused `MOT17-10` IDSW to jump (`166 -> 189`); *with* appearance, `4.0 s` + `freeze` dropped `MOT17-10` IDSW to `132` (`IDF1 43.38 -> 56.67`) and generalized cleanly to held-out `MOT17-04` (`IDSW 68 -> 32`) and `MOT17-11` (`IDSW 74 -> 48`).
   - **Fast CMC (`fast_mode=True`)** sped up `MOT17-09` (`2×`), `MOT17-10` (`3×`), and held-out `MOT17-11` (`56.87 -> 60.03` FPS, `0` backward passes) while preserving static deadband (`1050/1050` on `MOT17-04`).
2. **Which improvements showed mixed behavior alone / minor regressions:**
   - `freeze_size_on_miss` alone at `1.0 s` dipped `MOT17-09` IDF1 (`50.35 -> 47.24`) until paired with `max_lost_seconds + appearance`.
   - `max_lost_seconds = 3.0 s` alone increased `IDSW` (`248 -> 256`) without appearance gating.
   - `appearance` extraction cost ~`2.8 s` on dense 28k-box `MOT17-04` (`32.52 -> 29.91` tracker FPS), slightly outweighing CMC savings on that static sequence (`-1.60` FPS combined).
   - Previously tested Stage `3b` low-confidence pass (`0.20–0.50`) regressed on held-out `MOT17-11` (`HOTA -0.54, IDSW +4`) and remains disabled (`False`) in both `1.0` and `2.0`.
3. **Is TrackGuard AI 2.0 genuinely better than 1.0?**
   **Yes — decisively.** Across every single held-out accuracy and identity preservation metric (`HOTA +4.38`, `IDF1 +5.31`, `MOTA +0.23`, `IDSW -43.7%`, `Frag -14`, `FP -30`, `FN -36`) on both static (`04`) and moving (`11`) sequences, 2.0 outperforms 1.0 with zero held-out tuning.
4. **Is 2.0 safe to use for the RSKD submission?**
   **Yes, provided you choose intentionally how to package it:**
   - Right now on `trackguard-2.0`, `TrackerConfig()` still defaults to `1.0` (`TrackerConfig.v2()` holds the 2.0 preset), and `main` preserves `1.0` (`7b1e389`) intact with its existing Docker/README/ID-switch/walkthrough docs.
   - If you want **TrackGuard AI 2.0** to be the submitted default product, explicitly approve updating `processor.py` (`TrackerConfig.v2()`), `README.md`, Docker verification, and regenerating the 3 ID-switch visuals/walkthrough for `2.0` (or keep `1.0` on `main` as your baseline submission and showcase `trackguard-2.0` + this verified report alongside it).
