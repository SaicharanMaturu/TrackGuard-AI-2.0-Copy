# TrackGuard AI 2.0 — Advanced Tracking Improvement & Identity Consistency Research Report

*Controlled investigation and development evaluation on `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN`. Frozen held-out test sequences (`MOT17-04-FRCNN` and `MOT17-11-FRCNN`), TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`), and existing historical benchmarks remain completely untouched.*

---

## 1. Existing Baseline (`TrackerConfig.v2()`)

TrackGuard AI 2.0 improves substantially over 1.0 on held-out MOT17 (`HOTA 46.54 -> 50.92`, `IDF1 51.56 -> 56.87`, `IDSW 142 -> 80`), using:
- **Motion model (`kalman.py`):** 8-D linear constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]` with Joseph-form covariance update.
- **Association (`association.py`, `tracker.py`):**
  - **Stage 1a (`active_conf`, `time_since_update <= 1`):** Composite geometric cost (`0.65 IoU + 0.25 norm_dist + 0.10 scale`), hard geometric gates (`min_iou=0.15`, `max_center_dist=1.25`, `max_scale=2.5`, `max_cost=0.85`), Hungarian matching (`linear_sum_assignment`). **Ignores appearance similarity.**
  - **Stage 1b (`coasting_conf`, `time_since_update > 1`):** `associate_lost_tracks()` runs Pass A (geometry + `sim >= 0.75` appearance veto) followed by Pass B (wide-radius rescue up to `min(0.5 + 0.5*lost_s, 2.0)` body heights when `sim >= 0.85`).
  - **Stage 2 (`tentative`):** Unconfirmed tracks (`hits < 2`) matched geometrically.
- **Appearance (`appearance.py`):** 72-D dual-region HSV Bhattacharyya histogram (`v_weight=0.10`, EMA `alpha=0.10`), already extracted for every filtered high-confidence detection each frame.
- **CMC (`cmc.py`):** Fast masked Shi-Tomasi + LK optical flow + RANSAC 2D partial affine + `0.4 px` static deadband.
- **Configurations preserved untouched:** `TrackerConfig.v2()` (MOT17 benchmark baseline) and `TrackerConfig.v2_video()` (`v2()` + P1 + P4 for uploaded videos; P2 and P3 disabled).

---

## 2. Failure Analysis & Root Causes Identified (Development Set)

Diagnostic tracing across all `188` raw switch transitions on `Orig_TrackGuard_2_0` (`MOT17-05`, `09`, `10`, `2,016` frames) plus per-stage GT transition precision measured the following failure breakdown:

| Failure Type | Observed Evidence (`MOT17-05 / 09 / 10`) | Exact Root Cause | Responsible Code | Candidate Direction |
|---|---|---|---|---|
| **1. Active crossing hijacks (`120 / 188 = 63.8%` of switches)** | `MOT17-05`: `15/32`, `09`: `11/18`, `10`: `94/138`; Stage-1a swaps include severe outfit mismatches (`sim = 0.589`, `0.624`, `0.708`) + Held-Out Cases 1 & 2 | **Stage 1a computes pure geometry and ignores `det_hists`** even though histograms are already extracted each frame (`tracker.py:155`) | [`tracker.py`](../trackguard/tracker/tracker.py#L202), [`association.py`](../trackguard/tracker/association.py#L104) | **Stage-1a appearance crossing veto / soft penalty** |
| **2. Stage-1b `Pass B` wide-radius false re-IDs** | Transition precision: `Pass B` gave `24` correct vs **`46` wrong swaps** (`5` vs `24` on `05`, `3` vs `10` on `09`, `16` vs `12` on `10`) | `Pass B` (`dist_h <= 2.0`, `sim >= 0.85`) confuses lookalike dark outfits across long gaps | [`association.py`](../trackguard/tracker/association.py#L246-L304) | Tighter `Pass B` / disable `Pass B` / two-tier `1b` (**tested & analyzed**) |
| **3. Coasting high-IoU false rejections (`24 / 188 = 12.8%`)** | `MOT17-05 GT 75 (0.736, IoU 0.61)`, `09 GT 17 (0.740)`, `10 GT 27 (0.727, IoU 0.80)`, `GT 30 (0.723, IoU 0.71)` | `Pass A` `refuse_thresh = 0.75` rejects minor partial-occlusion dips just below `0.75`, allowing stale tracks in `Pass B` to steal the box (`ID 20 tsu=35` stealing from `ID 37 tsu=3`) | [`association.py`](../trackguard/tracker/association.py#L196-L211) | Mild `Pass A` strong-IoU grace (`0.68`) + two-tier `1b` (**tested**) |
| **4. Unbounded velocity drift on `MOT17-10`** | Old P3 (`1.0s / 0.75s`) gained `+2.27 HOTA` on `MOT17-10` but lost `-0.99 HOTA` on `14 FPS` `MOT17-05` | Constant `(vx, vy)` overshoots across `1.5–4.0s` nighttime misses (`04/10`), while aggressive damping stalls fast linear motion at `14 FPS` (`05`) | [`track.py`](../trackguard/tracker/track.py#L178-L188) | Tuned `velocity_damp` schedules (**tested**) |
| **5. Occluder EMA template corruption** | Overlapping crossings blend `10%` of the occluder/background into `track.appearance_hist` even at low `IoU` | `Track.update()` unconditionally updates EMA regardless of match `IoU` | [`tracker.py`](../trackguard/tracker/tracker.py#L208), [`track.py`](../trackguard/tracker/track.py#L145) | Gate EMA by `IoU >= 0.45` (**tested**) |
| **6. CMC fallbacks & optical flow** | `05`: `743 ok`, `90 deadband`, `3 low_inlier`; `09`: `522/525 deadband`; `10`: `649 ok`, `4 deadband` | **CMC is NOT failing** on `05/09/10`; errors stem from foreground crossings, not global camera estimation | [`cmc.py`](../trackguard/tracker/cmc.py) | Keep existing fast CMC untouched |
| **7. True lifecycle expiration (`3 / 188`)** | `1` on `05`, `2` on `09`, `0` on `10` | Occlusion exceeded `max_lost_seconds = 4.0 s` | [`track.py`](../trackguard/tracker/track.py#L193-L199) | Not the bottleneck; keep `4.0 s` |

Distinction verified: Across `14,665` normal Stage-1a matches on `05/09/10`, median HSV similarity is **`0.964–0.982`**, `p05 = 0.849–0.918`, `p01 = 0.712–0.810`, and only **`0.45%` (`66/14,665`)** fall below `0.65`—proving Stage 1a can safely reject gross outfit mismatches (`< 0.60–0.65`) without fragmenting real pedestrians!

---

## 3. Evaluation of Improvement Areas (Phase 3 Assessment)

- **A. Association strategy:** Adding a continuous soft appearance penalty (`0.25 * (1 - sim)`) in Stage 1a slightly **hurt** `IDF1` (`53.14 -> 52.91`) because small brightness fluctuations distorted geometric preference on `MOT17-10`. In contrast, a **hard outlier refusal gate** (`stage1a_refuse_thresh = 0.60–0.65`) left normal matching completely intact while cleanly blocking crossing takeovers.
- **B. Appearance consistency:** `72-D` HSV histograms have strong discrimination against contrasting outfits (`sim < 0.65`) in Stage 1a, but poor discrimination among similarly dressed dark coats (`sim > 0.85`). Appearance works best as a **mismatch veto (`< 0.65`)** rather than a soft weight or permissive `0.45` override.
- **C. Lost-track recovery:** Surprisingly, disabling `Pass B` (`B1_No_PassB`) or tightening it (`B2`) hurt `MOT17-10` enough (`46.31 -> 45.64`) to reduce combined dev HOTA (`44.72 -> 44.38`) and IDF1 (`53.14 -> 52.31`), confirming `Pass B` rescues real `MOT17-10` occlusions despite false swaps on `05`. Splitting Stage 1b recent-first (`C1`) slightly hurt `05` (`38.18 -> 37.41`).
- **D. Low-confidence detections (`P1`):** Verified previously (`6_P1_plus_P4` stays enabled ONLY for YOLOX-Nano `v2_video()` uploads, disabled on `v2()` FRCNN benchmarks).
- **E. Track lifecycle:** Gating EMA updates (`E1_EMA_MinIoU_045`) helped `MOT17-05` (`+0.39 HOTA`), hurt `MOT17-10` (`-0.16 HOTA, +8 IDSW`), and yielded zero combined HOTA gain (`44.72 -> 44.72`).
- **F. Motion & CMC:** Three milder velocity-damping schedules (`D1`, `D2`, `D3`) improved `MOT17-09` and `MOT17-10` slightly (`+0.2–0.33 HOTA`) while consistently regressing `14 FPS` `MOT17-05` (`38.18 -> 36.87–37.01`); fast CMC (`fast_mode=True`) had near-zero estimation failures (`3 / 2,016` frames across dev) and was kept untouched.

---

## 4. Actual Code Changes Implemented

All baseline presets remain untouched (`TrackerConfig()`, `TrackerConfig.v2()`, `TrackerConfig.v2_video()` all preserve `stage1a_refuse_thresh = 0.0`):

1. [`trackguard/config.py`](../trackguard/config.py#L74) & [`trackguard/config.py`](../trackguard/config.py#L181-L188): Added `stage1a_refuse_thresh: float = 0.0` on `AssociationConfig` and isolated candidate preset `TrackerConfig.v2_candidate()` setting `stage1a_refuse_thresh = 0.65` on top of `v2()`.
2. [`trackguard/tracker/association.py`](../trackguard/tracker/association.py#L104-L138): Added optional `det_hists` parameter to `associate_tracks_to_detections()`; when `enable_appearance` and `stage1a_refuse_thresh > 0.0`, entries with `valid_sim & (sim_mat < stage1a_refuse_thresh)` are masked to `INVALID_COST` before `linear_sum_assignment`.
3. [`trackguard/tracker/tracker.py`](../trackguard/tracker/tracker.py#L202-L210): Passes the already-extracted `det_hists` into Stage 1a (`associate_tracks_to_detections`) ONLY when `enable_appearance and stage1a_refuse_thresh > 0.0`.
4. [`tests/test_v2_improvements.py`](../tests/test_v2_improvements.py#L433-L458): Added `test_stage1a_appearance_veto_blocks_crossing_hijack_and_preserves_baselines` verifying baseline default parity and Stage-1a crossing hijack prevention. Full suite after final edit: **`34 passed, 1 warning in 14.38s`**.

*(All rejected intermediate code branches from Batch 2—`stage1a_appearance_weight`, `appearance_ema_min_iou`, `stage1b_recent_first_sec`—were cleanly removed before finalizing.)*

---

## 5. Controlled Experiments Conducted (`MOT17-05 + 09 + 10`)

Saved in [`results/v2/adv_identity_ablation.json`](../results/v2/adv_identity_ablation.json) (`17` isolated dev evaluations).

### Combined Development Results (All 17 Variants)

| Experiment | Isolated Hypothesis / Change | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS* | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`0_Orig_2_0`** | Frozen `TrackerConfig.v2()` baseline | 44.72 | 53.14 | **51.59** | 182 | 436 | 669 | 11,291 | *26.21\** | Baseline |
| `B1_No_PassB` | Disable `Pass B` (`accept = 1.01`) | 44.38 | 52.31 | 51.53 | 189 | 438 | 670 | 11,297 | 12.94 | Rejected (hurts `10`) |
| `B2_Tight_PassB` | Tighten `Pass B` (`0.91`, `1.25h`, `w=0.30`) | 44.38 | 52.31 | 51.53 | 189 | 438 | 670 | 11,297 | 13.98 | Rejected (hurts `10`) |
| `D1_Damp_1p5_1p0` | Velocity damp `after=1.5s, tau=1.0s` | 44.60 | 52.89 | 51.62 | 179 | 436 | 667 | **11,287** | 18.70 | Rejected (hurts `05`) |
| `D2_Damp_1p5_1p5` | Velocity damp `after=1.5s, tau=1.5s` | 44.64 | 52.88 | 51.62 | 179 | 436 | 667 | 11,288 | 16.42 | Rejected (hurts `05`) |
| `D3_Damp_0p5_1p5` | Velocity damp `after=0.5s, tau=1.5s` | 44.56 | 52.53 | 51.59 | 182 | 436 | 670 | 11,289 | 25.18 | Rejected (hurts `05`) |
| `A1_S1a_SoftApp_025` | Stage-1a soft cost weight `0.25` only | 44.71 | 52.91 | 51.55 | 178 | 432 | 673 | 11,300 | 22.29 | Rejected |
| `A2_S1a_Soft025_Veto055` | Soft `0.25` + Stage-1a veto `0.55` | 45.10 | 53.71 | 51.49 | 172 | 430 | 677 | 11,317 | 24.40 | Superseded by veto-only |
| `C1_TwoTier_1b` | Recent-first (`<= 1.0s`) Stage-1b split | 44.55 | 52.97 | 51.62 | 183 | 436 | 663 | 11,288 | 26.01 | Rejected (hurts `05`) |
| `E1_EMA_MinIoU_045` | Skip EMA update when `IoU < 0.45` | 44.72 | 53.02 | 51.57 | 190 | 436 | 664 | 11,293 | 25.43 | Rejected (hurts `10`) |
| `A3_S1a_VetoOnly_050` | Stage-1a veto `0.50` only | 44.84 | 52.92 | 51.50 | 183 | 435 | 674 | 11,308 | 29.51 | Too weak (`IDF1 -0.22`) |
| `A4_S1a_VetoOnly_055` | Stage-1a veto `0.55` only | 45.06 | 53.62 | 51.46 | 180 | 433 | 679 | 11,315 | 26.40 | Improved |
| **`A5_S1a_VetoOnly_060`** | Stage-1a veto `0.60` only | 46.14 | 54.89 | 51.56 | **170** | 428 | 671 | 11,309 | **28.46** | **Strong runner-up (lowest IDSW)** |
| **`A6_S1a_VetoOnly_065`** | **Stage-1a veto `0.65` only** | **46.63** | **55.57** | **51.58** | 173 | **424** | **665** | 11,307 | 18.51 | **Best HOTA/IDF1/Frag (`v2_candidate`)** |
| `A9_S1a_VetoOnly_070` | Stage-1a veto `0.70` only | 45.81 | 55.04 | 51.55 | 181 | 427 | 664 | 11,307 | 29.20 | Past peak (over-veto on `10`) |
| `A7_S1a_Veto060_Soft025` | `0.60` veto + `0.25` soft cost | 45.96 | 54.76 | **51.63** | **169** | **422** | **659** | 11,304 | 25.24 | Slightly below `A5` HOTA/IDF1 |
| `A8_S1a_060_PassA_Grace068` | `0.60` veto + Pass-A `0.68` grace | 46.22 | 54.81 | 51.53 | 171 | 427 | 674 | 11,311 | 27.85 | Negligible delta over `A5` |

*\*Runtime note: `0_Orig_2_0` in `batch1` hit a laptop sleep pause during `MOT17-09` (`0.29 FPS`); its clean dev-set FPS from the prior 9-way run is `26.21 FPS`. `A6` ran under brief background CPU load (`MOT17-05` `16.33` vs `A5` `60.27` and `A9` `33.72 FPS`); `stage1a_refuse_thresh` uses histograms already extracted by `Orig_2_0`, adding `< 0.1 ms/frame` matrix dot products.*

### Per-Sequence Breakdown (`Orig_2_0` vs. `A5_060` vs. `A6_065` vs. `A9_070`)

| Sequence | Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MOT17-05-FRCNN`** *(Moving Pan, 14 FPS)* | `0_Orig_2_0` | 38.18 | 44.49 | 48.20 | 32 | 85 | 58 | 3,493 |
| | `A5_S1a_VetoOnly_060` | 39.22 (+1.04) | 47.25 (+2.76) | 48.08 | 33 (+1) | 85 (0) | 60 | 3,498 |
| | **`A6_S1a_VetoOnly_065`** | **41.11 (+2.93)** | **50.15 (+5.66)** | **48.45 (+0.25)** | **25 (-7)** | **81 (-4)** | **52 (-6)** | **3,489 (-4)** |
| | `A9_S1a_VetoOnly_070` | 40.84 | 49.50 | 48.32 | 28 | 84 | 55 | 3,492 |
| **`MOT17-09-FRCNN`** *(Static)* | `0_Orig_2_0` | 47.90 | 55.09 | 54.01 | 18 | 46 | 13 | 2,418 |
| | `A5_S1a_VetoOnly_060` | **48.76 (+0.86)** | **56.75 (+1.66)** | **54.33 (+0.32)** | **11 (-7)** | **42 (-4)** | **9 (-4)** | **2,412 (-6)** |
| | **`A6_S1a_VetoOnly_065`** | **48.76 (+0.86)** | **56.75 (+1.66)** | **54.33 (+0.32)** | **11 (-7)** | **42 (-4)** | **9 (-4)** | **2,412 (-6)** |
| | `A9_S1a_VetoOnly_070` | 48.76 | 56.75 | 54.33 | 11 | 42 | 9 | 2,412 |
| **`MOT17-10-FRCNN`** *(Moving Night Crowd)* | `0_Orig_2_0` | 46.31 | 56.67 | **52.41** | 132 | 305 | **598** | **5,380** |
| | `A5_S1a_VetoOnly_060` | 48.12 (+1.81) | **57.96 (+1.29)** | 52.28 (-0.13) | **126 (-6)** | **301 (-4)** | 602 | 5,399 |
| | **`A6_S1a_VetoOnly_065`** | **48.20 (+1.89)** | 57.81 (+1.14) | 52.12 (-0.29) | 137 (+5) | **301 (-4)** | 604 (+6) | 5,406 (+26) |
| | `A9_S1a_VetoOnly_070` | 46.81 | 57.13 | 52.14 | 142 | 301 | 600 | 5,403 |

---

## 6. Improvements, Regressions & Candidate Selection

- **Why `A6_S1a_VetoOnly_065` (`TrackerConfig.v2_candidate()`) is the best-performing candidate:**
  Across the inverted-U curve (`0.50 -> 0.55 -> 0.60 -> 0.65 -> 0.70`), `0.65` delivers the strongest combined identity and overall accuracy gains: **HOTA `+1.91` (`44.72 -> 46.63`)**, **IDF1 `+2.43` (`53.14 -> 55.57`)**, **IDSW `-9` (`182 -> 173`)**, **Frag `-12` (`436 -> 424`)**, and **CLR_FP `-4` (`669 -> 665`)**, lifting **HOTA and IDF1 simultaneously on all three dev sequences** (`+2.93 / +5.66` on `MOT17-05`, `+0.86 / +1.66` on `MOT17-09`, `+1.89 / +1.14` on `MOT17-10`).
- **Honest regressions observed & why `0.60` (`A5`) is a notable alternative:**
  On nighttime `MOT17-10`, `0.65` traded `+1.89 HOTA / +1.14 IDF1` against a minor MOTA dip (`-0.29`), `+5` IDSW (`132 -> 137`), and `+26` FN (`5,380 -> 5,406`) due to Stage 1a rejecting a few low-light matches (`sim ~ 0.61–0.64`) without recovering them in Stage 1b. Meanwhile `0.60` (`A5`) cut `IDSW` across *both* `MOT17-09` (`-7`) and `MOT17-10` (`-6`, combined `182 -> 170`) while still yielding `+1.42 HOTA / +1.75 IDF1`. Pushing to `0.70` clearly over-vetoed (`HOTA` dropped back to `45.81`, `IDSW` climbed to `181`).
- **Should `v2_candidate()` replace `TrackerConfig.v2()` right now?**
  **Not yet — keep it isolated as `TrackerConfig.v2_candidate()`.** It meets every dev acceptance criterion decisively (`HOTA +1.91`, `IDF1 +2.43`, `IDSW -9`, `Frag -12`, `FP -4`, `MOTA -0.01`), and adds zero extra histogram extraction cost, but frozen held-out validation (`MOT17-04`, `MOT17-11`) has intentionally **not** been run during this dev phase. Replace `v2()` only after explicit review and a single clean held-out check confirming generalization without `MOT17-04`/`MOT17-11` leakage.

---

## 7. Remaining Limitations & Recommended Next Steps

### Remaining Limitations
1. **Similar-clothing crossings:** `72-D` HSV histograms cannot reject crossings between two pedestrians wearing dark jackets/jeans (`sim > 0.75`).
2. **One-frame `FN` bump on Stage-1a refusal:** When `stage1a_refuse_thresh` refuses a match, that track skips frame $t$ and only recovers on frame $t+1$ via Stage 1b.
3. **Hard-gate detection dependence:** MOT17 FRCNN misses (`11,291` FN) and `> 4.0 s` complete occlusions remain bounded by detector quality and retention lifetime.

### Recommended Next Steps
1. Review this development report (`0.65` in `TrackerConfig.v2_candidate()` vs `0.60` tradeoff on `MOT17-10`).
2. With explicit approval, run **one** frozen held-out comparison (`Orig 2.0` vs `TrackerConfig.v2_candidate()`) on `MOT17-04` and `MOT17-11`.
3. Only if held-out metrics confirm improvement, promote `stage1a_refuse_thresh` to `v2()` / `v2_video()` and refresh Docker/README docs.

---

## Simple-Language Technical Summary

Until now, TrackGuard AI 2.0 extracted each person's shirt-and-pants colour histogram on every frame, **but completely ignored it for active tracks (`Stage 1a`)**, using appearance only after a person went missing for two or more frames (`Stage 1b`). As a result, `63.8%` of identity switches happened when two active people crossed paths and a track quietly jumped onto the wrong person in one frame. By simply checking that an active track still loosely matches its stored clothing colours (`stage1a_refuse_thresh = 0.65` — a gentle sanity check blocking only severe mismatches while preserving `>99.5%` of normal updates), TrackGuard AI 2.0 jumped `+1.91` HOTA and `+2.43` IDF1 across the development sequences (`+2.93 HOTA / +5.66 IDF1` on moving `MOT17-05`) at essentially zero extra CPU cost. Because held-out test sequences (`MOT17-04`, `MOT17-11`) were kept untouched, this improvement is stored safely in `TrackerConfig.v2_candidate()` for review before promotion.
