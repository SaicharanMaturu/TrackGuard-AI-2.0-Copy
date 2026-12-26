# TrackGuard AI 2.0 — Complete Experiment History and Verified Results

**Verification Rule:** Every metric reported below was read directly from saved JSON artifacts, `TrackEval` summaries, or repository scripts on disk. Any metric cited from the separate **`Claude + Keep the ID`** workflow rather than `Antigravity + TrackGuard AI` is isolated in Section 6 so the two workflows remain strictly separated.

*(Evaluation protocols are strictly separated into distinct tables. Never compare FRCNN ground-truth runs directly against YOLOX-Nano non-GT runs.)*

---

## Table 1: TrackGuard AI — MOT17 FRCNN Official Benchmark Results (`1.0` & `2.0` Milestones)

Protocol: Pre-computed MOT17 `-FRCNN` detections (`det/det.txt`, `min_det_confidence = 0.50`), official `MOT17Labels/train` GT, preview `.webm` video frames (`coord_scale = 2.0` for `02/04/09/10/11/13`, `1.0` for `05`), evaluated via official `TrackEval` (`HOTA`, `CLEAR @ IoU=0.5`, `Identity @ IoU=0.5`). Hardware: Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5 CPU-only.

### 1A. TrackGuard 1.0 — Tuning (`MOT17-02 + 05`) & Comparison-Only (`MOT17-13`)

| Experiment Artifact | Variant | Sequence(s) | HOTA | IDF1 | MOTA | IDSW | Tracker FPS | Total FPS | Fallbacks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `results/tuning_baseline.json` | `baseline_tuning` *(initial pre-CMC tuning)* | `02 + 05` | 31.75 | 35.28 | 35.63 | 178 | — | — | 0/1,437 |
| `results/tuning_comparison.json` | `baseline_tuning` *(final 1.0 No-CMC)* | `MOT17-02` | 31.31 | 34.54 | 31.97 | 88 | 177.80 | 131.82 | 0/600 |
| `results/tuning_comparison.json` | `baseline_tuning` *(final 1.0 No-CMC)* | `MOT17-05` | 33.03 | 37.34 | 46.60 | 68 | 431.40 | 343.73 | 0/837 |
| `results/tuning_comparison.json` | `baseline_tuning` | `02 + 05` | 31.89 | 35.37 | 35.94 | 156 | 270.4* | 205.7* | 0/1,437 |
| `results/tuning_comparison.json` | `cmc_tuning` *(1.0 + CMC)* | `MOT17-02` | **31.32** | 34.54 | 31.97 | **88** | 67.80 | 59.72 | 598/600 (deadband) |
| `results/tuning_comparison.json` | `cmc_tuning` *(1.0 + CMC)* | `MOT17-05` | **35.44** | **41.18** | **46.96** | **63** | 78.87 | 75.08 | 94/837 |
| `results/tuning_comparison.json` | `cmc_tuning` *(1.0 + CMC)* | `02 + 05` | **32.63** | **36.50** | **36.03** | **151** | 73.8* | 67.8* | 692/1,437 |
| `../Trackguard AI/.../mot17_13_comparison.json` | `1.0 Baseline` *(comparison-only)* | `MOT17-13` | 44.51 | 51.53 | 48.27 | 196 | 39.47 | 29.50 | 0/750 |
| `../Trackguard AI/.../mot17_13_comparison.json` | `1.0 + CMC` *(comparison-only)* | `MOT17-13` | **45.17** | **52.34** | **48.52** | **190** | 13.30 | 12.00 | 1/750 |

*\*Combined tuning FPS calculated from exact summed sequence times in JSON.*

### 1B. Frozen Held-Out Test Evaluation (`MOT17-04-FRCNN + MOT17-11-FRCNN`, `1,950` frames, `158` GT IDs)

| Artifact | Tracker Configuration | Sequence | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Trk FPS | Total FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `results/test_comparison.json` | `1.0 Baseline` (No CMC) | `04 + 11` | 46.36 | — | — | 51.66 | 54.09 | 142 | — | — | — | — | — |
| `results/test_comparison.json` | `1.0 CMC` | `04 + 11` | 46.54 | — | — | 51.56 | 54.08 | 142 | — | — | — | — | — |
| `results/v2/heldout_1_0_vs_2_0/...json` | `TrackGuard 1.0 (CMC)` *(paired run)* | `MOT17-04` | 47.63 | — | — | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | 32.52 | 28.83 |
| `results/v2/heldout_1_0_vs_2_0/...json` | **`TrackGuard 2.0 (v2())`** | `MOT17-04` | **51.91** | 48.74 | 55.41 | **58.49** | **53.86** | **32** | **104** | **17** | **21,892** | 29.91 | 27.06 |
| `results/v2/heldout_1_0_vs_2_0/...json` | `TrackGuard 1.0 (CMC)` *(paired run)* | `MOT17-11` | 40.60 | — | — | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 | 51.16 |
| `results/v2/heldout_1_0_vs_2_0/...json` | **`TrackGuard 2.0 (v2())`** | `MOT17-11` | **45.59** | 52.79 | 39.38 | **48.95** | **56.55** | **48** | **63** | **112** | **3,940** | **60.03** | **53.56** |
| `results/v2/heldout_1_0_vs_2_0/...json` | `TrackGuard 1.0 (CMC)` *(combined)* | `04 + 11` | 46.54 | 49.03 | 44.26 | 51.56 | 54.08 | 142 | 181 | 159 | 25,868 | **40.53** | **36.10** |
| `results/v2/heldout_1_0_vs_2_0/...json` | **`TrackGuard 2.0 (v2())`** *(combined)* | `04 + 11` | **50.92** | **49.41** | **52.56** | **56.87** | **54.31** | **80** | **167** | **129** | **25,832** | 38.93 | 35.07 |
| `results/heldout_guard_c3_unlim/...json` | `1.0 + Guarded Low-Conf c3_unlim` *(rejected)* | `04 + 11` | 46.48 | — | — | 51.50 | 54.27 | 149 | 193 | 209 | 25,704 | 24.95 | 22.12 |
| `results/v2/final_candidate_heldout_validation.json` | **`A6 Candidate (v2_candidate, 0.65)`** | `MOT17-04` | **53.02** | 48.59 | **57.97** | **60.65** | **53.87** | **29** | 105 | 18 | 21,892 | 22.71 | 20.68 |
| `results/v2/final_candidate_heldout_validation.json` | **`A6 Candidate (v2_candidate, 0.65)`** | `MOT17-11` | **52.93** | **53.23** | **52.66** | **57.52** | **56.91** | **31** | 63 | **103** | **3,932** | **75.69** | **66.16** |
| `results/v2/final_candidate_heldout_validation.json` | **`A6 Candidate (v2_candidate, 0.65)`** | **`04 + 11`** | **53.02** | 49.36 | **57.04** | **60.11** | **54.37** | **60** | 168 | **121** | **25,824** | 33.55* | 30.29* |

*\*Paired `Baseline_v2` experienced transient laptop throttling in `final_candidate_heldout_validation.json` (`20.59` tracker FPS); algorithmically `A6` adds `< 0.1 ms/frame`.*

---

## Table 2: TrackGuard AI — MOT17 FRCNN Development-Sequence Ablations (`MOT17-05 + 09 + 10`, `2,016` frames, `216` GT IDs)

All experiments below ran on the 3 development sequences (`MOT17-05`, `09`, `10`) under identical FRCNN detections and `TrackEval` settings.

### 2A. 1.0 Low-Confidence Stage-3b & Guard Ablations (`results/low_conf_*`)
| Variant | Config Summary | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nocmc_baseline` | `1.0`, CMC off, Stage 3b off | 38.18 | 42.89 | 50.55 | 285 | 423 | 756 | 11,362 | Reference |
| `nocmc_low_0.15 / 0.20 / 0.25` | No-CMC + Stage 3b (`IoU>=0.25`) | 38.81 / 38.59 / 38.90 | 44.18 / 44.06 / 44.00 | 50.83 / 50.72 / 50.68 | 281 / 282 / 282 | 440 / 440 / 434 | 887 / 873 / 846 | 11,164..11,243 | Explored |
| `cmc_baseline` (`TG_1_0_cmc`) | `1.0` CMC, Stage 3b off | 39.30 | 44.25 | 51.02 | **248** | **444** | **717** | 11,320 | **1.0 Benchmark Default** |
| `cmc_low_0.15 / 0.20 / 0.25` | CMC + Stage 3b (`IoU>=0.25`) | 39.72 / 39.88 / 39.22 | 44.47 / 44.85 / 44.01 | 51.10 / 51.05 / 50.95 | 250 / 253 / 264 | 450 / 452 / 448 | 873 / 840 / 821 | 11,141..11,217 | `0.20` best, `10` regressed |
| `cmc_low_0.20_iou_0.35 / 0.40` | CMC + `0.20` + tighter IoU | 39.96 / **40.25** | 45.13 / **45.67** | **51.15** / 51.12 | 250 / 254 | 447 / 447 | 818 / 816 | 11,184 / 11,189 | Ghost `Track 28` found |
| `cmc_guard_c2_unlim / c3_unlim` | Guard `c<2` / `c<3`, `reset_tsu=False` | 40.19 / 40.20 | 45.30 / 45.31 | 51.13 / 51.13 | 254 / 253 | 451 / 449 | 807 / 812 | 11,195 / 11,192 | Tested held-out -> failed `11` |
| `cmc_guard_c2_age5 / c3_age8` | Guard with hard age cutoff `5` / `8` | 39.73 / 40.08 | 44.45 / 44.92 | 51.08 / 51.10 | 255 / 254 | 447 / 446 | 804 / 810 | 11,211 / 11,201 | Too strict on occlusions |

### 2B. TrackGuard 2.0 Component Build-Up (`results/v2/step_*`)
| Stage | Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | `TG_1_0_cmc` | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 | 28.11–55.24 | Baseline |
| Step A | `TG_2_0_fast_cmc` | 40.12 | 45.32 | 51.11 | 240 | 443 | 710 | 11,311 | 35.58 *(3x `10`)* | **Kept in `v2()`** |
| Step B | `TG_B_freeze` (`1s` life) | 39.23 | 43.92 | 51.15 | 237 | 442 | 715 | 11,301 | 56.69 | Synergy with C+D |
| Step D | `TG_D_2s` / `TG_D_3s` (no app) | 39.89 / 39.82 | 44.99 / 44.89 | 51.01 / 50.96 | 247 / 256 | 449 / 449 | 726 / 732 | 11,313 / 11,311 | 53.77 / 55.25 | Hurts IDSW alone |
| Step B+D | `TG_BD_3s` (no appearance) | 39.96 | 44.47 | 51.18 | 248 | 447 | 722 | 11,275 | 53.90 | Needs appearance |
| Split Only | `TG_split_only` (`1a/1b` split) | 42.74 | 48.87 | 51.29 | 208 | **432** | 691 | 11,319 | 54.11 | Major driver |
| Step C | `TG_C_app_only (v=0.15)` / `(v=0.05)` | 42.79 / 42.97 | 50.25 / 50.53 | 51.41 / 51.44 | 203 / 201 | 436 / 436 | 662 / **660** | 11,322 / 11,318 | 43.74 / 34.43 | Strong identity gain |
| **Combined** | `TG_ABCD_3s` / **`TG_ABCD_4s (v2)`** | 44.62 / **44.72** | 52.78 / **53.14** | 51.56 / **51.59** | 184 / **182** | 434 / 436 | 673 / 669 | **11,291** / **11,291** | 22.96 / 19.13* | **Frozen `2.0` (`4.0s`)** |

### 2C. 9-Way P1–P4 Development Isolation (`results/v2/dev_p1_p4_validation/` & scratch `dev_9way_isolation.json`)
| Config | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1_Orig_2_0` (`v2()`)** | 44.72 | 53.14 | 51.59 | **182** | **436** | **669** | 11,291 | 26.21 | **MOT17 Benchmark Baseline** |
| `2_Orig_plus_P1` | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 25.26 | Video-only |
| `3_Orig_plus_P2` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 32.46 | **Rejected** (`-0.50 HOTA, -1.61 IDF1`) |
| `4_Orig_plus_P3` | **45.74** | **53.75** | 51.58 | 184 | **436** | 671 | 11,288 | 26.01 | Held off (`05` vs `10` tradeoff) |
| `5_Orig_plus_P4` | 44.72 | 53.14 | 51.59 | **182** | **436** | **669** | 11,291 | 14.88 | Exact parity |
| **`6_P1_plus_P4` (`v2_video()`)** | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 16.53 | **Uploaded-Video Preset** |
| `7_P2_plus_P4` / `8_P3_plus_P4` | 44.22 / 45.74 | 51.53 / 53.75 | 51.53 / 51.58 | 186 / 184 | 438 / 436 | 675 / 671 | 11,295 / 11,288 | 12.37 / 10.46 | Rejected / Held off |
| `9_Combined_P1_P4` (P1+P2+P3+P4) | 44.17 | 51.56 | **51.67** | 204 | 448 | 787 | **11,130** | 14.13 | Rejected (P2 regresses) |

### 2D. 17-Variant Advanced Identity Consistency Study (`results/v2/adv_identity_ablation.json`)
| Variant | Change over `0_Orig_2_0` | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `0_Orig_2_0` | Frozen `v2()` | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | Baseline |
| `B1_No_PassB` / `B2_Tight_PassB` | Disable or tighten Stage-1b `Pass B` | 44.38 | 52.31 | 51.53 | 189 | 438 | 670 | 11,297 | **Rejected** (hurt `MOT17-10`) |
| `D1` / `D2` / `D3` (velocity damp) | `(1.5s/1.0s)`, `(1.5s/1.5s)`, `(0.5s/1.5s)` | 44.60 / 44.64 / 44.56 | 52.89 / 52.88 / 52.53 | 51.62 / 51.62 / 51.59 | 179 / 179 / 182 | 436 | 667 / 667 / 670 | 11,287..11,289 | **Rejected** (hurt 14 FPS `05`) |
| `A1_S1a_SoftApp_025` | Stage-1a soft `0.25*(1-sim)` | 44.71 | 52.91 | 51.55 | 178 | 432 | 673 | 11,300 | **Rejected** (`-0.23 IDF1`) |
| `A2_S1a_Soft025_Veto055` | Soft `0.25` + veto `0.55` | 45.10 | 53.71 | 51.49 | 172 | 430 | 677 | 11,317 | Superseded by veto-only |
| `C1_TwoTier_1b` | Recent-first (`<=1.0s`) Stage 1b | 44.55 | 52.97 | 51.62 | 183 | 436 | 663 | 11,288 | **Rejected** (hurt `05`) |
| `E1_EMA_MinIoU_045` | Skip EMA when `IoU < 0.45` | 44.72 | 53.02 | 51.57 | 190 | 436 | 664 | 11,293 | **Rejected** (`0` HOTA, `+8 IDSW`) |
| `A3_S1a_VetoOnly_050` | Stage-1a veto `0.50` | 44.84 | 52.92 | 51.50 | 183 | 435 | 674 | 11,308 | Weak |
| `A4_S1a_VetoOnly_055` | Stage-1a veto `0.55` | 45.06 | 53.62 | 51.46 | 180 | 433 | 679 | 11,315 | Improved |
| **`A5_S1a_VetoOnly_060`** | Stage-1a veto `0.60` | 46.14 | 54.89 | 51.56 | **170** | 428 | 671 | 11,309 | **Runner-up (`-12 IDSW`)** |
| **`A6_S1a_VetoOnly_065`** | **Stage-1a veto `0.65` (`v2_candidate`)** | **46.63** | **55.57** | 51.58 | 173 | **424** | 665 | 11,307 | **Best HOTA/IDF1 -> Held-Out Winner** |
| `A7` (`0.60+soft0.25`) / `A8` (`0.60+grace0.68`) | Hybrids around `0.60` | 45.96 / 46.22 | 54.76 / 54.81 | **51.63** / 51.53 | **169** / 171 | **422** / 427 | **659** / 674 | 11,304 / 11,311 | Near `A5` |
| `A9_S1a_VetoOnly_070` | Stage-1a veto `0.70` | 45.81 | 55.04 | 51.55 | 181 | 427 | 664 | 11,307 | Past peak (`MOT17-10` over-veto) |

---

## Table 3: TrackGuard AI — Qualitative / Non-GT Live Application & Uploaded Video Checks (`YOLOX-Nano`)

*(No ground-truth MOT17 labels apply to uploaded user clips; `YOLOX-Nano conf >= 0.20` was NEVER evaluated with `TrackEval` on MOT17 inside TrackGuard AI.)*

| Artifact | Clip / Endpoint | Preset | Confirmed Tracks | Short Tracks (`<10` hits) | Gap Events (Gap Frames) | Visible Track-Frames | Processing FPS |
|---|---|---|---:|---:|---:|---:|---:|
| Docker Smoke (`README.md:356`) | `samples/mot17_05_moving_8s.mp4` (`112f`, `640x480`) | `v2_video()` + CMC | 11 | — | — | — | 32.14 |
| Scratch `orig_v2_6b18475eb984.json` | `pexels_13s.mp4` (`401f`, `1080p`) | Original `2.0` (`YOLOX 0.20`) | 28 | 7 | 126 (`1,060`f) | 4,477 | 18.57 |
| Scratch `p1_v2_5378492981f4.json` | `pexels_13s.mp4` (`401f`) | `2.0 + P1` | 27 | 1 | 80 (`889`f) | 4,751 | 18.61 |
| Scratch `p2_v2_4563c8eaa07a.json` | `pexels_13s.mp4` (`401f`) | `2.0 + P1 + P2` | 24 | 1 | 83 (`1,098`f) | 4,752 | 16.93 |
| Scratch `p3_v2_2967ca82b844.json` | `pexels_13s.mp4` (`401f`) | `2.0 + P1 + P2 + P3` | 24 | 1 | 83 (`1,098`f) | 4,752 | 18.37 |
| Scratch `p4_v2_911a63bfbed7.json` | `pexels_13s.mp4` (`401f`) | `2.0 + P1 + P2 + P3 + P4` | 22 | 0 | 70 (`977`f) | 4,725 | 18.01 |
| `evidence/id_switch_summary.md:69` | `pexels_13s.mp4` (`401f`) | `v2_video()` (`P1 + P4`, visual inspect) | — | 1 | 73 (`6/10` visual handoffs fixed) | — | — |

---

## Table 4: Provenance Audit of Workflow-Separated Results (`Claude + Keep the ID` vs. `Antigravity + TrackGuard AI`)

Several metrics referenced during audit checks come from the author's separate **`Claude + Keep the ID`** workflow (`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`), **NOT** the `Antigravity + TrackGuard AI` codebase:

| Claim Requested for Verification | Status in `Antigravity + TrackGuard AI 2.0` | Verified Origin (`Claude + Keep the ID` vs. `TrackGuard AI`) | Actual `TrackGuard AI` Equivalent |
|---|---|---|---|
| **Camera motion: Video 13 IDSW `63 -> 41`** | **Belongs to `Claude + Keep the ID`** | `keepid/results/test_scores.json` (`MOT17-13` `det>=0.95`: `63 -> 41`) | TrackGuard 1.0 `MOT17-13`: `IDSW 196 -> 190` (`HOTA 44.51 -> 45.17`) |
| **Camera motion: Video 02 IDSW `16 -> 17`** | **Belongs to `Claude + Keep the ID`** | `keepid/results/test_scores.json` (`MOT17-02`: `IDSW 16 -> 17`) | TrackGuard 1.0 `MOT17-02`: `IDSW 88 -> 88` (`0` static regression) |
| **Clothing color: Video 11 IDSW `12 -> 9`** | **Belongs to `Claude + Keep the ID`** | `keepid/results/followup_test.json` (`MOT17-11`: `IDSW 12 -> 9`) | TrackGuard 2.0 `MOT17-11`: `IDSW 74 -> 48` (`v2()`), `48 -> 31` (`A6`) |
| **Clothing color: Video 04 IDSW `26 -> 28`** | **Belongs to `Claude + Keep the ID`** | `keepid/results/followup_test.json` (`MOT17-04`: `IDSW 26 -> 28`) | TrackGuard 2.0 `MOT17-04`: `IDSW 68 -> 32` (`v2()`), `32 -> 29` (`A6`) |
| **Product detector dev result: IDSW `112 -> 95`** | **Belongs to `Claude + Keep the ID`** | `keepid/results/product_check.md` (`YOLOX>=0.40` on `05/09/10`) | TrackGuard `YOLOX-Nano` dev: `Candidate E` `175 -> 144 IDSW` (`HOTA 30.34 -> 32.99`) |
| **Version `1.2.0`** | **Not used (`v1.0.0` / `v2.0.0` only)** | Neither `Antigravity + TrackGuard AI` (`1.0.0`/`2.0.0`) nor `Claude + Keep the ID` (`1.1.0`) uses `1.2.0` | TrackGuard versions are `1.0.0` (`main`) and `2.0.0` (`trackguard-2.0`) |
| **`A6` (`stage1a_refuse_thresh=0.65`) held-out** | **VERIFIED** | `results/v2/final_candidate_heldout_validation.json` | Combined `HOTA 50.92 -> 53.02`, `IDF1 56.87 -> 60.11`, `IDSW 80 -> 60` |
