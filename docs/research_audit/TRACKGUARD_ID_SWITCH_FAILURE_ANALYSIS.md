# TrackGuard AI 2.0 — ID-Switch Failure Investigation

**Primary Evidence Sources Audited:**
- TrackGuard 2.0 GT-verified evidence: `evidence/id_switch_summary.md` + 3 side-by-side PNG panels (`evidence/id_switch_examples/*.png`, visually inspected).
- TrackGuard 1.0 historical evidence: `results/id_switches/analysis.md` + 3 PNGs (`results/id_switches/*.png`).
- Development failure-mode trace: `docs/advanced_identity_improvement_report.md` (`188` dev switch transitions traced on `Orig_TrackGuard_2_0`).

---

## 1. Visual & Ground-Truth Verification of the Three Documented TrackGuard 2.0 Cases

All three documented TrackGuard 2.0 examples in `evidence/id_switch_summary.md` are **genuinely verified ID switches** against official MOT17 ground truth (`gt/gt.txt`, Hungarian matching `IoU >= 0.50`), **not** post-deletion track expirations:

| Case | Sequence & Preset | GT ID | Track Before -> After | Frame Span & Gap | Old Track State During Switch | True Failure Mechanism | Preventable by Existing / Candidate Code? |
|---|---|---|---|---|---|---|---|
| **Case 1** | `MOT17-04-FRCNN` (Still, `30 FPS`, `TrackerConfig.v2()`) | `GT 85` | `ID 19` -> `ID 31` | `F36 -> F53` (`17f`, `0.57s < 4.0s`) | **Active (`tsu == 0`)**; stayed locked onto neighbor `GT 89` (`IoU=0.89`) | Crossing pedestrian occlusion caused `GT 85` IoU to dip (`0.68 -> 0.13`); **Stage 1a** matched `ID 19` purely geometrically onto `GT 89` without checking HSV clothing color | **Yes (partially/strongly):** `v2_candidate()` (**A6** `stage1a_refuse_thresh=0.65`) adds HSV veto to Stage 1a whenever outfits differ (`MOT17-04` IDSW `32 -> 29`) |
| **Case 2** | `MOT17-11-FRCNN` (Moving, `30 FPS`, `TrackerConfig.v2()`) | `GT 14` | `ID 10` -> `ID 24` | `F314 -> F338` (`24f`, `0.80s < 4.0s`) | **Active (`tsu == 0`)**; hijacked dark-clothed passerby `GT 25` (`IoU=0.94`) | Foreground passerby pushed `GT 14` below `0.50` det gate (`0.92`-IoU box existed `<0.50`); **Stage 1a** grabbed `GT 25` geometrically; fast CMC was healthy (`180` inliers, `0.236 px`) | **Yes (A6 veto / ReID):** White shirt (`GT 14`) vs dark shirt (`GT 25`) fails `stage1a_refuse_thresh=0.65` (`MOT17-11` IDSW `48 -> 31`) |
| **Case 3** | `MOT17-05-FRCNN` (Moving, `14 FPS`, `v2_video()` / `P1+P4`) | `GT 36` | `ID 22` -> `ID 24` | `F305 -> F311` (`6f`, `0.43s < 4.0s`) | **Active (`lost_seconds == 0.0`)**; jumped onto neighbor `GT 33` (`IoU=0.82`) | **Stage 1a ran strictly before Stage 3b (`P1`)**, letting overlapping high-conf `GT 33` claim `ID 22` before `[0.20, 0.50)` box (`IoU=0.79`) was offered | **Yes (`A6` Stage-1a appearance veto)** stops white/pink child track `ID 22` from jumping to dark-coated man `GT 33` |

*(Direct visual inspection of `case1_mot17_04_gt85_id19_to_31.png`, `case2_mot17_11_gt14_id10_to_24.png`, and `case3_mot17_05_gt36_id22_to_24.png` confirms all bounding-box IDs and colors: green pre-switch boxes sit accurately on `GT 85`, `GT 14`, and `GT 36`, while red post-switch boxes sit cleanly on the same pedestrians with `ID 31`, `ID 24`, and `ID 24`—and in Case 3 the gray `ID 22` label visibly transferred onto the adjacent adult pedestrian.)*

*(Historical check: A superseded earlier draft mentioned an `MOT17-05 GT 14` gap of `122` frames/`8.71s > max_lost_seconds=4.0s` — that non-switch expiration was properly caught and replaced in commit `ae06ce2` by the genuine `6`-frame active switch `MOT17-05 GT 36: ID 22 -> ID 24`.)*

---

## 2. Historical TrackGuard 1.0 Cases (What 2.0 Solved vs. What Remained)

From `results/id_switches/analysis.md` (before `2.0` upgrades):
1. `MOT17-02 Baseline GT 62` (`F144 ID 15 -> F145 ID 23`, 1-frame geometric crossing swap): Caused by lacking any appearance check -> addressed partially by Stage-1b appearance (`2.0`) and directly by Stage-1a veto (`v2_candidate`).
2. `MOT17-05 Baseline GT 117` (`F13 ID 3 -> F31 ID 5`, 18-frame missed gap, CMC off -> `norm_center_dist = 1.73 > 1.25` gate): Solved directly by enabling CMC.
3. `MOT17-11 CMC GT 13` (`F32 ID 9 -> F86 ID 15`, 54-frame occlusion > `max_age=30` = `1.0s`): Directly motivated `2.0` extending `max_lost_seconds = 4.0s` (`120` frames at 30 FPS) + `freeze_size_on_miss`.

---

## 3. Quantitative Root-Cause Breakdown of Remaining Switches (`Orig_TrackGuard_2_0`)

Trace analysis across all `188` raw switch transitions on the MOT17 development set (`MOT17-05, 09, 10`, `2,016` frames — `docs/advanced_identity_improvement_report.md`):

| Root Cause Category | Share of `188` Dev Switches | Primary Sequences | Mechanism in Code |
|---|---:|---|---|
| **Stage-1a Active Crossing Hijacks** | **`120 / 188` (`63.8%`)** | `10` (`94`), `05` (`15`), `09` (`11`) | `tracker.py:202` passes `det_hists=None` when `stage1a_refuse_thresh == 0.0`, letting pure geometry transfer active tracks during overlaps (many with outfit `sim = 0.59–0.71`). |
| **Stage-1b Coasting High-IoU Over-Refusal** | `24 / 188` (`12.8%`) | `05`, `09`, `10` | `association.py:204` (`Pass A` `refuse_thresh = 0.75`) vetoes partially occluded matches (`sim = 0.72–0.74`, `IoU = 0.61–0.80`), letting stale tracks in `Pass B` steal them. |
| **Stage-1b `Pass B` False Lookalike Re-IDs** | `46` wrong vs `24` right transitions | `05` (`24` wrong), `09` (`10` wrong), `10` (`12` wrong) | `Pass B` (`dist_h <= 2.0` heights, `sim >= 0.85`) matches similarly dressed dark-coated strangers across wide distances. |
| **Lifecycle Expiry (`> 4.0 s`)** | `3 / 188` (`1.6%`) | `05` (`1`), `09` (`2`) | Complete occlusion exceeded `max_lost_seconds = 4.0`. |
| **CMC Estimation Failures** | `~0%` (`3 / 2,016` frames) | `05` (`3` low inlier) | Fast CMC failed only 3/2,016 frames; CMC is **not** a primary cause of switches on MOT17 dev or `MOT17-11` (`7/900`). |

---

## 4. Residual Failure Modes in `v2_candidate()` (`A6`) & `v2_video()` (`P1+P4`)
1. **Similar-clothing crossings (`sim >= 0.65`):** `72-D` HSV histograms cannot distinguish two people wearing black coats and dark trousers — accounting for most of the `60` residual held-out switches in `A6` (`29` on `04`, `31` on `11`).
2. **Low-light / color-constancy fragility:** On nighttime `MOT17-10`, tightening `stage1a_refuse_thresh` from `0.60` (`A5`) to `0.65` (`A6`) pushed IDSW up (`126 -> 137`) and added `+26` `CLR_FN` because shadow illumination dropped true match similarity slightly below `0.65` -> causing a 1-frame miss until Stage 1b or another track grabbed the box.
3. **Kalman velocity coasting drift without damping (`v2_video()`):** On slow-moving/stopping pedestrians in the `13.38s` street video, constant velocity without damping still drifted out of geometric gates during `> 1.5s` full-detector dropouts (4 remaining visual handoffs).
4. **Priority stealing in `v2_video()`:** Stage 1a (`>= 0.50` dets) executes before Stage 3b (`[0.20, 0.50)` dets), enabling Case 3 (`MOT17-05 GT 36`) when `stage1a_refuse_thresh=0.0`.
