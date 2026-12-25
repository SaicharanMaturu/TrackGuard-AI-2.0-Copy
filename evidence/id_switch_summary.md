# TrackGuard AI 2.0 — Three Genuine ID-Switch Investigations

All three primary cases below come directly from TrackGuard AI 2.0 tracking outputs evaluated against official MOT17 ground-truth (`gt/gt.txt`) annotations using Hungarian matching (`IoU >= 0.50`).

- **Visual legend in screenshots:** **Yellow outline** = ground-truth bounding box; **Green box** = assigned track ID *before* the switch; **Red box** = reassigned track ID *after* the switch; **Gray boxes** = neighboring active tracks.
- **Verification classification:** Cases 1–3 are **ground-truth-verified** on MOT17 (`TrackerConfig.v2()` held-out evaluation and `TrackerConfig.v2_video()`/`P1+P4` moving-camera evaluation). Section 4 records a clearly separated **visually assessed (non-GT)** observation on a user-uploaded street video for completeness.

---

## Case 1: Held-Out Still Camera — Stage-1a Crossing Hijack (`MOT17-04-FRCNN`)

- **Configuration:** Original TrackGuard AI 2.0 (`TrackerConfig.v2()`, CMC enabled, `P1–P4` disabled)
- **Sequence & Camera:** `MOT17-04-FRCNN` (Held-out test split, still elevated street camera, `1920x1080` at `30 FPS`)
- **Ground-Truth Identity:** `GT 85`
- **Frames:** Frame `36` (`ID 19`) -> Frame `53` (`ID 31`), **gap = 17 frames (`0.57 s`)**
- **Evidence:** ![Case 1 Before/After](id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)

### Observed Evidence & Diagnostics
- **Frame 36 (Before):** `GT 85` (`[410.0, 66.0, 51.0, 165.0]`) was tracked by confirmed `ID 19` (`[402.5, 75.9, 44.4, 163.3]`, `IoU(ID 19, GT 85) = 0.58`), closely overlapping nearby pedestrian `GT 89` (`IoU(ID 19, GT 89) = 0.52`).
- **Frames 37–51 (During Crossing):** `GT 85` became partially occluded while walking behind/near `GT 89`, so `GT 85`'s high-confidence FRCNN IoU fell from `0.68` (Frame 43) down to `0.19` (Frame 50) and `0.13` (Frame 51). Meanwhile `GT 89` kept steady detections.
- **Frame 53 (After):** `GT 85` (`[393.0, 50.0, 49.0, 160.0]`) re-acquired a strong detection (`conf = 0.991`, `IoU_with_GT = 0.912`). Because `ID 19` had remained locked onto `GT 89` (`IoU(ID 19, GT 89) = 0.89`, `IoU(ID 19, GT 85) = 0.08`), `GT 85` initialized a brand-new track **`ID 31`** (tentative at Frame 52, confirmed at Frame 53, `IoU_with_GT = 0.907`).
- **CMC Status:** `static_camera_deadband` (`used_fallback=True` by design on a stationary camera).

### Root Cause
In `trackguard/tracker/tracker.py` (`TrackGuardTracker.step`), confirmed tracks with `time_since_update <= 1` go through **Stage 1a** (`associate_tracks_to_detections`), which uses purely geometric cost (`iou_weight=0.65`, `center_dist_weight=0.25`, `scale_weight=0.10`) without consulting the HSV clothing-colour similarity stored on `Track.appearance_hist`. Because `ID 19` matched `GT 89` continuously (`time_since_update == 0`), Stage 1b's appearance veto (`0.75`) never triggered to reject the identity swap during the crossing.

- **Whether Improved Configuration Addresses This Case:** **Partially Addressed in Aggregate / Still Switches on GT 85 in Diagnostic Re-Run.** Enabling Stage-1a appearance vetoing (`A6`, `stage1a_refuse_thresh = 0.65` in `v2_candidate()`) reduces `MOT17-04` ID switches from `32` (`v2()`) to `29`. However, re-running `MOT17-04` diagnostically under `v2_video()` shows `GT 85` itself **still switches** (`ID 19 -> ID 31`, `F36 -> F53`, gap `17`), as residual swaps remain when two pedestrians share similar clothing histograms (`sim >= 0.65`).

---

## Case 2: Held-Out Moving Camera — Foreground Occlusion & Stage-1a Swap (`MOT17-11-FRCNN`)

- **Configuration:** Original TrackGuard AI 2.0 (`TrackerConfig.v2()`, CMC enabled, `P1–P4` disabled)
- **Sequence & Camera:** `MOT17-11-FRCNN` (Held-out test split, forward-moving handheld corridor camera, `1920x1080` at `30 FPS`)
- **Ground-Truth Identity:** `GT 14` (foreground shopper, `203x656` px at Frame 314)
- **Frames:** Frame `314` (`ID 10`) -> Frame `338` (`ID 24`), **gap = 24 frames (`0.80 s`)**
- **Evidence:** ![Case 2 Before/After](id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)

### Observed Evidence & Diagnostics
- **Frame 314 (Before):** `GT 14` (`[1262.0, 168.0, 203.0, 656.0]`) was accurately tracked by `ID 10` (`[1284.5, 166.7, 181.7, 653.6]`, `IoU = 0.88`).
- **Frames 315–336 (During Passing Occlusion):** At Frame 315, a dark-clothed foreground shopper (`GT 25` / adjacent path) crossed in front of `GT 14`. `GT 14` dropped below the `0.50` detector gate (`hi_det_iou = 0.28`; an accurate `0.92`-IoU detection existed below `0.50`), whereas an overlapping passerby detection fell within `ID 10`'s Stage-1a association gate. `ID 10` matched onto the passerby (`[1077.5, 198.0, 133.4, 507.7]`) at Frame 315 and continued tracking `GT 25` (`IoU = 0.70` at Frame 316, `0.94` at Frame 337, `0.92` at Frame 338).
- **Frame 338 (After):** `GT 14` (`[1236.0, 170.0, 249.0, 684.0]`) regained clean high-confidence detections (`conf = 0.996`, `IoU_with_GT = 0.953`), with high visual similarity (`app_sim = 0.902`) to `ID 10`'s stored white-shirt histogram. Because `ID 10` was still actively occupied by `GT 25`, `GT 14` spawned a new track **`ID 24`** (tentative Frame 337, confirmed Frame 338, `IoU_with_GT = 0.963`).
- **CMC Status:** Fast CMC ran cleanly at Frame 338 (`180` RANSAC inliers, `median_residual = 0.236 px`, `used_fallback = False`).

### Root Cause
Although optical-flow RANSAC CMC accurately compensated global camera motion, global 2D affine compensation cannot separate crossing foreground people. Two Stage-1a interactions caused the switch: (1) high-confidence threshold `min_det_confidence = 0.50` skipped `GT 14`'s `0.92`-IoU low-confidence box at Frame 315, and (2) Stage 1a (`associate_tracks_to_detections`) does not enforce an HSV appearance consistency check, allowing active track `ID 10` to transfer onto an differently dressed passerby (`GT 25`) without freezing or coasting `ID 10` for Stage-1b appearance recovery.

- **Whether Improved Configuration Addresses This Case:** **Aggregate IDSW Improved, Though GT 14 Still Switches Under `v2_video()`.** Adding `stage1a_refuse_thresh = 0.65` (`A6`) rejects contrasting Stage-1a transfers in aggregate, cutting `MOT17-11` ID switches by `35.4%` (`48 -> 31`) and raising `MOT17-11` HOTA from `45.59` to `52.93` under `v2_candidate()`. However, running `MOT17-11` diagnostically under `v2_video()` shows `GT 14` itself **still switches** (`ID 10 -> ID 25` at `F314 -> F338`, gap `24`, and `ID 25 -> ID 35` at `F616 -> F633`), confirming that sustained multi-frame foreground occlusion + low-conf interaction remains challenging.

---

## Case 3: Uploaded-Video Baseline (`v2_video_baseline()` / `P1 + P4`) — Stage-1a High-Confidence Priority Steal (`MOT17-05-FRCNN`)

- **Configuration:** Uploaded-Video Baseline (`TrackerConfig.v2_video_baseline()` — CMC enabled, `P1` guarded low-conf + `P4` duplicate suppression enabled, prior to Phase 5F's A6 Stage-1a veto promotion; evaluated in `6_P1_plus_P4` on `MOT17-05-FRCNN`)
- **Sequence & Camera:** `MOT17-05-FRCNN` (Handheld lateral-panning street camera, `640x480` at `14 FPS`)
- **Ground-Truth Identity:** `GT 36` (child in white/pink, `52x126` px at Frame 305 -> `63x133` px at Frame 311)
- **Frames:** Frame `305` (`ID 22`) -> Frame `311` (`ID 24`), **gap = 6 frames (`0.43 s`, well within `max_lost_seconds = 4.0 s`)**
- **Evidence:** ![Case 3 Before/After](id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)

### Observed Evidence & Diagnostics
- **Frame 305 (Before):** `GT 36` (`[338.0, 191.0, 52.0, 126.0]`) was tracked by newly confirmed `ID 22` (`[340.2, 187.7, 51.8, 128.2]`, `hi_iou = 0.88`), closely adjacent to background pedestrian `GT 33`.
- **Frame 306 (Switch Frame):** `GT 36`'s high-confidence detection dropped out (`hi_iou = 0.18`), leaving an accurate `0.79`-IoU detection in the `[0.20, 0.50)` low-confidence range. However, neighboring `GT 33` produced a high-confidence detection inside `ID 22`'s Stage-1a geometric gate, so `ID 22` matched `GT 33` (`[375.6, 163.5, 57.2, 147.3]`, `IoU(ID 22, GT 33) = 0.82`) **before** `P1` Stage-3b low-confidence recovery could run (`low_matches = []`).
- **Frames 307–311 (After):** `ID 22` remained actively attached to `GT 33` (`time_since_update == 0` continuously through Frame 311, `IoU(ID 22, GT 33) = 0.82`). When `GT 36` regained a high-confidence detection at Frame 307 (`hi_iou = 0.73`), Step 4 initialized tentative track **`ID 24`**, which survived brief F308–F310 misses (`tentative_max_age = 3`) and confirmed at Frame 311 (`[359.8, 186.2, 60.5, 137.8]`, `IoU_with_GT = 0.892`). Track `ID 22` was never terminated (`lost_seconds == 0.0`).
- **CMC Status:** Fast CMC ran cleanly across Frames 305–311 (`94–107` RANSAC inliers, `used_fallback = False`).

### Root Cause & Engineering Insight
Because `Stage 1a` matches high-confidence detections strictly before `Stage 3b` (`P1`), an active track whose target momentarily dips to `[0.20, 0.50)` can still be claimed in Stage 1a by an overlapping high-confidence neighbor without checking HSV clothing similarity. Note that this is a genuine **active-track identity switch** (`gap = 0.43 s`, both `ID 22` and `GT 36` continuously present), distinct from track expiration after `max_lost_seconds = 4.0 s`.

- **Whether Improved Configuration Addresses This Case:** **Aggregate IDSW Improved, Though GT 36 Itself Still Switches Under `v2_video()`.** Promoting `A6` (`stage1a_refuse_thresh = 0.65`) + low-conf `NSA (< 0.50)` into `v2_video()` cuts combined MOT17-dev `YOLOX-Nano` IDSW from `175` to `144` (`HOTA 30.34 -> 32.99`), and `test_stage1a_appearance_veto_blocks_crossing_hijack_and_preserves_baselines` verifies the Stage-1a mismatch gate in isolation. However, re-checking `MOT17-05 GT 36` directly under `v2_video()` shows that **`GT 36` itself still switches** (`ID 22 -> ID 24` on FRCNN `F305 -> F311`; `ID 45 -> ID 46` on saved `YOLOX-Nano` `F302 -> F304`, vs `46 -> 49` baseline) because `GT 36`'s Stage-1a transfer still clears `sim >= 0.65` or occurs before Stage 3b can intervene.

---

## 4. Visually Assessed Non-GT Check (User-Uploaded Street Clip)

For uploaded videos without MOT17 ground truth (`pexels_13s.mp4`, `401` frames, `30 FPS`, YOLOX-Nano `conf_threshold=0.20`), visual frame-by-frame inspection showed that enabling **P1 + P4** (`TrackerConfig.v2_video()`) reduced confirmed short-track clutter (`<10` hits: `7 -> 1`), cut trajectory gaps (`126 -> 73`), and eliminated `6` of `10` observed visual ID handoffs present in Original 2.0. The remaining `4` visual handoffs occurred when stationary/slow-walking pedestrians became fully occluded (`0` YOLOX-Nano detections) for `> 1.5–4.0 s` or experienced steep Kalman drift without velocity damping (`P3`, intentionally kept off after causing regressions on `MOT17-10`). *Because no external ground truth exists for that clip, these counts are explicitly reported as visually assessed rather than ground-truth verified.*
