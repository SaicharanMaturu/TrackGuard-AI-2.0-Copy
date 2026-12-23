# Three Genuine ID-Switch Investigations

All three cases were extracted directly from TrackGuard MOT17 outputs and compared against official `gt/gt.txt` annotations. Yellow inner outlines indicate the Ground-Truth bounding box; green indicates the track ID *before* the switch; red indicates the track ID *after* the switch.

---

## Case 1: Crossing Pedestrian Identity Swap (No Appearance Cue)
- **Sequence & Version:** `MOT17-02-FRCNN` (Still camera, 30 FPS) — Baseline
- **Ground-Truth Target:** `GT 62`
- **Frames:** Frame `144` (Track `ID 15`) -> Frame `145` (Track `ID 23`), **gap = 1 frame**
- **Evidence:** ![Case 1 Before/After](switch_1_mot17_02_crossing.png)
- **Observed Data:**
  - Frame 144: `GT 62` box `[525.0, 456.0, 30.0, 69.0]` was tracked as `ID 15` (`[533.27, 455.53, 27.26, 70.91]`).
  - Before Frame 145: `ID 15` (`state=confirmed`) predicted center `[547.14, 490.77, 26.95, 70.67]`, while a nearby younger track `ID 23` (created at frame 143) overlapped the leftward-shifted `GT 62` detection (`[519.61, 459.63, 29.23, 72.31]`, IoU with GT = `0.634`).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/association.py` (`build_cost_matrix` + `linear_sum_assignment`), association relies strictly on geometric IoU (`iou_weight=0.65`), normalized center distance (`center_dist_weight=0.25`), and scale consistency (`scale_weight=0.10`). When a crossing neighbor (`ID 23`) briefly aligned closer to `GT 62`'s frame-145 detection than `ID 15`'s forward-predicted box, Hungarian minimization assigned `ID 23` to `GT 62` and diverted `ID 15` to an adjacent detection.
- **How to Improve:**
  Add a lightweight appearance similarity term (e.g., color histogram / MobileNet ReID cosine distance) inside `build_cost_matrix`, or weight confirmed-track velocity smoothness more strongly when two confirmed/tentative tracks have overlapping IoU gates.

---

## Case 2: Camera-Induced Prediction Drift During Brief Detection Gap
- **Sequence & Version:** `MOT17-05-FRCNN` (Moving camera, 14 FPS) — Baseline
- **Ground-Truth Target:** `GT 117`
- **Frames:** Frame `13` (Track `ID 3`) -> Frame `31` (Track `ID 5`), **gap = 18 frames**
- **Evidence:** ![Case 2 Before/After](switch_2_mot17_05_camera_drift.png)
- **Observed Data:**
  - Frame 13: `GT 117` (`[392.0, 216.0, 12.0, 32.0]`) was tracked as `ID 3` (`[390.19, 218.0, 14.86, 33.21]`).
  - Frames 14–30: `GT 117` missed detections for 17 consecutive frames while the handheld camera panned left (shifting stationary background objects rightward in image coordinates).
  - Frame 31: `ID 3` was still alive (`time_since_update=17 <= max_age=30`), but its uncompensated Kalman prediction drifted to center `[534.99, 243.89, 16.54, 33.29]` while the reappearing target (`GT 117` at `[463.0, 206.0, 15.0, 38.0]`) was matched to `ID 5` (`[462.45, 206.48, 17.05, 39.41]`).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/tracker.py` (`step`) with `cmc.enabled=False`, `ID 3`'s Kalman state propagated using stale image-space velocity without camera ego-motion correction. By frame 31, the predicted center (`cx=535.0`) was `~64.5 px` away from the true detection (`cx=470.5`) on a `16.5x33.3` box (`diag=37.2 px`), yielding `IoU = 0.0` and `norm_center_dist = 1.73 > max_center_dist_gate (1.25)`. Hard gating in `build_cost_matrix` set the cost to `INVALID_COST`, blocking re-association and letting `ID 5` claim the detection.
- **How to Improve:**
  Enable Camera Motion Compensation (`cmc.enabled=True`, implemented in Version B) and damp stale velocity (`vx, vy`) during multi-frame occlusions so missed tracks do not overshoot under panning motion.

---

## Case 3: Long Occlusion Exceeding Track Retention (`max_age`)
- **Sequence & Version:** `MOT17-11-FRCNN` (Moving camera, 30 FPS) — Improved (+ CMC)
- **Ground-Truth Target:** `GT 13`
- **Frames:** Frame `32` (Track `ID 9`) -> Frame `86` (Track `ID 15`), **gap = 54 frames**
- **Evidence:** ![Case 3 Before/After](switch_3_mot17_11_long_occlusion.png)
- **Observed Data:**
  - Frame 32: `GT 13` (`[1517.0, 364.0, 46.0, 136.0]`) was tracked as `ID 9` (`[1516.97, 362.72, 50.5, 137.16]`).
  - Frames 33–85: `GT 13` lost detections for 53 frames as foreground shoppers passed across the right railing. Even though CMC accurately tracked camera motion at frame 86 (`300/300` RANSAC inliers, `median_residual=0.307 px`, `tx_seq=-9.56 px`, `ty_seq=-6.29 px`), `ID 9` had already transitioned to `TrackState.DELETED` (`old_track_present_before_step=False`).
  - Frame 85–86: When `GT 13` re-emerged (`[1528.0, 417.0, 46.0, 136.0]`), a brand-new tentative track `ID 15` (created at frame 85) matched and confirmed on it (`IoU = 0.861` with det, `0.921` with GT).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/track.py` (`Track.mark_missed`), `time_since_update > max_age (30 frames = 1.0 s at 30 FPS)` permanently moves `ID 9` to `DELETED` and removes it from `self.tracks` in `tracker.py`. Because no deleted-track gallery or appearance embedding exists, re-appearance after 1.8 seconds always spawns a fresh track ID.
- **How to Improve:**
  Maintain a short-term "lost track" gallery (e.g., up to 90–150 frames) paired with a lightweight ReID appearance embedding (OSNet-x0.25 ONNX) so geometric CMC + appearance matching can re-link targets occluded beyond `max_age`.
