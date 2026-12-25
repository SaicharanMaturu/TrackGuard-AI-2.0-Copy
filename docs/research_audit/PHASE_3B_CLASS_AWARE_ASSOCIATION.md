# TrackGuard AI 2.0 — Phase 3B: Class-Aware Detection and Association Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, built on Phase 3A)  
**Scope:** Class-aware per-class NMS in `YOLOXOnnxDetector`, class-compatibility gating across all association stages and duplicate-birth checks, and unified `class_id` propagation to summaries/video output.  
**Constraints Preserved:** Kalman filtering, association weights/gates, A6 (`stage1a_refuse_thresh = 0.0` default), CMC, MOT17 FRCNN behavior, dataset splits, saved results, and TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`) are untouched.

---

## 1. Files Changed in Phase 3B

| Status | File | Change Summary |
|---|---|---|
| **Modified** | [`trackguard/config.py`](../../trackguard/config.py) | Added `AssociationConfig.enforce_class_match: bool = True` (`+2` lines). |
| **Modified** | [`trackguard/detector/yolox_onnx.py`](../../trackguard/detector/yolox_onnx.py) | Added `per_class_nms()` helper and replaced class-agnostic `cv2.dnn.NMSBoxes` in `YOLOXOnnxDetector.detect()` (`+40 / -7` lines, `+43 / -5` net). |
| **Modified** | [`trackguard/tracker/association.py`](../../trackguard/tracker/association.py) | Added `_class_compatibility_mask()` helper and enforced class gating in `build_cost_matrix()` (Stages 1a, 1b Pass A, 2, 3b) and `associate_lost_tracks()` Pass B (`+32 / -5` diff lines). |
| **Modified** | [`trackguard/tracker/track.py`](../../trackguard/tracker/track.py) | Resolved unspecified track `class_id < 0` on first valid matched `detection.class_id >= 0` in `Track.update()` (`+2` lines). |
| **Modified** | [`trackguard/tracker/tracker.py`](../../trackguard/tracker/tracker.py) | Scoped Step-4 (`P4`) duplicate track suppression to same-class active confirmed tracks and included `"class_id"` directly in `get_all_tracks_summary()` (`+7` lines). |
| **Modified** | [`trackguard/video/processor.py`](../../trackguard/video/processor.py) | Read `item["class_id"]` directly from `get_all_tracks_summary()` to populate `item["class_name"]` (`+1 / -4` lines). |
| **Created** | [`tests/test_class_aware.py`](../../tests/test_class_aware.py) | Added 5 focused regression/unit tests for per-class NMS, detector handling, cross-class rejection across all stages, multi-class tracking, empty detections, and MOT17 person parity. |

---

## 2. Implementation Details

### 2.1 Detector Per-Class NMS (`trackguard/detector/yolox_onnx.py`)
- Extracted pure function `per_class_nms(boxes_tlwh, scores, class_ids, conf_threshold, nms_threshold) -> list[int]`.
- Empty detection arrays return `[]`. Non-empty arrays run `cv2.dnn.NMSBoxes` independently for each unique `class_id` in `cls_arr`, map local survivors back to original array indices, and sort retained indices by descending confidence (`(-score, idx)`).
- **Result:** Duplicate boxes of the *same* class (e.g., two `person` proposals) suppress identically to before, while overlapping *different* classes (e.g., `person` `0` on a `bicycle` `1` or in front of a `car` `2`) are both preserved. `conf_threshold` and `nms_threshold` remain untouched.

### 2.2 Class-Compatibility Gating Across All Matching Stages (`trackguard/tracker/association.py`)
- Added shared helper `_class_compatibility_mask(tracks, detections) -> np.ndarray`:
  $$\text{class\_ok}[i, j] = (t_i.\text{class\_id} < 0) \lor (d_j.\text{class\_id} < 0) \lor (t_i.\text{class\_id} == d_j.\text{class\_id})$$
- **Why allow `< 0`:** Preserves wildcard compatibility if a synthetic or custom caller omits class metadata via `class_id = -1`, while enforcing strict equality for all valid COCO classes (`>= 0`) and MOT17 FRCNN (`class_id = 1`).
- Applied inside:
  1. **`build_cost_matrix()`:** Gates incompatible track-detection pairs to `INVALID_COST = 1e6`, automatically protecting **Stage 1a** (active confirmed), **Stage 1b Pass A** (coasting overlap), **Stage 2** (tentative), and **Stage 3b** (`P1` low-confidence recovery).
  2. **`associate_lost_tracks()` Pass B:** Masks `allowed` wide-radius rescue candidates by `_class_compatibility_mask(...)`, ensuring long-range HSV color similarity cannot reassign a coasting `person` onto a `bicycle`/`car`.

### 2.3 Class-Consistent Lifecycle, Duplicate Suppression & Outputs (`track.py`, `tracker.py`, `processor.py`)
- **Step-4 Duplicate Birth Suppression (`tracker.py`):** In `v2_video()`, unmatched detections are compared against active confirmed tracks only of compatible class (`t.class_id < 0 or t.class_id == det.class_id` when `enforce_class_match=True`). A `bicycle` overlapping an active `person` rider (`IoU >= 0.38`) is no longer suppressed as a duplicate pedestrian.
- **Output Consistency (`tracker.py`, `processor.py`):** `TrackGuardTracker.get_all_tracks_summary()` now exports `"class_id": t.class_id` cleanly alongside `"track_id"`, `"first_seen_frame"`, etc., and `process_video()` maps `class_name = TRACKABLE_COCO_CLASSES.get(int(item.get("class_id", 0)), "target")`.

---

## 3. Verification & Test Results

### 3.1 Complete `pytest` Suite
Ran `pytest -v` in `D:\Documents\TrackGuard AI 2.0` after final edit:
- **Result:** **`41 passed, 1 warning in 13.45s`** (`StarletteDeprecationWarning` for `httpx`).
- New tests in [`tests/test_class_aware.py`](../../tests/test_class_aware.py):
  1. `test_per_class_nms_suppresses_same_class_and_keeps_cross_class` — empty array returns `[]`; overlapping `person` dup (`0.70`) suppressed by `person` (`0.90`), overlapping `bicycle` (`0.75`) and `car` (`0.85`) both retained in score order.
  2. `test_yolox_detect_uses_per_class_nms_and_handles_empty` — exercises `YOLOXOnnxDetector.detect()` with stubbed ONNX output across empty frames, empty predictions, and overlapping multi-class cells.
  3. `test_cross_class_rejection_and_same_class_matching_across_stages` — verifies `car` (`2`) at `IoU=1.0` over a `person` (`0`) track is rejected across Stage 1a, Stage 1b Pass A/B, Stage 3b low-confidence pass, while same-class `person` (`0`) recovers its original ID cleanly.
  4. `test_multiple_classes_track_concurrently_without_step4_suppression` — verifies `v2_video()` tracks an overlapping `person` (`0`) and `bicycle` (`1`) simultaneously as separate confirmed IDs (`class_id` `[0, 1]`).
  5. `test_empty_detections_and_existing_person_regression_parity` — verifies mid-sequence empty frame handling and exact `enforce_class_match=True` vs `False` output parity on MOT17-style `class_id=1` trajectories.

### 3.2 MOT17 Benchmark Bit-Exact Regression Check
Evaluated `TrackerConfig.v2()` (`Orig_TrackGuard_2_0`) on `MOT17-05-FRCNN` (837 frames) into a temporary directory and compared line-for-line against the saved benchmark output `results/v2/dev_p1_p4_validation/trackeval/trackers/Orig_TrackGuard_2_0/data/MOT17-05-FRCNN.txt`:
- **Result:** `Lines new: 3486, old: 3486, EXACT_MATCH: True` — **zero** benchmark change (`MOT17` detections all share `class_id = 1`).

---

## 4. Known Regressions & Limitations

- **Regressions:** None observed (`41/41` tests passed; `MOT17-05-FRCNN` output unchanged byte-for-byte).
- **YOLOX Single-Anchor Class Assumption:** `YOLOXOnnxDetector.detect()` selects `cls_ids = np.argmax(cls_scores, axis=1)` before `per_class_nms`, meaning two different classes sharing the exact same single anchor cell still emit the highest-scoring class for that cell (distinct nearby anchors preserve overlapping multi-class boxes via `per_class_nms`).
- **Docker rebuild note:** Container images built in Phase 3A would need a rebuild (`docker compose build`) when deploying these updated `trackguard/` source files inside Docker.

---

## 5. Rollback Instructions

1. **Instant config rollback (zero code revert):** Disable association-level gating via `AssociationConfig(enforce_class_match=False)`.
2. **Full Phase 3B source rollback:**
   ```bash
   git checkout -- trackguard/config.py trackguard/detector/yolox_onnx.py trackguard/tracker/association.py trackguard/tracker/track.py trackguard/tracker/tracker.py trackguard/video/processor.py
   ```
   and delete `tests/test_class_aware.py` (leaving Phase 3A's `cmc.py`, `frontend/Dockerfile`, `.dockerignore`, and regression tests intact).
