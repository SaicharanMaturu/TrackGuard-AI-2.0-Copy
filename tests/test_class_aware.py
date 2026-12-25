"""Tests for Phase 3B class-aware NMS, class-gated association, and multi-class tracking."""

from __future__ import annotations

import numpy as np

from trackguard.config import AssociationConfig, LifecycleConfig, TrackerConfig
from trackguard.detector.yolox_onnx import YOLOXOnnxDetector, per_class_nms
from trackguard.tracker.association import (
    INVALID_COST,
    associate_lost_tracks,
    associate_tracks_to_detections,
    build_cost_matrix,
)
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker


def test_per_class_nms_suppresses_same_class_and_keeps_cross_class() -> None:
    # Empty input must return cleanly
    assert per_class_nms(np.empty((0, 4)), np.empty((0,)), np.empty((0,)), 0.2, 0.45) == []

    # Box 0 (person, 0.90) heavily overlaps Box 1 (person dup, 0.70) AND Box 2 (bicycle, 0.75)
    boxes = np.array(
        [
            [100.0, 100.0, 60.0, 120.0],
            [102.0, 102.0, 58.0, 118.0],
            [100.0, 105.0, 60.0, 115.0],
            [300.0, 200.0, 80.0, 50.0],
        ],
        dtype=np.float64,
    )
    scores = np.array([0.90, 0.70, 0.75, 0.85], dtype=np.float64)
    classes = np.array([0, 0, 1, 2], dtype=np.int64)  # person, person, bicycle, car

    kept = per_class_nms(boxes, scores, classes, conf_threshold=0.20, nms_threshold=0.45)
    # Person dup (idx 1) suppressed by idx 0; bicycle (idx 2) and car (idx 3) retained, sorted by score
    assert kept == [0, 3, 2]


def test_yolox_detect_uses_per_class_nms_and_handles_empty() -> None:
    det_obj = object.__new__(YOLOXOnnxDetector)
    det_obj.input_size = (416, 416)
    det_obj.conf_threshold = 0.20
    det_obj.nms_threshold = 0.45
    det_obj.target_classes = {0: "person", 1: "bicycle", 2: "car"}
    det_obj._grids, det_obj._strides = YOLOXOnnxDetector._build_grids((416, 416))
    det_obj._cv_net = None

    num_cells = len(det_obj._grids)

    class _FakeSession:
        def __init__(self, raw_out: np.ndarray) -> None:
            self._raw_out = raw_out

        def run(self, _names, _inputs):
            return [self._raw_out]

    # Empty / below-threshold raw predictions -> []
    raw_empty = np.zeros((1, num_cells, 85), dtype=np.float32)
    det_obj._ort_session = _FakeSession(raw_empty)
    det_obj._ort_input_name = "images"
    frame = np.zeros((416, 416, 3), dtype=np.uint8)
    assert det_obj.detect(frame) == []
    assert det_obj.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []

    # Place overlapping person (idx 10), duplicate person (idx 11), and bicycle (idx 12)
    raw = np.zeros((1, num_cells, 85), dtype=np.float32)
    # Decode formula: cxcy = (tx + grid) * stride; wh = exp(tw,th) * stride
    for cell_i, cls_idx, conf, shift_x in [(10, 0, 0.90, 0.0), (11, 0, 0.65, -0.95), (12, 1, 0.78, -1.95)]:
        gx, gy = det_obj._grids[cell_i]
        stride = det_obj._strides[cell_i, 0]
        raw[0, cell_i, 0] = (100.0 / stride) - gx + shift_x * 0.05
        raw[0, cell_i, 1] = (120.0 / stride) - gy
        raw[0, cell_i, 2] = np.log(40.0 / stride)
        raw[0, cell_i, 3] = np.log(80.0 / stride)
        raw[0, cell_i, 4] = conf
        raw[0, cell_i, 5 + cls_idx] = 1.0

    det_obj._ort_session = _FakeSession(raw)
    dets = det_obj.detect(frame)
    assert [(d.class_id, round(d.confidence, 2)) for d in dets] == [(0, 0.90), (1, 0.78)]


def test_cross_class_rejection_and_same_class_matching_across_stages() -> None:
    # Even identical geometry and identical blank frame must reject cross-class matching
    cfg = TrackerConfig.v2_video()
    tracker = TrackGuardTracker(cfg)
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)

    person_det = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.92, class_id=0)
    tracker.step([person_det], frame_idx=1, frame=frame)
    confirmed = tracker.step([person_det], frame_idx=2, frame=frame)
    assert len(confirmed) == 1
    assert confirmed[0].class_id == 0

    # Frame 3: exact overlapping car detection (class_id=2) must NOT match confirmed person track
    car_det = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.95, class_id=2)
    gated, _, _, _, _ = build_cost_matrix(tracker.tracks, [car_det], cfg.association)
    assert gated[0, 0] >= INVALID_COST * 0.5

    res_stage1a = associate_tracks_to_detections(tracker.tracks, [car_det], cfg.association)
    assert res_stage1a.matches == []

    # Coast person track -> Stage 1b Pass A and wide-radius Pass B must ALSO reject cross-class car
    tracker.step([], frame_idx=3, frame=frame)
    tracker.step([], frame_idx=4, frame=frame)
    assert tracker.tracks[0].time_since_update > 1

    res_lost = associate_lost_tracks(
        tracker.tracks,
        [car_det],
        cfg.association,
        det_hists=[tracker.tracks[0].appearance_hist],
    )
    assert res_lost.matches == []

    # Low-confidence (Stage 3b) overlapping car detection must also be rejected
    low_car = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.35, class_id=2)
    res_low = tracker.step([low_car], frame_idx=5, frame=frame)
    assert res_low == []

    # Valid same-class person recovers original ID cleanly
    recovered = tracker.step([person_det], frame_idx=6, frame=frame)
    assert len(recovered) == 1
    assert recovered[0].track_id == confirmed[0].track_id
    assert recovered[0].class_id == 0


def test_multiple_classes_track_concurrently_without_step4_suppression() -> None:
    # In v2_video() (P4 dup_init_iou_thresh=0.38), an overlapping rider (person=0) and
    # bicycle (class_id=1) at IoU > 0.8 must both initialize and remain distinct confirmed tracks.
    cfg = TrackerConfig.v2_video()
    tracker = TrackGuardTracker(cfg)
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)

    rider = Detection(np.array([90.0, 60.0, 50.0, 120.0]), 0.90, class_id=0)
    bike = Detection(np.array([90.0, 65.0, 50.0, 115.0]), 0.85, class_id=1)

    tracker.step([rider, bike], frame_idx=1, frame=frame)
    confirmed = tracker.step([rider, bike], frame_idx=2, frame=frame)
    assert len(confirmed) == 2
    assert {t.class_id for t in confirmed} == {0, 1}

    summaries = tracker.get_all_tracks_summary(fps=10.0)
    assert [s["class_id"] for s in summaries] == [0, 1]


def test_empty_detections_and_existing_person_regression_parity() -> None:
    # Synthetic MOT17-style homogeneous person stream (class_id=1) must produce exact
    # identical trajectories with enforce_class_match=True vs enforce_class_match=False.
    seq = [
        [
            Detection(np.array([40.0 + f * 4.0, 50.0, 35.0, 90.0]), 0.92, class_id=1),
            Detection(np.array([200.0 - f * 3.0, 55.0, 35.0, 90.0]), 0.88, class_id=1),
        ]
        for f in range(1, 15)
    ]
    seq[5] = []  # empty detection frame mid-sequence

    cfg_on_geo = TrackerConfig(
        association=AssociationConfig(enforce_class_match=True),
        lifecycle=LifecycleConfig(freeze_size_on_miss=True, max_lost_seconds=4.0),
    )
    cfg_off_geo = TrackerConfig(
        association=AssociationConfig(enforce_class_match=False),
        lifecycle=LifecycleConfig(freeze_size_on_miss=True, max_lost_seconds=4.0),
    )

    t_on = TrackGuardTracker(cfg_on_geo)
    t_off = TrackGuardTracker(cfg_off_geo)
    for idx, dets in enumerate(seq, start=1):
        r_on = t_on.step(dets, frame_idx=idx)
        r_off = t_off.step(dets, frame_idx=idx)
        assert [t.track_id for t in r_on] == [t.track_id for t in r_off]

    assert t_on.get_all_tracks_summary() == t_off.get_all_tracks_summary()
