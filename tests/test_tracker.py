"""Unit tests for TrackGuard geometry, Kalman filter, association, and lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

from trackguard.config import AssociationConfig, LifecycleConfig, TrackerConfig
from trackguard.tracker.association import INVALID_COST, associate_tracks_to_detections, build_cost_matrix
from trackguard.tracker.geometry import (
    Detection,
    compute_iou_matrix,
    compute_normalized_center_distance_matrix,
    cxcywh_to_tlwh,
    tlwh_to_cxcywh,
    tlwh_to_xyxy,
    xyxy_to_tlwh,
)
from trackguard.tracker.kalman import BoxKalmanFilter
from trackguard.tracker.tracker import TrackGuardTracker


def test_geometry_round_trips_and_iou() -> None:
    tlwh = np.array([10.0, 20.0, 40.0, 80.0])
    xyxy = tlwh_to_xyxy(tlwh)
    assert np.allclose(xyxy, [10.0, 20.0, 50.0, 100.0])
    assert np.allclose(xyxy_to_tlwh(xyxy), tlwh)

    cxcywh = tlwh_to_cxcywh(tlwh)
    assert np.allclose(cxcywh, [30.0, 60.0, 40.0, 80.0])
    assert np.allclose(cxcywh_to_tlwh(cxcywh), tlwh)

    a = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert pytest.approx(iou[0, 0], abs=1e-6) == 1.0
    assert pytest.approx(iou[0, 1], abs=1e-6) == 50.0 / 150.0
    assert pytest.approx(iou[1, 0], abs=1e-6) == 0.0


def test_center_distance_matrix() -> None:
    a = np.array([[50.0, 50.0, 30.0, 40.0]])  # diag = 50
    b = np.array([[50.0, 50.0, 30.0, 40.0], [100.0, 50.0, 30.0, 40.0]])
    dist = compute_normalized_center_distance_matrix(a, b)
    assert pytest.approx(dist[0, 0], abs=1e-6) == 0.0
    assert pytest.approx(dist[0, 1], abs=1e-6) == 1.0


def test_kalman_time_aware_prediction_and_uncertainty() -> None:
    kf = BoxKalmanFilter()
    mean, cov = kf.initiate(np.array([100.0, 100.0, 40.0, 80.0]))
    # Predict to frame 2 (builds position-velocity cross-covariance), then update
    mean, cov = kf.predict(mean, cov, dt=1.0)
    mean, cov = kf.update(mean, cov, np.array([110.0, 100.0, 40.0, 80.0]))
    vx = mean[4]
    assert vx > 0.0

    m1, c1 = kf.predict(mean, cov, dt=1.0)
    m2, c2 = kf.predict(mean, cov, dt=2.0)
    assert m2[0] > m1[0] > mean[0]
    assert np.trace(c2) > np.trace(c1) > np.trace(cov)


def test_association_cost_gating_and_hungarian() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1),
        association=AssociationConfig(min_det_confidence=0.1),
    )
    tracker = TrackGuardTracker(cfg)
    d1 = Detection(np.array([10.0, 10.0, 40.0, 80.0]), 0.9)
    d2 = Detection(np.array([200.0, 200.0, 40.0, 80.0]), 0.9)
    tracker.step([d1, d2], frame_idx=1)
    assert len(tracker.tracks) == 2

    # Next frame: d1 moves slightly right, d2 stays, plus a far-away outlier detection
    d1_next = Detection(np.array([14.0, 10.0, 40.0, 80.0]), 0.9)
    d2_next = Detection(np.array([201.0, 200.0, 40.0, 80.0]), 0.9)
    d_far = Detection(np.array([800.0, 800.0, 40.0, 80.0]), 0.9)

    gated_cost, _, _, _, _ = build_cost_matrix(
        tracker.tracks, [d2_next, d_far, d1_next], cfg.association
    )
    # Far detection must be gated out for both tracks
    assert gated_cost[0, 1] >= INVALID_COST * 0.5
    assert gated_cost[1, 1] >= INVALID_COST * 0.5

    res = associate_tracks_to_detections(
        tracker.tracks, [d2_next, d_far, d1_next], cfg.association
    )
    match_map = {m.track_idx: m.det_idx for m in res.matches}
    assert match_map == {0: 2, 1: 0}
    assert res.unmatched_det_indices == [1]


def test_track_lifecycle_confirmation_occlusion_and_deletion() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=3, max_age=3, tentative_max_age=1),
        association=AssociationConfig(min_det_confidence=0.3),
    )
    tracker = TrackGuardTracker(cfg)

    # Frame 1-2: tentative track (not returned as confirmed yet)
    det = Detection(np.array([100.0, 100.0, 50.0, 100.0]), 0.9)
    assert len(tracker.step([det], frame_idx=1)) == 0
    assert len(tracker.tracks) == 1
    assert not tracker.tracks[0].is_confirmed

    # Frame 2: tentative hit 2
    assert len(tracker.step([det], frame_idx=2)) == 0
    assert not tracker.tracks[0].is_confirmed

    # Frame 3: confirmed on hit 3!
    confirmed = tracker.step([det], frame_idx=3)
    assert len(confirmed) == 1
    tid = confirmed[0].track_id
    assert tid == 1

    # Frame 4-5: temporary occlusion (2 missed detections <= max_age=3)
    assert len(tracker.step([], frame_idx=4)) == 0
    assert len(tracker.step([], frame_idx=5)) == 0
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].time_since_update == 2

    # Frame 6: target reappears -> same ID preserved!
    reappeared = tracker.step([det], frame_idx=6)
    assert len(reappeared) == 1
    assert reappeared[0].track_id == tid

    # Frames 7-10: 4 missed detections > max_age=3 -> track deleted
    for f in range(7, 11):
        tracker.step([], frame_idx=f)
    assert len(tracker.tracks) == 0

    # Verify history & summary
    summaries = tracker.get_all_tracks_summary(fps=10.0)
    assert len(summaries) == 1
    s = summaries[0]
    assert s["track_id"] == tid
    assert s["first_seen_frame"] == 1
    assert s["last_seen_frame"] == 6
    assert s["total_hits"] == 4
    assert len(s["trajectory"]) == 4


def test_tentative_track_expires_fast_on_missed_detection() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=3, max_age=10, tentative_max_age=1)
    )
    tracker = TrackGuardTracker(cfg)
    det = Detection(np.array([50.0, 50.0, 30.0, 60.0]), 0.9)
    tracker.step([det], frame_idx=1)
    assert len(tracker.tracks) == 1
    tracker.step([], frame_idx=2)
    assert len(tracker.tracks) == 1  # time_since_update == 1 <= 1
    tracker.step([], frame_idx=3)
    assert len(tracker.tracks) == 0  # time_since_update == 2 > 1 -> deleted
    assert tracker.get_all_tracks_summary() == []
