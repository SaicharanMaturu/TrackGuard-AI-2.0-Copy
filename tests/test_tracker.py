"""Unit tests for TrackGuard geometry, Kalman filter, association, and lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

from trackguard.config import AssociationConfig, KalmanConfig, LifecycleConfig, TrackerConfig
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


def test_nsa_kalman_covariance_scaling_stability_and_backward_compatibility() -> None:
    meas_init = np.array([100.0, 100.0, 40.0, 80.0])
    meas_next = np.array([120.0, 100.0, 40.0, 80.0])

    # 1. Opt-in disabled preserves bit-exact updates regardless of confidence
    kf_off = BoxKalmanFilter(KalmanConfig(use_nsa_conf=False))
    m0, c0 = kf_off.initiate(meas_init)
    m_pred, c_pred = kf_off.predict(m0, c0, dt=1.0)
    m_none, c_none = kf_off.update(m_pred, c_pred, meas_next, confidence=None)
    m_low_off, c_low_off = kf_off.update(m_pred, c_pred, meas_next, confidence=0.20)
    assert np.array_equal(m_none, m_low_off)
    assert np.array_equal(c_none, c_low_off)

    # 2. Unrestricted NSA (nsa_conf_threshold=None) scales across all confidences
    kf_nsa = BoxKalmanFilter(
        KalmanConfig(
            use_nsa_conf=True,
            nsa_conf_min=0.05,
            nsa_noise_floor=1.0,
            nsa_noise_scale=4.0,
            nsa_conf_threshold=None,
        )
    )
    _, s_high = kf_nsa.project(m_pred, c_pred, confidence=0.95)
    _, s_mid = kf_nsa.project(m_pred, c_pred, confidence=0.50)
    _, s_low = kf_nsa.project(m_pred, c_pred, confidence=0.20)
    assert np.trace(s_low) > np.trace(s_mid) > np.trace(s_high)

    m_high, c_high = kf_nsa.update(m_pred, c_pred, meas_next, confidence=0.95)
    m_low, c_low = kf_nsa.update(m_pred, c_pred, meas_next, confidence=0.20)
    # Lower confidence reduces center/velocity shift toward noisy observation and preserves larger cov
    assert (m_high[0] - m_pred[0]) > (m_low[0] - m_pred[0]) > 0.0
    assert m_high[4] > m_low[4] > 0.0
    assert np.trace(c_low) > np.trace(c_high)

    # 3. Numerical stability: extreme/non-finite confidences stay finite and symmetric PSD
    for extreme_conf in (0.0, -0.5, 1.5, float("nan"), float("inf")):
        m_ext, c_ext = kf_nsa.update(m_pred, c_pred, meas_next, confidence=extreme_conf)
        assert np.all(np.isfinite(m_ext))
        assert np.all(np.isfinite(c_ext))
        assert np.allclose(c_ext, c_ext.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(c_ext) > 0.0)


def test_nsa_kalman_threshold_gates_low_conf_only_and_preserves_high_conf() -> None:
    meas_init = np.array([100.0, 100.0, 40.0, 80.0])
    meas_next = np.array([120.0, 100.0, 40.0, 80.0])

    kf_off = BoxKalmanFilter(KalmanConfig(use_nsa_conf=False))
    kf_low_only = BoxKalmanFilter(
        KalmanConfig(
            use_nsa_conf=True,
            nsa_conf_threshold=0.50,
            nsa_noise_floor=1.0,
            nsa_noise_scale=4.0,
        )
    )
    kf_unrestricted = BoxKalmanFilter(
        KalmanConfig(
            use_nsa_conf=True,
            nsa_conf_threshold=None,
            nsa_noise_floor=1.0,
            nsa_noise_scale=4.0,
        )
    )

    m0, c0 = kf_off.initiate(meas_init)
    m_pred, c_pred = kf_off.predict(m0, c0, dt=1.0)

    # At or above threshold (0.50, 0.75, +inf) -> exact legacy Kalman output
    for hi_conf in (0.50, 0.75, float("inf")):
        m_legacy, c_legacy = kf_off.update(m_pred, c_pred, meas_next, confidence=hi_conf)
        m_thresh, c_thresh = kf_low_only.update(m_pred, c_pred, meas_next, confidence=hi_conf)
        assert np.array_equal(m_legacy, m_thresh)
        assert np.array_equal(c_legacy, c_thresh)

    # Below threshold (0.49, 0.20, 0.0, NaN) -> matches unrestricted NSA & stays damped/SPD
    for lo_conf in (0.49, 0.20):
        m_thresh, c_thresh = kf_low_only.update(m_pred, c_pred, meas_next, confidence=lo_conf)
        m_unres, c_unres = kf_unrestricted.update(m_pred, c_pred, meas_next, confidence=lo_conf)
        m_legacy, _ = kf_off.update(m_pred, c_pred, meas_next, confidence=lo_conf)
        assert np.array_equal(m_thresh, m_unres)
        assert np.array_equal(c_thresh, c_unres)
        assert (m_legacy[0] - m_pred[0]) > (m_thresh[0] - m_pred[0]) > 0.0

    for bad_conf in (0.0, -0.2, float("nan")):
        m_ext, c_ext = kf_low_only.update(m_pred, c_pred, meas_next, confidence=bad_conf)
        assert np.all(np.isfinite(m_ext))
        assert np.allclose(c_ext, c_ext.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(c_ext) > 0.0)

    # Custom threshold shifts the exact boundary as configured
    kf_custom = BoxKalmanFilter(KalmanConfig(use_nsa_conf=True, nsa_conf_threshold=0.65))
    m_below, _ = kf_custom.update(m_pred, c_pred, meas_next, confidence=0.60)
    m_at, _ = kf_custom.update(m_pred, c_pred, meas_next, confidence=0.65)
    m_leg, _ = kf_off.update(m_pred, c_pred, meas_next, confidence=0.65)
    assert np.array_equal(m_at, m_leg)
    assert (m_at[0] - m_pred[0]) > (m_below[0] - m_pred[0])


def test_nsa_tracker_opt_in_disabled_by_default_in_all_presets() -> None:
    for cfg in (
        TrackerConfig(),
        TrackerConfig.v2(),
        TrackerConfig.v2_candidate(),
        TrackerConfig.v2_video_baseline(),
        TrackerConfig.v2_video_a6(),
    ):
        assert cfg.kalman.use_nsa_conf is False

    # Candidate E promoted in TrackerConfig.v2_video() enables thresholded NSA (< 0.50)
    v2_vid = TrackerConfig.v2_video()
    assert v2_vid.kalman.use_nsa_conf is True
    assert v2_vid.kalman.nsa_conf_threshold == 0.50
    assert v2_vid.association.stage1a_refuse_thresh == 0.65
