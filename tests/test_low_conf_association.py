"""Focused unit tests for second-pass low-confidence detection association."""

from __future__ import annotations

import numpy as np

from trackguard.config import AssociationConfig, LifecycleConfig, TrackerConfig
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker


def test_low_conf_reconnects_unmatched_confirmed_track_with_strict_iou() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=5, tentative_max_age=2),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.15,
            low_pass_min_iou=0.25,
        ),
    )
    tracker = TrackGuardTracker(cfg)

    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    tracker.step([d_hi], frame_idx=1)
    confirmed = tracker.step([d_hi], frame_idx=2)
    assert len(confirmed) == 1
    tid = confirmed[0].track_id

    # Frame 3: high-conf missing, low-conf (0.30) overlaps cleanly (IoU > 0.25) -> reconnected!
    d_lo_good = Detection(np.array([104.0, 102.0, 40.0, 80.0]), 0.30)
    res3 = tracker.step([d_lo_good], frame_idx=3, record_diagnostics=True)
    assert len(res3) == 1
    assert res3[0].track_id == tid
    assert res3[0].time_since_update == 0
    assert tracker.low_conf_stats["matched"] == 1
    assert tracker.low_conf_stats["created_tracks"] == 0

    # Frame 4: low-conf shifted too far (IoU < 0.25, even though center dist <= 0.625 diag) -> strictly rejected!
    # box w=40, h=80 -> diag=89.44, shift x by 35px -> overlap=5x80=400, union=2*3200-400=6000 -> IoU=0.067 < 0.25
    d_lo_far = Detection(np.array([139.0, 102.0, 40.0, 80.0]), 0.30)
    res4 = tracker.step([d_lo_far], frame_idx=4, record_diagnostics=True)
    assert len(res4) == 0
    assert tracker.tracks[0].time_since_update == 1
    assert tracker.low_conf_stats["rejected"] == 1


def test_low_conf_cannot_create_new_tracks() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.15,
            low_pass_min_iou=0.25,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    d_lo = Detection(np.array([200.0, 200.0, 50.0, 100.0]), 0.40)
    for f in range(1, 5):
        out = tracker.step([d_lo], frame_idx=f)
        assert out == []
    assert len(tracker.tracks) == 0
    assert len(tracker.archive) == 0
    assert tracker.low_conf_stats["created_tracks"] == 0
    assert tracker.low_conf_stats["rejected"] == 4


def test_low_conf_cannot_match_tentative_tracks() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, tentative_max_age=1),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.15,
            low_pass_min_iou=0.25,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    # Frame 1: create tentative track (hits=1)
    d_hi = Detection(np.array([50.0, 50.0, 40.0, 80.0]), 0.85)
    assert tracker.step([d_hi], frame_idx=1) == []
    assert len(tracker.tracks) == 1
    assert not tracker.tracks[0].is_confirmed

    # Frame 2 & 3: identical-location low-conf detection must NOT update or confirm tentative track
    d_lo = Detection(np.array([50.0, 50.0, 40.0, 80.0]), 0.45)
    assert tracker.step([d_lo], frame_idx=2) == []
    assert tracker.tracks[0].hits == 1
    assert tracker.tracks[0].time_since_update == 1
    assert tracker.step([d_lo], frame_idx=3) == []
    assert len(tracker.tracks) == 0  # tentative track expired
    assert tracker.low_conf_stats["matched"] == 0


def test_already_matched_tracks_not_matched_again_and_one_to_one() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1, max_age=5),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.15,
            low_pass_min_iou=0.25,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    d1 = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    d2 = Detection(np.array([300.0, 100.0, 40.0, 80.0]), 0.90)
    tracker.step([d1, d2], frame_idx=1)
    assert len(tracker.tracks) == 2

    # Frame 2: Track 1 matched by high-conf d1_hi; Track 2 unmatched;
    # low-conf det overlaps Track 1 only -> Track 1 must NOT be re-matched or double-updated!
    d1_hi = Detection(np.array([101.0, 100.0, 40.0, 80.0]), 0.92)
    d1_lo_dup = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.35)
    res = tracker.step([d1_hi, d1_lo_dup], frame_idx=2)
    assert len(res) == 1
    assert res[0].track_id == 1
    assert res[0].hits == 2  # NOT 3
    assert res[0].confidence == 0.92  # NOT overwritten by 0.35
    assert tracker.low_conf_stats["matched"] == 0
    assert tracker.low_conf_stats["rejected"] == 1


def test_disabled_low_conf_pass_preserves_original_behavior() -> None:
    dets_seq = [
        [Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.85)],
        [Detection(np.array([102.0, 100.0, 40.0, 80.0]), 0.85)],
        [Detection(np.array([103.0, 100.0, 40.0, 80.0]), 0.35)],  # < 0.50
        [Detection(np.array([104.0, 100.0, 40.0, 80.0]), 0.85)],
    ]
    t_default = TrackGuardTracker(TrackerConfig())
    t_disabled = TrackGuardTracker(
        TrackerConfig(association=AssociationConfig(enable_low_conf_pass=False, low_det_confidence=0.15))
    )
    for idx, d in enumerate(dets_seq, 1):
        out_a = [(t.track_id, t.bbox_tlwh.tolist()) for t in t_default.step(d, idx)]
        out_b = [(t.track_id, t.bbox_tlwh.tolist()) for t in t_disabled.step(d, idx)]
        assert out_a == out_b
    assert t_default.get_all_tracks_summary() == t_disabled.get_all_tracks_summary()
