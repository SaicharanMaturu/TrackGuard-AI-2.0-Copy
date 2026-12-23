"""Unit tests for the Stage 3b low-confidence coasting/recency guard."""

from __future__ import annotations

import numpy as np

from trackguard.config import AssociationConfig, LifecycleConfig, TrackerConfig
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker


def test_guard_limits_repeated_low_conf_matches_and_preserves_time_since_update() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=10, tentative_max_age=2),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=True,
            low_pass_max_consecutive=2,
            low_pass_max_age_since_high=0,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    tracker.step([d_hi], frame_idx=1)
    confirmed = tracker.step([d_hi], frame_idx=2)
    assert len(confirmed) == 1

    d_lo = Detection(np.array([101.0, 100.0, 40.0, 80.0]), 0.35)

    # Low-conf hit #1 & #2 allowed, emitted, and advance time_since_update without resetting
    out3 = tracker.step([d_lo], frame_idx=3)
    assert len(out3) == 1
    assert out3[0].consecutive_low_conf_updates == 1
    assert out3[0].time_since_update == 1

    out4 = tracker.step([d_lo], frame_idx=4)
    assert len(out4) == 1
    assert out4[0].consecutive_low_conf_updates == 2
    assert out4[0].time_since_update == 2

    # Hit #3 exceeds low_pass_max_consecutive=2 -> rejected, not emitted
    out5 = tracker.step([d_lo], frame_idx=5)
    assert out5 == []
    assert tracker.tracks[0].consecutive_low_conf_updates == 2
    assert tracker.tracks[0].time_since_update == 3
    assert tracker.low_conf_stats["matched"] == 2
    assert tracker.low_conf_stats["rejected"] == 1
    assert tracker.low_conf_stats["created_tracks"] == 0


def test_high_conf_recovery_resets_low_conf_counter_and_age() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=10, tentative_max_age=2),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=True,
            low_pass_max_consecutive=2,
            low_pass_max_age_since_high=5,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    d_lo = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.30)

    tracker.step([d_hi], frame_idx=1)
    tracker.step([d_hi], frame_idx=2)
    tracker.step([d_lo], frame_idx=3)
    out4 = tracker.step([d_lo], frame_idx=4)
    assert len(out4) == 1
    assert out4[0].consecutive_low_conf_updates == 2
    assert out4[0].time_since_update == 2

    # Frame 5: high-confidence detection matches in Stage 1 -> resets both counters
    out5 = tracker.step([d_hi], frame_idx=5)
    assert len(out5) == 1
    assert out5[0].consecutive_low_conf_updates == 0
    assert out5[0].time_since_update == 0

    # Can once again recover up to 2 low-confidence frames
    out6 = tracker.step([d_lo], frame_idx=6)
    assert len(out6) == 1 and out6[0].consecutive_low_conf_updates == 1
    out7 = tracker.step([d_lo], frame_idx=7)
    assert len(out7) == 1 and out7[0].consecutive_low_conf_updates == 2


def test_track_expires_at_max_age_even_with_continuous_low_conf_clutter() -> None:
    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    d_lo = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.30)

    # Without guard: continuous low-conf clutter keeps resetting time_since_update forever
    cfg_unguarded = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1, max_age=3, tentative_max_age=1),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=False,
        ),
    )
    t_unguarded = TrackGuardTracker(cfg_unguarded)
    t_unguarded.step([d_hi], frame_idx=1)
    for f in range(2, 12):
        res = t_unguarded.step([d_lo], frame_idx=f)
        assert len(res) == 1
    assert len(t_unguarded.tracks) == 1

    # With guard: limit=2 stops matching at frame 4, track expires when time_since_update > max_age=3 (frame 5)
    cfg_guarded = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1, max_age=3, tentative_max_age=1),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=True,
            low_pass_max_consecutive=2,
            low_pass_max_age_since_high=0,
        ),
    )
    t_guarded = TrackGuardTracker(cfg_guarded)
    t_guarded.step([d_hi], frame_idx=1)
    assert len(t_guarded.step([d_lo], frame_idx=2)) == 1
    assert len(t_guarded.step([d_lo], frame_idx=3)) == 1
    assert t_guarded.step([d_lo], frame_idx=4) == []  # time_since_update == 3 <= max_age=3
    assert len(t_guarded.tracks) == 1
    assert t_guarded.step([d_lo], frame_idx=5) == []  # time_since_update == 4 > max_age=3 -> deleted
    assert len(t_guarded.tracks) == 0


def test_guard_recency_window_blocks_stale_tracks() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1, max_age=10, tentative_max_age=1),
        association=AssociationConfig(
            min_det_confidence=0.50,
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=True,
            low_pass_max_consecutive=3,
            low_pass_max_age_since_high=2,
        ),
    )
    tracker = TrackGuardTracker(cfg)
    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)
    d_lo = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.35)
    tracker.step([d_hi], frame_idx=1)
    tracker.step([], frame_idx=2)  # time_since_update == 1
    tracker.step([], frame_idx=3)  # time_since_update == 2
    # Frame 4 -> predict makes time_since_update == 3 > max_age_since_high=2 -> blocked
    assert tracker.step([d_lo], frame_idx=4) == []
    assert tracker.low_conf_stats["matched"] == 0
    assert tracker.low_conf_stats["rejected"] == 1


def test_guard_disabled_preserves_unguarded_low_conf_behavior() -> None:
    seq = [
        [Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.90)],
        [Detection(np.array([101.0, 100.0, 40.0, 80.0]), 0.90)],
        [Detection(np.array([102.0, 100.0, 40.0, 80.0]), 0.30)],
        [Detection(np.array([103.0, 100.0, 40.0, 80.0]), 0.30)],
        [Detection(np.array([104.0, 100.0, 40.0, 80.0]), 0.30)],
    ]
    t_default_guard = TrackGuardTracker(
        TrackerConfig(
            association=AssociationConfig(
                enable_low_conf_pass=True, low_det_confidence=0.20, low_pass_min_iou=0.40
            )
        )
    )
    t_explicit_disabled = TrackGuardTracker(
        TrackerConfig(
            association=AssociationConfig(
                enable_low_conf_pass=True,
                low_det_confidence=0.20,
                low_pass_min_iou=0.40,
                enable_low_conf_guard=False,
                low_pass_max_consecutive=1,
                low_pass_max_age_since_high=1,
            )
        )
    )
    for f, dets in enumerate(seq, 1):
        a = [(t.track_id, t.time_since_update, t.bbox_tlwh.tolist()) for t in t_default_guard.step(dets, f)]
        b = [(t.track_id, t.time_since_update, t.bbox_tlwh.tolist()) for t in t_explicit_disabled.step(dets, f)]
        assert a == b
    assert t_default_guard.low_conf_stats == t_explicit_disabled.low_conf_stats
