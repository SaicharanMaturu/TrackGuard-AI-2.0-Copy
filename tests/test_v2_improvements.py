"""Focused unit tests for TrackGuard AI 2.0 isolated improvements (A, B, C, D)."""

from __future__ import annotations

import cv2
import numpy as np

from trackguard.config import AssociationConfig, CMCConfig, LifecycleConfig, TrackerConfig
from trackguard.tracker.appearance import (
    blend_appearance,
    compute_appearance_similarity_matrix,
    extract_clothing_histograms,
)
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker


def _textured_bg(seed: int = 7, size: tuple[int, int] = (360, 640)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=size, dtype=np.uint8)
    blur = cv2.GaussianBlur(noise, (0, 0), 2.5)
    return cv2.cvtColor((blur * 2).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_fast_cmc_reuses_points_skips_backward_and_preserves_fallbacks() -> None:
    est = CameraMotionEstimator(CMCConfig(enabled=True, fast_mode=True, process_width=640))
    f1 = _textured_bg()
    M = np.float32([[1.0, 0.0, 14.0], [0.0, 1.0, -6.0]])
    f2 = cv2.warpAffine(f1, M, (640, 360), borderMode=cv2.BORDER_REFLECT)
    f3 = cv2.warpAffine(f2, M, (640, 360), borderMode=cv2.BORDER_REFLECT)

    _, info1 = est.estimate(f1, [])
    assert info1["used_fallback"] and info1["reason"] == "initial_frame"

    aff2, info2 = est.estimate(f2, [])
    assert not info2["used_fallback"]
    assert not info2["used_backward_flow"]  # clean textured shift skips bwd pass
    assert np.allclose(aff2[:, 2], [14.0, -6.0], atol=1.0)

    aff3, info3 = est.estimate(f3, [])
    assert not info3["used_fallback"]
    assert info3["reused_features"] is True
    assert np.allclose(aff3[:, 2], [14.0, -6.0], atol=1.0)

    # Static frame still triggers static_camera_deadband
    _, info_still = est.estimate(f3, [])
    assert info_still["used_fallback"] and info_still["reason"] == "static_camera_deadband"

    # Blank frame still triggers insufficient_features fallback
    _, info_blank = est.estimate(np.zeros((360, 640, 3), dtype=np.uint8), [])
    assert info_blank["used_fallback"]


def test_freeze_size_on_miss_prevents_box_dimension_drift() -> None:
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=10, freeze_size_on_miss=True)
    )
    tracker = TrackGuardTracker(cfg)
    # Rapidly growing boxes before occlusion
    for f in range(1, 5):
        w = 30.0 + 6.0 * f
        h = 60.0 + 12.0 * f
        tracker.step([Detection(np.array([100.0, 100.0, w, h]), 0.9)], frame_idx=f)

    size_before_miss = tracker.tracks[0].bbox_tlwh[2:].copy()
    assert abs(tracker.tracks[0].mean[6]) > 0.5
    # Miss 1: mark_missed zeroes vw, vh
    tracker.step([], frame_idx=5)
    size_after_1 = tracker.tracks[0].bbox_tlwh[2:].copy()
    assert tracker.tracks[0].mean[6] == 0.0
    assert tracker.tracks[0].mean[7] == 0.0
    # Miss 2 & 3: dimensions stay completely frozen
    tracker.step([], frame_idx=6)
    tracker.step([], frame_idx=7)
    size_after_3 = tracker.tracks[0].bbox_tlwh[2:].copy()
    assert np.allclose(size_after_1, size_after_3, atol=1e-6)
    assert size_before_miss[0] > 0


def test_seconds_based_max_lost_behaves_consistently_across_fps() -> None:
    d_hi = Detection(np.array([100.0, 100.0, 40.0, 80.0]), 0.9)
    for fps in (14.0, 30.0):
        dt_sec = 1.0 / fps
        cfg = TrackerConfig(
            lifecycle=LifecycleConfig(min_hits_to_confirm=1, max_lost_seconds=1.0)
        )
        tracker = TrackGuardTracker(cfg)
        tracker.step([d_hi], frame_idx=1, frame_dt_sec=dt_sec)
        # Survives up to 0.8s without detections
        n_keep = int(0.8 * fps)
        for f in range(2, 2 + n_keep):
            tracker.step([], frame_idx=f, frame_dt_sec=dt_sec)
        assert len(tracker.tracks) == 1
        # Expires once lost_seconds > 1.0s
        for f in range(2 + n_keep, 2 + n_keep + int(0.4 * fps) + 2):
            tracker.step([], frame_idx=f, frame_dt_sec=dt_sec)
        assert len(tracker.tracks) == 0


def _person_frame(shirt_bgr: tuple[int, int, int], pants_bgr: tuple[int, int, int], x: int) -> tuple[np.ndarray, Detection]:
    img = np.full((300, 500, 3), 120, dtype=np.uint8)
    # box [x, 80, 40, 100] -> y in [80, 180], upper 15-50% = [95, 130], lower 50-90% = [130, 170]
    img[80:130, x : x + 40] = shirt_bgr
    img[130:180, x : x + 40] = pants_bgr
    det = Detection(np.array([float(x), 80.0, 40.0, 100.0]), 0.90)
    return img, det


def test_clothing_appearance_vetoes_stranger_and_rescues_returning_target() -> None:
    img_a, det_a = _person_frame((20, 30, 220), (200, 50, 30), 100)   # red shirt, blue pants
    img_b, det_b = _person_frame((30, 210, 40), (40, 40, 210), 100)   # green shirt, red pants

    hists = extract_clothing_histograms(img_a, [det_a.bbox_tlwh], v_weight=0.10)
    hists_b = extract_clothing_histograms(img_b, [det_b.bbox_tlwh], v_weight=0.10)
    sim_ab, valid = compute_appearance_similarity_matrix(hists, hists_b)
    assert valid[0, 0] and sim_ab[0, 0] < 0.60
    blended = blend_appearance(hists[0], hists_b[0], alpha=0.1)
    assert abs(float(np.linalg.norm(blended)) - 1.0) < 1e-5

    # Vetoes overlapping wrong-coloured stranger after brief gap
    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=20),
        association=AssociationConfig(
            enable_appearance=True,
            appearance_v_weight=0.10,
            appearance_refuse_thresh=0.75,
            appearance_accept_thresh=0.84,
        ),
    )
    t_veto = TrackGuardTracker(cfg)
    t_veto.step([det_a], frame_idx=1, frame=img_a)
    res2 = t_veto.step([det_a], frame_idx=2, frame=img_a)
    orig_id = res2[0].track_id
    t_veto.step([], frame_idx=3, frame=img_a)  # now lost/coasting
    # Wrong-coloured person stands at same box [100] -> Track 1 refuses, new tentative Track 2 starts
    res4 = t_veto.step([det_b], frame_idx=4, frame=img_b)
    res5 = t_veto.step([det_b], frame_idx=5, frame=img_b)
    assert res5[0].track_id != orig_id

    # Rescues same-coloured returning person beyond normal IoU gate (~1.1 heights shifted after 1.5s)
    t_rescue = TrackGuardTracker(cfg)
    t_rescue.step([det_a], frame_idx=1, frame=img_a, frame_dt_sec=0.1)
    res_ok = t_rescue.step([det_a], frame_idx=2, frame=img_a, frame_dt_sec=0.1)
    id1 = res_ok[0].track_id
    for f in range(3, 18):  # hidden 1.5s (15 frames at 10fps) -> reach = min(0.5 + 0.5*1.6, 2.0) = 1.3 heights
        t_rescue.step([], frame_idx=f, frame=img_a, frame_dt_sec=0.1)
    img_ret, det_ret = _person_frame((20, 30, 220), (200, 50, 30), 210)  # shifted +110px (IoU=0, dist=1.1 heights)
    res_ret = t_rescue.step([det_ret], frame_idx=18, frame=img_ret, frame_dt_sec=0.1)
    assert len(res_ret) == 1
    assert res_ret[0].track_id == id1


def test_default_config_remains_1_0_while_v2_preset_enables_all_improvements() -> None:
    cfg1 = TrackerConfig()
    assert not cfg1.cmc.fast_mode
    assert not cfg1.lifecycle.freeze_size_on_miss
    assert cfg1.lifecycle.max_lost_seconds is None
    assert not cfg1.association.enable_appearance
    assert cfg1.version == "1.0.0"

    cfg2 = TrackerConfig.v2()
    assert cfg2.cmc.enabled and cfg2.cmc.fast_mode
    assert cfg2.lifecycle.freeze_size_on_miss
    assert cfg2.lifecycle.max_lost_seconds == 4.0
    assert cfg2.association.enable_appearance
    assert cfg2.version == "2.0.0"
