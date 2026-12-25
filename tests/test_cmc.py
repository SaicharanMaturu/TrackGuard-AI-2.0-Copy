"""Unit tests for Camera Motion Compensation (CMC) and safety fallbacks."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from trackguard.config import CMCConfig, LifecycleConfig, TrackerConfig
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker


def _make_textured_frame(width: int = 320, height: int = 240, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Draw crisp random corners/squares across the background so LK flow has strong texture
    for _ in range(120):
        x = int(rng.integers(5, width - 20))
        y = int(rng.integers(5, height - 20))
        w = int(rng.integers(6, 16))
        h = int(rng.integers(6, 16))
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    return img


def test_cmc_recovers_synthetic_camera_shift_with_coord_scale() -> None:
    base = _make_textured_frame(320, 240)
    shift_x, shift_y = 12.0, -6.0
    warp = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    shifted = cv2.warpAffine(base, warp, (320, 240), borderMode=cv2.BORDER_REFLECT)

    cmc = CameraMotionEstimator(CMCConfig(enabled=True, process_width=320))
    _, info0 = cmc.estimate(base, foreground_boxes_tlwh=[], coord_scale=(2.0, 2.0))
    assert info0["used_fallback"] is True
    assert info0["reason"] == "initial_frame"

    affine, info1 = cmc.estimate(shifted, foreground_boxes_tlwh=[], coord_scale=(2.0, 2.0))
    assert info1["used_fallback"] is False
    # Because coord_scale=(2.0, 2.0), translation in sequence coords should be 2x preview pixels
    assert pytest.approx(affine[0, 2], abs=1.5) == shift_x * 2.0
    assert pytest.approx(affine[1, 2], abs=1.5) == shift_y * 2.0


def test_cmc_fallback_on_featureless_or_black_frame() -> None:
    cmc = CameraMotionEstimator(CMCConfig(enabled=True, process_width=320))
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    cmc.estimate(blank, foreground_boxes_tlwh=[])
    affine, info = cmc.estimate(blank, foreground_boxes_tlwh=[])
    assert info["used_fallback"] is True
    assert info["reason"] == "insufficient_features"
    assert np.allclose(affine, np.eye(2, 3))


def test_cmc_fallback_on_sudden_excessive_jump() -> None:
    base = _make_textured_frame(320, 240)
    # Huge sudden shift exceeding max_translation_ratio=0.05
    warp = np.array([[1.0, 0.0, 60.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    jumped = cv2.warpAffine(base, warp, (320, 240), borderMode=cv2.BORDER_CONSTANT)

    cmc = CameraMotionEstimator(
        CMCConfig(enabled=True, process_width=320, max_translation_ratio=0.05)
    )
    cmc.estimate(base, foreground_boxes_tlwh=[])
    affine, info = cmc.estimate(jumped, foreground_boxes_tlwh=[])
    assert info["used_fallback"] is True
    assert np.allclose(affine, np.eye(2, 3))


def test_tracker_with_cmc_preserves_id_across_camera_pan() -> None:
    base = _make_textured_frame(320, 240)
    pan_x = 28.0  # Larger than half box width (box w=20 -> baseline IoU=0 on sudden pan)
    warp = np.array([[1.0, 0.0, pan_x], [0.0, 1.0, 0.0]], dtype=np.float32)
    panned = cv2.warpAffine(base, warp, (320, 240), borderMode=cv2.BORDER_REFLECT)

    cfg = TrackerConfig(
        lifecycle=LifecycleConfig(min_hits_to_confirm=1),
        cmc=CMCConfig(enabled=True, process_width=320),
    )
    cmc = CameraMotionEstimator(cfg.cmc)
    tracker = TrackGuardTracker(cfg, cmc_estimator=cmc)

    det1 = Detection(np.array([80.0, 100.0, 20.0, 40.0]), 0.95)
    res1 = tracker.step([det1], frame_idx=1, frame=base)
    assert len(res1) == 1
    tid = res1[0].track_id

    # Target sits stationary in world, so in panned image its box shifts by +pan_x
    det2 = Detection(np.array([80.0 + pan_x, 100.0, 20.0, 40.0]), 0.95)
    res2 = tracker.step([det2], frame_idx=2, frame=panned)
    assert len(res2) == 1
    assert res2[0].track_id == tid


def test_cmc_reset_clears_cached_points_and_restarts_cleanly() -> None:
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 255, size=(360, 640), dtype=np.uint8)
    base = cv2.cvtColor((cv2.GaussianBlur(noise, (0, 0), 2.5) * 2).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    warp1 = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -2.0]], dtype=np.float32)
    f2 = cv2.warpAffine(base, warp1, (640, 360), borderMode=cv2.BORDER_REFLECT)
    f3 = cv2.warpAffine(f2, warp1, (640, 360), borderMode=cv2.BORDER_REFLECT)

    cmc = CameraMotionEstimator(CMCConfig(enabled=True, process_width=640, fast_mode=True))
    cmc.estimate(base, foreground_boxes_tlwh=[])
    _, info2 = cmc.estimate(f2, foreground_boxes_tlwh=[])
    assert info2["used_fallback"] is False
    assert cmc._prev_pts is not None

    _, info3 = cmc.estimate(f3, foreground_boxes_tlwh=[])
    assert info3["used_fallback"] is False
    assert info3["reused_features"] is True
    assert cmc._frames_since_reseed >= 1

    # Reset must clear every temporal buffer immediately (including fast_mode point cache)
    cmc.reset()
    assert cmc._prev_gray is None
    assert cmc._prev_mask is None
    assert cmc._prev_pts is None
    assert cmc._frames_since_reseed == 0

    # Subsequent independent sequence must re-initialize on first frame then track accurately
    new_base = _make_textured_frame(320, 240, seed=99)
    new_shift = np.array([[1.0, 0.0, -7.0], [0.0, 1.0, 3.0]], dtype=np.float32)
    new_next = cv2.warpAffine(new_base, new_shift, (320, 240), borderMode=cv2.BORDER_REFLECT)

    aff_init, info_init = cmc.estimate(new_base, foreground_boxes_tlwh=[])
    assert info_init["used_fallback"] is True
    assert info_init["reason"] == "initial_frame"
    assert np.allclose(aff_init, np.eye(2, 3))

    aff_next, info_next = cmc.estimate(new_next, foreground_boxes_tlwh=[])
    assert info_next["used_fallback"] is False
    assert info_next["reused_features"] is False
    assert pytest.approx(aff_next[0, 2], abs=1.5) == -7.0
    assert pytest.approx(aff_next[1, 2], abs=1.5) == 3.0
