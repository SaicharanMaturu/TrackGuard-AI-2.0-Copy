"""Focused unit tests for TrackGuard AI 2.0 isolated improvements (A, B, C, D)."""

from __future__ import annotations

from dataclasses import replace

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
    assert cfg1.lifecycle.velocity_damp_after_sec is None
    assert cfg1.lifecycle.velocity_damp_tau_sec is None
    assert not cfg1.association.enable_appearance
    assert not cfg1.association.enable_low_conf_pass
    assert not cfg1.association.enable_low_conf_guard
    assert cfg1.association.dup_init_iou_thresh == 0.0
    assert cfg1.version == "1.0.0"

    cfg2 = TrackerConfig.v2()
    assert cfg2.cmc.enabled and cfg2.cmc.fast_mode
    assert cfg2.lifecycle.freeze_size_on_miss
    assert cfg2.lifecycle.max_lost_seconds == 4.0
    assert cfg2.association.enable_appearance
    assert cfg2.association.appearance_v_weight == 0.10
    assert cfg2.version == "2.0.0"
    # Original 2.0 benchmark baseline keeps P1, P2, P3, and P4 disabled
    assert not cfg2.association.enable_low_conf_pass
    assert not cfg2.association.enable_low_conf_guard
    assert cfg2.association.dup_init_iou_thresh == 0.0
    assert cfg2.association.appearance_accept_thresh == 0.85
    assert cfg2.association.appearance_recency_sec == 0.0
    assert cfg2.association.appearance_pass_a_weight == 0.0
    assert cfg2.association.appearance_far_dist_weight == 0.05
    assert cfg2.association.appearance_far_age_weight == 0.0
    assert cfg2.association.appearance_far_abs_dist is False
    assert cfg2.lifecycle.velocity_damp_after_sec is None
    assert cfg2.lifecycle.velocity_damp_tau_sec is None

    cfg_vid = TrackerConfig.v2_video()
    assert cfg_vid.cmc.enabled and cfg_vid.cmc.fast_mode
    assert cfg_vid.lifecycle.freeze_size_on_miss
    assert cfg_vid.lifecycle.max_lost_seconds == 4.0
    assert cfg_vid.association.enable_appearance
    assert cfg_vid.association.appearance_v_weight == 0.10
    assert cfg_vid.version == "2.0.0"
    # Video preset enables P1 + P4 only
    assert cfg_vid.association.enable_low_conf_pass
    assert cfg_vid.association.low_det_confidence == 0.20
    assert cfg_vid.association.low_pass_min_iou == 0.40
    assert cfg_vid.association.enable_low_conf_guard
    assert cfg_vid.association.low_pass_max_consecutive == 3
    assert cfg_vid.association.low_pass_max_age_since_high == 0
    assert cfg_vid.association.dup_init_iou_thresh == 0.38
    assert cfg_vid.association.dup_init_sim_thresh == 0.85
    assert cfg_vid.association.dup_init_ioa_thresh == 0.80
    # P2 and P3 remain disabled in v2_video()
    assert cfg_vid.association.appearance_accept_thresh == 0.85
    assert cfg_vid.association.appearance_recency_sec == 0.0
    assert cfg_vid.association.appearance_pass_a_weight == 0.0
    assert cfg_vid.association.appearance_far_dist_weight == 0.05
    assert cfg_vid.association.appearance_far_age_weight == 0.0
    assert cfg_vid.association.appearance_far_abs_dist is False
    assert cfg_vid.lifecycle.velocity_damp_after_sec is None
    assert cfg_vid.lifecycle.velocity_damp_tau_sec is None
    # Promoted Candidate E (A6 + low-conf NSA < 0.50) with preserved baseline & B fallback
    assert cfg_vid.association.stage1a_refuse_thresh == 0.65
    assert cfg_vid.kalman.use_nsa_conf is True
    assert cfg_vid.kalman.nsa_conf_threshold == 0.50
    cfg_vid_base = TrackerConfig.v2_video_baseline()
    assert cfg_vid_base.association.stage1a_refuse_thresh == 0.0
    assert cfg_vid_base.kalman.use_nsa_conf is False
    cfg_vid_b = TrackerConfig.v2_video_a6()
    assert cfg_vid_b.association.stage1a_refuse_thresh == 0.65
    assert cfg_vid_b.kalman.use_nsa_conf is False


def test_p2_stage1b_pass_a_recency_and_pass_b_proximity_tiebreak() -> None:
    base = TrackerConfig.v2()
    cfg = replace(
        base,
        association=replace(
            base.association,
            appearance_accept_thresh=0.84,
            appearance_recency_sec=1.5,
            appearance_strong_iou_gate=0.45,
            appearance_strong_iou_refuse_thresh=0.45,
            appearance_pass_a_weight=0.15,
            appearance_far_dist_weight=0.25,
            appearance_far_age_weight=0.08,
            appearance_far_abs_dist=True,
        ),
    )

    # 1) Recent track with strong IoU recovers across mild partial-occlusion colour dip (sim ~0.55-0.70),
    #    whereas stale (>1.5s) track or low-IoU pair still keeps strict 0.75 veto.
    img_a, det_a = _person_frame((20, 30, 220), (200, 50, 30), 100)
    # Mix a green occluder stripe across half of torso + legs inside central 20%-80% crop [108..132]
    # so Bhattacharyya similarity dips into ~0.50-0.72 while IoU remains 1.0
    img_partial = img_a.copy()
    img_partial[90:175, 108:121] = (40, 190, 50)
    sim_partial, _ = compute_appearance_similarity_matrix(
        extract_clothing_histograms(img_a, [det_a.bbox_tlwh], v_weight=0.10),
        extract_clothing_histograms(img_partial, [det_a.bbox_tlwh], v_weight=0.10),
    )
    assert 0.45 <= sim_partial[0, 0] < 0.75

    t_rec = TrackGuardTracker(cfg)
    t_rec.step([det_a], frame_idx=1, frame=img_a, frame_dt_sec=0.1)
    tid_rec = t_rec.step([det_a], frame_idx=2, frame=img_a, frame_dt_sec=0.1)[0].track_id
    # 3 missed frames (0.3s <= 1.5s) -> recent + IoU=1.0 allows recovery despite mild sim dip
    for f in range(3, 6):
        t_rec.step([], frame_idx=f, frame=img_a, frame_dt_sec=0.1)
    res_rec = t_rec.step([det_a], frame_idx=6, frame=img_partial, frame_dt_sec=0.1)
    assert [t.track_id for t in res_rec] == [tid_rec]

    # Same partial-occlusion colour dip AFTER > 1.5s unseen keeps strict 0.75 veto (protects stale identity)
    t_stale = TrackGuardTracker(cfg)
    t_stale.step([det_a], frame_idx=1, frame=img_a, frame_dt_sec=0.1)
    tid_stale = t_stale.step([det_a], frame_idx=2, frame=img_a, frame_dt_sec=0.1)[0].track_id
    for f in range(3, 21):  # 1.8s unseen -> lost_seconds > 1.5s
        t_stale.step([], frame_idx=f, frame=img_a, frame_dt_sec=0.1)
    res_stale = t_stale.step([det_a], frame_idx=21, frame=img_partial, frame_dt_sec=0.1)
    assert all(t.track_id != tid_stale for t in res_stale)

    # 2) Pass B proximity/recency preference: closer fresher track beats distant stale dark-clothing coincidence
    img_dark1, det_dark1 = _person_frame((35, 35, 45), (30, 30, 35), 100)
    img_dark2 = img_dark1.copy()
    det_dark2 = Detection(np.array([280.0, 80.0, 40.0, 100.0]), 0.90)
    t_far = TrackGuardTracker(cfg)
    # Track 1 (stale, far away at x=280) seen early at F1..F2
    t_far.step([det_dark2], frame_idx=1, frame=img_dark2, frame_dt_sec=0.1)
    id_stale_far = t_far.step([det_dark2], frame_idx=2, frame=img_dark2, frame_dt_sec=0.1)[0].track_id
    for f in range(3, 15):
        t_far.step([], frame_idx=f, frame=img_dark1, frame_dt_sec=0.1)
    # Track 2 (fresher, closer at x=100) seen at F15..F16
    t_far.step([det_dark1], frame_idx=15, frame=img_dark1, frame_dt_sec=0.1)
    id_fresh_near = t_far.step([det_dark1], frame_idx=16, frame=img_dark1, frame_dt_sec=0.1)[0].track_id
    for f in range(17, 29):  # both unmatched; by F29 Track 2 lost ~1.2s, Track 1 lost ~2.6s
        t_far.step([], frame_idx=f, frame=img_dark1, frame_dt_sec=0.1)
    # Reappearing target at x=185 (0.85 heights from x=100 vs 0.95 heights from x=280)
    det_ret = Detection(np.array([185.0, 80.0, 40.0, 100.0]), 0.90)
    img_ret, _ = _person_frame((35, 35, 45), (30, 30, 35), 185)
    res_far = t_far.step([det_ret], frame_idx=29, frame=img_ret, frame_dt_sec=0.1)
    assert [t.track_id for t in res_far] == [id_fresh_near]
    assert id_fresh_near != id_stale_far


def test_v2_guarded_low_conf_recovery_preserves_appearance_and_blocks_new_tracks() -> None:
    cfg = TrackerConfig.v2_video()
    tracker = TrackGuardTracker(cfg)  # no CMC estimator needed for unit test with frame=None

    img_a, det_a = _person_frame((20, 30, 220), (200, 50, 30), 100)
    det_hi1 = Detection(det_a.bbox_tlwh.copy(), 0.85)
    det_hi2 = Detection(det_a.bbox_tlwh.copy(), 0.85)

    tracker.step([det_hi1], frame_idx=1, frame=img_a, frame_dt_sec=1.0 / 30.0)
    res2 = tracker.step([det_hi2], frame_idx=2, frame=img_a, frame_dt_sec=1.0 / 30.0)
    assert len(res2) == 1
    tid = res2[0].track_id
    saved_hist = res2[0].appearance_hist.copy()

    # Low-confidence overlap on the track plus an unrelated low-confidence bystander box
    img_clutter, det_clutter_raw = _person_frame((30, 210, 40), (40, 40, 210), 100)
    det_low_target = Detection(det_clutter_raw.bbox_tlwh.copy(), 0.32)
    det_low_bystander = Detection(np.array([320.0, 90.0, 40.0, 100.0]), 0.38)

    # Up to 3 consecutive guarded low-conf recoveries succeed, keep track visible, and never alter appearance_hist
    for offset in range(1, 4):
        out = tracker.step(
            [det_low_target, det_low_bystander],
            frame_idx=2 + offset,
            frame=img_clutter,
            frame_dt_sec=1.0 / 30.0,
        )
        assert [t.track_id for t in out] == [tid]
        assert out[0].consecutive_low_conf_updates == offset
        assert out[0].time_since_update == offset
        assert np.allclose(out[0].appearance_hist, saved_hist, atol=1e-6)

    # 4th consecutive low-conf detection is blocked by low_pass_max_consecutive=3; bystander never creates a track
    out6 = tracker.step(
        [det_low_target, det_low_bystander],
        frame_idx=6,
        frame=img_clutter,
        frame_dt_sec=1.0 / 30.0,
    )
    assert out6 == []
    assert tracker.low_conf_stats["created_tracks"] == 0
    assert len(tracker.archive) == 1

    # High-confidence reacquisition resets low-conf streak so future brief drops recover again
    out7 = tracker.step([det_hi1], frame_idx=7, frame=img_a, frame_dt_sec=1.0 / 30.0)
    assert [t.track_id for t in out7] == [tid]
    assert out7[0].consecutive_low_conf_updates == 0
    assert out7[0].time_since_update == 0
    out8 = tracker.step([det_low_target], frame_idx=8, frame=img_a, frame_dt_sec=1.0 / 30.0)
    assert [t.track_id for t in out8] == [tid]
    assert out8[0].consecutive_low_conf_updates == 1


def test_p3_velocity_damping_preserves_fast_motion_and_bounds_long_drift() -> None:
    base = TrackerConfig.v2()
    cfg = replace(
        base,
        lifecycle=replace(
            base.lifecycle,
            velocity_damp_after_sec=1.0,
            velocity_damp_tau_sec=0.75,
        ),
    )
    dt_sec = 1.0 / 30.0
    t_fast = TrackGuardTracker(cfg)

    # Establish fast rightward pedestrian (+10 px/frame = 300 px/sec) over 6 frames
    for f in range(1, 7):
        x = 100.0 + 10.0 * (f - 1)
        t_fast.step(
            [Detection(np.array([x, 100.0, 40.0, 100.0]), 0.90)],
            frame_idx=f,
            frame_dt_sec=dt_sec,
        )
    tid = t_fast.tracks[0].track_id
    vx_init = float(t_fast.tracks[0].mean[4])
    assert vx_init > 7.5

    # Brief 0.5s occlusion (15 frames <= 1.0s grace) keeps 100% velocity so fast target reconnects
    for f in range(7, 22):
        t_fast.step([], frame_idx=f, frame_dt_sec=dt_sec)
    assert abs(float(t_fast.tracks[0].mean[4]) - vx_init) < 1e-6

    x_reappear = 100.0 + 10.0 * 21  # frame 22 position at constant velocity
    out_ret = t_fast.step(
        [Detection(np.array([x_reappear, 100.0, 40.0, 100.0]), 0.90)],
        frame_idx=22,
        frame_dt_sec=dt_sec,
    )
    assert [t.track_id for t in out_ret] == [tid]

    # Long 3.8s occlusion (> 1.0s grace) smoothly damps velocity below 5% and bounds drift
    x_before_long = float(t_fast.tracks[0].mean[0])
    vx_before_long = float(t_fast.tracks[0].mean[4])
    for f in range(23, 23 + 114):  # 3.8s unseen (< 4.0s retention)
        t_fast.step([], frame_idx=f, frame_dt_sec=dt_sec)
    assert len(t_fast.tracks) == 1
    vx_late = float(t_fast.tracks[0].mean[4])
    assert abs(vx_late) < 0.05 * abs(vx_before_long)
    # Total drift is bounded far below undamped 114 * vx_before_long
    assert (float(t_fast.tracks[0].mean[0]) - x_before_long) < 0.55 * (114.0 * vx_before_long)


def test_p4_step4_suppresses_duplicates_without_blocking_new_pedestrians() -> None:
    cfg = TrackerConfig.v2_video()
    tracker = TrackGuardTracker(cfg)

    # Confirm an existing pedestrian [100, 80, 60, 140]
    img = np.full((300, 500, 3), 120, dtype=np.uint8)
    img[80:150, 100:160] = (20, 30, 220)
    img[150:220, 100:160] = (200, 50, 30)
    # Different-coloured overlapping pedestrian centered nearby at x=122 (IoU ~0.46)
    img[80:150, 160:182] = (30, 210, 40)
    img[150:220, 160:182] = (40, 40, 210)
    # Clean separate pedestrian entering far to the right at x=300
    img[80:150, 300:355] = (180, 180, 30)
    img[150:220, 300:355] = (50, 50, 50)

    d_main = Detection(np.array([100.0, 80.0, 60.0, 140.0]), 0.90)
    tracker.step([d_main], frame_idx=1, frame=img)
    conf = tracker.step([d_main], frame_idx=2, frame=img)
    assert len(conf) == 1
    orig_id = conf[0].track_id

    # 1) Case F307-F311 style: same-appearance overlapping duplicate (IoU ~0.39, sim >= 0.85) is suppressed
    d_dup_same = Detection(np.array([112.0, 84.0, 58.0, 134.0]), 0.52)
    tracker.step([d_main, d_dup_same], frame_idx=3, frame=img)
    tracker.step([d_main, d_dup_same], frame_idx=4, frame=img)
    assert [t.track_id for t in tracker.tracks] == [orig_id]

    # 2) Case F44-F47 style: sub-box fragment mostly contained inside track (IoU ~0.43, ioa >= 0.80) is suppressed
    d_sub_frag = Detection(np.array([106.0, 95.0, 46.0, 80.0]), 0.52)
    tracker.step([d_main, d_sub_frag], frame_idx=5, frame=img)
    tracker.step([d_main, d_sub_frag], frame_idx=6, frame=img)
    assert [t.track_id for t in tracker.tracks] == [orig_id]

    # 3) Distinct clean pedestrian entering (IoU = 0.0) & distinct-coloured close walker (sim < 0.85, ioa < 0.80) both initialize
    d_new_far = Detection(np.array([300.0, 80.0, 55.0, 140.0]), 0.55)
    d_close_other = Detection(np.array([124.0, 80.0, 60.0, 140.0]), 0.60)
    tracker.step([d_main, d_new_far, d_close_other], frame_idx=7, frame=img)
    res8 = tracker.step([d_main, d_new_far, d_close_other], frame_idx=8, frame=img)
    assert len(res8) == 3
    assert orig_id in [t.track_id for t in res8]


def test_stage1a_appearance_veto_blocks_crossing_hijack_and_preserves_baselines() -> None:
    assert TrackerConfig().association.stage1a_refuse_thresh == 0.0
    assert TrackerConfig.v2().association.stage1a_refuse_thresh == 0.0
    assert TrackerConfig.v2_video_baseline().association.stage1a_refuse_thresh == 0.0
    assert TrackerConfig.v2_video_a6().association.stage1a_refuse_thresh == 0.65
    assert TrackerConfig.v2_video().association.stage1a_refuse_thresh == 0.65

    cand = TrackerConfig.v2_candidate()
    assert cand.association.stage1a_refuse_thresh == 0.65

    img_red_blue, det_person = _person_frame((20, 30, 220), (200, 50, 30), 100)
    img_green_red, det_cross = _person_frame((30, 210, 40), (40, 40, 210), 100)

    # Without Stage-1a veto (v2), active track immediately adopts wrong-coloured overlapping detection
    t_base = TrackGuardTracker(TrackerConfig.v2())
    t_base.step([det_person], frame_idx=1, frame=img_red_blue)
    id_base = t_base.step([det_person], frame_idx=2, frame=img_red_blue)[0].track_id
    t_base.step([det_cross], frame_idx=3, frame=img_green_red)
    res_base_4 = t_base.step([det_cross], frame_idx=4, frame=img_green_red)
    assert [t.track_id for t in res_base_4] == [id_base]

    # With Stage-1a veto (v2_candidate), active track refuses wrong-coloured hijack and preserves ID when true person returns
    t_cand = TrackGuardTracker(cand)
    t_cand.step([det_person], frame_idx=1, frame=img_red_blue)
    id_cand = t_cand.step([det_person], frame_idx=2, frame=img_red_blue)[0].track_id
    out_veto = t_cand.step([det_cross], frame_idx=3, frame=img_green_red)
    assert out_veto == []  # Track 1 refused wrong-coloured stranger, stays coasting
    res_ret = t_cand.step([det_person], frame_idx=4, frame=img_red_blue)
    assert id_cand in [t.track_id for t in res_ret]
