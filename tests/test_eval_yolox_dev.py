"""Focused tests for scripts/eval_yolox_dev.py harness guardrails and geometry."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.eval_yolox_dev import (
    APP_DETECTOR_CONF_THRESHOLD,
    DEV_SEQUENCES,
    EXPERIMENT_PRESET_SPECS,
    build_experiment_config,
    compute_detector_gt_metrics,
    scale_detection_to_sequence,
    validate_dev_sequences,
)
from trackguard.config import TrackerConfig
from trackguard.tracker.geometry import Detection


def test_validate_dev_sequences_blocks_heldout_and_unknown() -> None:
    assert validate_dev_sequences(list(DEV_SEQUENCES)) == list(DEV_SEQUENCES)

    with pytest.raises(ValueError, match="forbidden"):
        validate_dev_sequences(["MOT17-04-FRCNN"])

    with pytest.raises(ValueError, match="forbidden"):
        validate_dev_sequences(["MOT17-05-FRCNN", "MOT17-11-FRCNN"])

    with pytest.raises(ValueError, match="required"):
        validate_dev_sequences([])


def test_experiment_presets_keep_v2_video_untouched_and_gate_nsa() -> None:
    assert APP_DETECTOR_CONF_THRESHOLD == pytest.approx(0.20)
    assert set(EXPERIMENT_PRESET_SPECS.keys()) == {
        "A_v2_video_baseline",
        "B_v2_video_a6",
        "C_v2_video_nsa",
        "D_v2_video_a6_nsa",
        "E_v2_video_a6_low_nsa",
    }

    cfg_a = build_experiment_config("A_v2_video_baseline")
    assert cfg_a == TrackerConfig.v2_video_baseline()
    assert cfg_a.association.stage1a_refuse_thresh == pytest.approx(0.0)
    assert cfg_a.kalman.use_nsa_conf is False

    cfg_b = build_experiment_config("B_v2_video_a6")
    assert cfg_b == TrackerConfig.v2_video_a6()
    assert cfg_b.association.stage1a_refuse_thresh == pytest.approx(0.65)
    assert cfg_b.kalman.use_nsa_conf is False

    cfg_c = build_experiment_config("C_v2_video_nsa")
    assert cfg_c.association.stage1a_refuse_thresh == pytest.approx(0.0)
    assert cfg_c.kalman.use_nsa_conf is True
    assert cfg_c.kalman.nsa_conf_threshold is None

    cfg_d = build_experiment_config("D_v2_video_a6_nsa")
    assert cfg_d.association.stage1a_refuse_thresh == pytest.approx(0.65)
    assert cfg_d.kalman.use_nsa_conf is True
    assert cfg_d.kalman.nsa_conf_threshold is None

    cfg_e = build_experiment_config("E_v2_video_a6_low_nsa")
    assert cfg_e == TrackerConfig.v2_video()
    assert cfg_e.association.stage1a_refuse_thresh == pytest.approx(0.65)
    assert cfg_e.kalman.use_nsa_conf is True
    assert cfg_e.kalman.nsa_conf_threshold == pytest.approx(0.50)

    # Benchmark & 1.0 presets remain untouched
    assert TrackerConfig().kalman.use_nsa_conf is False
    assert TrackerConfig.v2().kalman.use_nsa_conf is False
    assert TrackerConfig.v2().association.stage1a_refuse_thresh == pytest.approx(0.0)


def test_scale_detection_to_sequence_converts_and_clips() -> None:
    det = Detection(
        bbox_tlwh=np.array([100.0, 50.0, 40.0, 120.0], dtype=np.float64),
        confidence=0.82,
        class_id=0,
    )
    scaled = scale_detection_to_sequence(det, coord_scale=(2.0, 2.0), seq_width=1920, seq_height=1080)
    assert scaled.bbox_tlwh.tolist() == pytest.approx([200.0, 100.0, 80.0, 240.0])
    assert scaled.confidence == pytest.approx(0.82)
    assert scaled.class_id == 0


def test_compute_detector_gt_metrics_handles_class_filter_and_distractors() -> None:
    dets = {
        1: [
            # Matches GT pedestrian at [100, 100, 50, 120]
            Detection(np.array([100.0, 100.0, 50.0, 120.0]), confidence=0.85, class_id=0),
            # Matches distractor box at [300, 100, 40, 100] -> ignored in distractor-excl precision
            Detection(np.array([300.0, 100.0, 40.0, 100.0]), confidence=0.40, class_id=0),
            # Non-person car overlapping pedestrian GT -> must be excluded from pedestrian eval
            Detection(np.array([100.0, 100.0, 50.0, 120.0]), confidence=0.95, class_id=2),
            # Genuine false-positive person at [500, 200, 30, 80]
            Detection(np.array([500.0, 200.0, 30.0, 80.0]), confidence=0.25, class_id=0),
        ]
    }
    gt_ped = {1: np.array([[100.0, 100.0, 50.0, 120.0]], dtype=np.float64)}
    gt_dist = {1: np.array([[300.0, 100.0, 40.0, 100.0]], dtype=np.float64)}

    m_020 = compute_detector_gt_metrics(dets, gt_ped, gt_dist, num_frames=1, conf_floor=0.20)
    assert m_020["person_detections"] == 3
    assert m_020["tp"] == 1
    assert m_020["fn"] == 0
    assert m_020["distractor_matches"] == 1
    assert m_020["fp_excl_distractors"] == 1
    assert m_020["recall_pct"] == pytest.approx(100.0)
    assert m_020["precision_excl_distractors_pct"] == pytest.approx(50.0)

    m_050 = compute_detector_gt_metrics(dets, gt_ped, gt_dist, num_frames=1, conf_floor=0.50)
    assert m_050["person_detections"] == 1
    assert m_050["tp"] == 1
    assert m_050["fp_excl_distractors"] == 0
    assert m_050["precision_excl_distractors_pct"] == pytest.approx(100.0)
