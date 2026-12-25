"""Standalone YOLOX-Nano MOT17 development evaluation harness (Phase 5A).

Strictly isolated to MOT17 development sequences (MOT17-05, MOT17-09, MOT17-10).
Refuses held-out sequences (MOT17-04, MOT17-11) to preserve evaluation integrity.
Separates YOLOX-Nano detection evaluation/caching from tracker + TrackEval runs.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import KalmanConfig, TrackerConfig
from trackguard.detector.yolox_onnx import (
    DEFAULT_MODEL_PATH,
    TRACKABLE_COCO_CLASSES,
    YOLOXOnnxDetector,
)
from trackguard.eval.mot17 import (
    DEFAULT_LABELS_DIR,
    DEFAULT_TRACKEVAL_DIR,
    DEFAULT_VIDEOS_DIR,
    get_hardware_summary,
    load_sequence_meta,
)
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.geometry import Detection, compute_iou_matrix
from trackguard.tracker.tracker import TrackGuardTracker

DEV_SEQUENCES: tuple[str, ...] = (
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
)
APP_DETECTOR_CONF_THRESHOLD = 0.20
YOLOX_PERSON_CLASS_ID = 0
DEFAULT_OUT_DIR = ROOT / "results" / "v2" / "phase5a_yolox_baseline"

EXPERIMENT_PRESET_SPECS: dict[str, dict[str, Any]] = {
    "A_v2_video_baseline": {
        "description": "Original TrackerConfig.v2_video_baseline() (P1 + P4, stage1a=0.0, NSA off)",
        "implemented": True,
        "enable_a6": False,
        "enable_nsa": False,
        "nsa_conf_threshold": None,
    },
    "B_v2_video_a6": {
        "description": "Experimental v2_video() + A6 (stage1a_refuse_thresh=0.65)",
        "implemented": True,
        "enable_a6": True,
        "enable_nsa": False,
        "nsa_conf_threshold": None,
    },
    "C_v2_video_nsa": {
        "description": "Experimental v2_video() + unrestricted NSA Kalman (Phase 5B)",
        "implemented": hasattr(KalmanConfig(), "use_nsa_conf"),
        "enable_a6": False,
        "enable_nsa": True,
        "nsa_conf_threshold": None,
    },
    "D_v2_video_a6_nsa": {
        "description": "Experimental v2_video() + A6 + unrestricted NSA Kalman (Phase 5B)",
        "implemented": hasattr(KalmanConfig(), "use_nsa_conf"),
        "enable_a6": True,
        "enable_nsa": True,
        "nsa_conf_threshold": None,
    },
    "E_v2_video_a6_low_nsa": {
        "description": "Experimental v2_video() + A6 + low-confidence-only NSA (conf < 0.50)",
        "implemented": hasattr(KalmanConfig(), "use_nsa_conf"),
        "enable_a6": True,
        "enable_nsa": True,
        "nsa_conf_threshold": 0.50,
    },
}


def validate_dev_sequences(sequences: list[str]) -> list[str]:
    """Reject any sequence outside MOT17-05, MOT17-09, and MOT17-10."""
    invalid = [s for s in sequences if s not in DEV_SEQUENCES]
    if invalid:
        raise ValueError(
            f"Sequence(s) {invalid} are forbidden in eval_yolox_dev.py. "
            f"Only development sequences {list(DEV_SEQUENCES)} are permitted."
        )
    if not sequences:
        raise ValueError("At least one development sequence is required.")
    return list(sequences)


def build_experiment_config(preset_name: str) -> TrackerConfig:
    """Build an isolated TrackerConfig for a named Phase 5 experiment without mutating presets."""
    if preset_name not in EXPERIMENT_PRESET_SPECS:
        raise KeyError(
            f"Unknown preset '{preset_name}'. Valid choices: {sorted(EXPERIMENT_PRESET_SPECS.keys())}"
        )
    spec = EXPERIMENT_PRESET_SPECS[preset_name]
    base = TrackerConfig.v2_video_baseline()

    assoc = base.association
    if spec["enable_a6"]:
        assoc = dataclasses.replace(assoc, stage1a_refuse_thresh=0.65)

    kalman = base.kalman
    if spec["enable_nsa"]:
        if not hasattr(kalman, "use_nsa_conf"):
            raise NotImplementedError(
                f"Preset '{preset_name}' requires KalmanConfig.use_nsa_conf (scheduled for Phase 5B)."
            )
        kalman = dataclasses.replace(
            kalman,
            use_nsa_conf=True,
            nsa_conf_threshold=spec.get("nsa_conf_threshold", 0.50),
        )

    return dataclasses.replace(base, association=assoc, kalman=kalman)


def create_app_yolox_detector(model_path: Path = DEFAULT_MODEL_PATH) -> YOLOXOnnxDetector:
    """Instantiate YOLOXOnnxDetector with exact application settings (conf=0.20)."""
    return YOLOXOnnxDetector(
        model_path=model_path,
        conf_threshold=APP_DETECTOR_CONF_THRESHOLD,
    )


def load_mot_gt_boxes(gt_path: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Load MOT17 GT pedestrian boxes (class 1, mark 1) and distractor boxes per frame."""
    ped_boxes: dict[int, list[list[float]]] = defaultdict(list)
    distractor_boxes: dict[int, list[list[float]]] = defaultdict(list)
    with gt_path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame_idx = int(float(row[0]))
            mark = int(float(row[6]))
            cls_id = int(float(row[7]))
            box = [float(row[2]), float(row[3]), float(row[4]), float(row[5])]
            if cls_id == 1 and mark == 1:
                ped_boxes[frame_idx].append(box)
            elif cls_id in (2, 7, 8, 12):  # static_person, person_on_vehicle, distractor, reflection
                distractor_boxes[frame_idx].append(box)

    ped_arr = {
        k: np.asarray(v, dtype=np.float64) for k, v in ped_boxes.items()
    }
    dist_arr = {
        k: np.asarray(v, dtype=np.float64) for k, v in distractor_boxes.items()
    }
    return ped_arr, dist_arr


def _tlwh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 2] = out[:, 0] + out[:, 2]
    out[:, 3] = out[:, 1] + out[:, 3]
    return out


def compute_detector_gt_metrics(
    dets_by_frame: dict[int, list[Detection]],
    gt_ped_by_frame: dict[int, np.ndarray],
    gt_dist_by_frame: dict[int, np.ndarray],
    num_frames: int,
    conf_floor: float,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Measure greedy IoU recall/precision for person detections (class_id==0) vs MOT17 pedestrian GT."""
    tp = 0
    fp_raw = 0
    fp_filtered = 0
    fn = 0
    ignored_distractor_matches = 0
    total_gt = 0
    total_person_dets = 0

    for frame_idx in range(1, num_frames + 1):
        gt_b = gt_ped_by_frame.get(frame_idx, np.empty((0, 4), dtype=np.float64))
        dist_b = gt_dist_by_frame.get(frame_idx, np.empty((0, 4), dtype=np.float64))
        p_dets = [
            d
            for d in dets_by_frame.get(frame_idx, [])
            if d.class_id == YOLOX_PERSON_CLASS_ID and d.confidence >= conf_floor
        ]
        p_dets.sort(key=lambda d: -d.confidence)

        total_gt += len(gt_b)
        total_person_dets += len(p_dets)

        if len(p_dets) == 0:
            fn += len(gt_b)
            continue

        det_xyxy = np.stack([d.bbox_xyxy for d in p_dets], axis=0)
        matched_det_mask = np.zeros(len(p_dets), dtype=bool)

        if len(gt_b) > 0:
            gt_xyxy = _tlwh_to_xyxy(gt_b)
            ious = compute_iou_matrix(det_xyxy, gt_xyxy)
            matched_gt = np.zeros(len(gt_b), dtype=bool)
            for di in range(len(p_dets)):
                best_gi = int(np.argmax(ious[di]))
                if ious[di, best_gi] >= iou_thresh and not matched_gt[best_gi]:
                    matched_gt[best_gi] = True
                    matched_det_mask[di] = True
                    tp += 1
            fn += int(np.sum(~matched_gt))

        unmatched_idxs = np.flatnonzero(~matched_det_mask)
        fp_raw += len(unmatched_idxs)

        if len(unmatched_idxs) > 0 and len(dist_b) > 0:
            dist_xyxy = _tlwh_to_xyxy(dist_b)
            d_ious = compute_iou_matrix(det_xyxy[unmatched_idxs], dist_xyxy)
            for row_i in range(len(unmatched_idxs)):
                if float(np.max(d_ious[row_i])) >= iou_thresh:
                    ignored_distractor_matches += 1
                else:
                    fp_filtered += 1
        else:
            fp_filtered += len(unmatched_idxs)

    recall = (tp / total_gt) if total_gt > 0 else 0.0
    prec_raw = (tp / total_person_dets) if total_person_dets > 0 else 0.0
    prec_filt = (tp / (tp + fp_filtered)) if (tp + fp_filtered) > 0 else 0.0
    f1_filt = (
        (2 * recall * prec_filt / (recall + prec_filt))
        if (recall + prec_filt) > 0
        else 0.0
    )
    return {
        "conf_floor": conf_floor,
        "iou_thresh": iou_thresh,
        "gt_pedestrian_boxes": total_gt,
        "person_detections": total_person_dets,
        "tp": tp,
        "fn": fn,
        "fp_raw": fp_raw,
        "fp_excl_distractors": fp_filtered,
        "distractor_matches": ignored_distractor_matches,
        "recall_pct": round(recall * 100.0, 2),
        "precision_raw_pct": round(prec_raw * 100.0, 2),
        "precision_excl_distractors_pct": round(prec_filt * 100.0, 2),
        "f1_excl_distractors_pct": round(f1_filt * 100.0, 2),
    }


def scale_detection_to_sequence(
    det: Detection,
    coord_scale: tuple[float, float],
    seq_width: int,
    seq_height: int,
) -> Detection:
    """Scale a frame-pixel Detection into MOT17 sequence/GT coordinates cleanly."""
    sx, sy = coord_scale
    x, y, w, h = det.bbox_tlwh.tolist()
    sx1 = float(np.clip(x * sx, 0.0, float(seq_width)))
    sy1 = float(np.clip(y * sy, 0.0, float(seq_height)))
    sw = float(np.clip(w * sx, 1.0, float(seq_width) - sx1))
    sh = float(np.clip(h * sy, 1.0, float(seq_height) - sy1))
    return Detection(
        bbox_tlwh=np.array([sx1, sy1, sw, sh], dtype=np.float64),
        confidence=float(det.confidence),
        class_id=int(det.class_id),
    )


def run_yolox_detection_stage(
    sequences: list[str],
    detector: YOLOXOnnxDetector,
    cache_path: Path,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
    force_redetect: bool = False,
) -> tuple[dict[str, dict[int, list[Detection]]], dict[str, Any]]:
    """Run (or load cached) YOLOX-Nano detections and separate detection-only metrics."""
    if cache_path.exists() and not force_redetect:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(seq in payload.get("sequences", {}) for seq in sequences):
            dets_map: dict[str, dict[int, list[Detection]]] = {}
            for seq in sequences:
                seq_frames: dict[int, list[Detection]] = {}
                for k_str, raw_list in payload["sequences"][seq]["frames"].items():
                    seq_frames[int(k_str)] = [
                        Detection(
                            bbox_tlwh=np.array(item[:4], dtype=np.float64),
                            confidence=float(item[4]),
                            class_id=int(item[5]),
                        )
                        for item in raw_list
                    ]
                dets_map[seq] = seq_frames
            return dets_map, payload["summary"]

    dets_map = {}
    serializable_seqs: dict[str, Any] = {}
    det_summary: dict[str, Any] = {
        "detector": "YOLOXOnnxDetector",
        "backend": detector.backend_name,
        "model_path": str(detector.model_path),
        "input_size": list(detector.input_size),
        "conf_threshold": detector.conf_threshold,
        "nms_threshold": detector.nms_threshold,
        "target_classes": {str(k): v for k, v in detector.target_classes.items()},
        "sequences": {},
    }

    for seq in sequences:
        meta = load_sequence_meta(seq, labels_dir=labels_dir, videos_dir=videos_dir)
        if not meta.video_path.exists():
            raise FileNotFoundError(f"Video not found for {seq}: {meta.video_path}")

        cap = cv2.VideoCapture(str(meta.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {meta.video_path}")
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        coord_scale = (meta.width / max(vw, 1), meta.height / max(vh, 1))

        seq_frames: dict[int, list[Detection]] = {}
        serialized_frames: dict[str, list[list[float | int]]] = {}
        class_counts: Counter[str] = Counter()
        low_conf_person = 0
        high_conf_person = 0
        det_time_sec = 0.0
        read_frames = 0
        oob_count = 0

        for frame_idx in range(1, meta.length + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                raise RuntimeError(
                    f"Frame alignment error on {seq}: stopped at {frame_idx}/{meta.length}."
                )
            read_frames += 1

            t0 = time.perf_counter()
            raw_dets = detector.detect(frame)
            det_time_sec += time.perf_counter() - t0

            scaled_dets: list[Detection] = []
            serialized_list: list[list[float | int]] = []
            for d in raw_dets:
                sd = scale_detection_to_sequence(d, coord_scale, meta.width, meta.height)
                x, y, w, h = sd.bbox_tlwh.tolist()
                if x < -1e-6 or y < -1e-6 or (x + w) > meta.width + 1e-4 or (y + h) > meta.height + 1e-4:
                    oob_count += 1
                scaled_dets.append(sd)
                serialized_list.append(
                    [float(x), float(y), float(w), float(h), float(sd.confidence), int(sd.class_id)]
                )
                cls_name = TRACKABLE_COCO_CLASSES.get(sd.class_id, f"cls_{sd.class_id}")
                class_counts[cls_name] += 1
                if sd.class_id == YOLOX_PERSON_CLASS_ID:
                    if sd.confidence >= 0.50:
                        high_conf_person += 1
                    else:
                        low_conf_person += 1

            seq_frames[frame_idx] = scaled_dets
            serialized_frames[str(frame_idx)] = serialized_list

        extra_ok, _ = cap.read()
        cap.release()

        gt_ped, gt_dist = load_mot_gt_boxes(meta.gt_path)
        det_eval_020 = compute_detector_gt_metrics(
            seq_frames, gt_ped, gt_dist, meta.length, conf_floor=0.20
        )
        det_eval_050 = compute_detector_gt_metrics(
            seq_frames, gt_ped, gt_dist, meta.length, conf_floor=0.50
        )

        dets_map[seq] = seq_frames
        serializable_seqs[seq] = {"frames": serialized_frames}
        det_summary["sequences"][seq] = {
            "gt_resolution": [meta.width, meta.height],
            "video_resolution": [vw, vh],
            "coord_scale": [round(coord_scale[0], 4), round(coord_scale[1], 4)],
            "seq_length": meta.length,
            "frames_decoded": read_frames,
            "extra_frames_after_seq_length": bool(extra_ok),
            "fps": meta.fps,
            "oob_boxes": oob_count,
            "det_only_time_sec": round(det_time_sec, 3),
            "det_only_fps": round(read_frames / max(det_time_sec, 1e-6), 2),
            "total_detections": int(sum(class_counts.values())),
            "class_counts": dict(sorted(class_counts.items())),
            "person_high_conf_ge_050": high_conf_person,
            "person_low_conf_020_050": low_conf_person,
            "eval_person_conf_020": det_eval_020,
            "eval_person_conf_050": det_eval_050,
        }
        print(
            f"[det] {seq:14s} | frames={read_frames}/{meta.length} | "
            f"detFPS={det_summary['sequences'][seq]['det_only_fps']:6.2f} | "
            f"person(>=0.50={high_conf_person}, [0.20,0.50)={low_conf_person}) | "
            f"non-person={sum(v for k, v in class_counts.items() if k != 'person')} | "
            f"GT recall@0.20={det_eval_020['recall_pct']:.2f}% prec(excl-dist)={det_eval_020['precision_excl_distractors_pct']:.2f}%"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"summary": det_summary, "sequences": serializable_seqs}),
        encoding="utf-8",
    )
    return dets_map, det_summary


def run_tracker_on_yolox_sequence(
    seq_name: str,
    config: TrackerConfig,
    tracker_name: str,
    dets_by_frame: dict[int, list[Detection]],
    output_root: Path,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
    det_only_time_sec: float = 0.0,
) -> dict[str, Any]:
    """Run TrackGuardTracker on precomputed scaled YOLOX detections and emit pedestrian MOT17 outputs."""
    meta = load_sequence_meta(seq_name, labels_dir=labels_dir, videos_dir=videos_dir)
    cmc_estimator = CameraMotionEstimator(config.cmc) if config.cmc.enabled else None
    tracker = TrackGuardTracker(config=config, cmc_estimator=cmc_estimator)

    cap = cv2.VideoCapture(str(meta.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {meta.video_path}")
    vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    coord_scale = (meta.width / max(vw, 1.0), meta.height / max(vh, 1.0))

    out_dir = output_root / "trackers" / tracker_name / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{seq_name}.txt"

    lines: list[str] = []
    cmc_fallbacks = 0
    cmc_frames = 0
    emitted_person_rows = 0
    filtered_non_person_rows = 0

    tracemalloc.start()
    t_start = time.perf_counter()
    tracker_time = 0.0

    for frame_idx in range(1, meta.length + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            tracemalloc.stop()
            raise RuntimeError(f"Video decode error at frame {frame_idx}/{meta.length} on {seq_name}.")

        dets = dets_by_frame.get(frame_idx, [])
        t0 = time.perf_counter()
        active_tracks = tracker.step(
            detections=dets,
            frame_idx=frame_idx,
            frame=frame,
            dt=1.0,
            coord_scale=coord_scale,
            record_diagnostics=config.cmc.enabled,
            frame_dt_sec=1.0 / max(meta.fps, 1.0),
        )
        tracker_time += time.perf_counter() - t0

        if config.cmc.enabled and tracker.frame_diagnostics:
            info = tracker.frame_diagnostics[-1].cmc_info
            if info.get("enabled"):
                cmc_frames += 1
                if info.get("used_fallback"):
                    cmc_fallbacks += 1

        for trk in active_tracks:
            if trk.class_id != YOLOX_PERSON_CLASS_ID:
                filtered_non_person_rows += 1
                continue
            x, y, w, h = trk.bbox_tlwh.tolist()
            lines.append(
                f"{frame_idx},{trk.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{trk.confidence:.4f},-1,-1,-1\n"
            )
            emitted_person_rows += 1

    video_plus_tracker_time = time.perf_counter() - t_start
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cap.release()

    out_bytes = "".join(lines).encode("utf-8")
    out_file.write_bytes(out_bytes)
    output_sha256 = hashlib.sha256(out_bytes).hexdigest()

    combined_det_tracker_sec = det_only_time_sec + tracker_time
    return {
        "sequence": seq_name,
        "tracker_name": tracker_name,
        "frames": meta.length,
        "det_only_time_sec": round(det_only_time_sec, 3),
        "tracker_only_time_sec": round(tracker_time, 3),
        "video_read_plus_tracker_time_sec": round(video_plus_tracker_time, 3),
        "det_plus_tracker_time_sec": round(combined_det_tracker_sec, 3),
        "tracker_only_fps": round(meta.length / max(tracker_time, 1e-6), 2),
        "det_plus_tracker_fps": round(meta.length / max(combined_det_tracker_sec, 1e-6), 2),
        "peak_python_mem_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        "cmc_frames": cmc_frames,
        "cmc_fallbacks": cmc_fallbacks,
        "low_conf_matched": int(tracker.low_conf_stats.get("matched", 0)),
        "low_conf_rejected": int(tracker.low_conf_stats.get("rejected", 0)),
        "emitted_person_rows": emitted_person_rows,
        "filtered_non_person_rows": filtered_non_person_rows,
        "output_sha256": output_sha256,
        "output_file": str(out_file),
    }


def run_trackeval_dev(
    sequences: list[str],
    tracker_names: list[str],
    trackeval_root: Path,
    labels_dir: Path = DEFAULT_LABELS_DIR,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Run official MOTChallenge TrackEval returning HOTA, DetA, AssA, IDF1, MOTA, IDSW, etc."""
    for attr, alias in [("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, attr):
            setattr(np, attr, alias)
    if str(DEFAULT_TRACKEVAL_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_TRACKEVAL_DIR))
    import trackeval  # type: ignore

    seq_info = {
        seq: load_sequence_meta(seq, labels_dir=labels_dir).length for seq in sequences
    }

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg["PRINT_RESULTS"] = False
    eval_cfg["PRINT_CONFIG"] = False
    eval_cfg["TIME_PROGRESS"] = False
    eval_cfg["DISPLAY_LESS_PROGRESS"] = True
    eval_cfg["OUTPUT_SUMMARY"] = True
    eval_cfg["OUTPUT_DETAILED"] = False
    eval_cfg["PLOT_CURVES"] = False

    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg["GT_FOLDER"] = str(labels_dir)
    ds_cfg["TRACKERS_FOLDER"] = str(trackeval_root / "trackers")
    ds_cfg["OUTPUT_FOLDER"] = str(trackeval_root / "results")
    ds_cfg["TRACKERS_TO_EVAL"] = tracker_names
    ds_cfg["CLASSES_TO_EVAL"] = ["pedestrian"]
    ds_cfg["BENCHMARK"] = "MOT17"
    ds_cfg["SPLIT_TO_EVAL"] = "train"
    ds_cfg["SKIP_SPLIT_FOL"] = True
    ds_cfg["PRINT_CONFIG"] = False
    ds_cfg["SEQ_INFO"] = seq_info

    evaluator = trackeval.Evaluator(eval_cfg)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(ds_cfg)]
    metrics_list = [
        trackeval.metrics.HOTA({"METRICS": ["HOTA"], "PRINT_CONFIG": False}),
        trackeval.metrics.CLEAR({"METRICS": ["CLEAR"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"METRICS": ["Identity"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}),
    ]
    raw_res, _ = evaluator.evaluate(dataset_list, metrics_list)

    parsed: dict[str, dict[str, dict[str, float | int]]] = {}
    for t_name in tracker_names:
        parsed[t_name] = {}
        for seq in list(sequences) + ["COMBINED_SEQ"]:
            cls_res = raw_res["MotChallenge2DBox"][t_name][seq]["pedestrian"]
            hota_res = cls_res["HOTA"]
            clr = cls_res["CLEAR"]
            ident = cls_res["Identity"]
            cnt = cls_res["Count"]
            parsed[t_name][seq] = {
                "HOTA": round(float(np.mean(hota_res["HOTA"])) * 100.0, 2),
                "DetA": round(float(np.mean(hota_res["DetA"])) * 100.0, 2),
                "AssA": round(float(np.mean(hota_res["AssA"])) * 100.0, 2),
                "IDF1": round(float(ident["IDF1"]) * 100.0, 2),
                "MOTA": round(float(clr["MOTA"]) * 100.0, 2),
                "IDSW": int(clr["IDSW"]),
                "Frag": int(clr["Frag"]),
                "CLR_FP": int(clr["CLR_FP"]),
                "CLR_FN": int(clr["CLR_FN"]),
                "IDs": int(cnt["IDs"]),
                "GT_IDs": int(cnt["GT_IDs"]),
            }
    return parsed


def verify_live_vs_cached_parity(
    seq_name: str,
    detector: YOLOXOnnxDetector,
    cached_dets: dict[int, list[Detection]],
    config: TrackerConfig,
    cached_sha256: str,
    tmp_root: Path,
) -> dict[str, Any]:
    """Verify running live detector.detect(frame) matches cached detections byte-for-byte."""
    meta = load_sequence_meta(seq_name)
    cap = cv2.VideoCapture(str(meta.video_path))
    vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    coord_scale = (meta.width / max(vw, 1.0), meta.height / max(vh, 1.0))

    live_dets: dict[int, list[Detection]] = {}
    max_bbox_diff = 0.0
    max_conf_diff = 0.0
    count_mismatches = 0

    for frame_idx in range(1, meta.length + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Parity check decode failure on {seq_name} frame {frame_idx}")
        raw = detector.detect(frame)
        scaled = [scale_detection_to_sequence(d, coord_scale, meta.width, meta.height) for d in raw]
        live_dets[frame_idx] = scaled
        c_list = cached_dets.get(frame_idx, [])
        if len(scaled) != len(c_list):
            count_mismatches += 1
        else:
            for d_live, d_cache in zip(scaled, c_list):
                max_bbox_diff = max(
                    max_bbox_diff, float(np.max(np.abs(d_live.bbox_tlwh - d_cache.bbox_tlwh)))
                )
                max_conf_diff = max(max_conf_diff, abs(d_live.confidence - d_cache.confidence))
    cap.release()

    live_stats = run_tracker_on_yolox_sequence(
        seq_name=seq_name,
        config=config,
        tracker_name="_live_parity_check",
        dets_by_frame=live_dets,
        output_root=tmp_root,
    )
    return {
        "sequence": seq_name,
        "count_mismatches": count_mismatches,
        "max_bbox_diff_px": round(max_bbox_diff, 4),
        "max_conf_diff": round(max_conf_diff, 6),
        "cached_sha256": cached_sha256,
        "live_sha256": live_stats["output_sha256"],
        "output_exact_match": cached_sha256 == live_stats["output_sha256"],
    }


def evaluate_yolox_variants(
    variant_names: list[str],
    sequences: list[str],
    out_dir: Path,
    json_name: str = "results.json",
    force_redetect: bool = False,
    verify_reproducibility: bool = False,
) -> dict[str, Any]:
    """Run decoupled YOLOX detection stage + isolated tracker evaluation + TrackEval."""
    validate_dev_sequences(sequences)
    variants: list[tuple[str, TrackerConfig]] = [
        (name, build_experiment_config(name)) for name in variant_names
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    detector = create_app_yolox_detector()
    cache_path = out_dir / "yolox_detections_cache.json"
    dets_by_seq, det_summary = run_yolox_detection_stage(
        sequences=sequences,
        detector=detector,
        cache_path=cache_path,
        force_redetect=force_redetect,
    )

    trackeval_root = out_dir / "trackeval"
    runtime_data: dict[str, dict[str, Any]] = {}
    configs_used: dict[str, Any] = {}

    for t_name, cfg in variants:
        configs_used[t_name] = dataclasses.asdict(cfg)
        runtime_data[t_name] = {}
        for seq in sequences:
            det_sec = det_summary["sequences"][seq]["det_only_time_sec"]
            stats = run_tracker_on_yolox_sequence(
                seq_name=seq,
                config=cfg,
                tracker_name=t_name,
                dets_by_frame=dets_by_seq[seq],
                output_root=trackeval_root,
                det_only_time_sec=det_sec,
            )
            runtime_data[t_name][seq] = stats
            print(
                f"[trk] {t_name:22s} | {seq:14s} | "
                f"trk={stats['tracker_only_time_sec']:5.2f}s ({stats['tracker_only_fps']:6.2f} FPS) | "
                f"det+trk={stats['det_plus_tracker_fps']:6.2f} FPS | "
                f"cmc_fb={stats['cmc_fallbacks']}/{stats['cmc_frames']} | "
                f"low(m={stats['low_conf_matched']},r={stats['low_conf_rejected']}) | "
                f"rows(ped={stats['emitted_person_rows']},non={stats['filtered_non_person_rows']})"
            )

    metrics = run_trackeval_dev(
        sequences=sequences,
        tracker_names=variant_names,
        trackeval_root=trackeval_root,
    )

    for t_name in variant_names:
        tot_frames = sum(runtime_data[t_name][s]["frames"] for s in sequences)
        tot_trk_sec = sum(runtime_data[t_name][s]["tracker_only_time_sec"] for s in sequences)
        tot_det_sec = sum(runtime_data[t_name][s]["det_only_time_sec"] for s in sequences)
        runtime_data[t_name]["COMBINED_SEQ"] = {
            "frames": tot_frames,
            "det_only_time_sec": round(tot_det_sec, 3),
            "tracker_only_time_sec": round(tot_trk_sec, 3),
            "det_only_fps": round(tot_frames / max(tot_det_sec, 1e-6), 2),
            "tracker_only_fps": round(tot_frames / max(tot_trk_sec, 1e-6), 2),
            "det_plus_tracker_fps": round(tot_frames / max(tot_det_sec + tot_trk_sec, 1e-6), 2),
            "peak_python_mem_mb": max(runtime_data[t_name][s]["peak_python_mem_mb"] for s in sequences),
        }

    print("\n=== YOLOX-NANO MOT17 DEV TRACKEVAL RESULTS ===")
    for t_name in variant_names:
        for seq in list(sequences) + ["COMBINED_SEQ"]:
            m = metrics[t_name][seq]
            rt = runtime_data[t_name][seq]
            print(
                f"{t_name:22s} | {seq:14s} | HOTA={m['HOTA']:5.2f} DetA={m['DetA']:5.2f} AssA={m['AssA']:5.2f} | "
                f"IDF1={m['IDF1']:5.2f} MOTA={m['MOTA']:5.2f} | IDSW={m['IDSW']:3d} Frag={m['Frag']:3d} | "
                f"FP={m['CLR_FP']:5d} FN={m['CLR_FN']:5d} | trkFPS={rt['tracker_only_fps']:6.2f} e2eFPS={rt['det_plus_tracker_fps']:6.2f}"
            )

    repro_checks: dict[str, Any] | None = None
    if verify_reproducibility:
        first_name, first_cfg = variants[0]
        repro_checks = {"cached_repeat_exact": {}, "live_vs_cached_parity": {}}
        repeat_root = out_dir / "_repro_tmp"
        for seq in sequences:
            rep = run_tracker_on_yolox_sequence(
                seq_name=seq,
                config=first_cfg,
                tracker_name=f"{first_name}_repeat",
                dets_by_frame=dets_by_seq[seq],
                output_root=repeat_root,
                det_only_time_sec=det_summary["sequences"][seq]["det_only_time_sec"],
            )
            orig_sha = runtime_data[first_name][seq]["output_sha256"]
            repro_checks["cached_repeat_exact"][seq] = orig_sha == rep["output_sha256"]
        repro_checks["live_vs_cached_parity"] = verify_live_vs_cached_parity(
            seq_name=sequences[0],
            detector=detector,
            cached_dets=dets_by_seq[sequences[0]],
            config=first_cfg,
            cached_sha256=runtime_data[first_name][sequences[0]]["output_sha256"],
            tmp_root=repeat_root,
        )
        print(f"\n[repro] cached_repeat_exact={repro_checks['cached_repeat_exact']}")
        print(f"[repro] live_vs_cached_parity={repro_checks['live_vs_cached_parity']}")

    payload: dict[str, Any] = {
        "evaluation_note": (
            "Evaluated using application YOLOX-Nano ONNX (conf=0.20), not MOT17 FRCNN det.txt. "
            "Do not compare these numbers directly with FRCNN metrics as same-detector baselines."
        ),
        "sequences": sequences,
        "presets_registered": EXPERIMENT_PRESET_SPECS,
        "hardware": get_hardware_summary(),
        "detection_summary": det_summary,
        "metrics": metrics,
        "runtime": runtime_data,
        "configs": configs_used,
        "reproducibility_checks": repro_checks,
    }
    out_json = out_dir / json_name
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOX-Nano MOT17 development evaluation harness.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["A_v2_video_baseline"],
        help="Experiment variant names from EXPERIMENT_PRESET_SPECS.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=list(DEV_SEQUENCES),
        help="MOT17 development sequences (strictly 05, 09, 10 only).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for cached detections, TrackEval outputs, and JSON summary.",
    )
    parser.add_argument(
        "--json-name",
        default="yolox_dev_baseline.json",
        help="Output JSON filename under --out-dir.",
    )
    parser.add_argument(
        "--force-redetect",
        action="store_true",
        help="Re-run YOLOX-Nano detector instead of reusing existing cached detections.",
    )
    parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="Run repeat determinism and live-vs-cached parity verification.",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print registered Phase 5 experiment presets and exit.",
    )
    args = parser.parse_args()

    if args.list_presets:
        for name, spec in EXPERIMENT_PRESET_SPECS.items():
            status = "READY" if spec["implemented"] else "PENDING_PHASE_5B"
            print(f"{name:22s} [{status}] -> {spec['description']}")
        return

    evaluate_yolox_variants(
        variant_names=args.variants,
        sequences=args.sequences,
        out_dir=args.out_dir,
        json_name=args.json_name,
        force_redetect=args.force_redetect,
        verify_reproducibility=args.verify_reproducibility,
    )


if __name__ == "__main__":
    main()
