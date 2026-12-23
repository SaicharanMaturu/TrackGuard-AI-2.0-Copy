"""MOT17 sequence runner and TrackEval metrics extraction."""

from __future__ import annotations

import configparser
import csv
import os
import platform
import sys
import time
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trackguard.config import TrackerConfig
from trackguard.tracker.geometry import Detection
from trackguard.tracker.tracker import TrackGuardTracker

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_LABELS_DIR = ROOT / "data" / "mot17" / "MOT17Labels" / "train"
DEFAULT_VIDEOS_DIR = ROOT / "data" / "mot17" / "videos"
DEFAULT_TRACKEVAL_DIR = ROOT / "third_party" / "TrackEval"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "trackeval_outputs"


@dataclass(frozen=True)
class SequenceMeta:
    name: str
    base_name: str
    width: int
    height: int
    length: int
    fps: float
    det_path: Path
    gt_path: Path
    video_path: Path


def load_sequence_meta(
    seq_name: str,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
) -> SequenceMeta:
    """Read seqinfo.ini and resolve paths for a MOT17 sequence (e.g. MOT17-02-FRCNN)."""
    seq_dir = labels_dir / seq_name
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    base_name = seq_name.replace("-FRCNN", "").replace("-DPM", "").replace("-SDP", "")
    return SequenceMeta(
        name=seq_name,
        base_name=base_name,
        width=int(s["imWidth"]),
        height=int(s["imHeight"]),
        length=int(s["seqLength"]),
        fps=float(s["frameRate"]),
        det_path=seq_dir / "det" / "det.txt",
        gt_path=seq_dir / "gt" / "gt.txt",
        video_path=videos_dir / f"{base_name}-FRCNN-raw.webm",
    )


def load_mot_detections(det_path: Path) -> dict[int, list[Detection]]:
    """Load MOTChallenge det.txt into frame_idx -> list[Detection]."""
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    with det_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            frame_idx = int(float(row[0]))
            x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            conf = float(row[6]) if len(row) > 6 else 1.0
            by_frame[frame_idx].append(
                Detection(
                    bbox_tlwh=np.array([x, y, w, h], dtype=np.float64),
                    confidence=conf,
                    class_id=1,
                )
            )
    return by_frame


def run_tracker_on_sequence(
    seq_name: str,
    config: TrackerConfig,
    tracker_name: str,
    cmc_estimator_factory=None,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    read_video: bool = True,
    record_diagnostics: bool = False,
) -> dict:
    """Run TrackGuardTracker on one MOT17 sequence and write MOTChallenge output file."""
    meta = load_sequence_meta(seq_name, labels_dir=labels_dir, videos_dir=videos_dir)
    dets_by_frame = load_mot_detections(meta.det_path)

    cmc_estimator = (
        cmc_estimator_factory(config.cmc)
        if (config.cmc.enabled and cmc_estimator_factory is not None)
        else None
    )
    tracker = TrackGuardTracker(config=config, cmc_estimator=cmc_estimator)

    cap = None
    coord_scale = (1.0, 1.0)
    if read_video or config.cmc.enabled:
        if not meta.video_path.exists():
            raise FileNotFoundError(f"Preview video not found: {meta.video_path}")
        cap = cv2.VideoCapture(str(meta.video_path))
        vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if vw > 0 and vh > 0:
            coord_scale = (meta.width / vw, meta.height / vh)

    out_dir = output_root / "trackers" / tracker_name / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{seq_name}.txt"

    lines: list[str] = []
    cmc_fallbacks = 0
    cmc_frames = 0

    tracemalloc.start()
    t_start = time.perf_counter()
    tracker_time = 0.0

    for frame_idx in range(1, meta.length + 1):
        frame = None
        if cap is not None:
            ok, img = cap.read()
            if ok:
                frame = img

        dets = dets_by_frame.get(frame_idx, [])
        t0 = time.perf_counter()
        active_tracks = tracker.step(
            detections=dets,
            frame_idx=frame_idx,
            frame=frame,
            dt=1.0,
            coord_scale=coord_scale,
            record_diagnostics=record_diagnostics or config.cmc.enabled,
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
            x, y, w, h = trk.bbox_tlwh.tolist()
            lines.append(
                f"{frame_idx},{trk.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{trk.confidence:.4f},-1,-1,-1\n"
            )

    total_time = time.perf_counter() - t_start
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if cap is not None:
        cap.release()

    with out_file.open("w", encoding="utf-8") as f:
        f.writelines(lines)

    return {
        "sequence": seq_name,
        "tracker_name": tracker_name,
        "frames": meta.length,
        "total_time_sec": round(total_time, 3),
        "tracker_only_time_sec": round(tracker_time, 3),
        "total_fps": round(meta.length / max(total_time, 1e-6), 2),
        "tracker_only_fps": round(meta.length / max(tracker_time, 1e-6), 2),
        "peak_python_mem_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        "cmc_frames": cmc_frames,
        "cmc_fallbacks": cmc_fallbacks,
        "output_file": str(out_file),
        "coord_scale": coord_scale,
        "tracker": tracker if record_diagnostics else None,
    }


def run_trackeval(
    sequences: list[str],
    tracker_names: list[str],
    labels_dir: Path = DEFAULT_LABELS_DIR,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    trackeval_dir: Path = DEFAULT_TRACKEVAL_DIR,
) -> dict[str, dict[str, dict[str, float]]]:
    """Run official TrackEval on given sequences and return per-tracker, per-seq metrics."""
    # NumPy 2.x compatibility shim for TrackEval without modifying third_party files
    for attr, alias in [("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, attr):
            setattr(np, attr, alias)

    if str(trackeval_dir) not in sys.path:
        sys.path.insert(0, str(trackeval_dir))
    import trackeval  # type: ignore

    seq_info: dict[str, int | None] = {}
    for seq in sequences:
        meta = load_sequence_meta(seq, labels_dir=labels_dir)
        seq_info[seq] = meta.length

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
    ds_cfg["TRACKERS_FOLDER"] = str(output_root / "trackers")
    ds_cfg["OUTPUT_FOLDER"] = str(output_root / "results")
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

    ds_name = "MotChallenge2DBox"
    parsed: dict[str, dict[str, dict[str, float]]] = {}
    for trk_name in tracker_names:
        parsed[trk_name] = {}
        for seq in list(sequences) + ["COMBINED_SEQ"]:
            cls_res = raw_res[ds_name][trk_name][seq]["pedestrian"]
            hota_arr = cls_res["HOTA"]["HOTA"]
            hota = float(np.mean(hota_arr)) * 100.0
            idf1 = float(cls_res["Identity"]["IDF1"]) * 100.0
            mota = float(cls_res["CLEAR"]["MOTA"]) * 100.0
            idsw = int(cls_res["CLEAR"]["IDSW"])
            parsed[trk_name][seq] = {
                "HOTA": round(hota, 2),
                "IDF1": round(idf1, 2),
                "MOTA": round(mota, 2),
                "IDSW": idsw,
            }
    return parsed


def get_hardware_summary() -> dict[str, str | int]:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 0,
    }
