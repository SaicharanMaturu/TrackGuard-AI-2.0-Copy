"""Shared MOT17 development & held-out evaluation runner for TrackGuard AI 2.0 experiments."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import TrackerConfig
from trackguard.eval.mot17 import (
    DEFAULT_LABELS_DIR,
    DEFAULT_TRACKEVAL_DIR,
    get_hardware_summary,
    load_sequence_meta,
    run_tracker_on_sequence,
)
from trackguard.tracker.cmc import CameraMotionEstimator

DEV_SEQUENCES = ["MOT17-05-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN"]
HELDOUT_SEQUENCES = ["MOT17-04-FRCNN", "MOT17-11-FRCNN"]


def run_trackeval_full(
    sequences: list[str],
    tracker_names: list[str],
    trackeval_root: Path,
) -> dict[str, dict[str, dict]]:
    for attr, alias in [("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, attr):
            setattr(np, attr, alias)
    if str(DEFAULT_TRACKEVAL_DIR) not in sys.path:
        sys.path.insert(0, str(DEFAULT_TRACKEVAL_DIR))
    import trackeval  # type: ignore

    seq_info = {seq: load_sequence_meta(seq).length for seq in sequences}

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg["PRINT_RESULTS"] = False
    eval_cfg["PRINT_CONFIG"] = False
    eval_cfg["TIME_PROGRESS"] = False
    eval_cfg["DISPLAY_LESS_PROGRESS"] = True
    eval_cfg["OUTPUT_SUMMARY"] = True
    eval_cfg["OUTPUT_DETAILED"] = False
    eval_cfg["PLOT_CURVES"] = False

    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg["GT_FOLDER"] = str(DEFAULT_LABELS_DIR)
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

    parsed: dict[str, dict[str, dict]] = {}
    for t_name in tracker_names:
        parsed[t_name] = {}
        for seq in list(sequences) + ["COMBINED_SEQ"]:
            cls_res = raw_res["MotChallenge2DBox"][t_name][seq]["pedestrian"]
            clr = cls_res["CLEAR"]
            ident = cls_res["Identity"]
            cnt = cls_res["Count"]
            parsed[t_name][seq] = {
                "HOTA": round(float(np.mean(cls_res["HOTA"]["HOTA"])) * 100.0, 2),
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


def evaluate_variants(
    variants: list[tuple[str, TrackerConfig]],
    sequences: list[str],
    out_dir: Path,
    json_name: str,
) -> dict:
    trackeval_root = out_dir / "trackeval"
    tracker_names: list[str] = []
    runtime_data: dict[str, dict[str, dict]] = {}
    configs_used: dict[str, dict] = {}

    for t_name, cfg in variants:
        tracker_names.append(t_name)
        configs_used[t_name] = dataclasses.asdict(cfg)
        runtime_data[t_name] = {}
        for seq in sequences:
            stats = run_tracker_on_sequence(
                seq_name=seq,
                config=cfg,
                tracker_name=t_name,
                cmc_estimator_factory=(lambda c: CameraMotionEstimator(c)) if cfg.cmc.enabled else None,
                output_root=trackeval_root,
                read_video=True,
                record_diagnostics=True,
            )
            trk_obj = stats.pop("tracker")
            bwd_count = 0
            if cfg.cmc.enabled and trk_obj is not None:
                bwd_count = sum(
                    1
                    for d in trk_obj.frame_diagnostics
                    if not d.cmc_info.get("used_fallback", False)
                    and d.cmc_info.get("used_backward_flow", True)
                )
            stats["cmc_backward_passes"] = bwd_count
            runtime_data[t_name][seq] = stats
            print(
                f"[run] {t_name:30s} | {seq} | tot={stats['total_time_sec']:5.2f}s ({stats['total_fps']:6.2f} FPS) | "
                f"trk={stats['tracker_only_time_sec']:5.2f}s ({stats['tracker_only_fps']:6.2f} FPS) | "
                f"cmc_fb={stats['cmc_fallbacks']}/{stats['cmc_frames']} bwd={bwd_count}"
            )

    metrics = run_trackeval_full(sequences=sequences, tracker_names=tracker_names, trackeval_root=trackeval_root)

    print(f"\n=== TRACKEVAL RESULTS ({json_name}) ===")
    for t_name in tracker_names:
        for seq in sequences + ["COMBINED_SEQ"]:
            m = metrics[t_name][seq]
            if seq == "COMBINED_SEQ":
                fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in sequences)
                    / sum(runtime_data[t_name][s]["tracker_only_time_sec"] for s in sequences),
                    2,
                )
                tot_fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in sequences)
                    / sum(runtime_data[t_name][s]["total_time_sec"] for s in sequences),
                    2,
                )
            else:
                fps = runtime_data[t_name][seq]["tracker_only_fps"]
                tot_fps = runtime_data[t_name][seq]["total_fps"]
            print(
                f"{t_name:30s} | {seq:14s} | HOTA={m['HOTA']:5.2f} | IDF1={m['IDF1']:5.2f} | MOTA={m['MOTA']:5.2f} | "
                f"IDSW={m['IDSW']:3d} | Frag={m['Frag']:3d} | FP={m['CLR_FP']:5d} | FN={m['CLR_FN']:5d} | "
                f"IDs={m['IDs']:3d} | trkFPS={fps:6.2f} totFPS={tot_fps:6.2f}"
            )

    payload = {
        "sequences": sequences,
        "hardware": get_hardware_summary(),
        "metrics": metrics,
        "runtime": runtime_data,
        "configs": configs_used,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / json_name
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_json}")
    return payload
