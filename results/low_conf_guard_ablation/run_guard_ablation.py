"""Controlled ablation for Stage 3b low-confidence coasting/recency guard on MOT17-05, 09, 10."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import AssociationConfig, CMCConfig, TrackerConfig
from trackguard.eval.mot17 import (
    DEFAULT_LABELS_DIR,
    DEFAULT_TRACKEVAL_DIR,
    get_hardware_summary,
    load_sequence_meta,
    run_tracker_on_sequence,
)
from trackguard.tracker.cmc import CameraMotionEstimator

DEV_SEQUENCES = ["MOT17-05-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN"]
OUT_DIR = Path(__file__).resolve().parent
TRACKEVAL_OUT = OUT_DIR / "trackeval"

LOW_DET_CONFIDENCE = 0.20
LOW_PASS_MIN_IOU = 0.40

# (name, enable_low_conf_pass, enable_low_conf_guard, max_consecutive, max_age_since_high)
VARIANTS = [
    ("cmc_baseline", False, False, 0, 0),
    ("cmc_unguarded", True, False, 0, 0),
    ("cmc_guard_c2_unlim", True, True, 2, 0),
    ("cmc_guard_c3_unlim", True, True, 3, 0),
    ("cmc_guard_c2_age5", True, True, 2, 5),
    ("cmc_guard_c3_age8", True, True, 3, 8),
]


def _run_trackeval_full(sequences: list[str], tracker_names: list[str]) -> dict[str, dict[str, dict]]:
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
    ds_cfg["TRACKERS_FOLDER"] = str(TRACKEVAL_OUT / "trackers")
    ds_cfg["OUTPUT_FOLDER"] = str(TRACKEVAL_OUT / "results")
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


def main() -> None:
    tracker_names: list[str] = []
    runtime_data: dict[str, dict[str, dict]] = {}
    configs_used: dict[str, dict] = {}

    for label, enable_low, enable_guard, max_consec, max_age_high in VARIANTS:
        t_name = f"TrackGuard_{label}"
        tracker_names.append(t_name)
        assoc_cfg = AssociationConfig(
            enable_low_conf_pass=enable_low,
            low_det_confidence=LOW_DET_CONFIDENCE,
            low_pass_min_iou=LOW_PASS_MIN_IOU,
            enable_low_conf_guard=enable_guard,
            low_pass_max_consecutive=max_consec,
            low_pass_max_age_since_high=max_age_high,
        )
        cfg = TrackerConfig(
            association=assoc_cfg,
            cmc=CMCConfig(enabled=True),
        )
        configs_used[t_name] = dataclasses.asdict(cfg)
        runtime_data[t_name] = {}

        for seq in DEV_SEQUENCES:
            stats = run_tracker_on_sequence(
                seq_name=seq,
                config=cfg,
                tracker_name=t_name,
                cmc_estimator_factory=lambda c: CameraMotionEstimator(c),
                output_root=TRACKEVAL_OUT,
                read_video=True,
                record_diagnostics=True,
            )
            trk_obj = stats.pop("tracker")
            low_stats = dict(trk_obj.low_conf_stats)
            stats["low_conf_stats"] = low_stats
            runtime_data[t_name][seq] = stats
            print(
                f"[run] {t_name:28s} | {seq} | tracker={stats['tracker_only_time_sec']:5.2f}s ({stats['tracker_only_fps']:6.2f} FPS) | "
                f"low_matched={low_stats['matched']:3d}, low_rejected={low_stats['rejected']:3d}, low_created={low_stats['created_tracks']}"
            )

    metrics = _run_trackeval_full(sequences=DEV_SEQUENCES, tracker_names=tracker_names)

    print("\n=== TRACKEVAL RESULTS (CMC, low=0.20, iou=0.40, guard ablation) ===")
    for t_name in tracker_names:
        for seq in DEV_SEQUENCES + ["COMBINED_SEQ"]:
            m = metrics[t_name][seq]
            if seq == "COMBINED_SEQ":
                matched = sum(runtime_data[t_name][s]["low_conf_stats"]["matched"] for s in DEV_SEQUENCES)
                rejected = sum(runtime_data[t_name][s]["low_conf_stats"]["rejected"] for s in DEV_SEQUENCES)
                created = sum(runtime_data[t_name][s]["low_conf_stats"]["created_tracks"] for s in DEV_SEQUENCES)
                fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in DEV_SEQUENCES)
                    / sum(runtime_data[t_name][s]["tracker_only_time_sec"] for s in DEV_SEQUENCES),
                    2,
                )
                tot_fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in DEV_SEQUENCES)
                    / sum(runtime_data[t_name][s]["total_time_sec"] for s in DEV_SEQUENCES),
                    2,
                )
            else:
                ls = runtime_data[t_name][seq]["low_conf_stats"]
                matched, rejected, created = ls["matched"], ls["rejected"], ls["created_tracks"]
                fps = runtime_data[t_name][seq]["tracker_only_fps"]
                tot_fps = runtime_data[t_name][seq]["total_fps"]
            print(
                f"{t_name:28s} | {seq:14s} | HOTA={m['HOTA']:5.2f} | IDF1={m['IDF1']:5.2f} | MOTA={m['MOTA']:5.2f} | "
                f"IDSW={m['IDSW']:3d} | Frag={m['Frag']:3d} | FP={m['CLR_FP']:4d} | FN={m['CLR_FN']:5d} | IDs={m['IDs']:3d} | "
                f"FPS={fps:6.2f} (tot={tot_fps:5.2f}) | low(m={matched:3d},r={rejected:3d},new={created})"
            )

    payload = {
        "sequences": DEV_SEQUENCES,
        "low_det_confidence": LOW_DET_CONFIDENCE,
        "low_pass_min_iou": LOW_PASS_MIN_IOU,
        "hardware": get_hardware_summary(),
        "metrics": metrics,
        "runtime": runtime_data,
        "configs": configs_used,
    }
    out_json = OUT_DIR / "guard_ablation.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_json}")


if __name__ == "__main__":
    main()
