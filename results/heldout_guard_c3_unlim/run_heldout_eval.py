"""Frozen held-out evaluation of cmc_guard_c3_unlim vs original CMC baseline on MOT17-04 and MOT17-11."""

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

HELDOUT_SEQUENCES = ["MOT17-04-FRCNN", "MOT17-11-FRCNN"]
OUT_DIR = Path(__file__).resolve().parent
TRACKEVAL_OUT = OUT_DIR / "trackeval"

VARIANTS = [
    (
        "cmc_baseline",
        AssociationConfig(enable_low_conf_pass=False),
    ),
    (
        "cmc_guard_c3_unlim",
        AssociationConfig(
            enable_low_conf_pass=True,
            low_det_confidence=0.20,
            low_pass_min_iou=0.40,
            enable_low_conf_guard=True,
            low_pass_max_consecutive=3,
            low_pass_max_age_since_high=0,
        ),
    ),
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

    for label, assoc_cfg in VARIANTS:
        t_name = f"TrackGuard_{label}"
        tracker_names.append(t_name)
        cfg = TrackerConfig(
            association=assoc_cfg,
            cmc=CMCConfig(enabled=True),
        )
        configs_used[t_name] = dataclasses.asdict(cfg)
        runtime_data[t_name] = {}

        for seq in HELDOUT_SEQUENCES:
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
                f"[run] {t_name:28s} | {seq} | total={stats['total_time_sec']:5.2f}s ({stats['total_fps']:6.2f} FPS) | "
                f"tracker={stats['tracker_only_time_sec']:5.2f}s ({stats['tracker_only_fps']:6.2f} FPS) | "
                f"low_matched={low_stats['matched']:3d}, low_rejected={low_stats['rejected']:3d}, low_created={low_stats['created_tracks']}"
            )

    metrics = _run_trackeval_full(sequences=HELDOUT_SEQUENCES, tracker_names=tracker_names)

    # Verify exact parity with frozen original test_comparison.json CMC baseline
    orig_ref = json.loads((ROOT / "results" / "test_comparison.json").read_text(encoding="utf-8"))
    orig_cmc = orig_ref["metrics"]["TrackGuard_cmc_test"]
    parity_checks = {}
    for seq in HELDOUT_SEQUENCES + ["COMBINED_SEQ"]:
        cur = metrics["TrackGuard_cmc_baseline"][seq]
        ref = orig_cmc[seq]
        parity_checks[seq] = all(
            cur[k] == ref[k] for k in ("HOTA", "IDF1", "MOTA", "IDSW")
        )

    print("\n=== HELD-OUT TRACKEVAL RESULTS (MOT17-04 & MOT17-11) ===")
    for t_name in tracker_names:
        for seq in HELDOUT_SEQUENCES + ["COMBINED_SEQ"]:
            m = metrics[t_name][seq]
            if seq == "COMBINED_SEQ":
                matched = sum(runtime_data[t_name][s]["low_conf_stats"]["matched"] for s in HELDOUT_SEQUENCES)
                rejected = sum(runtime_data[t_name][s]["low_conf_stats"]["rejected"] for s in HELDOUT_SEQUENCES)
                created = sum(runtime_data[t_name][s]["low_conf_stats"]["created_tracks"] for s in HELDOUT_SEQUENCES)
                fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in HELDOUT_SEQUENCES)
                    / sum(runtime_data[t_name][s]["tracker_only_time_sec"] for s in HELDOUT_SEQUENCES),
                    2,
                )
                tot_fps = round(
                    sum(runtime_data[t_name][s]["frames"] for s in HELDOUT_SEQUENCES)
                    / sum(runtime_data[t_name][s]["total_time_sec"] for s in HELDOUT_SEQUENCES),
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

    print("\nOriginal baseline parity vs results/test_comparison.json:", parity_checks)

    payload = {
        "split": "test_heldout",
        "sequences": HELDOUT_SEQUENCES,
        "baseline_parity_with_test_comparison_json": parity_checks,
        "hardware": get_hardware_summary(),
        "metrics": metrics,
        "runtime": runtime_data,
        "configs": configs_used,
    }
    out_json = OUT_DIR / "heldout_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_json}")


if __name__ == "__main__":
    main()
