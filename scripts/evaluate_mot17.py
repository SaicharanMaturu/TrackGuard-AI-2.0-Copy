"""CLI script to evaluate Baseline and CMC trackers on MOT17 tuning or test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import CMCConfig, TrackerConfig
from trackguard.eval.mot17 import (
    get_hardware_summary,
    run_trackeval,
    run_tracker_on_sequence,
)
SPLITS = {
    "tuning": ["MOT17-02-FRCNN", "MOT17-05-FRCNN"],
    "test": ["MOT17-04-FRCNN", "MOT17-11-FRCNN"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["tuning", "test"],
        default="tuning",
        help="Which frozen MOT17 split to evaluate (never tune on 'test').",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "cmc", "both"],
        default="baseline",
        help="Which tracker version(s) to evaluate.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save structured JSON evaluation results.",
    )
    args = parser.parse_args()

    sequences = SPLITS[args.split]
    modes = ["baseline", "cmc"] if args.mode == "both" else [args.mode]

    cmc_factory = None
    if "cmc" in modes:
        from trackguard.tracker.cmc import CameraMotionEstimator

        cmc_factory = lambda cfg: CameraMotionEstimator(cfg)

    tracker_names: list[str] = []
    runtime_stats: dict[str, dict[str, dict]] = {}

    for m in modes:
        t_name = f"TrackGuard_{m}_{args.split}"
        tracker_names.append(t_name)
        runtime_stats[t_name] = {}
        cfg = TrackerConfig(cmc=CMCConfig(enabled=(m == "cmc")))
        for seq in sequences:
            stats = run_tracker_on_sequence(
                seq_name=seq,
                config=cfg,
                tracker_name=t_name,
                cmc_estimator_factory=cmc_factory,
                read_video=True,
            )
            stats.pop("tracker", None)
            runtime_stats[t_name][seq] = stats
            print(
                f"[run] {t_name} | {seq}: total={stats['total_time_sec']}s "
                f"({stats['total_fps']} FPS), tracker={stats['tracker_only_time_sec']}s "
                f"({stats['tracker_only_fps']} FPS), cmc_fallbacks={stats['cmc_fallbacks']}/{stats['cmc_frames']}"
            )

    metrics = run_trackeval(sequences=sequences, tracker_names=tracker_names)
    print("\n=== TRACKEVAL RESULTS ===")
    for t_name in tracker_names:
        for seq in sequences + ["COMBINED_SEQ"]:
            m = metrics[t_name][seq]
            print(
                f"{t_name:28s} | {seq:16s} | HOTA={m['HOTA']:6.2f} | IDF1={m['IDF1']:6.2f} | "
                f"MOTA={m['MOTA']:6.2f} | IDSW={m['IDSW']:4d}"
            )

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": args.split,
            "sequences": sequences,
            "hardware": get_hardware_summary(),
            "metrics": metrics,
            "runtime": runtime_stats,
        }
        args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[saved] {args.save_json}")


if __name__ == "__main__":
    main()
