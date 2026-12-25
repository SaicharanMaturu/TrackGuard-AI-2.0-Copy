"""Controlled Phase 5D NSA confidence-threshold sensitivity runner.

Evaluates thresholds [0.40, 0.45, 0.50, 0.55, 0.60] plus A6-only reference
using identical cached YOLOX-Nano detections on MOT17-05, MOT17-09, and MOT17-10.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_yolox_dev import (
    DEV_SEQUENCES,
    create_app_yolox_detector,
    run_trackeval_dev,
    run_tracker_on_yolox_sequence,
    run_yolox_detection_stage,
    validate_dev_sequences,
)
from trackguard.config import TrackerConfig
from trackguard.eval.mot17 import get_hardware_summary

THRESHOLDS: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60)
PHASE5A_CACHE = ROOT / "results" / "v2" / "phase5a_yolox_baseline" / "yolox_detections_cache.json"
PHASE5C_JSON = ROOT / "results" / "v2" / "phase5c_low_conf_nsa" / "phase5c_comparison.json"
OUT_DIR = ROOT / "results" / "v2" / "phase5d_nsa_sensitivity"


def build_a6_nsa_config(nsa_conf_threshold: float | None) -> TrackerConfig:
    """Create isolated v2_video_baseline() + A6 config, optionally enabling thresholded NSA."""
    base = TrackerConfig.v2_video_baseline()
    assoc = dataclasses.replace(base.association, stage1a_refuse_thresh=0.65)
    if nsa_conf_threshold is None:
        return dataclasses.replace(base, association=assoc)
    kalman = dataclasses.replace(
        base.kalman,
        use_nsa_conf=True,
        nsa_conf_threshold=float(nsa_conf_threshold),
    )
    return dataclasses.replace(base, association=assoc, kalman=kalman)


def main() -> None:
    sequences = validate_dev_sequences(list(DEV_SEQUENCES))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "yolox_detections_cache.json"
    if not cache_path.exists():
        shutil.copy2(PHASE5A_CACHE, cache_path)

    detector = create_app_yolox_detector()
    dets_by_seq, det_summary = run_yolox_detection_stage(
        sequences=sequences,
        detector=detector,
        cache_path=cache_path,
        force_redetect=False,
    )

    variants: list[tuple[str, float | None, TrackerConfig]] = [
        ("B_a6_only", None, build_a6_nsa_config(None)),
    ] + [
        (f"E_nsa_{int(round(t * 100)):03d}", t, build_a6_nsa_config(t))
        for t in THRESHOLDS
    ]

    trackeval_root = OUT_DIR / "trackeval"
    variant_names = [v[0] for v in variants]
    runtime_data: dict[str, dict[str, Any]] = {}
    configs_used: dict[str, Any] = {}

    for v_name, thresh, cfg in variants:
        configs_used[v_name] = {
            "nsa_conf_threshold": thresh,
            "config": dataclasses.asdict(cfg),
        }
        runtime_data[v_name] = {}
        for seq in sequences:
            det_sec = det_summary["sequences"][seq]["det_only_time_sec"]
            stats = run_tracker_on_yolox_sequence(
                seq_name=seq,
                config=cfg,
                tracker_name=v_name,
                dets_by_frame=dets_by_seq[seq],
                output_root=trackeval_root,
                det_only_time_sec=det_sec,
            )
            runtime_data[v_name][seq] = stats
            print(
                f"[trk] {v_name:14s} | {seq:14s} | "
                f"trk={stats['tracker_only_time_sec']:5.2f}s ({stats['tracker_only_fps']:6.2f} FPS) | "
                f"det+trk={stats['det_plus_tracker_fps']:6.2f} FPS | "
                f"low(m={stats['low_conf_matched']},r={stats['low_conf_rejected']})",
                flush=True,
            )

    metrics = run_trackeval_dev(
        sequences=sequences,
        tracker_names=variant_names,
        trackeval_root=trackeval_root,
    )

    for v_name in variant_names:
        tot_frames = sum(runtime_data[v_name][s]["frames"] for s in sequences)
        tot_trk_sec = sum(runtime_data[v_name][s]["tracker_only_time_sec"] for s in sequences)
        tot_det_sec = sum(runtime_data[v_name][s]["det_only_time_sec"] for s in sequences)
        runtime_data[v_name]["COMBINED_SEQ"] = {
            "frames": tot_frames,
            "det_only_time_sec": round(tot_det_sec, 3),
            "tracker_only_time_sec": round(tot_trk_sec, 3),
            "det_only_fps": round(tot_frames / max(tot_det_sec, 1e-6), 2),
            "tracker_only_fps": round(tot_frames / max(tot_trk_sec, 1e-6), 2),
            "det_plus_tracker_fps": round(tot_frames / max(tot_det_sec + tot_trk_sec, 1e-6), 2),
            "peak_python_mem_mb": max(
                runtime_data[v_name][s]["peak_python_mem_mb"] for s in sequences
            ),
        }

    # Reproducibility & exact parity checks vs Phase 5C + independent repeat run on E_nsa_050
    phase5c_data = json.loads(PHASE5C_JSON.read_text(encoding="utf-8"))
    parity_checks: dict[str, Any] = {
        "b_matches_phase5c_sha256": {},
        "t050_matches_phase5c_sha256": {},
        "repeat_determinism_sha256": {},
    }
    for seq in sequences:
        parity_checks["b_matches_phase5c_sha256"][seq] = (
            runtime_data["B_a6_only"][seq]["output_sha256"]
            == phase5c_data["runtime"]["B_v2_video_a6"][seq]["output_sha256"]
        )
        parity_checks["t050_matches_phase5c_sha256"][seq] = (
            runtime_data["E_nsa_050"][seq]["output_sha256"]
            == phase5c_data["runtime"]["E_v2_video_a6_low_nsa"][seq]["output_sha256"]
        )

    with tempfile.TemporaryDirectory() as td:
        for v_name in ("E_nsa_045", "E_nsa_050", "E_nsa_055"):
            thresh = float(v_name.split("_")[-1]) / 100.0
            rep = run_tracker_on_yolox_sequence(
                seq_name="MOT17-05-FRCNN",
                config=build_a6_nsa_config(thresh),
                tracker_name=f"{v_name}_repeat",
                dets_by_frame=dets_by_seq["MOT17-05-FRCNN"],
                output_root=Path(td),
            )
            parity_checks["repeat_determinism_sha256"][v_name] = (
                rep["output_sha256"] == runtime_data[v_name]["MOT17-05-FRCNN"]["output_sha256"]
            )

    print("\n=== PHASE 5D NSA THRESHOLD SENSITIVITY (YOLOX-NANO DEV) ===", flush=True)
    for v_name in variant_names:
        for seq in list(sequences) + ["COMBINED_SEQ"]:
            m = metrics[v_name][seq]
            rt = runtime_data[v_name][seq]
            print(
                f"{v_name:14s} | {seq:14s} | HOTA={m['HOTA']:5.2f} DetA={m['DetA']:5.2f} AssA={m['AssA']:5.2f} | "
                f"IDF1={m['IDF1']:5.2f} MOTA={m['MOTA']:5.2f} | IDSW={m['IDSW']:3d} Frag={m['Frag']:3d} | "
                f"FP={m['CLR_FP']:4d} FN={m['CLR_FN']:5d} | trkFPS={rt['tracker_only_fps']:5.2f} e2eFPS={rt['det_plus_tracker_fps']:5.2f}",
                flush=True,
            )

    print("\n[parity]", json.dumps(parity_checks), flush=True)

    payload = {
        "evaluation_note": (
            "Phase 5D controlled NSA confidence threshold sensitivity sweep with A6 enabled "
            "and identical cached YOLOX-Nano detections on MOT17-05, 09, 10."
        ),
        "thresholds_tested": list(THRESHOLDS),
        "sequences": sequences,
        "hardware": get_hardware_summary(),
        "metrics": metrics,
        "runtime": runtime_data,
        "configs": configs_used,
        "reproducibility_checks": parity_checks,
    }
    out_json = OUT_DIR / "phase5d_sensitivity.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
