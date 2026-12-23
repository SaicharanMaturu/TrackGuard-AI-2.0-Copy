"""Extract exact diagnostics and before-and-after visual evidence for 3 genuine ID switches."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_id_switches import find_id_switches, render_before_after_panel
from trackguard.config import CMCConfig, TrackerConfig
from trackguard.eval.mot17 import load_mot_detections, load_sequence_meta
from trackguard.tracker.association import build_cost_matrix
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.tracker import TrackGuardTracker


def trace_case(
    seq_name: str,
    use_cmc: bool,
    gt_id: int,
    f_before: int,
    f_after: int,
    tracker_file: Path,
    out_img: Path,
) -> dict:
    sw_list = find_id_switches(seq_name, tracker_file)
    target_sw = None
    for sw in sw_list:
        if sw["gt_id"] == gt_id and sw["frame_before"] == f_before and sw["frame_after"] == f_after:
            target_sw = sw
            break
    if target_sw is None:
        raise RuntimeError(f"Switch not found for {seq_name} GT={gt_id} {f_before}->{f_after}")

    render_before_after_panel(seq_name, tracker_file, target_sw, out_img)

    # Re-run up to f_after to inspect internal association decisions at f_after
    meta = load_sequence_meta(seq_name)
    dets_by_frame = load_mot_detections(meta.det_path)
    cfg = TrackerConfig(cmc=CMCConfig(enabled=use_cmc))
    cmc = CameraMotionEstimator(cfg.cmc) if use_cmc else None
    tracker = TrackGuardTracker(cfg, cmc_estimator=cmc)

    import cv2

    cap = cv2.VideoCapture(str(meta.video_path)) if use_cmc else None
    vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap else meta.width
    vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap else meta.height
    coord_scale = (meta.width / vw, meta.height / vh) if vw > 0 else (1.0, 1.0)

    snapshot: dict = {}
    for f in range(1, f_after + 1):
        img = None
        if cap is not None:
            ok, frame_bgr = cap.read()
            if ok:
                img = frame_bgr
        dets = dets_by_frame.get(f, [])
        if f == f_after:
            # Inspect predicted state of old_pred_id right before association
            old_id = target_sw["old_pred_id"]
            old_trk = next((t for t in tracker.tracks if t.track_id == old_id), None)
            snapshot["old_track_present_before_step"] = old_trk is not None
            if old_trk is not None:
                snapshot["old_track_time_since_update"] = old_trk.time_since_update
                snapshot["old_track_state_before"] = old_trk.state.value
            # Step tracker and inspect diagnostics
            filtered = [
                d for d in dets
                if d.confidence >= cfg.association.min_det_confidence
                and d.bbox_tlwh[2] > 1.0 and d.bbox_tlwh[3] > 1.0
            ]
            # Peek predictions using a dry copy of old_trk if present
            if old_trk is not None:
                pred_mean, _ = tracker.kf.predict(old_trk.mean.copy(), old_trk.cov.copy(), dt=1.0)
                snapshot["old_track_pred_cxcywh"] = [round(float(v), 2) for v in pred_mean[:4]]
        tracker.step(dets, frame_idx=f, frame=img, coord_scale=coord_scale, record_diagnostics=True)
        if f == f_after:
            diag = tracker.frame_diagnostics[-1]
            snapshot["cmc_info"] = diag.cmc_info
            snapshot["confirmed_matches"] = diag.confirmed_matches
            snapshot["tentative_matches"] = diag.tentative_matches
            snapshot["created_track_ids"] = diag.created_track_ids
            snapshot["deleted_track_ids"] = diag.deleted_track_ids
            # Check old_pred_id state after f_after
            old_arch = tracker.archive.get(target_sw["old_pred_id"])
            new_arch = tracker.archive.get(target_sw["new_pred_id"])
            snapshot["old_track_last_frame_after"] = old_arch.last_frame if old_arch else None
            snapshot["old_track_state_after"] = old_arch.state.value if old_arch else None
            snapshot["new_track_first_frame"] = new_arch.first_frame if new_arch else None

    if cap is not None:
        cap.release()

    return {"switch": target_sw, "diagnostics": snapshot, "image": str(out_img)}


def main() -> None:
    out_dir = ROOT / "results" / "id_switches"
    cases = [
        (
            "MOT17-02-FRCNN",
            False,
            62,
            144,
            145,
            ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_baseline_tuning" / "data" / "MOT17-02-FRCNN.txt",
            out_dir / "switch_1_mot17_02_crossing.png",
        ),
        (
            "MOT17-05-FRCNN",
            False,
            117,
            13,
            31,
            ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_baseline_tuning" / "data" / "MOT17-05-FRCNN.txt",
            out_dir / "switch_2_mot17_05_camera_drift.png",
        ),
        (
            "MOT17-11-FRCNN",
            True,
            13,
            32,
            86,
            ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_cmc_test" / "data" / "MOT17-11-FRCNN.txt",
            out_dir / "switch_3_mot17_11_long_occlusion.png",
        ),
    ]
    for args in cases:
        res = trace_case(*args)
        sw = res["switch"]
        diag = res["diagnostics"]
        print(f"\n=== {sw['sequence']} | GT {sw['gt_id']} ({sw['frame_before']} -> {sw['frame_after']}) ===")
        print("Switch:", sw)
        print("Diagnostics:", {k: v for k, v in diag.items() if k != "confirmed_matches"})
        print("Saved image:", res["image"])


if __name__ == "__main__":
    main()
