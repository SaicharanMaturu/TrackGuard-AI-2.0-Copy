"""Identify genuine ID switches from MOT17 tracker outputs vs ground truth and save visual evidence."""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.eval.mot17 import load_sequence_meta
from trackguard.tracker.geometry import compute_iou_matrix, tlwh_to_xyxy


def _load_mot_boxes(path: Path, is_gt: bool = False) -> dict[int, list[tuple[int, np.ndarray]]]:
    by_frame: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            obj_id = int(float(row[1]))
            box = np.array([float(row[2]), float(row[3]), float(row[4]), float(row[5])], dtype=np.float64)
            if is_gt:
                consider = int(float(row[6]))
                cls_id = int(float(row[7]))
                if consider != 1 or cls_id != 1:
                    continue
            by_frame[frame].append((obj_id, box))
    return by_frame


def find_id_switches(seq_name: str, tracker_file: Path, iou_thresh: float = 0.5) -> list[dict]:
    meta = load_sequence_meta(seq_name)
    gt_by_frame = _load_mot_boxes(meta.gt_path, is_gt=True)
    pred_by_frame = _load_mot_boxes(tracker_file, is_gt=False)

    last_gt_to_pred: dict[int, tuple[int, int, np.ndarray, np.ndarray]] = {}
    switches: list[dict] = []

    for frame in range(1, meta.length + 1):
        gts = gt_by_frame.get(frame, [])
        preds = pred_by_frame.get(frame, [])
        if not gts or not preds:
            continue

        gt_xyxy = np.stack([tlwh_to_xyxy(b) for _, b in gts], axis=0)
        pr_xyxy = np.stack([tlwh_to_xyxy(b) for _, b in preds], axis=0)
        iou = compute_iou_matrix(gt_xyxy, pr_xyxy)
        cost = np.where(iou >= iou_thresh, 1.0 - iou, 1e6)
        r_ind, c_ind = linear_sum_assignment(cost)

        for r, c in zip(r_ind.tolist(), c_ind.tolist()):
            if cost[r, c] >= 1e5:
                continue
            gt_id, gt_box = gts[r]
            pred_id, pred_box = preds[c]

            if gt_id in last_gt_to_pred:
                prev_pred_id, prev_frame, prev_gt_box, prev_pred_box = last_gt_to_pred[gt_id]
                if prev_pred_id != pred_id:
                    switches.append(
                        {
                            "sequence": seq_name,
                            "gt_id": gt_id,
                            "frame_before": prev_frame,
                            "frame_after": frame,
                            "gap_frames": frame - prev_frame,
                            "old_pred_id": prev_pred_id,
                            "new_pred_id": pred_id,
                            "iou_after": round(float(iou[r, c]), 3),
                            "before_pred_box": prev_pred_box.tolist(),
                            "after_pred_box": pred_box.tolist(),
                            "before_gt_box": prev_gt_box.tolist(),
                            "after_gt_box": gt_box.tolist(),
                        }
                    )
            last_gt_to_pred[gt_id] = (pred_id, frame, gt_box, pred_box)

    return switches


def render_before_after_panel(
    seq_name: str,
    tracker_file: Path,
    sw: dict,
    out_path: Path,
) -> None:
    meta = load_sequence_meta(seq_name)
    pred_by_frame = _load_mot_boxes(tracker_file, is_gt=False)
    gt_by_frame = _load_mot_boxes(meta.gt_path, is_gt=True)

    f_before = sw["frame_before"]
    f_after = sw["frame_after"]

    cap = cv2.VideoCapture(str(meta.video_path))
    vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx = vw / meta.width
    sy = vh / meta.height

    frames_needed = {f_before, f_after}
    captured: dict[int, np.ndarray] = {}
    idx = 1
    while len(captured) < len(frames_needed):
        ok, img = cap.read()
        if not ok:
            break
        if idx in frames_needed:
            captured[idx] = img
        idx += 1
    cap.release()

    panels: list[np.ndarray] = []
    for label, f_num, focus_id in [
        ("BEFORE", f_before, sw["old_pred_id"]),
        ("AFTER", f_after, sw["new_pred_id"]),
    ]:
        img = captured[f_num].copy()
        # Draw all predictions lightly in cyan/gray
        for pid, pbox in pred_by_frame.get(f_num, []):
            x, y, w, h = pbox
            x1, y1 = int(round(x * sx)), int(round(y * sy))
            x2, y2 = int(round((x + w) * sx)), int(round((y + h) * sy))
            if pid == focus_id:
                color = (0, 255, 0) if label == "BEFORE" else (0, 0, 255)
                thick = 3
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
                lbl = f"ID {pid} (GT {sw['gt_id']})"
                font_sc = 0.5 if img.shape[1] <= 700 else 0.6
                (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 2)
                tx = max(4, min(x1, img.shape[1] - tw - 6))
                cv2.putText(
                    img,
                    lbl,
                    (tx, max(54, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_sc,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 180), 1)
                cv2.putText(
                    img,
                    f"ID {pid}",
                    (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )

        # Draw GT box dashed/yellow thin outline for target
        for gid, gbox in gt_by_frame.get(f_num, []):
            if gid == sw["gt_id"]:
                x, y, w, h = gbox
                gx1, gy1 = int(round(x * sx)), int(round(y * sy))
                gx2, gy2 = int(round((x + w) * sx)), int(round((y + h) * sy))
                cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 255), 1)

        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1)
        hdr_sc = 0.45 if img.shape[1] <= 700 else 0.62
        cv2.putText(
            img,
            f"{seq_name} | {label} F{f_num} | GT {sw['gt_id']} -> ID {focus_id}",
            (8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            hdr_sc,
            (255, 255, 255),
            1 if img.shape[1] <= 700 else 2,
            cv2.LINE_AA,
        )
        panels.append(img)

    # Concatenate side by side
    combined = np.hstack(panels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)


def main() -> None:
    cases = [
        ("MOT17-02-FRCNN", ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_baseline_tuning" / "data" / "MOT17-02-FRCNN.txt"),
        ("MOT17-05-FRCNN", ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_baseline_tuning" / "data" / "MOT17-05-FRCNN.txt"),
        ("MOT17-11-FRCNN", ROOT / "data" / "trackeval_outputs" / "trackers" / "TrackGuard_cmc_test" / "data" / "MOT17-11-FRCNN.txt"),
    ]
    for seq, path in cases:
        sw_list = find_id_switches(seq, path)
        print(f"\n=== {seq} ({path.parent.parent.name}): {len(sw_list)} switches ===")
        # Show diverse examples: short-gap (occlusion/swap) and longer-gap (occlusion > max_age)
        for sw in sw_list[:8]:
            print(
                f"  GT={sw['gt_id']:3d} | f_before={sw['frame_before']:4d} (ID {sw['old_pred_id']:3d}) "
                f"-> f_after={sw['frame_after']:4d} (ID {sw['new_pred_id']:3d}) | gap={sw['gap_frames']:3d}"
            )


if __name__ == "__main__":
    main()
