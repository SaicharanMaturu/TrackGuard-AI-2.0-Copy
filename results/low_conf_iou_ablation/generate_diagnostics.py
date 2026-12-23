"""Generate diagnostic breakdowns, side-by-side PNG panels, and short MP4 clips comparing CMC baseline vs low-conf 0.20 + IoU 0.40."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import AssociationConfig, CMCConfig, TrackerConfig
from trackguard.eval.mot17 import load_mot_detections, load_sequence_meta
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.geometry import compute_iou_matrix, tlwh_to_xyxy
from trackguard.tracker.tracker import TrackGuardTracker

OUT_DIR = Path(__file__).resolve().parent / "diagnostics"
BASE_PRED_DIR = Path(__file__).resolve().parent / "trackeval" / "trackers" / "TrackGuard_cmc_baseline" / "data"
EXP_PRED_DIR = Path(__file__).resolve().parent / "trackeval" / "trackers" / "TrackGuard_cmc_low_0.20_iou_0.40" / "data"


def load_gt_all(path: Path):
    act: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    ign: dict[int, list[np.ndarray]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            fr, oid = int(r[0]), int(r[1])
            box = np.array([float(r[2]), float(r[3]), float(r[4]), float(r[5])], dtype=np.float64)
            if int(r[6]) == 1 and int(r[7]) == 1:
                act[fr][oid] = box
            else:
                ign[fr].append(box)
    return act, ign


def load_preds(path: Path) -> dict[int, list[tuple[int, np.ndarray]]]:
    by_f: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if not r:
                continue
            by_f[int(float(r[0]))].append(
                (int(float(r[1])), np.array([float(r[2]), float(r[3]), float(r[4]), float(r[5])], dtype=np.float64))
            )
    return by_f


def collect_low_conf_history(seq_name: str) -> dict[int, list[dict]]:
    meta = load_sequence_meta(seq_name)
    dets_by_f = load_mot_detections(meta.det_path)
    cfg = TrackerConfig(
        association=AssociationConfig(enable_low_conf_pass=True, low_det_confidence=0.20, low_pass_min_iou=0.40),
        cmc=CMCConfig(enabled=True),
    )
    trk = TrackGuardTracker(cfg, cmc_estimator=CameraMotionEstimator(cfg.cmc))
    cap = cv2.VideoCapture(str(meta.video_path))
    vw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cs = (meta.width / vw, meta.height / vh)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for f in range(1, meta.length + 1):
        ok, img = cap.read()
        dets = dets_by_f.get(f, [])
        low_dets = [d for d in dets if 0.20 <= d.confidence < 0.50 and d.bbox_tlwh[2] > 1.0 and d.bbox_tlwh[3] > 1.0]
        trk.step(dets, frame_idx=f, frame=img if ok else None, coord_scale=cs, record_diagnostics=True)
        for tid, didx, _, miou in trk.frame_diagnostics[-1].low_conf_matches:
            d = low_dets[didx]
            by_frame[f].append(
                {
                    "track_id": tid,
                    "conf": round(float(d.confidence), 3),
                    "match_iou": round(float(miou), 3),
                    "bbox": d.bbox_tlwh,
                }
            )
    cap.release()
    return by_frame


def _draw_box(img: np.ndarray, box: np.ndarray, sx: float, sy: float, color: tuple[int, int, int], label: str, thick: int = 2) -> None:
    x1 = int(round(box[0] * sx))
    y1 = int(round(box[1] * sy))
    x2 = int(round((box[0] + box[2]) * sx))
    y2 = int(round((box[1] + box[3]) * sy))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1 - 2)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(img, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def _render_side_by_side_frame(
    raw_img: np.ndarray,
    frame_idx: int,
    sx: float,
    sy: float,
    gt_boxes: dict[int, np.ndarray],
    highlight_gts: set[int],
    base_preds: list[tuple[int, np.ndarray]],
    exp_preds: list[tuple[int, np.ndarray]],
    low_events: list[dict],
    highlight_tracks: set[int],
    title: str,
) -> np.ndarray:
    h, w = raw_img.shape[:2]
    left = raw_img.copy()
    right = raw_img.copy()

    # Draw highlighted GT boxes cleanly in cyan
    for gid in highlight_gts:
        gb = gt_boxes.get(gid)
        if gb is not None:
            _draw_box(left, gb, sx, sy, (255, 255, 0), f"GT:{gid}", thick=1)
            _draw_box(right, gb, sx, sy, (255, 255, 0), f"GT:{gid}", thick=1)

    for pid, pb in base_preds:
        col = (0, 140, 255) if pid in highlight_tracks else (180, 180, 180)
        th = 2 if pid in highlight_tracks else 1
        lbl = f"ID:{pid}" if pid in highlight_tracks else ""
        if not highlight_tracks:
            lbl = f"ID:{pid}"
        _draw_box(left, pb, sx, sy, col, lbl, thick=th)

    low_by_tid = {ev["track_id"]: ev for ev in low_events}
    for pid, pb in exp_preds:
        is_low = pid in low_by_tid
        if is_low:
            col = (255, 0, 255)
            lbl = f"ID:{pid} [LOW c={low_by_tid[pid]['conf']:.2f}]"
            th = 3
        elif pid in highlight_tracks:
            col = (0, 230, 80)
            lbl = f"ID:{pid}"
            th = 2
        else:
            col = (180, 180, 180)
            lbl = ""
            th = 1
        _draw_box(right, pb, sx, sy, col, lbl, thick=th)

    # Header bar
    cv2.rectangle(left, (0, 0), (w, 26), (25, 25, 25), -1)
    cv2.rectangle(right, (0, 0), (w, 26), (25, 25, 25), -1)
    cv2.putText(left, f"CMC Baseline | f={frame_idx} | {title}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(right, f"Low-Conf 0.20 + IoU 0.40 | f={frame_idx} | low_hits={len(low_events)}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 160), 1, cv2.LINE_AA)

    combined = np.hstack([left, right])
    return combined


def build_panel_and_clip(
    seq_name: str,
    low_hist: dict[int, list[dict]],
    f_start: int,
    f_end: int,
    key_frames: list[int],
    highlight_gts: set[int],
    highlight_tracks: set[int],
    title: str,
    panel_name: str,
    clip_name: str | None = None,
) -> None:
    meta = load_sequence_meta(seq_name)
    gt_act, _ = load_gt_all(meta.gt_path)
    base_p = load_preds(BASE_PRED_DIR / f"{seq_name}.txt")
    exp_p = load_preds(EXP_PRED_DIR / f"{seq_name}.txt")

    cap = cv2.VideoCapture(str(meta.video_path))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = vw / meta.width, vh / meta.height

    writer = None
    if clip_name:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(OUT_DIR / clip_name), fourcc, 10.0, (vw * 2, vh))

    panel_rows = []
    target_set = set(key_frames)
    for f in range(1, max(f_end, max(key_frames)) + 1):
        ok, img = cap.read()
        if not ok:
            break
        if f >= f_start and f <= f_end:
            rendered = _render_side_by_side_frame(
                img,
                f,
                sx,
                sy,
                gt_act.get(f, {}),
                highlight_gts,
                base_p.get(f, []),
                exp_p.get(f, []),
                low_hist.get(f, []),
                highlight_tracks,
                title,
            )
            if writer is not None:
                writer.write(rendered)
            if f in target_set:
                panel_rows.append(rendered)

    cap.release()
    if writer is not None:
        writer.release()

    if panel_rows:
        grid = np.vstack(panel_rows)
        # Resize width if huge so PNG stays crisp and easy to inspect
        if grid.shape[1] > 1400:
            scale = 1400.0 / grid.shape[1]
            grid = cv2.resize(grid, (1400, int(round(grid.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT_DIR / panel_name), grid)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    low_05 = collect_low_conf_history("MOT17-05-FRCNN")
    low_09 = collect_low_conf_history("MOT17-09-FRCNN")
    low_10 = collect_low_conf_history("MOT17-10-FRCNN")

    # 1. MOT17-05 improved GT 34 + GT 36 (frames 304..335)
    build_panel_and_clip(
        "MOT17-05-FRCNN",
        low_05,
        f_start=303,
        f_end=336,
        key_frames=[306, 329, 331],
        highlight_gts={34, 36},
        highlight_tracks={11, 19, 20, 24, 25},
        title="MOT17-05 GT34 & GT36",
        panel_name="panel_1_mot17_05_gt34_36.png",
        clip_name="clip_mot17_05_gt34_36_f303_336.mp4",
    )

    # 2. MOT17-09 improved GT 11 + GT 14 (frames 445..470)
    build_panel_and_clip(
        "MOT17-09-FRCNN",
        low_09,
        f_start=445,
        f_end=475,
        key_frames=[450, 455, 456],
        highlight_gts={11, 14},
        highlight_tracks={2, 15, 16},
        title="MOT17-09 GT11 & GT14",
        panel_name="panel_2_mot17_09_gt11_14.png",
        clip_name="clip_mot17_09_gt11_14_f445_475.mp4",
    )

    # 3. MOT17-10 ghost-track background FP Track 28 -> GT 7 flip-flop (frames 228..310)
    build_panel_and_clip(
        "MOT17-10-FRCNN",
        low_10,
        f_start=228,
        f_end=310,
        key_frames=[245, 286, 290, 306],
        highlight_gts={7},
        highlight_tracks={8, 24, 28, 36},
        title="MOT17-10 Track28 FP -> GT7",
        panel_name="panel_3_mot17_10_track28_gt7.png",
        clip_name="clip_mot17_10_track28_gt7_f228_310.mp4",
    )

    # 4. MOT17-10 dense crossing GT 41 + GT 72 partial-recovery/FP (two focused panels)
    build_panel_and_clip(
        "MOT17-10-FRCNN",
        low_10,
        f_start=21,
        f_end=42,
        key_frames=[25, 30, 40],
        highlight_gts={41, 39},
        highlight_tracks={16, 17, 18},
        title="MOT17-10 Crossing GT41",
        panel_name="panel_4_mot17_10_gt41_crossing.png",
        clip_name=None,
    )
    build_panel_and_clip(
        "MOT17-10-FRCNN",
        low_10,
        f_start=585,
        f_end=620,
        key_frames=[589, 592, 616],
        highlight_gts={72},
        highlight_tracks={99, 100, 112, 68},
        title="MOT17-10 GT72 LowConf",
        panel_name="panel_5_mot17_10_gt72_lowconf.png",
        clip_name=None,
    )
    print("Generated panels and clips in", OUT_DIR)


if __name__ == "__main__":
    main()
