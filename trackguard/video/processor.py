"""Video validation, CPU detection+tracking pipeline, and browser-safe MP4 rendering."""

from __future__ import annotations

import dataclasses
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from trackguard.config import TrackerConfig
from trackguard.detector.yolox_onnx import TRACKABLE_COCO_CLASSES, YOLOXOnnxDetector
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.tracker import Track, TrackGuardTracker

logger = logging.getLogger(__name__)

MAX_VIDEO_DURATION_SEC = 20.0
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".m4v"}


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails format, integrity, or duration checks."""


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def _palette_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a track ID."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def validate_video_file(
    video_path: Path, max_duration_sec: float = MAX_VIDEO_DURATION_SEC
) -> VideoMetadata:
    """Validate that the file is a decodable non-empty video <= max_duration_sec."""
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise VideoValidationError("Uploaded file is empty or missing.")

    if video_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported file extension '{video_path.suffix}'. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError("Unable to open video stream: corrupted or unsupported file.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, first_frame = cap.read()
        if not ok or first_frame is None or width <= 0 or height <= 0:
            raise VideoValidationError("Video contains no decodable frames.")

        if not np.isfinite(fps) or fps <= 0.1 or fps > 240.0:
            fps = 25.0

        # Guard against missing/inaccurate container frame count headers
        actual_frames = reported_frames
        if actual_frames <= 0:
            actual_frames = 1
            while cap.read()[0]:
                actual_frames += 1
                if actual_frames / fps > max_duration_sec + 1.0:
                    break

        duration_sec = actual_frames / fps
        if duration_sec > max_duration_sec + 0.25:
            raise VideoValidationError(
                f"Video duration ({duration_sec:.1f}s) exceeds the {max_duration_sec:.0f}s limit."
            )

        return VideoMetadata(
            width=width,
            height=height,
            fps=round(fps, 2),
            frame_count=actual_frames,
            duration_sec=round(duration_sec, 2),
        )
    finally:
        cap.release()


def _draw_annotations(
    frame: np.ndarray,
    active_tracks: list[Track],
    frame_idx: int,
    mode_label: str,
) -> np.ndarray:
    canvas = frame.copy()
    for trk in active_tracks:
        x, y, w, h = trk.bbox_tlwh.tolist()
        x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
        x2, y2 = min(canvas.shape[1] - 1, int(round(x + w))), min(
            canvas.shape[0] - 1, int(round(y + h))
        )
        color = _palette_color(trk.track_id)

        # Draw trailing path (last 20 observations)
        pts = [
            (
                int(round(pt.bbox_tlwh[0] + 0.5 * pt.bbox_tlwh[2])),
                int(round(pt.bbox_tlwh[1] + pt.bbox_tlwh[3])),
            )
            for pt in trk.history[-20:]
        ]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cls_name = TRACKABLE_COCO_CLASSES.get(trk.class_id, "target")
        label = f"ID {trk.track_id} | {cls_name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        by1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, by1), (min(canvas.shape[1] - 1, x1 + tw + 8), by1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, by1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    hud = f"TrackGuard AI [{mode_label}] | Frame {frame_idx} | Active IDs: {len(active_tracks)}"
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 520), 34), (18, 22, 30), -1)
    cv2.putText(
        canvas,
        hud,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 242, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _transcode_browser_mp4(raw_mp4: Path, final_mp4: Path) -> Path:
    """Convert raw MP4 to browser-compatible H.264 MP4 when ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
            raw_mp4.unlink(missing_ok=True)
            return final_mp4
        logger.warning("ffmpeg transcode failed (%s); falling back to OpenCV output.", proc.stderr)
    raw_mp4.replace(final_mp4)
    return final_mp4


def process_video(
    input_path: Path,
    output_path: Path,
    detector: YOLOXOnnxDetector,
    use_cmc: bool = True,
    progress_callback: Callable[[int, int, int, str], None] | None = None,
    tracker_config: TrackerConfig | None = None,
) -> dict:
    """Run full detection + tracking + annotation on a validated video file."""
    meta = validate_video_file(input_path)
    base_v2 = tracker_config if tracker_config is not None else TrackerConfig.v2_video()
    cfg = dataclasses.replace(
        base_v2,
        cmc=dataclasses.replace(base_v2.cmc, enabled=use_cmc),
    )
    cmc = CameraMotionEstimator(cfg.cmc) if use_cmc else None
    tracker = TrackGuardTracker(config=cfg, cmc_estimator=cmc)

    cap = cv2.VideoCapture(str(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = output_path.with_suffix(".raw.mp4")

    # Prefer avc1 locally if ffmpeg isn't installed; else mp4v -> ffmpeg libx264
    ffmpeg_exists = shutil.which("ffmpeg") is not None
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ffmpeg_exists else "avc1"))
    writer = cv2.VideoWriter(str(raw_out), fourcc, meta.fps, (meta.width, meta.height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, (meta.width, meta.height)
        )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter for annotated output.")

    frame_idx = 0
    cmc_fallbacks = 0
    t0 = time.perf_counter()
    mode_label = "2.0 + CMC" if use_cmc else "2.0 No-CMC"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1

            dets = detector.detect(frame)
            active = tracker.step(
                detections=dets,
                frame_idx=frame_idx,
                frame=frame,
                dt=1.0,
                record_diagnostics=use_cmc,
                frame_dt_sec=1.0 / max(meta.fps, 1.0),
            )
            if use_cmc and tracker.frame_diagnostics:
                if tracker.frame_diagnostics[-1].cmc_info.get("used_fallback"):
                    cmc_fallbacks += 1

            annotated = _draw_annotations(frame, active, frame_idx, mode_label)
            writer.write(annotated)

            if progress_callback is not None and (frame_idx == 1 or frame_idx % 5 == 0 or frame_idx == meta.frame_count):
                pct = min(95, max(1, int(round(95.0 * frame_idx / max(meta.frame_count, 1)))))
                progress_callback(
                    pct,
                    frame_idx,
                    max(meta.frame_count, frame_idx),
                    f"Tracking frame {frame_idx}/{max(meta.frame_count, frame_idx)}...",
                )
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        raw_out.unlink(missing_ok=True)
        raise VideoValidationError("Video ended unexpectedly with 0 decoded frames.")

    if progress_callback is not None:
        progress_callback(97, frame_idx, frame_idx, "Finalizing annotated video encoding...")

    final_video = _transcode_browser_mp4(raw_out, output_path)
    elapsed = time.perf_counter() - t0
    tracks_summary = tracker.get_all_tracks_summary(fps=meta.fps)
    for item in tracks_summary:
        item["class_name"] = TRACKABLE_COCO_CLASSES.get(int(item.get("class_id", 0)), "target")

    if progress_callback is not None:
        progress_callback(100, frame_idx, frame_idx, "Tracking complete.")

    return {
        "output_video_path": str(final_video),
        "metadata": {
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "total_frames": frame_idx,
            "duration_sec": round(frame_idx / meta.fps, 2),
            "processing_time_sec": round(elapsed, 2),
            "processing_fps": round(frame_idx / max(elapsed, 1e-6), 2),
            "tracker_mode": cfg.mode_name,
            "cmc_enabled": use_cmc,
            "cmc_fallbacks": cmc_fallbacks,
            "detector_backend": detector.backend_name,
            "total_tracks": len(tracks_summary),
            "stage1a_refuse_thresh": cfg.association.stage1a_refuse_thresh,
            "use_nsa_conf": cfg.kalman.use_nsa_conf,
            "nsa_conf_threshold": cfg.kalman.nsa_conf_threshold,
            "low_conf_matched": int(tracker.low_conf_stats.get("matched", 0)),
            "low_conf_rejected": int(tracker.low_conf_stats.get("rejected", 0)),
        },
        "tracks": tracks_summary,
    }
