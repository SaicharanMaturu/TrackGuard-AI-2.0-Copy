"""Phase 5E application-level integration comparison for Default (A), B (A6), and E (A6+NSA<0.50).

Exercises the exact FastAPI / process_video() application pipeline (YOLOX-Nano conf=0.20,
browser MP4 encoding, track summary & trajectory history, RAM/CPU speed, and config checks)
without modifying any default preset in TrackerConfig.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.main import MODEL_PATH, app
from trackguard.config import TrackerConfig
from trackguard.detector.yolox_onnx import YOLOXOnnxDetector
from trackguard.eval.mot17 import get_hardware_summary
from trackguard.video.processor import process_video

OUT_DIR = ROOT / "results" / "v2" / "phase5e_app_integration"
SAMPLE_CLIPS: list[tuple[str, Path]] = [
    ("mot17_05_moving_8s", ROOT / "samples" / "mot17_05_moving_8s.mp4"),
    ("mot17_09_static_17_5s", ROOT / "data" / "mot17" / "videos" / "MOT17-09-FRCNN-raw.webm"),
]


def _get_rss_mb() -> float | None:
    try:
        import os
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _build_app_candidates() -> list[tuple[str, TrackerConfig | None]]:
    cand_a = TrackerConfig.v2_video_baseline()
    cand_b = TrackerConfig.v2_video_a6()
    cand_e = TrackerConfig.v2_video()
    return [
        ("A_default_v2_video", cand_a),
        ("B_a6_only", cand_b),
        ("E_a6_low_nsa_050", cand_e),
    ]


def _validate_rendered_mp4(mp4_path: Path, expected_frames: int, expected_wh: tuple[int, int]) -> dict[str, Any]:
    raw_head = mp4_path.read_bytes()[:32]
    has_ftyp = b"ftyp" in raw_head

    cap = cv2.VideoCapture(str(mp4_path))
    opened = cap.isOpened()
    decoded = 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    first_nonzero = False
    while opened:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if decoded == 0 and float(frame.mean()) > 1.0:
            first_nonzero = True
        decoded += 1
    cap.release()

    sha256 = hashlib.sha256(mp4_path.read_bytes()).hexdigest()
    return {
        "exists": mp4_path.exists(),
        "size_bytes": mp4_path.stat().st_size,
        "has_ftyp_header": has_ftyp,
        "cv2_opened": opened,
        "decoded_frames": decoded,
        "expected_frames": expected_frames,
        "frame_count_exact": decoded == expected_frames,
        "resolution": [w, h],
        "resolution_exact": (w, h) == expected_wh,
        "first_frame_non_black": first_nonzero,
        "valid": bool(has_ftyp and opened and decoded == expected_frames and (w, h) == expected_wh and first_nonzero),
        "sha256": sha256,
    }


def _analyze_app_tracks(tracks: list[dict[str, Any]]) -> dict[str, Any]:
    cls_counts = Counter(t.get("class_name", "unknown") for t in tracks)
    hits_list = [int(t["total_hits"]) for t in tracks]
    spans = [int(t["last_seen_frame"]) - int(t["first_seen_frame"]) + 1 for t in tracks]
    short_le3 = sum(1 for h in hits_list if h <= 3)

    gap_events = 0
    gap_frames = 0
    tracks_with_gaps = 0
    completeness_vals: list[float] = []
    for t, span, hits in zip(tracks, spans, hits_list):
        pts = t.get("trajectory", [])
        trk_has_gap = False
        for prev_pt, cur_pt in zip(pts, pts[1:]):
            diff = int(cur_pt["frame"]) - int(prev_pt["frame"])
            if diff > 1:
                gap_events += 1
                gap_frames += diff - 1
                trk_has_gap = True
        if trk_has_gap:
            tracks_with_gaps += 1
        completeness_vals.append(hits / max(span, 1))

    sorted_hits = sorted(hits_list)
    median_hits = sorted_hits[len(sorted_hits) // 2] if sorted_hits else 0
    return {
        "total_confirmed_tracks": len(tracks),
        "class_counts": dict(sorted(cls_counts.items())),
        "short_tracks_le_3_hits": short_le3,
        "total_visible_track_frames": sum(hits_list),
        "mean_hits_per_track": round(sum(hits_list) / max(len(hits_list), 1), 2),
        "median_hits_per_track": median_hits,
        "max_hits": max(hits_list) if hits_list else 0,
        "tracks_with_gaps": tracks_with_gaps,
        "gap_events_gt1_frame": gap_events,
        "total_gap_frames_in_spans": gap_frames,
        "mean_span_completeness_pct": round(100.0 * sum(completeness_vals) / max(len(completeness_vals), 1), 2),
    }


def _verify_fastapi_defaults(detector: YOLOXOnnxDetector) -> dict[str, Any]:
    with TestClient(app) as client:
        h = client.get("/health").json()
        post = client.post("/track/sample/mot17_05_moving_8s.mp4?mode=cmc")
        assert post.status_code == 202
        job_id = post.json()["job_id"]
        import time

        final = None
        for _ in range(180):
            r = client.get(f"/track/{job_id}").json()
            if r["status"] in {"completed", "failed"}:
                final = r
                break
            time.sleep(0.25)
        assert final is not None and final["status"] == "completed", final
    return {
        "health": h,
        "default_sample_job": {
            "job_id": job_id,
            "metadata": final["metadata"],
            "track_stats": _analyze_app_tracks(final["tracks"]),
        },
        "v2_video_preset_default": dataclasses.asdict(TrackerConfig.v2_video()),
        "detector_conf_threshold": detector.conf_threshold,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = YOLOXOnnxDetector(model_path=MODEL_PATH, conf_threshold=0.20)
    default_api_check = _verify_fastapi_defaults(detector)

    candidates = _build_app_candidates()
    results: dict[str, dict[str, Any]] = {}

    for clip_id, clip_path in SAMPLE_CLIPS:
        assert clip_path.exists(), f"Missing clip: {clip_path}"
        results[clip_id] = {}
        for cand_name, cfg_override in candidates:
            out_mp4 = OUT_DIR / f"{clip_id}__{cand_name}.mp4"
            tracemalloc.start()
            res = process_video(
                input_path=clip_path,
                output_path=out_mp4,
                detector=detector,
                use_cmc=True,
                tracker_config=cfg_override,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            meta = res["metadata"]
            mp4_check = _validate_rendered_mp4(
                out_mp4,
                expected_frames=meta["total_frames"],
                expected_wh=(meta["width"], meta["height"]),
            )
            assert mp4_check["valid"], f"Invalid rendered video for {clip_id}/{cand_name}: {mp4_check}"

            # Strict assertion that A6 / NSA flags applied exactly as intended
            if cand_name == "A_default_v2_video":
                assert meta["stage1a_refuse_thresh"] == 0.0
                assert meta["use_nsa_conf"] is False
            elif cand_name == "B_a6_only":
                assert meta["stage1a_refuse_thresh"] == 0.65
                assert meta["use_nsa_conf"] is False
            elif cand_name == "E_a6_low_nsa_050":
                assert meta["stage1a_refuse_thresh"] == 0.65
                assert meta["use_nsa_conf"] is True
                assert meta["nsa_conf_threshold"] == 0.50

            trk_stats = _analyze_app_tracks(res["tracks"])
            entry = {
                "metadata": meta,
                "peak_python_mem_mb": round(peak_bytes / (1024 * 1024), 2),
                "process_rss_mb": _get_rss_mb(),
                "video_validation": mp4_check,
                "track_continuity": trk_stats,
            }
            results[clip_id][cand_name] = entry
            print(
                f"[app] {clip_id:22s} | {cand_name:18s} | "
                f"fps={meta['processing_fps']:5.2f} ({meta['processing_time_sec']:5.2f}s) | "
                f"mem={entry['peak_python_mem_mb']:5.2f}MB | "
                f"trks={trk_stats['total_confirmed_tracks']:2d} short={trk_stats['short_tracks_le_3_hits']:2d} | "
                f"hits={trk_stats['total_visible_track_frames']:4d} gaps={trk_stats['gap_events_gt1_frame']:2d}({trk_stats['total_gap_frames_in_spans']:3d}f) | "
                f"comp={trk_stats['mean_span_completeness_pct']:5.2f}% | "
                f"a6={meta['stage1a_refuse_thresh']} nsa={meta['use_nsa_conf']}({meta['nsa_conf_threshold']})",
                flush=True,
            )

    payload = {
        "note": (
            "Application-level pipeline integration tests (not ground-truth benchmark metrics). "
            "Default presets remain unchanged."
        ),
        "hardware": get_hardware_summary(),
        "default_api_verification": default_api_check,
        "clips": results,
    }
    out_json = OUT_DIR / "phase5e_app_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
