"""Integration tests for video validation, YOLOX detector, and FastAPI endpoints."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app


def _write_synthetic_video(path: Path, num_frames: int, fps: float, size: tuple[int, int] = (160, 120)) -> None:
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(num_frames):
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        cx = 20 + (i * 2) % max(20, w - 40)
        cv2.rectangle(frame, (cx, 30), (cx + 24, 90), (200, 220, 240), -1)
        vw.write(frame)
    vw.release()


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ready"] is True
        assert data["status"] == "ready"
        assert data["version"] == "2.0.0"
        assert data["tracker_mode"] == "v2_video_cmc_appearance_p1_p4"
        assert data["tracker"] == "TrackGuardTracker"
        assert app.state.detector.conf_threshold == 0.20


def test_invalid_video_inputs_return_clear_errors(tmp_path: Path) -> None:
    with TestClient(app) as client:
        # 1. Empty file
        r_empty = client.post(
            "/track", files={"file": ("empty.mp4", b"", "video/mp4")}
        )
        assert r_empty.status_code == 400
        assert "empty" in r_empty.json()["detail"].lower()

        # 2. Unsupported extension
        r_txt = client.post(
            "/track", files={"file": ("notes.txt", b"not a video", "text/plain")}
        )
        assert r_txt.status_code == 400
        assert "unsupported" in r_txt.json()["detail"].lower()

        # 3. Corrupted MP4 bytes
        r_corrupt = client.post(
            "/track", files={"file": ("bad.mp4", b"\x00\x01\x02corruptdata", "video/mp4")}
        )
        assert r_corrupt.status_code == 400

        # 4. Duration > 20 seconds (25s @ 5 FPS = 125 frames)
        long_vid = tmp_path / "too_long.mp4"
        _write_synthetic_video(long_vid, num_frames=125, fps=5.0)
        with long_vid.open("rb") as f:
            r_long = client.post("/track", files={"file": ("too_long.mp4", f, "video/mp4")})
        assert r_long.status_code == 400
        assert "20s" in r_long.json()["detail"]

        # 5. Missing job ID
        r_missing = client.get("/track/doesnotexist")
        assert r_missing.status_code == 404


def test_end_to_end_real_sample_tracking_and_history() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "mot17_05_moving_8s.mp4"
    assert sample_path.exists()

    # Trim first 2 seconds (28 frames) into memory/temp for fast CI test execution
    cap = cv2.VideoCapture(str(sample_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 14.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    short_clip = sample_path.parent / "_ci_test_2s.mp4"
    vw = cv2.VideoWriter(str(short_clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(28):
        ok, frame = cap.read()
        if not ok:
            break
        vw.write(frame)
    cap.release()
    vw.release()

    try:
        with TestClient(app) as client:
            with short_clip.open("rb") as f:
                post_res = client.post(
                    "/track",
                    files={"file": ("clip_2s.mp4", f, "video/mp4")},
                    data={"mode": "cmc"},
                )
            assert post_res.status_code == 202
            job_id = post_res.json()["job_id"]

            final_data = None
            for _ in range(60):
                poll = client.get(f"/track/{job_id}")
                assert poll.status_code == 200
                data = poll.json()
                if data["status"] in {"completed", "failed"}:
                    final_data = data
                    break
                time.sleep(0.25)

            assert final_data is not None
            assert final_data["status"] == "completed", final_data.get("error")
            assert final_data["progress"] == 100
            assert final_data["metadata"]["total_frames"] == 28
            assert final_data["metadata"]["cmc_enabled"] is True
            assert isinstance(final_data["tracks"], list)
            assert len(final_data["tracks"]) >= 1

            first_trk = final_data["tracks"][0]
            assert "track_id" in first_trk
            assert "first_seen_frame" in first_trk
            assert "last_seen_frame" in first_trk
            assert "first_seen_sec" in first_trk
            assert "last_seen_sec" in first_trk
            assert len(first_trk["trajectory"]) >= 2

            vid_res = client.get(f"/track/{job_id}/video")
            assert vid_res.status_code == 200
            assert len(vid_res.content) > 5000

            samples_res = client.get("/samples")
            assert samples_res.status_code == 200
            names = [s["name"] for s in samples_res.json()["samples"]]
            assert "mot17_05_moving_8s.mp4" in names
    finally:
        short_clip.unlink(missing_ok=True)


def test_process_video_uses_v2_video_p1_p4_preset(tmp_path: Path, monkeypatch) -> None:
    import trackguard.video.processor as proc_mod

    clip = tmp_path / "tiny.mp4"
    _write_synthetic_video(clip, num_frames=4, fps=10.0)
    out = tmp_path / "tiny_out.mp4"

    captured_configs: list = []
    real_tracker_cls = proc_mod.TrackGuardTracker

    def _spy_tracker(*args, **kwargs):
        captured_configs.append(kwargs.get("config") if "config" in kwargs else args[0])
        return real_tracker_cls(*args, **kwargs)

    class _DummyDetector:
        backend_name = "dummy"

        def detect(self, frame):
            return []

    monkeypatch.setattr(proc_mod, "TrackGuardTracker", _spy_tracker)
    proc_mod.process_video(clip, out, detector=_DummyDetector(), use_cmc=True)

    assert len(captured_configs) == 1
    cfg = captured_configs[0]
    assert cfg == proc_mod.TrackerConfig.v2_video()
    assert cfg.association.enable_low_conf_pass is True
    assert cfg.association.enable_low_conf_guard is True
    assert cfg.association.dup_init_iou_thresh == 0.38
    assert cfg.association.appearance_recency_sec == 0.0
    assert cfg.association.appearance_pass_a_weight == 0.0
    assert cfg.lifecycle.velocity_damp_after_sec is None
    assert cfg.lifecycle.velocity_damp_tau_sec is None
