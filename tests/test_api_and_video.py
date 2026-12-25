"""Integration tests for video validation, YOLOX detector, and FastAPI endpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.app.main as main_mod
from backend.app.job_manager import JobManager, TrackJob
from backend.app.main import app


@pytest.fixture(autouse=True)
def _isolate_api_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep API tests isolated inside tmp_path so backend/storage remains clean."""
    monkeypatch.setattr(main_mod, "STORAGE_DIR", tmp_path / "api_storage")
    app.state.job_manager = None
    app.state.ready = False
    yield
    jm = getattr(app.state, "job_manager", None)
    if jm is not None:
        jm.shutdown()
    app.state.job_manager = None
    app.state.ready = False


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
        assert data["tracker_mode"] == "v2_video_cmc_appearance_p1_p4_a6_low_nsa"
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
            assert final_data["metadata"]["stage1a_refuse_thresh"] == 0.65
            assert final_data["metadata"]["use_nsa_conf"] is True
            assert final_data["metadata"]["nsa_conf_threshold"] == 0.50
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
    # Promoted Candidate E defaults inside v2_video()
    assert cfg.association.stage1a_refuse_thresh == 0.65
    assert cfg.kalman.use_nsa_conf is True
    assert cfg.kalman.nsa_conf_threshold == 0.50


def test_process_video_accepts_non_default_tracker_config_override(tmp_path: Path, monkeypatch) -> None:
    import trackguard.video.processor as proc_mod

    clip = tmp_path / "tiny_override.mp4"
    _write_synthetic_video(clip, num_frames=4, fps=10.0)
    out_a = tmp_path / "tiny_override_a.mp4"
    out_b = tmp_path / "tiny_override_b.mp4"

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

    # Verify explicit rollback to Baseline A and Candidate B fallback work cleanly
    res_a = proc_mod.process_video(
        clip,
        out_a,
        detector=_DummyDetector(),
        use_cmc=True,
        tracker_config=proc_mod.TrackerConfig.v2_video_baseline(),
    )
    res_b = proc_mod.process_video(
        clip,
        out_b,
        detector=_DummyDetector(),
        use_cmc=True,
        tracker_config=proc_mod.TrackerConfig.v2_video_a6(),
    )

    assert len(captured_configs) == 2
    assert res_a["metadata"]["stage1a_refuse_thresh"] == 0.0
    assert res_a["metadata"]["use_nsa_conf"] is False
    assert res_b["metadata"]["stage1a_refuse_thresh"] == 0.65
    assert res_b["metadata"]["use_nsa_conf"] is False
    # Promoted default Candidate E in v2_video() and FRCNN benchmark presets remain intact
    default_v2_video = proc_mod.TrackerConfig.v2_video()
    assert default_v2_video.association.stage1a_refuse_thresh == 0.65
    assert default_v2_video.kalman.use_nsa_conf is True
    assert default_v2_video.kalman.nsa_conf_threshold == 0.50
    assert proc_mod.TrackerConfig().association.stage1a_refuse_thresh == 0.0
    assert proc_mod.TrackerConfig().kalman.use_nsa_conf is False
    assert proc_mod.TrackerConfig.v2().association.stage1a_refuse_thresh == 0.0
    assert proc_mod.TrackerConfig.v2().kalman.use_nsa_conf is False


def test_docker_build_hygiene_and_gateway_routing() -> None:
    root = Path(__file__).resolve().parent.parent
    dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")
    for required_ignore in ("data/", "results/", "models/", "frontend/node_modules/", ".git/"):
        assert required_ignore in dockerignore

    fe_df = (root / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "package-lock.json" in fe_df
    assert "npm ci" in fe_df
    assert (root / "frontend" / "package-lock.json").exists()

    nginx_conf = (root / "gateway" / "nginx.conf").read_text(encoding="utf-8")
    for route in ("location = /health", "location /track", "location /samples", "location /"):
        assert route in nginx_conf
    assert "proxy_pass http://tracker:8000" in nginx_conf
    assert "proxy_pass http://frontend:80" in nginx_conf

    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"8081:80"' in compose


def test_job_manager_persists_completed_recovers_interrupted_and_cleans_raw(tmp_path: Path) -> None:
    class _DummyDetector:
        backend_name = "dummy"

        def detect(self, frame):
            return []

    jobs_dir = tmp_path / "jobs"
    outputs_dir = tmp_path / "outputs"
    uploads_dir = tmp_path / "uploads"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    done_in = uploads_dir / "done_in.mp4"
    done_out = outputs_dir / "donejob123456_annotated.mp4"
    done_in.write_bytes(b"in")
    done_out.write_bytes(b"out")

    (jobs_dir / "donejob123456.json").write_text(
        json.dumps(
            {
                "job_id": "donejob123456",
                "input_path": str(done_in),
                "output_path": str(done_out),
                "use_cmc": True,
                "status": "completed",
                "progress": 100,
                "processed_frames": 10,
                "total_frames": 10,
                "message": "Completed",
                "error": None,
                "created_at": "2026-12-26T00:00:01+00:00",
                "completed_at": "2026-12-26T00:00:02+00:00",
                "metadata": {"total_tracks": 1, "total_frames": 10},
                "tracks": [{"track_id": 1, "first_seen_frame": 1, "last_seen_frame": 10}],
            }
        ),
        encoding="utf-8",
    )

    interrupted_out = outputs_dir / "deadjob123456_annotated.mp4"
    interrupted_raw = outputs_dir / "deadjob123456_annotated.raw.mp4"
    interrupted_out.write_bytes(b"partial")
    interrupted_raw.write_bytes(b"rawtemp")
    (jobs_dir / "deadjob123456.json").write_text(
        json.dumps(
            {
                "job_id": "deadjob123456",
                "input_path": str(uploads_dir / "dead_in.mp4"),
                "output_path": str(interrupted_out),
                "use_cmc": True,
                "status": "processing",
                "progress": 42,
                "processed_frames": 5,
                "total_frames": 10,
                "message": "Tracking frame 5/10...",
                "error": None,
                "created_at": "2026-12-26T00:00:03+00:00",
                "completed_at": None,
            }
        ),
        encoding="utf-8",
    )

    jm = JobManager(detector=_DummyDetector(), storage_dir=tmp_path)
    try:
        restored = jm.get_job("donejob123456")
        assert restored is not None
        assert restored.status == "completed"
        payload = jm.serialize_job(restored)
        assert payload["annotated_video_url"] == "/track/donejob123456/video"
        assert payload["tracks"] == [{"track_id": 1, "first_seen_frame": 1, "last_seen_frame": 10}]

        interrupted = jm.get_job("deadjob123456")
        assert interrupted is not None
        assert interrupted.status == "failed"
        assert interrupted.error is not None and "interrupted" in interrupted.error.lower()
        assert not interrupted_raw.exists()
        assert not interrupted_out.exists()
        assert jm.get_job("../escape") is None
    finally:
        jm.shutdown()


def test_job_manager_prunes_oldest_jobs_above_limit(tmp_path: Path) -> None:
    class _DummyDetector:
        backend_name = "dummy"

        def detect(self, frame):
            return []

    jm = JobManager(detector=_DummyDetector(), storage_dir=tmp_path, max_stored_jobs=2)
    try:
        with jm._lock:
            for idx in range(3):
                jid = f"job{idx:04d}"
                in_p = jm.uploads_dir / f"{jid}.mp4"
                out_p = jm.outputs_dir / f"{jid}_annotated.mp4"
                in_p.write_bytes(b"in")
                out_p.write_bytes(b"out")
                j = TrackJob(
                    job_id=jid,
                    input_path=in_p,
                    output_path=out_p,
                    use_cmc=True,
                    status="completed",
                    progress=100,
                    created_at=f"2026-12-26T00:00:0{idx}+00:00",
                )
                jm._jobs[jid] = j
                jm._persist_job_locked(j)
            jm._prune_old_jobs_locked()

        assert jm.get_job("job0000") is None
        assert not (jm.uploads_dir / "job0000.mp4").exists()
        assert not (jm.outputs_dir / "job0000_annotated.mp4").exists()
        assert not (jm.jobs_dir / "job0000.json").exists()
        assert jm.get_job("job0001") is not None
        assert jm.get_job("job0002") is not None
    finally:
        jm.shutdown()
