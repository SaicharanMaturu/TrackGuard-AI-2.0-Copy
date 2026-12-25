"""FastAPI service exposing /health, /track, and /track/{job_id} endpoints."""

from __future__ import annotations

import logging
import os
import shutil
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.job_manager import JobManager
from trackguard.config import TrackerConfig
from trackguard.detector.yolox_onnx import YOLOXOnnxDetector
from trackguard.video.processor import VideoValidationError, validate_video_file

_V2_VERSION = TrackerConfig.v2_video().version

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("trackguard.api")

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB safety cap
MAX_STORED_JOBS = int(os.getenv("TRACKGUARD_MAX_STORED_JOBS", "50"))
STORAGE_DIR = Path(os.getenv("TRACKGUARD_STORAGE_DIR", str(ROOT / "backend" / "storage")))
SAMPLES_DIR = ROOT / "samples"
MODEL_PATH = Path(os.getenv("TRACKGUARD_MODEL_PATH", str(ROOT / "models" / "yolox_nano.onnx")))


def _init_services(app: FastAPI) -> None:
    if getattr(app.state, "job_manager", None) is not None:
        return
    # Lower detector floor (0.20) lets [0.20, 0.50) detections reach guarded Stage 3b recovery
    # while Stage 1 association and new track creation remain gated at min_det_confidence=0.50.
    detector = YOLOXOnnxDetector(model_path=MODEL_PATH, conf_threshold=0.20)
    app.state.detector = detector
    app.state.job_manager = JobManager(
        detector=detector,
        storage_dir=STORAGE_DIR,
        max_stored_jobs=MAX_STORED_JOBS,
    )
    app.state.ready = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_services(app)
    yield
    jm: JobManager | None = getattr(app.state, "job_manager", None)
    if jm is not None:
        jm.shutdown()
        app.state.job_manager = None
        app.state.ready = False


app = FastAPI(
    title="TrackGuard AI 2.0 API",
    version=_V2_VERSION,
    description="Motion-Aware & Appearance-Preserving Multi-Object Tracking Service (v2.0)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_manager() -> JobManager:
    if getattr(app.state, "job_manager", None) is None:
        _init_services(app)
    return app.state.job_manager


@app.get("/health")
def health() -> dict:
    """Return tracker version and service readiness status."""
    ready = bool(getattr(app.state, "ready", False))
    if not ready:
        _init_services(app)
        ready = True
    detector: YOLOXOnnxDetector = app.state.detector
    return {
        "status": "ready" if ready else "initializing",
        "ready": ready,
        "version": _V2_VERSION,
        "tracker": "TrackGuardTracker",
        "tracker_mode": "v2_video_cmc_appearance_p1_p4_a6_low_nsa",
        "detector": "yolox_nano_onnx",
        "detector_backend": detector.backend_name,
    }


@app.post("/track", status_code=202)
async def create_tracking_job(
    file: UploadFile = File(...),
    mode: str = Form("cmc"),
) -> dict:
    """Upload a video clip (<= 20s) and enqueue asynchronous tracking."""
    jm = _get_manager()
    if mode not in {"cmc", "baseline"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tracking mode '{mode}'. Use 'cmc' or 'baseline'.",
        )

    filename = Path(file.filename or "upload.mp4").name
    suffix = Path(filename).suffix.lower() or ".bin"
    saved_path = jm.uploads_dir / f"{uuid.uuid4().hex[:12]}{suffix}"

    total_bytes = 0
    try:
        with saved_path.open("wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded video exceeds the 100 MB file size limit.",
                    )
                out_f.write(chunk)
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    try:
        meta = await run_in_threadpool(validate_video_file, saved_path)
    except VideoValidationError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = jm.create_job(
        input_path=saved_path,
        use_cmc=(mode == "cmc"),
        total_frames=meta.frame_count,
    )
    return jm.serialize_job(job)


@app.get("/track/{job_id}")
def get_tracking_job(job_id: str) -> dict:
    """Get processing progress and, when complete, annotated video URL and track list."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Tracking job '{job_id}' not found.")
    return jm.serialize_job(job)


@app.get("/track/{job_id}/video")
def get_annotated_video(job_id: str) -> FileResponse:
    """Download/stream the annotated output video for a completed job."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Tracking job '{job_id}' not found.")
    if job.status != "completed" or not job.output_path.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Annotated video is not ready (current status: {job.status}).",
        )
    return FileResponse(
        path=job.output_path,
        media_type="video/mp4",
        filename=f"trackguard_{job_id}.mp4",
    )


@app.get("/track/{job_id}/input")
def get_original_video(job_id: str) -> FileResponse:
    """Serve the uploaded original clip for side-by-side comparison."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None or not job.input_path.exists():
        raise HTTPException(status_code=404, detail=f"Input video for job '{job_id}' not found.")
    ext = job.input_path.suffix.lower()
    media_type = "video/webm" if ext == ".webm" else "video/mp4"
    return FileResponse(path=job.input_path, media_type=media_type)


@app.get("/samples")
def list_samples() -> dict:
    """List bundled public sample clips available for one-click testing."""
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    items = []
    for p in sorted(SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".mp4", ".webm", ".avi", ".mov"}:
            items.append({"name": p.name, "size_bytes": p.stat().st_size})
    return {"samples": items}


@app.post("/track/sample/{sample_name}", status_code=202)
async def track_bundled_sample(sample_name: str, mode: str = "cmc") -> dict:
    """Run tracking on an included public sample clip."""
    jm = _get_manager()
    safe_name = Path(sample_name).name
    src = SAMPLES_DIR / safe_name
    if not src.exists() or not src.is_file():
        raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
    if mode not in {"cmc", "baseline"}:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'.")

    dst = jm.uploads_dir / f"{uuid.uuid4().hex[:12]}_{safe_name}"
    shutil.copy2(src, dst)
    try:
        meta = await run_in_threadpool(validate_video_file, dst)
    except VideoValidationError as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = jm.create_job(input_path=dst, use_cmc=(mode == "cmc"), total_frames=meta.frame_count)
    return jm.serialize_job(job)
