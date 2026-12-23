"""Non-blocking background job manager for asynchronous video tracking."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trackguard.detector.yolox_onnx import YOLOXOnnxDetector
from trackguard.video.processor import VideoValidationError, process_video

logger = logging.getLogger(__name__)


@dataclass
class TrackJob:
    job_id: str
    input_path: Path
    output_path: Path
    use_cmc: bool
    status: str = "queued"
    progress: int = 0
    processed_frames: int = 0
    total_frames: int = 0
    message: str = "Queued for processing"
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: str | None = None
    metadata: dict[str, Any] | None = None
    tracks: list[dict[str, Any]] | None = None


class JobManager:
    """Manages async video processing jobs without blocking FastAPI's event loop."""

    def __init__(
        self,
        detector: YOLOXOnnxDetector,
        storage_dir: Path,
        max_workers: int = 2,
    ) -> None:
        self.detector = detector
        self.uploads_dir = storage_dir / "uploads"
        self.outputs_dir = storage_dir / "outputs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self._jobs: dict[str, TrackJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trackguard")

    def create_job(self, input_path: Path, use_cmc: bool = True, total_frames: int = 0) -> TrackJob:
        job_id = uuid.uuid4().hex[:12]
        output_path = self.outputs_dir / f"{job_id}_annotated.mp4"
        job = TrackJob(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            use_cmc=use_cmc,
            total_frames=total_frames,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_job, job_id)
        return job

    def _update_progress(
        self, job_id: str, progress: int, processed: int, total: int, message: str
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "processing"
            job.progress = progress
            job.processed_frames = processed
            job.total_frames = total
            job.message = message

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "processing"
            job.progress = 1
            job.message = "Initializing detector and tracker..."

        try:
            result = process_video(
                input_path=job.input_path,
                output_path=job.output_path,
                detector=self.detector,
                use_cmc=job.use_cmc,
                progress_callback=lambda pct, cur, tot, msg: self._update_progress(
                    job_id, pct, cur, tot, msg
                ),
            )
            with self._lock:
                job.status = "completed"
                job.progress = 100
                job.processed_frames = result["metadata"]["total_frames"]
                job.total_frames = result["metadata"]["total_frames"]
                job.message = (
                    f"Completed: {result['metadata']['total_tracks']} tracks across "
                    f"{result['metadata']['total_frames']} frames."
                )
                job.metadata = result["metadata"]
                job.tracks = result["tracks"]
                job.completed_at = datetime.now(timezone.utc).isoformat()
        except VideoValidationError as exc:
            logger.warning("Job %s rejected during validation: %s", job_id, exc)
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.message = f"Validation failed: {exc}"
                job.completed_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            logger.exception("Job %s failed unexpectedly", job_id)
            with self._lock:
                job.status = "failed"
                job.error = f"Processing failed: {exc}"
                job.message = "Processing failed due to an internal error."
                job.completed_at = datetime.now(timezone.utc).isoformat()

    def get_job(self, job_id: str) -> TrackJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def serialize_job(self, job: TrackJob) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "processed_frames": job.processed_frames,
            "total_frames": job.total_frames,
            "message": job.message,
            "error": job.error,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
            "original_video_url": f"/track/{job.job_id}/input" if job.input_path.exists() else None,
            "annotated_video_url": None,
            "metadata": None,
            "tracks": None,
        }
        if job.status == "completed":
            payload["annotated_video_url"] = f"/track/{job.job_id}/video"
            payload["metadata"] = job.metadata
            payload["tracks"] = job.tracks
        return payload

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
