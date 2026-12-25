"""Non-blocking background job manager for asynchronous video tracking."""

from __future__ import annotations

import json
import logging
import re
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
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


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
        max_stored_jobs: int = 50,
    ) -> None:
        self.detector = detector
        self.storage_dir = storage_dir
        self.uploads_dir = storage_dir / "uploads"
        self.outputs_dir = storage_dir / "outputs"
        self.jobs_dir = storage_dir / "jobs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.max_stored_jobs = max(1, int(max_stored_jobs))

        self._jobs: dict[str, TrackJob] = {}
        self._lock = threading.Lock()
        self._recover_and_cleanup_storage()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trackguard")

    def _job_meta_path(self, job_id: str) -> Path | None:
        if not _SAFE_JOB_ID_RE.fullmatch(job_id):
            return None
        return self.jobs_dir / f"{job_id}.json"

    def _persist_job_locked(self, job: TrackJob) -> None:
        meta_path = self._job_meta_path(job.job_id)
        if meta_path is None:
            return
        record = {
            "job_id": job.job_id,
            "input_path": str(job.input_path),
            "output_path": str(job.output_path),
            "use_cmc": job.use_cmc,
            "status": job.status,
            "progress": job.progress,
            "processed_frames": job.processed_frames,
            "total_frames": job.total_frames,
            "message": job.message,
            "error": job.error,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
            "metadata": job.metadata,
            "tracks": job.tracks,
        }
        tmp_path = meta_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(record), encoding="utf-8")
        tmp_path.replace(meta_path)

    @staticmethod
    def _job_from_record(record: dict[str, Any]) -> TrackJob:
        return TrackJob(
            job_id=str(record["job_id"]),
            input_path=Path(record["input_path"]),
            output_path=Path(record["output_path"]),
            use_cmc=bool(record.get("use_cmc", True)),
            status=str(record.get("status", "failed")),
            progress=int(record.get("progress", 0)),
            processed_frames=int(record.get("processed_frames", 0)),
            total_frames=int(record.get("total_frames", 0)),
            message=str(record.get("message", "")),
            error=record.get("error"),
            created_at=str(record.get("created_at", "")),
            completed_at=record.get("completed_at"),
            metadata=record.get("metadata"),
            tracks=record.get("tracks"),
        )

    def _delete_job_files(self, job: TrackJob) -> None:
        job.input_path.unlink(missing_ok=True)
        job.output_path.unlink(missing_ok=True)
        job.output_path.with_suffix(".raw.mp4").unlink(missing_ok=True)
        meta_path = self._job_meta_path(job.job_id)
        if meta_path is not None:
            meta_path.unlink(missing_ok=True)

    def _prune_old_jobs_locked(self) -> None:
        if len(self._jobs) <= self.max_stored_jobs:
            return
        inactive = sorted(
            (j for j in self._jobs.values() if j.status in {"completed", "failed"}),
            key=lambda j: j.created_at,
        )
        for old_job in inactive:
            if len(self._jobs) <= self.max_stored_jobs:
                break
            self._jobs.pop(old_job.job_id, None)
            self._delete_job_files(old_job)

    def _recover_and_cleanup_storage(self) -> None:
        # Remove leftover raw intermediate transcode files from interrupted runs
        for raw_file in self.outputs_dir.glob("*.raw.mp4"):
            raw_file.unlink(missing_ok=True)
        for tmp_meta in self.jobs_dir.glob("*.json.tmp"):
            tmp_meta.unlink(missing_ok=True)

        with self._lock:
            for meta_file in sorted(self.jobs_dir.glob("*.json")):
                try:
                    record = json.loads(meta_file.read_text(encoding="utf-8"))
                    job = self._job_from_record(record)
                except Exception:
                    logger.warning("Ignoring corrupt job metadata file %s", meta_file)
                    meta_file.unlink(missing_ok=True)
                    continue
                if job.status in {"queued", "processing"}:
                    job.status = "failed"
                    job.error = "Tracking job interrupted by service restart."
                    job.message = "Interrupted by service restart."
                    job.completed_at = datetime.now(timezone.utc).isoformat()
                    job.output_path.unlink(missing_ok=True)
                    job.output_path.with_suffix(".raw.mp4").unlink(missing_ok=True)
                    self._persist_job_locked(job)
                self._jobs[job.job_id] = job
            self._prune_old_jobs_locked()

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
            self._persist_job_locked(job)
            self._prune_old_jobs_locked()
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
            self._persist_job_locked(job)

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
                self._persist_job_locked(job)
                self._prune_old_jobs_locked()
        except VideoValidationError as exc:
            logger.warning("Job %s rejected during validation: %s", job_id, exc)
            job.output_path.with_suffix(".raw.mp4").unlink(missing_ok=True)
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.message = f"Validation failed: {exc}"
                job.completed_at = datetime.now(timezone.utc).isoformat()
                self._persist_job_locked(job)
        except Exception as exc:
            logger.exception("Job %s failed unexpectedly", job_id)
            job.output_path.with_suffix(".raw.mp4").unlink(missing_ok=True)
            with self._lock:
                job.status = "failed"
                job.error = f"Processing failed: {exc}"
                job.message = "Processing failed due to an internal error."
                job.completed_at = datetime.now(timezone.utc).isoformat()
                self._persist_job_locked(job)

    def get_job(self, job_id: str) -> TrackJob | None:
        meta_path = self._job_meta_path(job_id)
        if meta_path is None:
            return None
        with self._lock:
            cached = self._jobs.get(job_id)
            if cached is not None:
                return cached
            if not meta_path.exists():
                return None
            try:
                record = json.loads(meta_path.read_text(encoding="utf-8"))
                restored = self._job_from_record(record)
            except Exception:
                return None
            self._jobs[job_id] = restored
            return restored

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
