import { useEffect, useState } from "react";
import { TrackJobResponse } from "../types";
import {
  AlertCircleIcon,
  CheckCircleIcon,
  ClockIcon,
  CloseIcon,
  RefreshIcon,
} from "./Icons";

interface ProcessingTrackerProps {
  job: TrackJobResponse | null;
  submittedFilename: string | null;
  errorMsg: string | null;
  onDismissError: () => void;
  onResetJob: () => void;
}

interface StageDef {
  id: string;
  label: string;
  detail: string;
}

const STAGES: StageDef[] = [
  {
    id: "queued",
    label: "Queued",
    detail: "Job accepted & scheduled",
  },
  {
    id: "tracking",
    label: "Detection & Tracking",
    detail: "YOLOX-Nano + CMC + Candidate E",
  },
  {
    id: "encoding",
    label: "Encoding",
    detail: "Browser-safe MP4 rendering",
  },
  {
    id: "done",
    label: "Completed",
    detail: "Trajectories & video ready",
  },
];

function resolveActiveStageIndex(job: TrackJobResponse): number {
  if (job.status === "completed") return 3;
  if (job.status === "queued") return 0;
  if (job.status === "processing") {
    return job.progress >= 96 ? 2 : 1;
  }
  // Failed: map last known progress cleanly
  if (job.progress >= 96) return 2;
  if (job.progress > 0) return 1;
  return 0;
}

export function ProcessingTracker({
  job,
  submittedFilename,
  errorMsg,
  onDismissError,
  onResetJob,
}: ProcessingTrackerProps) {
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  const isActive = job?.status === "queued" || job?.status === "processing";

  useEffect(() => {
    if (!job?.created_at) {
      setElapsedSec(0);
      return;
    }

    const startMs = Date.parse(job.created_at);
    if (!Number.isFinite(startMs)) {
      setElapsedSec(0);
      return;
    }

    const computeElapsed = () => {
      const endMs =
        job.completed_at && Number.isFinite(Date.parse(job.completed_at))
          ? Date.parse(job.completed_at)
          : Date.now();
      return Math.max(0, (endMs - startMs) / 1000);
    };

    setElapsedSec(computeElapsed());
    if (!isActive) return;

    const id = window.setInterval(() => {
      setElapsedSec(computeElapsed());
    }, 250);
    return () => window.clearInterval(id);
  }, [job?.created_at, job?.completed_at, isActive]);

  if (!job && !errorMsg) {
    return null;
  }

  const stageIdx = job ? resolveActiveStageIndex(job) : 0;
  const isFailed = job?.status === "failed";
  const pct = job ? Math.max(0, Math.min(100, job.progress)) : 0;

  return (
    <div className="processing-stack">
      {errorMsg && (
        <div className="alert error" role="alert">
          <AlertCircleIcon size={18} />
          <div className="alert-body">
            <strong>Tracking / Input Error</strong>
            <p>{errorMsg}</p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onDismissError}
            aria-label="Dismiss error message"
          >
            <CloseIcon size={14} />
          </button>
        </div>
      )}

      {job && (job.status !== "completed" || !job.metadata) && (
        <section className={`card processing-card ${isFailed ? "is-failed" : ""}`}>
          <div className="card-header-row">
            <div>
              <div className="file-row">
                <h2>Processing Pipeline</h2>
                <span className="badge badge-neutral mono">Job {job.job_id}</span>
                {submittedFilename && (
                  <span className="badge badge-blue mono">{submittedFilename}</span>
                )}
                <span
                  className={`badge ${
                    isFailed
                      ? "badge-error"
                      : job.status === "queued"
                        ? "badge-warning"
                        : "badge-cyan"
                  }`}
                >
                  {isFailed
                    ? "Failed"
                    : job.status === "queued"
                      ? "Queued"
                      : job.progress >= 96
                        ? "Encoding MP4"
                        : "Processing"}
                </span>
              </div>
              <p className="card-subtitle" style={{ marginTop: 4 }}>
                {job.message}
              </p>
            </div>

            <div className="processing-metrics tabular-nums">
              <span className="processing-pct">{pct}%</span>
              <span className="processing-frames">
                {job.processed_frames} / {job.total_frames || "?"} frames
              </span>
              {job.created_at && (
                <span className="processing-elapsed">
                  <ClockIcon size={13} />
                  <span>{elapsedSec.toFixed(1)}s elapsed</span>
                </span>
              )}
            </div>
          </div>

          <div
            className="progress-track progress-track-lg"
            role="progressbar"
            aria-valuenow={pct}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Video tracking progress"
          >
            <div
              className={`progress-fill ${isActive ? "is-shimmer" : ""} ${
                isFailed ? "is-error" : ""
              }`}
              style={{ width: `${pct}%` }}
            />
          </div>

          <div className="stepper-grid" aria-label="Processing stages">
            {STAGES.map((stage, idx) => {
              const state = isFailed
                ? idx < stageIdx
                  ? "done"
                  : idx === stageIdx
                    ? "failed"
                    : "pending"
                : idx < stageIdx || (job.status === "completed" && idx === 3)
                  ? "done"
                  : idx === stageIdx
                    ? "active"
                    : "pending";

              return (
                <div key={stage.id} className={`stepper-node ${state}`}>
                  <div className="stepper-node-head">
                    <span className="stepper-dot">
                      {state === "done" ? (
                        <CheckCircleIcon size={14} />
                      ) : state === "failed" ? (
                        <AlertCircleIcon size={14} />
                      ) : (
                        <span className="stepper-index tabular-nums">{idx + 1}</span>
                      )}
                    </span>
                    <span className="stepper-title">{stage.label}</span>
                  </div>
                  <p className="stepper-detail">{stage.detail}</p>
                </div>
              );
            })}
          </div>

          {isFailed && (
            <div className="processing-fail-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onResetJob}
              >
                <RefreshIcon size={14} />
                <span>Clear Failed Job &amp; Try Another Clip</span>
              </button>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
