import React, { useEffect, useMemo, useRef, useState } from "react";
import { TrackJobResponse } from "../types";
import {
  AlertCircleIcon,
  ArrowLeftIcon,
  CheckCircleIcon,
  ClockIcon,
  ColumnsIcon,
  DownloadIcon,
  EyeIcon,
  MaximizeIcon,
  PauseIcon,
  PlayIcon,
  RotateCcwIcon,
} from "./Icons";

interface VideoResultsStageProps {
  apiBase: string;
  job: TrackJobResponse;
  submittedFilename: string | null;
  onReturnToWorkspace: () => void;
}

const SPEED_OPTIONS = [0.5, 1, 1.5, 2] as const;

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  const mm = String(mins).padStart(2, "0");
  const ss = rem.toFixed(1).padStart(4, "0");
  return `${mm}:${ss}`;
}

function formatCompletedAt(iso?: string | null): string | null {
  if (!iso) return null;
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return null;
  return new Date(ts).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function VideoResultsStage({
  apiBase,
  job,
  submittedFilename,
  onReturnToWorkspace,
}: VideoResultsStageProps) {
  const meta = job.metadata;
  const tracks = job.tracks || [];
  const hasOriginalComparison = Boolean(job.original_video_url);

  const [viewMode, setViewMode] = useState<"annotated" | "compare">("annotated");
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(meta?.duration_sec || 0);
  const [videoLoading, setVideoLoading] = useState<boolean>(true);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [downloading, setDownloading] = useState<boolean>(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const annotatedRef = useRef<HTMLVideoElement | null>(null);
  const originalRef = useRef<HTMLVideoElement | null>(null);
  const syncingRef = useRef<boolean>(false);

  const annotatedSrc = job.annotated_video_url
    ? `${apiBase}${job.annotated_video_url}`
    : "";
  const originalSrc = job.original_video_url
    ? `${apiBase}${job.original_video_url}`
    : "";

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(meta?.duration_sec || 0);
    setVideoLoading(true);
    setVideoError(null);
    setCompareError(null);
    setDownloadError(null);
    if (!hasOriginalComparison) {
      setViewMode("annotated");
    }
  }, [job.job_id, meta?.duration_sec, hasOriginalComparison]);

  useEffect(() => {
    if (annotatedRef.current) {
      annotatedRef.current.playbackRate = playbackRate;
    }
    if (originalRef.current) {
      originalRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, viewMode]);

  const categoryCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const t of tracks) {
      const cls = t.class_name || "target";
      counts.set(cls, (counts.get(cls) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [tracks]);

  const totalDetections = useMemo(
    () => tracks.reduce((sum, t) => sum + t.total_hits, 0),
    [tracks]
  );

  const runSyncAction = (fn: () => void) => {
    syncingRef.current = true;
    try {
      fn();
    } finally {
      window.setTimeout(() => {
        syncingRef.current = false;
      }, 60);
    }
  };

  const handleTogglePlay = async () => {
    const primary = annotatedRef.current;
    if (!primary || videoError) return;

    if (primary.paused || primary.ended) {
      if (primary.ended) {
        primary.currentTime = 0;
        if (originalRef.current && viewMode === "compare") {
          originalRef.current.currentTime = 0;
        }
      }
      primary.playbackRate = playbackRate;
      if (originalRef.current && viewMode === "compare") {
        originalRef.current.playbackRate = playbackRate;
        originalRef.current.currentTime = primary.currentTime;
      }
      try {
        await primary.play();
        if (originalRef.current && viewMode === "compare" && !compareError) {
          originalRef.current.play().catch(() => {
            /* Browser may gate secondary clip without mute; secondary is already muted */
          });
        }
        setIsPlaying(true);
      } catch {
        setIsPlaying(false);
      }
    } else {
      runSyncAction(() => {
        primary.pause();
        if (originalRef.current && viewMode === "compare") {
          originalRef.current.pause();
        }
      });
      setIsPlaying(false);
    }
  };

  const handleRestart = async () => {
    const primary = annotatedRef.current;
    if (!primary || videoError) return;
    runSyncAction(() => {
      primary.currentTime = 0;
      if (originalRef.current && viewMode === "compare") {
        originalRef.current.currentTime = 0;
      }
    });
    setCurrentTime(0);
    if (primary.paused) {
      try {
        await primary.play();
        if (originalRef.current && viewMode === "compare" && !compareError) {
          originalRef.current.play().catch(() => {});
        }
        setIsPlaying(true);
      } catch {
        setIsPlaying(false);
      }
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const nextTime = Number(e.target.value);
    setCurrentTime(nextTime);
    runSyncAction(() => {
      if (annotatedRef.current) {
        annotatedRef.current.currentTime = nextTime;
      }
      if (originalRef.current && viewMode === "compare") {
        originalRef.current.currentTime = nextTime;
      }
    });
  };

  const handleSwitchViewMode = (next: "annotated" | "compare") => {
    if (next === viewMode) return;
    const primary = annotatedRef.current;
    const cur = primary ? primary.currentTime : currentTime;
    const shouldPlay = primary ? !primary.paused && !primary.ended : false;
    setViewMode(next);
    if (next === "compare") {
      window.requestAnimationFrame(() => {
        if (originalRef.current) {
          runSyncAction(() => {
            if (!originalRef.current) return;
            originalRef.current.currentTime = cur;
            originalRef.current.playbackRate = playbackRate;
            if (shouldPlay) {
              originalRef.current.play().catch(() => {});
            } else {
              originalRef.current.pause();
            }
          });
        }
      });
    }
  };

  const handleFullscreen = () => {
    const target = stageRef.current || annotatedRef.current;
    if (!target) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (target.requestFullscreen) {
      target.requestFullscreen().catch(() => {});
    }
  };

  const handleDownloadAnnotated = async () => {
    if (!annotatedSrc || downloading) return;
    setDownloading(true);
    setDownloadError(null);
    const modeSuffix = meta?.cmc_enabled ? "cmc" : "no_cmc";
    const filename = `trackguard_${job.job_id}_${modeSuffix}.mp4`;
    try {
      const res = await fetch(annotatedSrc);
      if (!res.ok) {
        throw new Error(`Download failed (HTTP ${res.status})`);
      }
      const blob = await res.blob();
      const blobUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = blobUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : "Failed to download annotated video."
      );
    } finally {
      setDownloading(false);
    }
  };

  if (!meta || job.status !== "completed") {
    return null;
  }

  const completedLabel = formatCompletedAt(job.completed_at);
  const effectiveDuration = Math.max(duration || meta.duration_sec || 0.1, 0.1);

  return (
    <section className="card results-stage-card" ref={stageRef}>
      {/* A. Results Header */}
      <div className="results-header">
        <div className="results-title-block">
          <div className="file-row">
            <span className="badge badge-success">
              <CheckCircleIcon size={13} />
              <span>Completed</span>
            </span>
            <span className="badge badge-neutral mono">Job {job.job_id}</span>
            {submittedFilename && (
              <span className="badge badge-blue mono">{submittedFilename}</span>
            )}
            <span className={`badge ${meta.cmc_enabled ? "badge-cyan" : "badge-neutral"}`}>
              {meta.cmc_enabled
                ? "TrackGuard 2.0 — CMC Enabled"
                : "TrackGuard 2.0 — No CMC"}
            </span>
          </div>

          <h2>Annotated Video Showcase &amp; Comparison</h2>

          <div className="results-submeta tabular-nums">
            <span>Processed in {meta.processing_time_sec}s ({meta.processing_fps} FPS)</span>
            {completedLabel && (
              <>
                <span>&middot;</span>
                <span className="file-row" style={{ gap: 5 }}>
                  <ClockIcon size={13} />
                  <span>Completed {completedLabel}</span>
                </span>
              </>
            )}
          </div>
        </div>

        <div className="results-header-actions">
          {hasOriginalComparison && (
            <div className="segmented-toggle" role="group" aria-label="Video player layout mode">
              <button
                type="button"
                className={`seg-btn ${viewMode === "annotated" ? "active" : ""}`}
                onClick={() => handleSwitchViewMode("annotated")}
              >
                <EyeIcon size={14} />
                <span>Annotated Hero</span>
              </button>
              <button
                type="button"
                className={`seg-btn ${viewMode === "compare" ? "active" : ""}`}
                onClick={() => handleSwitchViewMode("compare")}
              >
                <ColumnsIcon size={14} />
                <span>Side-by-Side Sync</span>
              </button>
            </div>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onReturnToWorkspace}
          >
            <ArrowLeftIcon size={14} />
            <span>Back to Upload</span>
          </button>
        </div>
      </div>

      {/* B & C. Video Player(s) */}
      <div className={`player-stage-grid ${viewMode === "compare" ? "is-compare" : "is-hero"}`}>
        {viewMode === "compare" && hasOriginalComparison && (
          <div className="player-panel">
            <div className="player-panel-bar">
              <span className="player-label">Original Input Clip</span>
              <span className="player-spec mono tabular-nums">
                {meta.width}&times;{meta.height} &middot; {meta.fps} FPS
              </span>
            </div>
            <div className="player-frame-box">
              {compareError ? (
                <div className="player-error-state">
                  <AlertCircleIcon size={20} />
                  <span>Original clip unavailable: {compareError}</span>
                </div>
              ) : (
                <video
                  ref={originalRef}
                  src={originalSrc}
                  muted
                  playsInline
                  preload="metadata"
                  className="stage-video-el"
                  onError={() =>
                    setCompareError("Browser could not decode original input codec.")
                  }
                />
              )}
            </div>
          </div>
        )}

        <div className="player-panel player-panel-primary">
          <div className="player-panel-bar">
            <span className="player-label">
              TrackGuard Annotated Output
              {viewMode === "compare" && <span className="badge badge-blue">Primary</span>}
            </span>
            <span className="player-spec mono tabular-nums">
              {meta.width}&times;{meta.height} &middot; {meta.fps} FPS &middot;{" "}
              {meta.total_tracks} IDs
            </span>
          </div>

          <div className="player-frame-box">
            {videoLoading && !videoError && (
              <div className="player-loading-badge" role="status">
                Loading annotated MP4 stream...
              </div>
            )}

            {videoError ? (
              <div className="player-error-state" role="alert">
                <AlertCircleIcon size={22} />
                <div>
                  <strong>Annotated video playback unavailable</strong>
                  <p>{videoError}</p>
                </div>
              </div>
            ) : (
              <video
                ref={annotatedRef}
                src={annotatedSrc}
                muted
                playsInline
                preload="metadata"
                className="stage-video-el"
                onClick={handleTogglePlay}
                onLoadStart={() => setVideoLoading(true)}
                onCanPlay={() => setVideoLoading(false)}
                onLoadedMetadata={(e) => {
                  const vid = e.currentTarget;
                  if (Number.isFinite(vid.duration) && vid.duration > 0) {
                    setDuration(vid.duration);
                  }
                  setVideoLoading(false);
                }}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  setCurrentTime(t);
                  if (
                    !syncingRef.current &&
                    viewMode === "compare" &&
                    originalRef.current &&
                    !compareError
                  ) {
                    const diff = Math.abs(originalRef.current.currentTime - t);
                    if (diff > 0.18) {
                      runSyncAction(() => {
                        if (originalRef.current) {
                          originalRef.current.currentTime = t;
                        }
                      });
                    }
                  }
                }}
                onPlay={() => {
                  setIsPlaying(true);
                  if (
                    !syncingRef.current &&
                    viewMode === "compare" &&
                    originalRef.current &&
                    !compareError
                  ) {
                    originalRef.current.playbackRate = playbackRate;
                    originalRef.current.play().catch(() => {});
                  }
                }}
                onPause={() => {
                  setIsPlaying(false);
                  if (!syncingRef.current && viewMode === "compare" && originalRef.current) {
                    originalRef.current.pause();
                  }
                }}
                onEnded={() => {
                  setIsPlaying(false);
                  if (originalRef.current) {
                    originalRef.current.pause();
                  }
                }}
                onError={() => {
                  setVideoLoading(false);
                  setVideoError(
                    "Unable to stream or decode the annotated MP4 output in this browser. Try downloading the MP4 below."
                  );
                }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Unified Studio Transport Bar */}
      <div className="transport-bar">
        <div className="transport-left">
          <button
            type="button"
            className="btn btn-sm"
            disabled={!annotatedSrc || Boolean(videoError)}
            onClick={handleTogglePlay}
            aria-label={isPlaying ? "Pause video" : "Play video"}
          >
            {isPlaying ? <PauseIcon size={15} /> : <PlayIcon size={15} />}
            <span>{isPlaying ? "Pause" : "Play"}</span>
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={!annotatedSrc || Boolean(videoError)}
            onClick={handleRestart}
            title="Restart from 00:00"
            aria-label="Restart video"
          >
            <RotateCcwIcon size={14} />
            <span>Restart</span>
          </button>

          <span className="transport-time tabular-nums">
            {formatTime(currentTime)} / {formatTime(duration || meta.duration_sec)}
          </span>
        </div>

        <div className="transport-scrubber-wrap">
          <input
            type="range"
            min={0}
            max={effectiveDuration}
            step={0.01}
            value={Math.min(currentTime, effectiveDuration)}
            disabled={!annotatedSrc || Boolean(videoError)}
            onChange={handleSeek}
            aria-label="Seek video timeline"
            className="transport-scrubber"
          />
        </div>

        <div className="transport-right">
          <div className="speed-group" role="group" aria-label="Playback speed">
            {SPEED_OPTIONS.map((spd) => (
              <button
                key={spd}
                type="button"
                className={`speed-btn tabular-nums ${
                  playbackRate === spd ? "active" : ""
                }`}
                onClick={() => setPlaybackRate(spd)}
              >
                {spd}x
              </button>
            ))}
          </div>

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={handleFullscreen}
            title="Toggle fullscreen"
            aria-label="Toggle fullscreen stage"
          >
            <MaximizeIcon size={14} />
          </button>

          {job.annotated_video_url && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={downloading}
              onClick={handleDownloadAnnotated}
            >
              <DownloadIcon size={14} />
              <span>{downloading ? "Downloading..." : "Download MP4"}</span>
            </button>
          )}
        </div>
      </div>

      {downloadError && (
        <div className="alert error" role="alert" style={{ marginTop: 12, marginBottom: 0 }}>
          <AlertCircleIcon size={16} />
          <div>
            <strong>Annotated MP4 Download Error:</strong> {downloadError}
          </div>
        </div>
      )}

      {/* D. Genuine Clip & Results Metadata Bar */}
      <div className="results-facts-strip tabular-nums">
        <div className="fact-item">
          <span className="fact-k">Total Identities</span>
          <span className="fact-v">{meta.total_tracks}</span>
        </div>
        <div className="fact-item">
          <span className="fact-k">Frames Processed</span>
          <span className="fact-v">
            {job.processed_frames} / {meta.total_frames}
          </span>
        </div>
        <div className="fact-item">
          <span className="fact-k">Clip Duration</span>
          <span className="fact-v">{meta.duration_sec}s</span>
        </div>
        <div className="fact-item">
          <span className="fact-k">Observed Hits</span>
          <span className="fact-v">{totalDetections}</span>
        </div>
        <div className="fact-item fact-item-wide">
          <span className="fact-k">Detected Categories</span>
          <span className="fact-v">
            {categoryCounts.length > 0
              ? categoryCounts.map(([cls, count]) => `${cls} (${count})`).join(" · ")
              : "None"}
          </span>
        </div>
      </div>
    </section>
  );
}
