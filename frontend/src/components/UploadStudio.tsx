import React, { useEffect, useRef, useState } from "react";
import {
  HealthConnectionState,
  HealthResponse,
  SampleInfo,
} from "../types";
import {
  AlertCircleIcon,
  AlertTriangleIcon,
  CheckCircleIcon,
  FilmIcon,
  FolderOpenIcon,
  InfoIcon,
  PlayIcon,
  RadarIcon,
  RefreshIcon,
  ShieldCheckIcon,
  SlidersIcon,
  TrashIcon,
  UploadCloudIcon,
  VideoIcon,
} from "./Icons";

const ALLOWED_EXTENSIONS = [".mp4", ".webm", ".avi", ".mov", ".mkv", ".m4v"];
const SUPPORTED_LABELS = ["MP4", "WEBM", "AVI", "MOV", "MKV", "M4V"];
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const MAX_DURATION_SEC = 20.0;
const DURATION_TOLERANCE_SEC = 0.25;

type ValidationStatus =
  | "idle"
  | "checking"
  | "valid"
  | "metadata_unavailable"
  | "error";

interface FileValidationResult {
  status: ValidationStatus;
  blocking: boolean;
  headline: string;
  guidance: string;
  extension: string;
  durationSec: number | null;
  width: number | null;
  height: number | null;
  canPlayPreview: boolean;
}

interface UploadStudioProps {
  health: HealthResponse | null;
  healthState: HealthConnectionState;
  healthError: string | null;
  onRefreshHealth: () => void;
  selectedFile: File | null;
  selectedSample: string | null;
  onSelectFile: (file: File | null) => void;
  onSelectSample: (sampleName: string | null) => void;
  mode: "cmc" | "baseline";
  onChangeMode: (mode: "cmc" | "baseline") => void;
  samples: SampleInfo[];
  samplesLoading: boolean;
  samplesError: string | null;
  onRetrySamples: () => void;
  submitting: boolean;
  isRunning: boolean;
  onStartTracking: () => void;
  onRunSampleImmediate: (sampleName: string) => void;
}

function getFileExtension(filename: string): string {
  const idx = filename.lastIndexOf(".");
  if (idx === -1) return "";
  return filename.slice(idx).toLowerCase();
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function UploadStudio({
  health,
  healthState,
  healthError,
  onRefreshHealth,
  selectedFile,
  selectedSample,
  onSelectFile,
  onSelectSample,
  mode,
  onChangeMode,
  samples,
  samplesLoading,
  samplesError,
  onRetrySamples,
  submitting,
  isRunning,
  onStartTracking,
  onRunSampleImmediate,
}: UploadStudioProps) {
  const [dragActive, setDragActive] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [validation, setValidation] = useState<FileValidationResult>({
    status: "idle",
    blocking: false,
    headline: "",
    guidance: "",
    extension: "",
    durationSec: null,
    width: null,
    height: null,
    canPlayPreview: false,
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      setValidation({
        status: "idle",
        blocking: false,
        headline: "",
        guidance: "",
        extension: "",
        durationSec: null,
        width: null,
        height: null,
        canPlayPreview: false,
      });
      return;
    }

    const ext = getFileExtension(selectedFile.name);
    const extBadge = ext ? ext.slice(1).toUpperCase() : "NO EXT";

    if (selectedFile.size === 0) {
      setPreviewUrl(null);
      setValidation({
        status: "error",
        blocking: true,
        headline: "Empty video file (0 bytes)",
        guidance: "Replace this file with a valid non-empty video clip.",
        extension: extBadge,
        durationSec: null,
        width: null,
        height: null,
        canPlayPreview: false,
      });
      return;
    }

    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      setPreviewUrl(null);
      setValidation({
        status: "error",
        blocking: true,
        headline: `Unsupported file type (${ext || "unknown"})`,
        guidance: `Choose a clip in one of the supported formats: ${SUPPORTED_LABELS.join(", ")}.`,
        extension: extBadge,
        durationSec: null,
        width: null,
        height: null,
        canPlayPreview: false,
      });
      return;
    }

    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      setPreviewUrl(null);
      setValidation({
        status: "error",
        blocking: true,
        headline: `File exceeds the 100 MB limit (${formatBytes(selectedFile.size)})`,
        guidance: "Compress or trim the video clip under 100 MB before uploading.",
        extension: extBadge,
        durationSec: null,
        width: null,
        height: null,
        canPlayPreview: false,
      });
      return;
    }

    let cancelled = false;
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    setValidation({
      status: "checking",
      blocking: false,
      headline: "Inspecting local video metadata...",
      guidance: "Reading duration and dimensions in browser.",
      extension: extBadge,
      durationSec: null,
      width: null,
      height: null,
      canPlayPreview: false,
    });

    const probe = document.createElement("video");
    probe.preload = "metadata";
    probe.muted = true;
    probe.src = objectUrl;

    probe.onloadedmetadata = () => {
      if (cancelled) return;
      const rawDuration = probe.duration;
      const hasDuration = Number.isFinite(rawDuration) && rawDuration > 0;
      const w = probe.videoWidth > 0 ? probe.videoWidth : null;
      const h = probe.videoHeight > 0 ? probe.videoHeight : null;

      if (!hasDuration || w === null || h === null) {
        setValidation({
          status: "metadata_unavailable",
          blocking: false,
          headline: "Partial browser metadata — server validation will verify stream",
          guidance:
            "Browser could not confirm full video dimensions/duration; backend OpenCV validation remains authoritative on upload.",
          extension: extBadge,
          durationSec: hasDuration ? Number(rawDuration.toFixed(2)) : null,
          width: w,
          height: h,
          canPlayPreview: w !== null && h !== null,
        });
        return;
      }

      const roundedDur = Number(rawDuration.toFixed(2));
      if (rawDuration > MAX_DURATION_SEC + DURATION_TOLERANCE_SEC) {
        setValidation({
          status: "error",
          blocking: true,
          headline: `Duration (${roundedDur.toFixed(1)}s) exceeds the 20s limit`,
          guidance: "Trim the clip to 20 seconds or less and replace the file.",
          extension: extBadge,
          durationSec: roundedDur,
          width: w,
          height: h,
          canPlayPreview: true,
        });
        return;
      }

      setValidation({
        status: "valid",
        blocking: false,
        headline: "Validated locally and ready for tracking",
        guidance: `${w}x${h} resolution, ${roundedDur.toFixed(2)}s clip duration (backend confirms final OpenCV decode).`,
        extension: extBadge,
        durationSec: roundedDur,
        width: w,
        height: h,
        canPlayPreview: true,
      });
    };

    probe.onerror = () => {
      if (cancelled) return;
      setValidation({
        status: "metadata_unavailable",
        blocking: false,
        headline: "Browser preview/metadata unavailable for this codec",
        guidance:
          "Containers like AVI/MKV or non-web codecs may not decode in Chrome; backend OpenCV validation will verify integrity and <= 20s duration on submit.",
        extension: extBadge,
        durationSec: null,
        width: null,
        height: null,
        canPlayPreview: false,
      });
    };

    return () => {
      cancelled = true;
      probe.src = "";
      URL.revokeObjectURL(objectUrl);
    };
  }, [selectedFile]);

  const busy = submitting || isRunning;

  const openFilePicker = () => {
    if (busy) return;
    fileInputRef.current?.click();
  };

  const handleIncomingFile = (file: File | null) => {
    if (!file || busy) return;
    onSelectSample(null);
    onSelectFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (busy) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleIncomingFile(e.dataTransfer.files[0]);
    }
  };

  const handleDropzoneKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openFilePicker();
    }
  };

  const activeSampleObj = selectedSample
    ? samples.find((s) => s.name === selectedSample) || null
    : null;

  const hasValidFile = Boolean(selectedFile && !validation.blocking);
  const canLaunch = !busy && (hasValidFile || Boolean(selectedSample));

  const connectionLabel =
    healthState === "connected"
      ? `API Online (${health?.detector_backend || "ready"})`
      : healthState === "connecting"
        ? "Connecting to /health..."
        : "Backend Disconnected";

  return (
    <div className="upload-studio">
      {/* 1 & 2. Workspace heading + Backend connection status */}
      <div className="workspace-intro-bar">
        <div>
          <h2 className="workspace-heading">Multi-Object Tracking Studio</h2>
          <p className="workspace-desc">
            Upload moving-camera or street video clips (up to 20s), configure Camera Motion Compensation, and analyze preserved object identities.
          </p>
        </div>

        <div className="workspace-conn-cluster">
          <span
            className={`health-status-pill ${healthState}`}
            title={healthError || undefined}
          >
            <span
              className={`dot ${
                healthState === "connected"
                  ? "ok"
                  : healthState === "disconnected"
                    ? "err"
                    : ""
              }`}
            />
            <span>{connectionLabel}</span>
            {healthState === "disconnected" && (
              <button
                type="button"
                className="health-retry-btn"
                onClick={onRefreshHealth}
                aria-label="Retry backend health connection"
                title="Retry /health check"
              >
                <RefreshIcon size={13} />
              </button>
            )}
          </span>
        </div>
      </div>

      {/* Main Studio Grid */}
      <div className="studio-layout-grid">
        {/* Left Column: Main Upload Panel + Selected Preview + Sample Video Library */}
        <div className="studio-main-col">
          {/* 3. Main Video Upload Area */}
          <section className="card studio-upload-card">
            <div className="card-header-row">
              <div>
                <h2>1. Video Input</h2>
                <p className="card-subtitle">
                  Drag and drop a local clip or select a bundled sequence below.
                </p>
              </div>
              <div className="format-pill-row" aria-label="Supported formats and limits">
                <span className="badge badge-neutral">Max 20s</span>
                <span className="badge badge-neutral">Max 100 MB</span>
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              className="sr-only-input"
              aria-label="Browse video file"
              accept=".mp4,.webm,.avi,.mov,.mkv,.m4v,video/*"
              disabled={busy}
              onChange={(e) => {
                const f = e.target.files?.[0] || null;
                handleIncomingFile(f);
                e.target.value = "";
              }}
            />

            <div
              role="button"
              tabIndex={busy ? -1 : 0}
              aria-disabled={busy}
              aria-label="Upload video clip by dragging and dropping or pressing Enter to browse"
              className={`studio-dropzone ${dragActive ? "active" : ""} ${
                busy ? "disabled" : ""
              }`}
              onClick={openFilePicker}
              onKeyDown={handleDropzoneKeyDown}
              onDragOver={(e) => {
                e.preventDefault();
                if (!busy) setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
            >
              <div className="dropzone-icon-ring">
                <UploadCloudIcon size={28} strokeWidth={1.75} />
              </div>
              <div className="dropzone-copy">
                <h3>
                  {dragActive
                    ? "Drop video clip to stage for tracking"
                    : "Drop video clip here, or click to browse"}
                </h3>
                <p>
                  Frames are validated server-side with OpenCV and processed on CPU via YOLOX-Nano and Candidate E.
                </p>
              </div>
              <div className="dropzone-formats">
                {SUPPORTED_LABELS.map((fmt) => (
                  <span key={fmt} className="format-chip">
                    {fmt}
                  </span>
                ))}
              </div>
              <div className="dropzone-empty-hint">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={busy}
                  onClick={(e) => {
                    e.stopPropagation();
                    openFilePicker();
                  }}
                >
                  <FolderOpenIcon size={14} />
                  <span>Choose Video File</span>
                </button>
              </div>
            </div>

            {/* 4. Selected-Video Preview (File or Bundled Sample) */}
            {selectedFile ? (
              <div
                className={`preview-panel validation-${validation.status}`}
                aria-live="polite"
              >
                <div className="preview-panel-grid">
                  <div className="preview-media-box">
                    {previewUrl && validation.canPlayPreview ? (
                      <video
                        src={previewUrl}
                        controls
                        muted
                        playsInline
                        preload="metadata"
                        className="preview-video-el"
                      />
                    ) : (
                      <div className="preview-media-fallback">
                        <VideoIcon size={24} />
                        <span>
                          {validation.status === "error"
                            ? "Preview blocked"
                            : "Codec preview unavailable"}
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="preview-details">
                    <div className="preview-title-row">
                      <div className="preview-filename-group">
                        <span className="preview-file-name" title={selectedFile.name}>
                          {selectedFile.name}
                        </span>
                        <span className="badge badge-blue mono">
                          {validation.extension}
                        </span>
                      </div>
                      <div className="preview-actions">
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          disabled={busy}
                          onClick={openFilePicker}
                        >
                          <FolderOpenIcon size={14} />
                          <span>Replace</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm btn-danger-ghost"
                          disabled={busy}
                          onClick={() => onSelectFile(null)}
                        >
                          <TrashIcon size={14} />
                          <span>Remove</span>
                        </button>
                      </div>
                    </div>

                    <div className="preview-meta-pills tabular-nums">
                      <span className="meta-kv">
                        <span className="meta-k">Size</span>
                        <span className="meta-v">{formatBytes(selectedFile.size)}</span>
                      </span>
                      <span className="meta-kv">
                        <span className="meta-k">Duration</span>
                        <span className="meta-v">
                          {validation.durationSec !== null
                            ? `${validation.durationSec.toFixed(2)}s`
                            : "Pending OpenCV"}
                        </span>
                      </span>
                      <span className="meta-kv">
                        <span className="meta-k">Dimensions</span>
                        <span className="meta-v">
                          {validation.width !== null && validation.height !== null
                            ? `${validation.width} x ${validation.height}`
                            : "Pending OpenCV"}
                        </span>
                      </span>
                    </div>

                    <div className={`validation-feedback ${validation.status}`}>
                      <span className="validation-icon">
                        {validation.status === "valid" ? (
                          <CheckCircleIcon size={16} />
                        ) : validation.status === "error" ? (
                          <AlertCircleIcon size={16} />
                        ) : validation.status === "metadata_unavailable" ? (
                          <AlertTriangleIcon size={16} />
                        ) : (
                          <InfoIcon size={16} />
                        )}
                      </span>
                      <div>
                        <strong>{validation.headline}</strong>
                        <p>{validation.guidance}</p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            ) : activeSampleObj ? (
              <div className="preview-panel validation-valid" aria-live="polite">
                <div className="sample-staged-bar">
                  <div className="sample-staged-info">
                    <span className="sample-thumb-badge">
                      <FilmIcon size={20} />
                    </span>
                    <div>
                      <div className="preview-filename-group">
                        <span className="preview-file-name">{activeSampleObj.name}</span>
                        <span className="badge badge-cyan">Bundled Sample</span>
                      </div>
                      <p className="sample-staged-meta tabular-nums">
                        {formatBytes(activeSampleObj.size_bytes)} &middot; Validated server-side via POST /track/sample
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={busy}
                    onClick={() => onSelectSample(null)}
                  >
                    <TrashIcon size={14} />
                    <span>Clear Selection</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="studio-empty-stage">
                <InfoIcon size={15} />
                <span>
                  No video staged yet. Drop a file above or pick a sample clip below to inspect validation details and launch tracking.
                </span>
              </div>
            )}
          </section>

          {/* 5. Sample Video Library (GET /samples) */}
          <section className="card">
            <div className="card-header-row">
              <div>
                <h2>2. Sample Video Library</h2>
                <p className="card-subtitle">
                  Bundled sequences served directly from <code className="mono">GET /samples</code>.
                </p>
              </div>
              {samplesError && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={onRetrySamples}
                >
                  <RefreshIcon size={14} />
                  <span>Retry Samples</span>
                </button>
              )}
            </div>

            {samplesLoading ? (
              <div className="empty-box" role="status">
                Loading available sample videos from backend...
              </div>
            ) : samplesError ? (
              <div className="alert error" role="alert" style={{ marginBottom: 0 }}>
                <AlertCircleIcon size={16} />
                <div>
                  <strong>Unable to load sample library:</strong> {samplesError}
                </div>
              </div>
            ) : samples.length === 0 ? (
              <div className="empty-box">
                No bundled sample videos are available on this server. Upload a local video clip above to run tracking.
              </div>
            ) : (
              <div className="sample-library-grid">
                {samples.map((sample) => {
                  const isSelected = selectedSample === sample.name;
                  const ext = getFileExtension(sample.name).replace(".", "").toUpperCase() || "VIDEO";
                  return (
                    <div
                      key={sample.name}
                      className={`sample-card ${isSelected ? "selected" : ""}`}
                    >
                      <div className="sample-card-top">
                        <div className="sample-card-visual">
                          <FilmIcon size={20} />
                        </div>
                        <div className="sample-card-meta">
                          <div className="sample-card-name" title={sample.name}>
                            {sample.name}
                          </div>
                          <div className="sample-card-sub tabular-nums">
                            <span>{ext}</span>
                            <span>&middot;</span>
                            <span>{formatBytes(sample.size_bytes)}</span>
                          </div>
                        </div>
                        {isSelected && (
                          <span className="badge badge-cyan">Selected</span>
                        )}
                      </div>

                      <div className="sample-card-actions">
                        <button
                          type="button"
                          className={`btn btn-sm ${
                            isSelected ? "btn-secondary" : "btn-ghost"
                          }`}
                          disabled={busy}
                          onClick={() => {
                            onSelectFile(null);
                            onSelectSample(isSelected ? null : sample.name);
                          }}
                        >
                          {isSelected ? "Selected" : "Select Sample"}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={busy}
                          onClick={() => {
                            onSelectFile(null);
                            onSelectSample(sample.name);
                            onRunSampleImmediate(sample.name);
                          }}
                        >
                          <PlayIcon size={13} />
                          <span>Run Sample</span>
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>

        {/* Right Column: 6. Tracking-Mode Selector + 7. Active Engine Spec + 8. Start Tracking Action */}
        <aside className="studio-side-col">
          <section className="card studio-config-card">
            <div className="card-header-row">
              <div>
                <h2>3. Tracking Configuration</h2>
                <p className="card-subtitle">
                  Both modes use the promoted Candidate E pipeline.
                </p>
              </div>
              <span className="badge badge-blue">
                <RadarIcon size={13} />
                <span>Candidate E</span>
              </span>
            </div>

            <div
              className="mode-cards-stack"
              role="radiogroup"
              aria-label="Tracking Mode Selection"
            >
              <button
                type="button"
                role="radio"
                aria-checked={mode === "cmc"}
                disabled={busy}
                className={`mode-option-card ${mode === "cmc" ? "active" : ""}`}
                onClick={() => onChangeMode("cmc")}
              >
                <div className="mode-option-head">
                  <span className="mode-option-title">
                    TRACKGUARD AI 2.0 &mdash; CMC ENABLED
                  </span>
                  <span className="badge badge-cyan">Recommended</span>
                </div>
                <p className="mode-option-desc">
                  Camera Motion Compensation enabled. Designed for moving-camera footage.
                </p>
                <div className="mode-option-code mono">mode=&quot;cmc&quot;</div>
              </button>

              <button
                type="button"
                role="radio"
                aria-checked={mode === "baseline"}
                disabled={busy}
                className={`mode-option-card ${mode === "baseline" ? "active" : ""}`}
                onClick={() => onChangeMode("baseline")}
              >
                <div className="mode-option-head">
                  <span className="mode-option-title">
                    TRACKGUARD AI 2.0 &mdash; NO CMC
                  </span>
                  <span className="badge badge-neutral">Ablation</span>
                </div>
                <p className="mode-option-desc">
                  Camera Motion Compensation disabled for comparing Candidate E performance without camera-motion correction.
                </p>
                <div className="mode-option-code mono">mode=&quot;baseline&quot;</div>
              </button>
            </div>

            {/* 7. Active Engine Configuration Summary (Read-Only) */}
            <div className="engine-spec-panel">
              <div className="engine-spec-head">
                <span className="file-row">
                  <SlidersIcon size={14} />
                  <span>Active Candidate E Specification</span>
                </span>
                <span className="badge badge-neutral">
                  <ShieldCheckIcon size={12} />
                  <span>Read-Only</span>
                </span>
              </div>
              <div className="spec-list">
                <div className="spec-row">
                  <span className="spec-key">Association Threshold (A6)</span>
                  <span className="spec-val tabular-nums">0.65</span>
                </div>
                <div className="spec-row">
                  <span className="spec-key">NSA Confidence Threshold</span>
                  <span className="spec-val tabular-nums">0.50</span>
                </div>
                <div className="spec-row">
                  <span className="spec-key">YOLOX-Nano Detector Conf</span>
                  <span className="spec-val tabular-nums">0.20</span>
                </div>
                <div className="spec-row">
                  <span className="spec-key">Runtime Preset</span>
                  <span className="spec-val">
                    {health
                      ? health.tracker_mode
                      : healthState === "connecting"
                        ? "Checking /health..."
                        : "Unavailable (offline)"}
                  </span>
                </div>
              </div>
            </div>

            {/* 8. Start Tracking Action */}
            <div className="launch-dock">
              <div className="launch-summary">
                <div className="launch-summary-label">Staged Job Summary</div>
                <div className="launch-summary-value">
                  {selectedFile ? (
                    <span className="mono">{selectedFile.name}</span>
                  ) : selectedSample ? (
                    <span className="mono">{selectedSample} (sample)</span>
                  ) : (
                    <span className="text-muted">Select a video clip or sample</span>
                  )}
                </div>
                <div className="launch-summary-mode">
                  {mode === "cmc"
                    ? "Candidate E + Optical-Flow CMC"
                    : "Candidate E (CMC Disabled)"}
                </div>
              </div>

              <button
                type="button"
                className="btn launch-cta-btn"
                disabled={!canLaunch}
                onClick={onStartTracking}
              >
                <PlayIcon size={16} />
                <span>
                  {submitting
                    ? "Uploading & Initializing..."
                    : isRunning
                      ? "Tracking in Progress..."
                      : "Start Tracking"}
                </span>
              </button>
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
