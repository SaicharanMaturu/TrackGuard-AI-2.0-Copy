import React, { useEffect, useRef, useState } from "react";
import { TrajectoryViewer } from "./components/TrajectoryViewer";
import { HealthResponse, SampleInfo, TrackJobResponse } from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mode, setMode] = useState<"cmc" | "baseline">("cmc");
  const [dragActive, setDragActive] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [job, setJob] = useState<TrackJobResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data: HealthResponse) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => setHealthError(String(err)));

    fetch(`${API_BASE}/samples`)
      .then((r) => (r.ok ? r.json() : { samples: [] }))
      .then((data) => setSamples(data.samples || []))
      .catch(() => setSamples([]));

    return () => {
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
      }
    };
  }, []);

  const stopPolling = () => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const startPolling = (jobId: string) => {
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/track/${jobId}`);
        if (!res.ok) {
          throw new Error(`Status check failed (HTTP ${res.status})`);
        }
        const data: TrackJobResponse = await res.json();
        setJob(data);
        if (data.status === "completed") {
          stopPolling();
          if (data.tracks && data.tracks.length > 0) {
            setSelectedTrackId(data.tracks[0].track_id);
          }
        } else if (data.status === "failed") {
          stopPolling();
          setErrorMsg(data.error || "Tracking job failed.");
        }
      } catch (err) {
        stopPolling();
        setErrorMsg(err instanceof Error ? err.message : "Failed to poll job status.");
      }
    }, 500);
  };

  const handleUploadSubmit = async () => {
    if (!selectedFile) {
      setErrorMsg("Please choose a video file (up to 20 seconds) before starting.");
      return;
    }
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSubmitting(true);
    stopPolling();

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("mode", mode);

      const res = await fetch(`${API_BASE}/track`, {
        method: "POST",
        body: formData,
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || `Upload rejected (HTTP ${res.status})`);
      }
      const created: TrackJobResponse = body;
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setJob(null);
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSampleRun = async (sampleName: string) => {
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSubmitting(true);
    stopPolling();
    try {
      const res = await fetch(
        `${API_BASE}/track/sample/${encodeURIComponent(sampleName)}?mode=${mode}`,
        { method: "POST" }
      );
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || `Sample launch failed (HTTP ${res.status})`);
      }
      const created: TrackJobResponse = body;
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start sample tracking.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setSelectedFile(e.dataTransfer.files[0]);
      setErrorMsg(null);
    }
  };

  const tracks = job?.tracks || [];
  const meta = job?.metadata || null;
  const isRunning = job?.status === "queued" || job?.status === "processing";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>TrackGuard AI</h1>
          <p>Motion-Aware Multi-Object Tracking &amp; Identity Preservation Dashboard</p>
        </div>
        <div className="health-pill">
          <span className={`dot ${health?.ready ? "ok" : healthError ? "err" : ""}`} />
          {health ? (
            <span>
              v{health.version} &middot; {health.tracker} &middot; {health.detector} ({health.detector_backend})
            </span>
          ) : healthError ? (
            <span>Service offline: {healthError}</span>
          ) : (
            <span>Checking service readiness...</span>
          )}
        </div>
      </header>

      <section className="card">
        <h2>1. Upload Video Clip (Max 20 Seconds)</h2>
        <div className="controls-grid">
          <div
            className={`dropzone ${dragActive ? "active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
          >
            <div>
              <strong>Select or drop a video clip</strong>{" "}
              <span style={{ color: "#8fa3b8", fontSize: "0.84rem" }}>
                (.mp4, .webm, .avi, .mov &mdash; up to 20s)
              </span>
            </div>
            <div className="file-row">
              <input
                type="file"
                accept="video/*,.mp4,.webm,.avi,.mov,.mkv"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setSelectedFile(f);
                  setErrorMsg(null);
                }}
              />
              {selectedFile && (
                <span style={{ fontSize: "0.82rem", color: "#38bdf8" }}>
                  {selectedFile.name} ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
                </span>
              )}
            </div>
            <div className="file-row">
              <button
                className="btn"
                onClick={handleUploadSubmit}
                disabled={submitting || isRunning || !selectedFile}
              >
                {submitting ? "Uploading..." : isRunning ? "Processing..." : "Run TrackGuard"}
              </button>
              {samples.map((s) => (
                <button
                  key={s.name}
                  className="btn btn-secondary"
                  onClick={() => handleSampleRun(s.name)}
                  disabled={submitting || isRunning}
                >
                  Run Sample: {s.name}
                </button>
              ))}
            </div>
          </div>

          <div className="mode-panel">
            <div>
              <label htmlFor="tracker-mode">Tracker Configuration</label>
              <select
                id="tracker-mode"
                className="select-input"
                value={mode}
                onChange={(e) => setMode(e.target.value as "cmc" | "baseline")}
                disabled={isRunning}
              >
                <option value="cmc">Version B: Improved (Kalman + Custom Assoc + CMC)</option>
                <option value="baseline">Version A: Baseline (Kalman + Custom Assoc)</option>
              </select>
            </div>
            <div style={{ fontSize: "0.8rem", color: "#8fa3b8" }}>
              Runs YOLOX-Nano CPU detection followed by global background optical-flow RANSAC camera motion compensation and Hungarian assignment.
            </div>
          </div>
        </div>
      </section>

      {errorMsg && (
        <div className="alert error" role="alert">
          <strong>Input / Processing Error:</strong> {errorMsg}
        </div>
      )}

      {job && (
        <section className="card">
          <div className="progress-header">
            <span>
              <strong>Job {job.job_id}</strong> &mdash; {job.message}
            </span>
            <span>
              {job.progress}% ({job.processed_frames}/{job.total_frames || "?"} frames)
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${job.progress}%` }} />
          </div>
        </section>
      )}

      {job?.status === "completed" && meta && (
        <>
          <div className="alert success">
            Tracking completed in {meta.processing_time_sec}s ({meta.processing_fps} FPS) &mdash;{" "}
            {meta.total_tracks} confirmed target identities tracked.
          </div>

          <section className="stats-grid">
            <div className="stat-card">
              <div className="stat-label">Confirmed IDs</div>
              <div className="stat-value">{meta.total_tracks}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Clip Duration</div>
              <div className="stat-value">{meta.duration_sec}s</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Frames Processed</div>
              <div className="stat-value">{meta.total_frames}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">CPU Throughput</div>
              <div className="stat-value">{meta.processing_fps} FPS</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Tracker Mode</div>
              <div className="stat-value" style={{ fontSize: "1rem" }}>
                {meta.cmc_enabled ? "Improved (CMC)" : "Baseline"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">CMC Fallbacks</div>
              <div className="stat-value">{meta.cmc_fallbacks}</div>
            </div>
          </section>

          <section className="card">
            <h2>2. Original vs. Annotated Video Playback</h2>
            <div className="videos-grid">
              <div className="video-box">
                <div className="video-title">
                  <span>Original Input Clip</span>
                  <span>
                    {meta.width}&times;{meta.height} @ {meta.fps} FPS
                  </span>
                </div>
                {job.original_video_url && (
                  <video controls preload="metadata" src={`${API_BASE}${job.original_video_url}`} />
                )}
              </div>
              <div className="video-box">
                <div className="video-title">
                  <span>TrackGuard Annotated Output</span>
                  {job.annotated_video_url && (
                    <a
                      href={`${API_BASE}${job.annotated_video_url}`}
                      download={`trackguard_${job.job_id}.mp4`}
                      style={{ color: "#38bdf8", textDecoration: "none" }}
                    >
                      Download MP4
                    </a>
                  )}
                </div>
                {job.annotated_video_url && (
                  <video controls autoPlay muted playsInline src={`${API_BASE}${job.annotated_video_url}`} />
                )}
              </div>
            </div>
          </section>

          <section className="card">
            <h2>3. Identity Registry &amp; Track History Visualization</h2>
            <div className="analysis-grid">
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Track ID</th>
                      <th>Class</th>
                      <th>First Seen</th>
                      <th>Last Seen</th>
                      <th>Hits</th>
                      <th>Timeline</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tracks.map((t) => {
                      const leftPct = ((t.first_seen_frame - 1) / Math.max(meta.total_frames, 1)) * 100;
                      const widthPct = Math.max(
                        4,
                        ((t.last_seen_frame - t.first_seen_frame + 1) / Math.max(meta.total_frames, 1)) * 100
                      );
                      const isSel = selectedTrackId === t.track_id;
                      return (
                        <tr
                          key={t.track_id}
                          className={isSel ? "selected" : ""}
                          onClick={() =>
                            setSelectedTrackId(isSel ? null : t.track_id)
                          }
                        >
                          <td>
                            <strong>#{t.track_id}</strong>
                          </td>
                          <td>{t.class_name || "target"}</td>
                          <td>
                            F{t.first_seen_frame} ({t.first_seen_sec}s)
                          </td>
                          <td>
                            F{t.last_seen_frame} ({t.last_seen_sec}s)
                          </td>
                          <td>{t.total_hits}</td>
                          <td>
                            <div className="span-bar-bg">
                              <div
                                className="span-bar-fill"
                                style={{
                                  left: `${Math.min(96, leftPct)}%`,
                                  width: `${Math.min(100 - leftPct, widthPct)}%`,
                                }}
                              />
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div>
                <TrajectoryViewer
                  tracks={tracks}
                  width={meta.width}
                  height={meta.height}
                  selectedTrackId={selectedTrackId}
                  onSelectTrack={(id) =>
                    setSelectedTrackId(selectedTrackId === id ? null : id)
                  }
                />
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
