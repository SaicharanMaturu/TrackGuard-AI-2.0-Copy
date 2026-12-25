import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnalyticsWorkbench } from "./components/AnalyticsWorkbench";
import { ArchitectureView } from "./components/ArchitectureView";
import { IdentityRegistry } from "./components/IdentityRegistry";
import { ProcessingTracker } from "./components/ProcessingTracker";
import { SelectedTrackPanel } from "./components/SelectedTrackPanel";
import { TopNav } from "./components/TopNav";
import { TrajectoryViewer } from "./components/TrajectoryViewer";
import { UploadStudio } from "./components/UploadStudio";
import { VideoResultsStage } from "./components/VideoResultsStage";
import {
  HealthConnectionState,
  HealthResponse,
  SampleInfo,
  TrackJobResponse,
  WorkspaceView,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export default function App() {
  const [activeView, setActiveView] = useState<WorkspaceView>("workspace");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [samplesLoading, setSamplesLoading] = useState<boolean>(true);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedSample, setSelectedSample] = useState<string | null>(null);
  const [mode, setMode] = useState<"cmc" | "baseline">("cmc");

  const [submitting, setSubmitting] = useState(false);
  const [job, setJob] = useState<TrackJobResponse | null>(null);
  const [submittedFilename, setSubmittedFilename] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [classFilter, setClassFilter] = useState<string>("all");

  const pollTimerRef = useRef<number | null>(null);
  const activePollJobRef = useRef<string | null>(null);
  const resultsAnchorRef = useRef<HTMLDivElement | null>(null);

  const fetchHealth = useCallback(() => {
    setHealthLoading(true);
    fetch(`${API_BASE}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data: HealthResponse) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => {
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        setHealthLoading(false);
      });
  }, []);

  const fetchSamples = useCallback(() => {
    setSamplesLoading(true);
    fetch(`${API_BASE}/samples`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => {
        setSamples(Array.isArray(data.samples) ? data.samples : []);
        setSamplesError(null);
      })
      .catch((err) => {
        setSamples([]);
        setSamplesError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        setSamplesLoading(false);
      });
  }, []);

  const stopPolling = useCallback(() => {
    activePollJobRef.current = null;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    fetchSamples();

    return () => {
      stopPolling();
    };
  }, [fetchHealth, fetchSamples, stopPolling]);

  const startPolling = useCallback(
    (jobId: string) => {
      stopPolling();
      activePollJobRef.current = jobId;

      const scheduleNext = () => {
        if (activePollJobRef.current !== jobId) return;
        pollTimerRef.current = window.setTimeout(async () => {
          if (activePollJobRef.current !== jobId) return;
          try {
            const res = await fetch(`${API_BASE}/track/${jobId}`);
            if (!res.ok) {
              throw new Error(`Status check failed (HTTP ${res.status})`);
            }
            const data: TrackJobResponse = await res.json();
            if (activePollJobRef.current !== jobId) return;

            setJob(data);
            if (data.status === "completed") {
              stopPolling();
              if (data.tracks && data.tracks.length > 0) {
                setSelectedTrackId(data.tracks[0].track_id);
              }
            } else if (data.status === "failed") {
              stopPolling();
              setErrorMsg(data.error || "Tracking job failed.");
            } else {
              scheduleNext();
            }
          } catch (err) {
            stopPolling();
            setErrorMsg(
              err instanceof Error ? err.message : "Failed to poll job status."
            );
          }
        }, 500);
      };

      scheduleNext();
    },
    [stopPolling]
  );

  const handleUploadSubmit = async () => {
    if (!selectedFile) {
      setErrorMsg("Please choose a video file (up to 20 seconds) before starting.");
      return;
    }
    const targetName = selectedFile.name;
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSearchQuery("");
    setClassFilter("all");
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
      setSubmittedFilename(targetName);
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setJob(null);
      setSubmittedFilename(null);
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSampleRun = async (sampleName: string) => {
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSearchQuery("");
    setClassFilter("all");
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
      setSubmittedFilename(sampleName);
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to start sample tracking."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartTracking = async () => {
    if (selectedFile) {
      await handleUploadSubmit();
    } else if (selectedSample) {
      await handleSampleRun(selectedSample);
    } else {
      setErrorMsg(
        "Please choose a video file (up to 20 seconds) or select a sample clip before starting."
      );
    }
  };

  const tracks = job?.tracks || [];
  const meta = job?.metadata || null;
  const isRunning = job?.status === "queued" || job?.status === "processing";

  const filteredTracks = useMemo(() => {
    const cleanQuery = searchQuery.trim().replace(/^#/, "");
    return tracks.filter((t) => {
      const cls = t.class_name || "target";
      if (classFilter !== "all" && cls !== classFilter) {
        return false;
      }
      if (cleanQuery && !String(t.track_id).includes(cleanQuery)) {
        return false;
      }
      return true;
    });
  }, [tracks, classFilter, searchQuery]);

  const selectedTrack = useMemo(
    () => tracks.find((t) => t.track_id === selectedTrackId) || null,
    [tracks, selectedTrackId]
  );

  const handleSelectTrackToggle = (id: number) => {
    setSelectedTrackId((prev) => (prev === id ? null : id));
  };

  const handleChangeClassFilter = (cls: string) => {
    setClassFilter(cls);
    if (cls !== "all" && selectedTrackId !== null) {
      const match = tracks.find((t) => t.track_id === selectedTrackId);
      if (match && (match.class_name || "target") !== cls) {
        setSelectedTrackId(null);
      }
    }
  };

  const healthState: HealthConnectionState = healthLoading
    ? "connecting"
    : health?.ready
      ? "connected"
      : "disconnected";

  return (
    <div className="app-root">
      <TopNav
        activeView={activeView}
        onChangeView={setActiveView}
        health={health}
        healthError={healthError}
        healthState={healthState}
        onRefreshHealth={fetchHealth}
      />

      <main className="app-shell">
        {activeView === "architecture" ? (
          <ArchitectureView
            health={health}
            healthError={healthError}
            healthState={healthState}
            lastJob={job}
            onRefreshHealth={fetchHealth}
            onReturnToWorkspace={() => setActiveView("workspace")}
          />
        ) : (
          <>
            <UploadStudio
              health={health}
              healthState={healthState}
              healthError={healthError}
              onRefreshHealth={fetchHealth}
              selectedFile={selectedFile}
              selectedSample={selectedSample}
              onSelectFile={(f) => {
                setSelectedFile(f);
                setErrorMsg(null);
              }}
              onSelectSample={(name) => {
                setSelectedSample(name);
                setErrorMsg(null);
              }}
              mode={mode}
              onChangeMode={setMode}
              samples={samples}
              samplesLoading={samplesLoading}
              samplesError={samplesError}
              onRetrySamples={fetchSamples}
              submitting={submitting}
              isRunning={isRunning}
              onStartTracking={handleStartTracking}
              onRunSampleImmediate={handleSampleRun}
            />

            <ProcessingTracker
              job={job}
              submittedFilename={submittedFilename}
              errorMsg={errorMsg}
              onDismissError={() => setErrorMsg(null)}
              onResetJob={() => {
                stopPolling();
                setJob(null);
                setErrorMsg(null);
                setSubmittedFilename(null);
              }}
            />

            {job?.status === "completed" && meta && (
              <div ref={resultsAnchorRef} className="results-workspace-stack">
                <VideoResultsStage
                  apiBase={API_BASE}
                  job={job}
                  submittedFilename={submittedFilename}
                  onReturnToWorkspace={() => {
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                />

                <AnalyticsWorkbench
                  meta={meta}
                  allTracks={tracks}
                  filteredTracks={filteredTracks}
                  selectedTrackId={selectedTrackId}
                  activeClassFilter={classFilter}
                  onSelectClassFilter={handleChangeClassFilter}
                  onSelectTrack={handleSelectTrackToggle}
                />

                <section className="card">
                  <div className="card-header-row">
                    <div>
                      <h2>Identity Registry &amp; Spatial Trajectory Analysis</h2>
                      <p className="card-subtitle">
                        Search, filter, sort, and export confirmed identities. Selections synchronize across Registry, Presence Timeline, and Trajectory Canvas.
                      </p>
                    </div>
                  </div>

                  <div className="identity-spatial-grid">
                    <IdentityRegistry
                      job={job}
                      allTracks={tracks}
                      filteredTracks={filteredTracks}
                      totalFrames={meta.total_frames}
                      selectedTrackId={selectedTrackId}
                      searchQuery={searchQuery}
                      classFilter={classFilter}
                      onChangeSearch={setSearchQuery}
                      onChangeClassFilter={handleChangeClassFilter}
                      onSelectTrack={handleSelectTrackToggle}
                      onClearSelection={() => setSelectedTrackId(null)}
                    />

                    <div className="spatial-inspector-col">
                      <TrajectoryViewer
                        tracks={filteredTracks}
                        width={meta.width}
                        height={meta.height}
                        selectedTrackId={selectedTrackId}
                        onSelectTrack={handleSelectTrackToggle}
                      />
                    </div>
                  </div>

                  <SelectedTrackPanel
                    track={selectedTrack}
                    totalFrames={meta.total_frames}
                    onClearSelection={() => setSelectedTrackId(null)}
                  />
                </section>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
