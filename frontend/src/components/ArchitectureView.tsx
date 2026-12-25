import { HealthConnectionState, HealthResponse, TrackJobResponse } from "../types";
import {
  ArchitectureIcon,
  RadarIcon,
  RefreshIcon,
  ServerIcon,
  ShieldCheckIcon,
  SlidersIcon,
  WorkspaceIcon,
} from "./Icons";

interface ArchitectureViewProps {
  health: HealthResponse | null;
  healthError: string | null;
  healthState: HealthConnectionState;
  lastJob: TrackJobResponse | null;
  onRefreshHealth: () => void;
  onReturnToWorkspace: () => void;
}

const PIPELINE_STAGES = [
  {
    stage: "01",
    title: "Video Input & Validation",
    detail:
      "Ingests MP4, WEBM, AVI, MOV, MKV, or M4V clips (up to 100 MB, 20s) via OpenCV frame decoding and stream validation.",
    badge: "<= 20s Clip",
  },
  {
    stage: "02",
    title: "YOLOX-Nano ONNX Detection",
    detail:
      "CPU ONNX inference at conf >= 0.20 with per-class NMS. Detections >= 0.50 drive primary association and new track init.",
    badge: "conf >= 0.20",
  },
  {
    stage: "03",
    title: "Camera Motion Compensation",
    detail:
      "When enabled (mode=\"cmc\"), background Shi-Tomasi points + optical flow + RANSAC affine warp compensate camera motion.",
    badge: "Optional CMC",
  },
  {
    stage: "04",
    title: "Kalman Prediction & NSA",
    detail:
      "8-DOF state [cx, cy, w, h, vx, vy, vw, vh] with bounding-box size freezing on misses and adaptive NSA noise below conf 0.50.",
    badge: "NSA < 0.50",
  },
  {
    stage: "05",
    title: "Association & Matching",
    detail:
      "Same-class composite Hungarian cost (0.65 IoU + 0.25 dist + 0.10 scale), A6 Stage-1a appearance veto (0.65), and P1 Stage-3b recovery.",
    badge: "A6 = 0.65",
  },
  {
    stage: "06",
    title: "Track Management",
    detail:
      "Confirmation lifecycle, overlapping duplicate track suppression (P4: dup_iou 0.38), and 4.0s occlusion retention archive.",
    badge: "4.0s Lock",
  },
  {
    stage: "07",
    title: "Annotated Video Output",
    detail:
      "Renders per-ID trajectories, bounding boxes, and HUD telemetry into H.264 MP4 alongside structured JSON track summaries.",
    badge: "MP4 + JSON",
  },
];

export function ArchitectureView({
  health,
  healthError,
  healthState,
  lastJob,
  onRefreshHealth,
  onReturnToWorkspace,
}: ArchitectureViewProps) {
  const lastMeta = lastJob?.metadata || null;

  return (
    <div>
      <section className="card">
        <div className="card-header-row">
          <div>
            <h2>Pipeline &amp; Engine Architecture</h2>
            <p className="card-subtitle">
              Live backend service telemetry and TrackGuard AI 2.0 Candidate E tracking architecture.
            </p>
          </div>
          <div className="file-row">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onRefreshHealth}
            >
              <RefreshIcon size={14} />
              <span>Refresh /health</span>
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onReturnToWorkspace}
            >
              <WorkspaceIcon size={14} />
              <span>Back to Workspace</span>
            </button>
          </div>
        </div>

        <div className="pipeline-steps">
          {PIPELINE_STAGES.map((item) => (
            <article key={item.stage} className="pipeline-node">
              <div className="pipeline-node-head">
                <span className="pipeline-stage-num">STAGE {item.stage}</span>
                <span className="badge badge-blue mono">{item.badge}</span>
              </div>
              <h3>{item.title}</h3>
              <p>{item.detail}</p>
            </article>
          ))}
        </div>
      </section>

      <div className="arch-grid">
        <section className="card arch-col-5">
          <div className="card-header-row">
            <div>
              <h2>Live Backend Telemetry</h2>
              <p className="card-subtitle">Direct readout from GET /health</p>
            </div>
            <span
              className={`badge ${
                healthState === "connected"
                  ? "badge-success"
                  : healthState === "connecting"
                    ? "badge-warning"
                    : "badge-error"
              }`}
            >
              {healthState === "connected"
                ? "Connected"
                : healthState === "connecting"
                  ? "Connecting"
                  : "Disconnected"}
            </span>
          </div>

          {health ? (
            <div className="spec-list">
              <div className="spec-row">
                <span className="spec-key">Service Status</span>
                <span className="spec-val">
                  {health.status} (ready={String(health.ready)})
                </span>
              </div>
              <div className="spec-row">
                <span className="spec-key">Application Version</span>
                <span className="spec-val">{health.version}</span>
              </div>
              <div className="spec-row">
                <span className="spec-key">Tracker Class</span>
                <span className="spec-val">{health.tracker}</span>
              </div>
              <div className="spec-row">
                <span className="spec-key">Active Preset</span>
                <span className="spec-val">{health.tracker_mode}</span>
              </div>
              <div className="spec-row">
                <span className="spec-key">Detector</span>
                <span className="spec-val">{health.detector}</span>
              </div>
              <div className="spec-row">
                <span className="spec-key">Inference Backend</span>
                <span className="spec-val">{health.detector_backend}</span>
              </div>
            </div>
          ) : (
            <div className="empty-box">
              <ServerIcon size={20} />
              <p style={{ margin: "8px 0 4px", color: "var(--text-primary)" }}>
                {healthState === "connecting"
                  ? "Waiting for /health response..."
                  : "Backend /health endpoint is currently unreachable."}
              </p>
              {healthError && (
                <p style={{ margin: 0, fontSize: "var(--text-xs)" }} className="mono">
                  {healthError}
                </p>
              )}
            </div>
          )}
        </section>

        <section className="card arch-col-7">
          <div className="card-header-row">
            <div>
              <h2>Candidate E Active Parameters</h2>
              <p className="card-subtitle">
                Production configuration active in TrackGuard 2.0 video processing
              </p>
            </div>
            <span className="badge badge-cyan">
              <ShieldCheckIcon size={13} />
              <span>Candidate E</span>
            </span>
          </div>

          <div className="spec-list">
            <div className="spec-row">
              <span className="spec-key">High-Confidence Gate (Stage 1 &amp; Init)</span>
              <span className="spec-val">min_det_confidence = 0.50</span>
            </div>
            <div className="spec-row">
              <span className="spec-key">Guarded Low-Conf Recovery (P1 · Stage 3b)</span>
              <span className="spec-val">conf [0.20, 0.50), IoU &gt;= 0.40, max 3 hits</span>
            </div>
            <div className="spec-row">
              <span className="spec-key">Stage-1a Appearance Hijack Veto (A6)</span>
              <span className="spec-val">
                stage1a_refuse_thresh = {lastMeta?.stage1a_refuse_thresh ?? 0.65}
              </span>
            </div>
            <div className="spec-row">
              <span className="spec-key">Confidence-Adaptive NSA Kalman</span>
              <span className="spec-val">
                use_nsa_conf = {String(lastMeta?.use_nsa_conf ?? true)}, threshold &lt;{" "}
                {lastMeta?.nsa_conf_threshold ?? 0.50}
              </span>
            </div>
            <div className="spec-row">
              <span className="spec-key">Duplicate Init Suppression (P4) &amp; Retention</span>
              <span className="spec-val">
                dup_iou = 0.38 · max_lost_seconds = 4.0s
              </span>
            </div>
            <div className="spec-row">
              <span className="spec-key">Last Completed Run Telemetry</span>
              <span className="spec-val">
                {lastMeta
                  ? `${lastMeta.total_tracks} tracks · ${lastMeta.processing_fps} FPS · low_conf matched ${lastMeta.low_conf_matched ?? 0}`
                  : "No job completed in this session"}
              </span>
            </div>
          </div>
        </section>

        <section className="card arch-col-12">
          <div className="card-header-row">
            <div>
              <h2>Execution Modes Exposed by POST /track</h2>
              <p className="card-subtitle">
                Both runtime modes share the Candidate E association/Kalman core; the selector toggles Camera Motion Compensation.
              </p>
            </div>
            <span className="badge badge-neutral">
              <SlidersIcon size={13} />
              <span>mode = &quot;cmc&quot; | &quot;baseline&quot;</span>
            </span>
          </div>

          <div className="mode-compare-grid">
            <div className="surface-elevated">
              <div className="file-row" style={{ marginBottom: 8 }}>
                <RadarIcon size={16} />
                <strong>mode=&quot;cmc&quot; — TrackGuard 2.0 + CMC</strong>
                <span className="badge badge-blue">Default</span>
              </div>
              <p className="card-subtitle">
                Runs background optical-flow RANSAC Camera Motion Compensation prior to Kalman state comparison, stabilizing track boxes under camera pan, tilt, and handheld jitter.
              </p>
            </div>

            <div className="surface-elevated">
              <div className="file-row" style={{ marginBottom: 8 }}>
                <ArchitectureIcon size={16} />
                <strong>mode=&quot;baseline&quot; — TrackGuard 2.0 (No CMC)</strong>
                <span className="badge">Ablation</span>
              </div>
              <p className="card-subtitle">
                Disables optical-flow CMC (<code>cmc.enabled = false</code>) while keeping Candidate E association, A6 appearance veto, and low-confidence NSA active for side-by-side comparison.
              </p>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
