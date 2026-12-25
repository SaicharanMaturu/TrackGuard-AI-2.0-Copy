import { useState } from "react";
import {
  HealthConnectionState,
  HealthResponse,
  WorkspaceView,
} from "../types";
import {
  ArchitectureIcon,
  CloseIcon,
  MenuIcon,
  RadarIcon,
  RefreshIcon,
  TrackGuardLogo,
  WorkspaceIcon,
} from "./Icons";

interface TopNavProps {
  activeView: WorkspaceView;
  onChangeView: (view: WorkspaceView) => void;
  health: HealthResponse | null;
  healthError: string | null;
  healthState: HealthConnectionState;
  onRefreshHealth: () => void;
}

function formatEngineLabel(health: HealthResponse): {
  primary: string;
  secondary: string;
} {
  const rawMode = health.tracker_mode || "";
  let primary = health.tracker || "TrackGuardTracker";

  if (rawMode === "v2_video_cmc_appearance_p1_p4_a6_low_nsa") {
    primary = "Candidate E · A6+NSA";
  } else if (rawMode) {
    primary = rawMode;
  }

  const detName =
    health.detector === "yolox_nano_onnx" ? "YOLOX-Nano" : health.detector;
  const secondary = `${detName} · ${health.detector_backend}`;
  return { primary, secondary };
}

export function TopNav({
  activeView,
  onChangeView,
  health,
  healthError,
  healthState,
  onRefreshHealth,
}: TopNavProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const versionTag = health?.version ? `v${health.version}` : "v2.0.0";
  const engineInfo = health ? formatEngineLabel(health) : null;

  const healthLabel =
    healthState === "connected"
      ? "Connected"
      : healthState === "connecting"
        ? "Connecting..."
        : "Disconnected";

  const healthTitle =
    healthState === "connected" && health
      ? `Backend ready (${health.status}) · ${health.tracker} v${health.version} · ${health.tracker_mode}`
      : healthState === "connecting"
        ? "Checking /health endpoint..."
        : healthError
          ? `Backend /health unreachable: ${healthError}`
          : "Backend service reported not ready.";

  const handleSelectView = (view: WorkspaceView) => {
    onChangeView(view);
    setMobileMenuOpen(false);
  };

  return (
    <header className="topnav">
      <div className="topnav-inner">
        <div className="topnav-brand">
          <span className="brand-mark">
            <TrackGuardLogo size={36} />
          </span>
          <div className="brand-copy">
            <div className="brand-title-row">
              <h1 className="brand-name">TrackGuard AI</h1>
              <span className="brand-version">{versionTag}</span>
            </div>
            <p className="brand-subtitle">
              Motion-Aware Multi-Object Tracking
            </p>
          </div>
        </div>

        <nav className="topnav-tabs" aria-label="Primary Workspace Navigation">
          <button
            type="button"
            className={`nav-tab ${activeView === "workspace" ? "active" : ""}`}
            aria-current={activeView === "workspace" ? "page" : undefined}
            onClick={() => handleSelectView("workspace")}
          >
            <WorkspaceIcon size={15} />
            <span>Tracking Workspace</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeView === "architecture" ? "active" : ""}`}
            aria-current={activeView === "architecture" ? "page" : undefined}
            onClick={() => handleSelectView("architecture")}
          >
            <ArchitectureIcon size={15} />
            <span>Pipeline &amp; Engine Architecture</span>
          </button>
        </nav>

        <div className="topnav-status">
          <div
            className="engine-chip"
            title={
              health
                ? `Active backend engine: ${health.tracker_mode} (${health.detector} / ${health.detector_backend})`
                : healthTitle
            }
          >
            <RadarIcon size={14} />
            {engineInfo ? (
              <>
                <span className="tabular-nums">{engineInfo.primary}</span>
                <span className="engine-chip-sub">{engineInfo.secondary}</span>
              </>
            ) : healthState === "connecting" ? (
              <span>Checking engine...</span>
            ) : (
              <span>Engine offline</span>
            )}
          </div>

          <div
            className={`health-status-pill ${healthState}`}
            role="status"
            aria-live="polite"
            title={healthTitle}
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
            <span>{healthLabel}</span>
            {healthState === "disconnected" && (
              <button
                type="button"
                className="health-retry-btn"
                onClick={onRefreshHealth}
                title="Retry /health check"
                aria-label="Retry backend health check"
              >
                <RefreshIcon size={13} />
              </button>
            )}
          </div>
        </div>

        <button
          type="button"
          className="mobile-menu-btn"
          aria-expanded={mobileMenuOpen}
          aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
          onClick={() => setMobileMenuOpen((prev) => !prev)}
        >
          {mobileMenuOpen ? <CloseIcon size={18} /> : <MenuIcon size={18} />}
        </button>
      </div>

      {mobileMenuOpen && (
        <div className="topnav-mobile-drawer">
          <nav className="mobile-nav-list" aria-label="Mobile Navigation">
            <button
              type="button"
              className={`nav-tab ${activeView === "workspace" ? "active" : ""}`}
              aria-current={activeView === "workspace" ? "page" : undefined}
              onClick={() => handleSelectView("workspace")}
            >
              <span className="file-row">
                <WorkspaceIcon size={15} />
                <span>Tracking Workspace</span>
              </span>
            </button>
            <button
              type="button"
              className={`nav-tab ${activeView === "architecture" ? "active" : ""}`}
              aria-current={activeView === "architecture" ? "page" : undefined}
              onClick={() => handleSelectView("architecture")}
            >
              <span className="file-row">
                <ArchitectureIcon size={15} />
                <span>Pipeline &amp; Engine Architecture</span>
              </span>
            </button>
          </nav>

          <div className="mobile-status-box">
            <div className="engine-chip">
              <RadarIcon size={14} />
              <span>
                {engineInfo
                  ? `${engineInfo.primary} · ${engineInfo.secondary}`
                  : healthState === "connecting"
                    ? "Checking engine..."
                    : "Engine offline"}
              </span>
            </div>
            <div className={`health-status-pill ${healthState}`} title={healthTitle}>
              <span
                className={`dot ${
                  healthState === "connected"
                    ? "ok"
                    : healthState === "disconnected"
                      ? "err"
                      : ""
                }`}
              />
              <span>{healthLabel}</span>
              {healthState === "disconnected" && (
                <button
                  type="button"
                  className="health-retry-btn"
                  onClick={onRefreshHealth}
                  title="Retry /health check"
                  aria-label="Retry backend health check"
                >
                  <RefreshIcon size={13} />
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
