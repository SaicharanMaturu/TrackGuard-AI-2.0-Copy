import { useMemo, useState } from "react";
import { JobMetadata, TrackSummary } from "../types";
import { trackDurationSec } from "../utils/trackUtils";
import {
  CategoryBreakdownChart,
  CategoryStat,
  TrackPresenceTimeline,
} from "./AnalyticsCharts";

interface AnalyticsWorkbenchProps {
  meta: JobMetadata;
  allTracks: TrackSummary[];
  filteredTracks: TrackSummary[];
  selectedTrackId: number | null;
  activeClassFilter: string;
  onSelectClassFilter: (cls: string) => void;
  onSelectTrack: (trackId: number) => void;
}

type WorkbenchTab = "split" | "timeline" | "categories";

export function AnalyticsWorkbench({
  meta,
  allTracks,
  filteredTracks,
  selectedTrackId,
  activeClassFilter,
  onSelectClassFilter,
  onSelectTrack,
}: AnalyticsWorkbenchProps) {
  const [tab, setTab] = useState<WorkbenchTab>("split");

  const categories: CategoryStat[] = useMemo(() => {
    const map = new Map<string, { count: number; totalHits: number }>();
    for (const trk of allTracks) {
      const name = trk.class_name || "target";
      const prev = map.get(name) || { count: 0, totalHits: 0 };
      map.set(name, {
        count: prev.count + 1,
        totalHits: prev.totalHits + trk.total_hits,
      });
    }
    const total = Math.max(allTracks.length, 1);
    return Array.from(map.entries())
      .map(([name, val]) => ({
        name,
        count: val.count,
        totalHits: val.totalHits,
        pct: (val.count / total) * 100,
      }))
      .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  }, [allTracks]);

  const avgSpanSec = useMemo(() => {
    if (allTracks.length === 0) return 0;
    const sum = allTracks.reduce((acc, t) => acc + trackDurationSec(t), 0);
    return Number((sum / allTracks.length).toFixed(2));
  }, [allTracks]);

  const avgHitsPerTrack = useMemo(() => {
    if (allTracks.length === 0) return 0;
    const sum = allTracks.reduce((acc, t) => acc + t.total_hits, 0);
    return Number((sum / allTracks.length).toFixed(1));
  }, [allTracks]);

  const hasLowConfStats =
    typeof meta.low_conf_matched === "number" ||
    typeof meta.low_conf_rejected === "number";

  const cmcCompensatedFrames = Math.max(0, meta.total_frames - meta.cmc_fallbacks);

  return (
    <section className="analytics-workbench">
      {/* A. KPI Executive Strip */}
      <div className="kpi-grid tabular-nums">
        <div className="stat-card">
          <div className="stat-label">Confirmed Identities</div>
          <div className="stat-value">{meta.total_tracks}</div>
          <div className="stat-sub">
            {categories.length} {categories.length === 1 ? "category" : "categories"} detected
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-label">CPU Throughput</div>
          <div className="stat-value">{meta.processing_fps} FPS</div>
          <div className="stat-sub">Completed in {meta.processing_time_sec}s</div>
        </div>

        <div className="stat-card">
          <div className="stat-label">Processed Frames</div>
          <div className="stat-value">{meta.total_frames}</div>
          <div className="stat-sub">
            {meta.duration_sec}s @ {meta.fps} FPS
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-label">Average Track Span</div>
          <div className="stat-value">{avgSpanSec.toFixed(2)}s</div>
          <div className="stat-sub">{avgHitsPerTrack} observed hits / ID</div>
        </div>

        <div className="stat-card">
          <div className="stat-label">CMC Stabilization</div>
          <div className="stat-value">
            {meta.cmc_enabled ? "Enabled" : "Disabled"}
          </div>
          <div className="stat-sub">
            {meta.cmc_enabled
              ? `${cmcCompensatedFrames}/${meta.total_frames} compensated · ${meta.cmc_fallbacks} fallbacks`
              : "No camera motion warp"}
          </div>
        </div>

        {hasLowConfStats && (
          <div className="stat-card">
            <div className="stat-label">Low-Conf Recovery (P1)</div>
            <div className="stat-value">{meta.low_conf_matched ?? 0}</div>
            <div className="stat-sub">
              {meta.low_conf_rejected ?? 0} low-conf boxes filtered
            </div>
          </div>
        )}
      </div>

      {/* B, C, D. Analytics Sub-Views */}
      <div className="card">
        <div className="card-header-row">
          <div>
            <h2>Tracking Analytics &amp; Presence Timeline</h2>
            <p className="card-subtitle">
              Object class distribution and frame-by-frame identity observations ({filteredTracks.length} of {allTracks.length} shown).
            </p>
          </div>

          <div className="segmented-toggle" role="tablist" aria-label="Analytics layout view">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "split"}
              className={`seg-btn ${tab === "split" ? "active" : ""}`}
              onClick={() => setTab("split")}
            >
              Overview
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "timeline"}
              className={`seg-btn ${tab === "timeline" ? "active" : ""}`}
              onClick={() => setTab("timeline")}
            >
              Timeline Focus
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "categories"}
              className={`seg-btn ${tab === "categories" ? "active" : ""}`}
              onClick={() => setTab("categories")}
            >
              Categories ({categories.length})
            </button>
          </div>
        </div>

        <div className={`analytics-panels ${tab === "split" ? "is-split" : "is-single"}`}>
          {(tab === "split" || tab === "categories") && (
            <div className="surface-elevated">
              <div className="panel-subhead">
                <h3>Object Category Breakdown</h3>
                {activeClassFilter !== "all" && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => onSelectClassFilter("all")}
                  >
                    Clear &quot;{activeClassFilter}&quot;
                  </button>
                )}
              </div>
              <CategoryBreakdownChart
                categories={categories}
                activeClassFilter={activeClassFilter}
                onSelectCategory={onSelectClassFilter}
              />
            </div>
          )}

          {(tab === "split" || tab === "timeline") && (
            <div className="surface-elevated">
              <div className="panel-subhead">
                <h3>Multi-Track Presence Timeline</h3>
                <span className="badge badge-neutral tabular-nums">
                  {filteredTracks.length} {filteredTracks.length === 1 ? "row" : "rows"}
                </span>
              </div>
              <TrackPresenceTimeline
                tracks={filteredTracks}
                totalFrames={meta.total_frames}
                selectedTrackId={selectedTrackId}
                onSelectTrack={onSelectTrack}
              />
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
