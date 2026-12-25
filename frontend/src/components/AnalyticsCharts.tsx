import { TrackSummary } from "../types";
import { getObservedFrameIntervals, trackColor } from "../utils/trackUtils";

export interface CategoryStat {
  name: string;
  count: number;
  pct: number;
  totalHits: number;
}

interface CategoryBreakdownProps {
  categories: CategoryStat[];
  activeClassFilter: string;
  onSelectCategory: (className: string) => void;
}

export function CategoryBreakdownChart({
  categories,
  activeClassFilter,
  onSelectCategory,
}: CategoryBreakdownProps) {
  if (categories.length === 0) {
    return (
      <div className="empty-box">
        No object category detections available in this job.
      </div>
    );
  }

  return (
    <div className="category-bars-list">
      {categories.map((cat) => {
        const isActive = activeClassFilter === cat.name;
        return (
          <button
            key={cat.name}
            type="button"
            className={`category-bar-item ${isActive ? "active" : ""}`}
            onClick={() => onSelectCategory(isActive ? "all" : cat.name)}
            aria-pressed={isActive}
          >
            <div className="category-bar-head">
              <span className="category-name">{cat.name}</span>
              <span className="category-counts tabular-nums">
                <strong>{cat.count}</strong> IDs ({cat.pct.toFixed(1)}%) &middot;{" "}
                {cat.totalHits} hits
              </span>
            </div>
            <div className="category-bar-track">
              <div
                className="category-bar-fill"
                style={{ width: `${Math.max(4, cat.pct)}%` }}
              />
            </div>
          </button>
        );
      })}
    </div>
  );
}

interface PresenceTimelineProps {
  tracks: TrackSummary[];
  totalFrames: number;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number) => void;
}

export function TrackPresenceTimeline({
  tracks,
  totalFrames,
  selectedTrackId,
  onSelectTrack,
}: PresenceTimelineProps) {
  const safeTotal = Math.max(totalFrames, 1);

  if (tracks.length === 0) {
    return (
      <div className="empty-box">
        No identities match the active filter for timeline visualization.
      </div>
    );
  }

  const midFrame = Math.max(1, Math.round(safeTotal / 2));

  return (
    <div className="presence-timeline-wrap">
      <div className="presence-axis-header tabular-nums">
        <span className="presence-id-col">Identity</span>
        <div className="presence-axis-scale">
          <span>F1</span>
          <span>F{midFrame}</span>
          <span>F{safeTotal}</span>
        </div>
        <span className="presence-span-col">Span</span>
      </div>

      <div className="presence-rows-scroll" role="list" aria-label="Track presence timeline">
        {tracks.map((trk) => {
          const isSelected = selectedTrackId === trk.track_id;
          const color = trackColor(trk.track_id);
          const intervals = getObservedFrameIntervals(trk);

          const spanLeftPct = Math.max(
            0,
            Math.min(100, ((trk.first_seen_frame - 1) / safeTotal) * 100)
          );
          const spanRightPct = Math.max(
            spanLeftPct,
            Math.min(100, (trk.last_seen_frame / safeTotal) * 100)
          );
          const spanWidthPct = Math.max(0.8, spanRightPct - spanLeftPct);

          return (
            <button
              key={trk.track_id}
              type="button"
              role="listitem"
              aria-pressed={isSelected}
              className={`presence-row ${isSelected ? "selected" : ""}`}
              onClick={() => onSelectTrack(trk.track_id)}
              title={`Track #${trk.track_id} (${trk.class_name || "target"}): F${trk.first_seen_frame}-F${trk.last_seen_frame}, ${trk.total_hits} observed hits`}
            >
              <span className="presence-id-col tabular-nums">
                <span className="id-swatch" style={{ backgroundColor: color }} />
                <strong>#{trk.track_id}</strong>
              </span>

              <span className="presence-lane">
                {/* Dashed span from first_seen_frame to last_seen_frame shows gaps */}
                <span
                  className="presence-span-gap"
                  style={{
                    left: `${spanLeftPct}%`,
                    width: `${spanWidthPct}%`,
                  }}
                />

                {/* Solid segments rendered strictly where observed trajectory frames exist */}
                {intervals.map((iv) => {
                  const leftPct = Math.max(
                    0,
                    Math.min(100, ((iv.start - 1) / safeTotal) * 100)
                  );
                  const widthPct = Math.max(
                    0.9,
                    ((iv.end - iv.start + 1) / safeTotal) * 100
                  );
                  return (
                    <span
                      key={`${iv.start}-${iv.end}`}
                      className="presence-observed-seg"
                      style={{
                        left: `${leftPct}%`,
                        width: `${Math.min(100 - leftPct, widthPct)}%`,
                        backgroundColor: color,
                      }}
                    />
                  );
                })}
              </span>

              <span className="presence-span-col mono tabular-nums">
                F{trk.first_seen_frame}&ndash;{trk.last_seen_frame}
              </span>
            </button>
          );
        })}
      </div>

      <div className="trajectory-legend">
        <span className="legend-chip">
          <span className="legend-solid" /> Observed trajectory frames
        </span>
        <span className="legend-chip">
          <span className="legend-dashed" /> Unobserved gap between first &amp; last seen
        </span>
        <span>Click any row to isolate identity</span>
      </div>
    </div>
  );
}
