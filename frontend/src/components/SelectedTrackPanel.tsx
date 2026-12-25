import { useMemo } from "react";
import { TrackSummary } from "../types";
import {
  trackColor,
  trackDurationSec,
  trackFrameSpan,
} from "../utils/trackUtils";
import { CloseIcon, CrosshairIcon } from "./Icons";

interface SelectedTrackPanelProps {
  track: TrackSummary | null;
  totalFrames: number;
  onClearSelection: () => void;
}

export function SelectedTrackPanel({
  track,
  totalFrames,
  onClearSelection,
}: SelectedTrackPanelProps) {
  const pathTelemetry = useMemo(() => {
    if (!track || track.trajectory.length === 0) {
      return null;
    }
    const pts = track.trajectory;
    const first = pts[0];
    const last = pts[pts.length - 1];
    const netDisplacement = Math.hypot(last.cx - first.cx, last.cy - first.cy);

    let totalPathLen = 0;
    for (let i = 1; i < pts.length; i += 1) {
      totalPathLen += Math.hypot(
        pts[i].cx - pts[i - 1].cx,
        pts[i].cy - pts[i - 1].cy
      );
    }

    return {
      pointCount: pts.length,
      startX: first.cx,
      startY: first.cy,
      endX: last.cx,
      endY: last.cy,
      netDisplacement: Math.round(netDisplacement),
      totalPathLen: Math.round(totalPathLen),
      lastBbox: last.bbox.map((v) => Math.round(v)),
    };
  }, [track]);

  if (!track) {
    return (
      <div className="selected-track-empty">
        <CrosshairIcon size={20} />
        <div>
          <strong>No Identity Selected</strong>
          <p>
            Click any row in the Identity Registry, bar in the Presence Timeline, or path in the Trajectory Viewer to inspect coordinates, detection hits, and span details.
          </p>
        </div>
      </div>
    );
  }

  const color = trackColor(track.track_id);
  const durSec = trackDurationSec(track);
  const frameSpan = trackFrameSpan(track);
  const clipCoveragePct = Math.min(
    100,
    Math.round((frameSpan / Math.max(totalFrames, 1)) * 100)
  );
  const hitDensityPct = Math.min(
    100,
    Math.round((track.total_hits / frameSpan) * 100)
  );

  return (
    <div className="selected-track-card">
      <div className="selected-track-head">
        <div className="file-row">
          <span
            className="id-swatch id-swatch-lg"
            style={{ backgroundColor: color }}
          />
          <div>
            <div className="file-row" style={{ gap: 8 }}>
              <h3 className="selected-track-title tabular-nums">
                Track #{track.track_id}
              </h3>
              <span className="badge badge-blue">
                {track.class_name || "target"}
                {typeof track.class_id === "number" ? ` (cls ${track.class_id})` : ""}
              </span>
            </div>
            <p className="card-subtitle tabular-nums">
              Confirmed for {durSec.toFixed(2)}s across {frameSpan} frames ({clipCoveragePct}% of clip)
            </p>
          </div>
        </div>

        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={onClearSelection}
        >
          <CloseIcon size={14} />
          <span>Deselect</span>
        </button>
      </div>

      <div className="selected-track-metrics tabular-nums">
        <div className="meta-kv">
          <span className="meta-k">First Seen</span>
          <span className="meta-v">
            F{track.first_seen_frame} ({track.first_seen_sec}s)
          </span>
        </div>
        <div className="meta-kv">
          <span className="meta-k">Last Seen</span>
          <span className="meta-v">
            F{track.last_seen_frame} ({track.last_seen_sec}s)
          </span>
        </div>
        <div className="meta-kv">
          <span className="meta-k">Observed Hits</span>
          <span className="meta-v">
            {track.total_hits} ({hitDensityPct}% of span)
          </span>
        </div>
        <div className="meta-kv">
          <span className="meta-k">Latest Confidence</span>
          <span className="meta-v">{(track.confidence * 100).toFixed(1)}%</span>
        </div>
        <div className="meta-kv">
          <span className="meta-k">Trajectory Points</span>
          <span className="meta-v">{track.trajectory.length} points</span>
        </div>
        <div className="meta-kv">
          <span className="meta-k">Net Displacement</span>
          <span className="meta-v">
            {pathTelemetry ? `${pathTelemetry.netDisplacement} px` : "Unavailable"}
          </span>
        </div>
      </div>

      {pathTelemetry && (
        <div className="selected-track-coords mono tabular-nums">
          <span>
            Start Center: ({pathTelemetry.startX}, {pathTelemetry.startY}) px
          </span>
          <span>
            End Center: ({pathTelemetry.endX}, {pathTelemetry.endY}) px
          </span>
          <span>Path Travel: {pathTelemetry.totalPathLen} px</span>
          <span>
            Latest Box [x,y,w,h]: [{pathTelemetry.lastBbox.join(", ")}]
          </span>
        </div>
      )}
    </div>
  );
}
