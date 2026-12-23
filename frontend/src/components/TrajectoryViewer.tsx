import React from "react";
import { TrackSummary } from "../types";

interface Props {
  tracks: TrackSummary[];
  width: number;
  height: number;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number) => void;
}

function trackColor(trackId: number): string {
  const hue = (trackId * 47 * 2) % 360;
  return `hsl(${hue}, 82%, 60%)`;
}

export const TrajectoryViewer: React.FC<Props> = ({
  tracks,
  width,
  height,
  selectedTrackId,
  onSelectTrack,
}) => {
  const safeW = Math.max(width, 1);
  const safeH = Math.max(height, 1);

  if (tracks.length === 0) {
    return (
      <div className="empty-box">
        No confirmed tracks recorded in this video clip.
      </div>
    );
  }

  return (
    <div className="trajectory-wrapper">
      <svg
        viewBox={`0 0 ${safeW} ${safeH}`}
        className="trajectory-svg"
        role="img"
        aria-label="2D image-plane track trajectories"
      >
        {/* Subtle coordinate grid */}
        <line x1={safeW / 2} y1={0} x2={safeW / 2} y2={safeH} stroke="#1f2d3d" strokeDasharray="6 6" />
        <line x1={0} y1={safeH / 2} x2={safeW} y2={safeH / 2} stroke="#1f2d3d" strokeDasharray="6 6" />

        {tracks.map((trk) => {
          const isSelected = selectedTrackId === trk.track_id;
          const dimOther = selectedTrackId !== null && !isSelected;
          const color = trackColor(trk.track_id);
          const pts = trk.trajectory.map((p) => `${p.cx},${p.cy}`).join(" ");
          const first = trk.trajectory[0];
          const last = trk.trajectory[trk.trajectory.length - 1];

          return (
            <g
              key={trk.track_id}
              style={{ cursor: "pointer", opacity: dimOther ? 0.22 : 1 }}
              onClick={() => onSelectTrack(trk.track_id)}
            >
              {pts && (
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth={isSelected ? 4 : 2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={pts}
                />
              )}
              {first && (
                <circle
                  cx={first.cx}
                  cy={first.cy}
                  r={isSelected ? 5 : 3}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                />
              )}
              {last && (
                <>
                  <circle cx={last.cx} cy={last.cy} r={isSelected ? 6 : 4} fill={color} />
                  <text
                    x={Math.min(safeW - 32, last.cx + 7)}
                    y={Math.max(16, last.cy - 6)}
                    fill={color}
                    fontSize={Math.max(12, Math.round(safeW / 46))}
                    fontWeight={isSelected ? 700 : 500}
                  >
                    #{trk.track_id}
                  </text>
                </>
              )}
            </g>
          );
        })}
      </svg>
      <div className="trajectory-legend">
        <span>Hollow circle: First seen</span>
        <span>Filled dot: Last seen</span>
        <span>Click any trajectory or row to isolate ID</span>
      </div>
    </div>
  );
};
