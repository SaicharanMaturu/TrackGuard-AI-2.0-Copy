import React, { useMemo, useRef, useState } from "react";
import { TrackSummary } from "../types";
import { trackColor } from "../utils/trackUtils";
import { RotateCcwIcon, ZoomInIcon, ZoomOutIcon } from "./Icons";

interface Props {
  tracks: TrackSummary[];
  width: number;
  height: number;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number) => void;
}

function getDirectionMarker(
  pts: { cx: number; cy: number }[]
): { x: number; y: number; angleDeg: number } | null {
  if (pts.length < 2) return null;
  const end = pts[pts.length - 1];
  for (let i = pts.length - 2; i >= 0; i -= 1) {
    const dx = end.cx - pts[i].cx;
    const dy = end.cy - pts[i].cy;
    if (Math.hypot(dx, dy) >= 6) {
      return {
        x: end.cx,
        y: end.cy,
        angleDeg: (Math.atan2(dy, dx) * 180) / Math.PI,
      };
    }
  }
  return null;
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

  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragStartRef = useRef<{
    clientX: number;
    clientY: number;
    panX: number;
    panY: number;
    moved: boolean;
  } | null>(null);

  const padLeft = Math.max(36, Math.round(safeW * 0.065));
  const padBottom = Math.max(24, Math.round(safeH * 0.065));
  const padTop = Math.max(14, Math.round(safeH * 0.035));
  const padRight = Math.max(16, Math.round(safeW * 0.03));

  const fullW = safeW + padLeft + padRight;
  const fullH = safeH + padTop + padBottom;

  const viewW = fullW / zoom;
  const viewH = fullH / zoom;
  const maxPanX = Math.max(0, fullW - viewW);
  const maxPanY = Math.max(0, fullH - viewH);
  const clampedPanX = Math.max(0, Math.min(maxPanX, pan.x));
  const clampedPanY = Math.max(0, Math.min(maxPanY, pan.y));

  const xTicks = useMemo(
    () => [0, 0.25, 0.5, 0.75, 1].map((r) => Math.round(safeW * r)),
    [safeW]
  );
  const yTicks = useMemo(
    () => [0, 0.25, 0.5, 0.75, 1].map((r) => Math.round(safeH * r)),
    [safeH]
  );

  if (tracks.length === 0) {
    return (
      <div className="empty-box">
        No confirmed tracks recorded in this video clip.
      </div>
    );
  }

  const handleZoom = (delta: number) => {
    setZoom((prev) => {
      const next = Math.max(1, Math.min(4, Number((prev + delta).toFixed(2))));
      if (next === 1) {
        setPan({ x: 0, y: 0 });
      }
      return next;
    });
  };

  const handleResetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const axisFontSize = Math.max(10, Math.round(safeW / 54));
  const labelFontSize = Math.max(11, Math.round(safeW / 46));
  const showAllLabels = tracks.length <= 10 || zoom >= 1.5;

  return (
    <div className="trajectory-wrapper">
      <div className="trajectory-toolbar">
        <span className="trajectory-dims mono tabular-nums">
          Image Plane: {safeW} &times; {safeH} px
          {zoom > 1 ? ` · Zoom ${zoom.toFixed(1)}x` : ""}
        </span>
        <div className="trajectory-zoom-controls">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            disabled={zoom <= 1}
            onClick={() => handleZoom(-0.5)}
            aria-label="Zoom out trajectory canvas"
            title="Zoom out"
          >
            <ZoomOutIcon size={14} />
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            disabled={zoom >= 4}
            onClick={() => handleZoom(0.5)}
            aria-label="Zoom in trajectory canvas"
            title="Zoom in"
          >
            <ZoomInIcon size={14} />
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            disabled={zoom === 1 && pan.x === 0 && pan.y === 0}
            onClick={handleResetView}
            aria-label="Reset trajectory zoom and pan"
            title="Reset view"
          >
            <RotateCcwIcon size={13} />
          </button>
        </div>
      </div>

      <svg
        viewBox={`${clampedPanX} ${clampedPanY} ${viewW} ${viewH}`}
        className={`trajectory-svg ${zoom > 1 ? "is-pannable" : ""}`}
        role="img"
        aria-label="2D image-plane track trajectories"
        onMouseDown={(e) => {
          if (zoom <= 1) return;
          dragStartRef.current = {
            clientX: e.clientX,
            clientY: e.clientY,
            panX: clampedPanX,
            panY: clampedPanY,
            moved: false,
          };
        }}
        onMouseMove={(e) => {
          if (!dragStartRef.current || zoom <= 1) return;
          const svgEl = e.currentTarget;
          const rect = svgEl.getBoundingClientRect();
          if (rect.width <= 0 || rect.height <= 0) return;
          const dxPx = e.clientX - dragStartRef.current.clientX;
          const dyPx = e.clientY - dragStartRef.current.clientY;
          if (Math.hypot(dxPx, dyPx) > 4) {
            dragStartRef.current.moved = true;
          }
          const scaleX = viewW / rect.width;
          const scaleY = viewH / rect.height;
          setPan({
            x: Math.max(0, Math.min(maxPanX, dragStartRef.current.panX - dxPx * scaleX)),
            y: Math.max(0, Math.min(maxPanY, dragStartRef.current.panY - dyPx * scaleY)),
          });
        }}
        onMouseUp={() => {
          window.setTimeout(() => {
            dragStartRef.current = null;
          }, 0);
        }}
        onMouseLeave={() => {
          dragStartRef.current = null;
        }}
      >
        {/* Plot area background */}
        <rect
          x={padLeft}
          y={padTop}
          width={safeW}
          height={safeH}
          fill="#060a13"
          stroke="#1a2740"
          strokeWidth={1.25 / zoom}
        />

        {/* Coordinate Grid Lines & X/Y Axis Ticks */}
        {xTicks.map((tick) => {
          const xPos = padLeft + tick;
          return (
            <g key={`x-${tick}`}>
              <line
                x1={xPos}
                y1={padTop}
                x2={xPos}
                y2={padTop + safeH}
                stroke="#142034"
                strokeDasharray="4 4"
                strokeWidth={1 / zoom}
              />
              <text
                x={xPos}
                y={padTop + safeH + axisFontSize + 5}
                textAnchor="middle"
                fill="#8494ad"
                fontSize={axisFontSize}
                fontFamily="monospace"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {yTicks.map((tick) => {
          const yPos = padTop + tick;
          return (
            <g key={`y-${tick}`}>
              <line
                x1={padLeft}
                y1={yPos}
                x2={padLeft + safeW}
                y2={yPos}
                stroke="#142034"
                strokeDasharray="4 4"
                strokeWidth={1 / zoom}
              />
              <text
                x={padLeft - 6}
                y={yPos + axisFontSize * 0.35}
                textAnchor="end"
                fill="#8494ad"
                fontSize={axisFontSize}
                fontFamily="monospace"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {/* Trajectories rendered inside plot space */}
        <g transform={`translate(${padLeft}, ${padTop})`}>
          {tracks.map((trk) => {
            const isSelected = selectedTrackId === trk.track_id;
            const dimOther = selectedTrackId !== null && !isSelected;
            const color = trackColor(trk.track_id);
            const pts = trk.trajectory.map((p) => `${p.cx},${p.cy}`).join(" ");
            const first = trk.trajectory[0];
            const last = trk.trajectory[trk.trajectory.length - 1];
            const arrow = getDirectionMarker(trk.trajectory);
            const showLabel = isSelected || (!dimOther && showAllLabels);

            return (
              <g
                key={trk.track_id}
                style={{
                  cursor: "pointer",
                  opacity: dimOther ? 0.16 : 1,
                  transition: "opacity 160ms ease",
                }}
                onClick={() => {
                  if (dragStartRef.current?.moved) return;
                  onSelectTrack(trk.track_id);
                }}
              >
                {pts && (
                  <polyline
                    fill="none"
                    stroke={color}
                    strokeWidth={(isSelected ? 3.8 : 1.9) / Math.sqrt(zoom)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    points={pts}
                  />
                )}
                {first && (
                  <circle
                    cx={first.cx}
                    cy={first.cy}
                    r={(isSelected ? 5 : 3.2) / Math.sqrt(zoom)}
                    fill="#060a13"
                    stroke={color}
                    strokeWidth={2 / Math.sqrt(zoom)}
                  />
                )}
                {arrow && (isSelected || tracks.length <= 15) && (
                  <polygon
                    points="-6,-4 4,0 -6,4"
                    fill={color}
                    transform={`translate(${arrow.x}, ${arrow.y}) rotate(${arrow.angleDeg}) scale(${1 / Math.sqrt(zoom)})`}
                  />
                )}
                {last && !arrow && (
                  <circle
                    cx={last.cx}
                    cy={last.cy}
                    r={(isSelected ? 5.5 : 3.6) / Math.sqrt(zoom)}
                    fill={color}
                  />
                )}
                {last && showLabel && (
                  <g
                    transform={`translate(${Math.min(safeW - 38, last.cx + 7)}, ${Math.max(
                      16,
                      last.cy - 6
                    )})`}
                  >
                    <rect
                      x={-3}
                      y={-labelFontSize}
                      width={String(trk.track_id).length * labelFontSize * 0.65 + 14}
                      height={labelFontSize + 5}
                      rx={4}
                      fill="rgba(6, 10, 19, 0.86)"
                      stroke={isSelected ? color : "#1a2740"}
                      strokeWidth={1 / Math.sqrt(zoom)}
                    />
                    <text
                      x={3}
                      y={1}
                      fill={color}
                      fontSize={labelFontSize}
                      fontWeight={isSelected ? 700 : 600}
                      fontFamily="monospace"
                    >
                      #{trk.track_id}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </g>
      </svg>

      <div className="trajectory-legend">
        <span>Hollow circle: Start (cx, cy)</span>
        <span>Arrow / Dot: End direction</span>
        <span>Axes: Image pixels (X / Y)</span>
        <span>Click any path to isolate ID{zoom > 1 ? " · Drag canvas to pan" : ""}</span>
      </div>
    </div>
  );
};
