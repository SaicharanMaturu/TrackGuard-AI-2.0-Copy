import { useMemo, useState } from "react";
import { TrackJobResponse, TrackSummary } from "../types";
import { trackColor, trackDurationSec } from "../utils/trackUtils";
import {
  ArrowUpDownIcon,
  CloseIcon,
  DownloadIcon,
  SearchIcon,
} from "./Icons";

export type SortField =
  | "track_id"
  | "class_name"
  | "first_seen_frame"
  | "last_seen_frame"
  | "duration"
  | "total_hits"
  | "confidence";

interface IdentityRegistryProps {
  job: TrackJobResponse;
  allTracks: TrackSummary[];
  filteredTracks: TrackSummary[];
  totalFrames: number;
  selectedTrackId: number | null;
  searchQuery: string;
  classFilter: string;
  onChangeSearch: (q: string) => void;
  onChangeClassFilter: (cls: string) => void;
  onSelectTrack: (trackId: number) => void;
  onClearSelection: () => void;
}

function csvEscape(val: unknown): string {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function triggerTextDownload(content: string, mimeType: string, filename: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function IdentityRegistry({
  job,
  allTracks,
  filteredTracks,
  totalFrames,
  selectedTrackId,
  searchQuery,
  classFilter,
  onChangeSearch,
  onChangeClassFilter,
  onSelectTrack,
  onClearSelection,
}: IdentityRegistryProps) {
  const [sortField, setSortField] = useState<SortField>("track_id");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");

  const classOptions = useMemo(() => {
    return Array.from(
      new Set(allTracks.map((t) => t.class_name || "target"))
    ).sort();
  }, [allTracks]);

  const sortedTracks = useMemo(() => {
    const list = [...filteredTracks];
    list.sort((a, b) => {
      let cmp = 0;
      if (sortField === "track_id") cmp = a.track_id - b.track_id;
      else if (sortField === "first_seen_frame")
        cmp = a.first_seen_frame - b.first_seen_frame;
      else if (sortField === "last_seen_frame")
        cmp = a.last_seen_frame - b.last_seen_frame;
      else if (sortField === "duration")
        cmp = trackDurationSec(a) - trackDurationSec(b);
      else if (sortField === "total_hits") cmp = a.total_hits - b.total_hits;
      else if (sortField === "confidence") cmp = a.confidence - b.confidence;
      else
        cmp = (a.class_name || "target").localeCompare(b.class_name || "target");

      return sortDir === "asc" ? cmp : -cmp;
    });
    return list;
  }, [filteredTracks, sortField, sortDir]);

  const handleHeaderSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortField(field);
      setSortDir(field === "track_id" || field === "first_seen_frame" ? "asc" : "desc");
    }
  };

  const handleExportJson = () => {
    const payload = {
      job_id: job.job_id,
      completed_at: job.completed_at ?? null,
      metadata: job.metadata,
      exported_tracks_count: sortedTracks.length,
      tracks: sortedTracks.map((t) => ({
        ...t,
        duration_sec: trackDurationSec(t),
      })),
    };
    triggerTextDownload(
      JSON.stringify(payload, null, 2),
      "application/json;charset=utf-8",
      `trackguard_${job.job_id}_identities.json`
    );
  };

  const handleExportCsv = () => {
    const headers = [
      "track_id",
      "class_id",
      "class_name",
      "first_seen_frame",
      "last_seen_frame",
      "first_seen_sec",
      "last_seen_sec",
      "duration_sec",
      "total_hits",
      "confidence",
      "trajectory_points",
    ];
    const rows = sortedTracks.map((t) =>
      [
        t.track_id,
        t.class_id ?? "",
        t.class_name || "target",
        t.first_seen_frame,
        t.last_seen_frame,
        t.first_seen_sec,
        t.last_seen_sec,
        trackDurationSec(t),
        t.total_hits,
        t.confidence,
        t.trajectory.length,
      ]
        .map(csvEscape)
        .join(",")
    );
    triggerTextDownload(
      [headers.join(","), ...rows].join("\n"),
      "text/csv;charset=utf-8",
      `trackguard_${job.job_id}_identities.csv`
    );
  };

  const safeTotalFrames = Math.max(totalFrames, 1);

  return (
    <div className="registry-panel">
      <div className="registry-toolbar">
        <div className="registry-filters">
          <div className="search-input-wrap">
            <SearchIcon size={14} className="search-icon" />
            <input
              type="text"
              className="text-input search-input"
              placeholder="Search Track ID (e.g. 4)"
              aria-label="Search identity registry by Track ID"
              value={searchQuery}
              onChange={(e) => onChangeSearch(e.target.value)}
            />
          </div>

          <select
            className="select-input registry-select"
            aria-label="Filter identities by object class"
            value={classFilter}
            onChange={(e) => onChangeClassFilter(e.target.value)}
          >
            <option value="all">All Classes ({allTracks.length})</option>
            {classOptions.map((cls) => (
              <option key={cls} value={cls}>
                {cls}
              </option>
            ))}
          </select>

          <select
            className="select-input registry-select"
            aria-label="Sort identities"
            value={`${sortField}:${sortDir}`}
            onChange={(e) => {
              const [field, dir] = e.target.value.split(":") as [SortField, "asc" | "desc"];
              setSortField(field);
              setSortDir(dir);
            }}
          >
            <option value="track_id:asc">Sort: Track ID (Asc)</option>
            <option value="track_id:desc">Sort: Track ID (Desc)</option>
            <option value="total_hits:desc">Sort: Most Detections</option>
            <option value="duration:desc">Sort: Longest Duration</option>
            <option value="first_seen_frame:asc">Sort: First Seen</option>
            <option value="confidence:desc">Sort: Confidence</option>
          </select>
        </div>

        <div className="registry-actions">
          {selectedTrackId !== null && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onClearSelection}
            >
              <CloseIcon size={13} />
              <span>Clear #{selectedTrackId}</span>
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={sortedTracks.length === 0}
            onClick={handleExportJson}
          >
            <DownloadIcon size={13} />
            <span>JSON</span>
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={sortedTracks.length === 0}
            onClick={handleExportCsv}
          >
            <DownloadIcon size={13} />
            <span>CSV</span>
          </button>
        </div>
      </div>

      {sortedTracks.length === 0 ? (
        <div className="empty-box">
          <p style={{ margin: "0 0 10px" }}>
            No tracked identities match the current search or class filter.
          </p>
          {(searchQuery || classFilter !== "all") && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => {
                onChangeSearch("");
                onChangeClassFilter("all");
              }}
            >
              Reset Filters
            </button>
          )}
        </div>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("track_id")}
                  >
                    <span>ID</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("class_name")}
                  >
                    <span>Class</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("first_seen_frame")}
                  >
                    <span>First Seen</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("last_seen_frame")}
                  >
                    <span>Last Seen</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("duration")}
                  >
                    <span>Duration</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("total_hits")}
                  >
                    <span>Hits</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>
                  <button
                    type="button"
                    className="th-sort-btn"
                    onClick={() => handleHeaderSort("confidence")}
                  >
                    <span>Conf</span>
                    <ArrowUpDownIcon size={12} />
                  </button>
                </th>
                <th>Span</th>
              </tr>
            </thead>
            <tbody>
              {sortedTracks.map((t) => {
                const durSec = trackDurationSec(t);
                const leftPct =
                  ((t.first_seen_frame - 1) / safeTotalFrames) * 100;
                const widthPct = Math.max(
                  4,
                  ((t.last_seen_frame - t.first_seen_frame + 1) / safeTotalFrames) *
                    100
                );
                const isSel = selectedTrackId === t.track_id;
                const color = trackColor(t.track_id);
                return (
                  <tr
                    key={t.track_id}
                    tabIndex={0}
                    aria-selected={isSel}
                    className={isSel ? "selected" : ""}
                    onClick={() => onSelectTrack(t.track_id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectTrack(t.track_id);
                      }
                    }}
                  >
                    <td>
                      <span className="file-row" style={{ gap: 7 }}>
                        <span
                          className="id-swatch"
                          style={{ backgroundColor: color }}
                        />
                        <strong>#{t.track_id}</strong>
                      </span>
                    </td>
                    <td>
                      <span className="badge badge-neutral">
                        {t.class_name || "target"}
                      </span>
                    </td>
                    <td className="mono">
                      F{t.first_seen_frame} ({t.first_seen_sec}s)
                    </td>
                    <td className="mono">
                      F{t.last_seen_frame} ({t.last_seen_sec}s)
                    </td>
                    <td className="mono">{durSec.toFixed(2)}s</td>
                    <td className="mono">{t.total_hits}</td>
                    <td className="mono">{(t.confidence * 100).toFixed(0)}%</td>
                    <td>
                      <div className="span-bar-bg">
                        <div
                          className="span-bar-fill"
                          style={{
                            left: `${Math.min(96, leftPct)}%`,
                            width: `${Math.min(100 - leftPct, widthPct)}%`,
                            background: color,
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
      )}
    </div>
  );
}
