import { TrackSummary } from "../types";

export function trackColor(trackId: number): string {
  const hue = (trackId * 47 * 2) % 360;
  return `hsl(${hue}, 82%, 60%)`;
}

export function trackDurationSec(track: TrackSummary): number {
  return Math.max(0, Number((track.last_seen_sec - track.first_seen_sec).toFixed(2)));
}

export function trackFrameSpan(track: TrackSummary): number {
  return Math.max(1, track.last_seen_frame - track.first_seen_frame + 1);
}

export interface FrameInterval {
  start: number;
  end: number;
}

/**
 * Group genuinely recorded trajectory observation frames into contiguous intervals.
 * Does not interpolate missed/unobserved gap frames.
 */
export function getObservedFrameIntervals(track: TrackSummary): FrameInterval[] {
  if (!track.trajectory || track.trajectory.length === 0) {
    return [];
  }
  const uniqueFrames = Array.from(
    new Set(
      track.trajectory
        .map((pt) => pt.frame)
        .filter((f) => Number.isFinite(f) && f >= 1)
    )
  ).sort((a, b) => a - b);

  if (uniqueFrames.length === 0) return [];

  const intervals: FrameInterval[] = [];
  let start = uniqueFrames[0];
  let prev = uniqueFrames[0];
  for (let i = 1; i < uniqueFrames.length; i += 1) {
    const f = uniqueFrames[i];
    if (f === prev + 1) {
      prev = f;
    } else {
      intervals.push({ start, end: prev });
      start = f;
      prev = f;
    }
  }
  intervals.push({ start, end: prev });
  return intervals;
}
