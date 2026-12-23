export interface TrajectoryPoint {
  frame: number;
  bbox: [number, number, number, number];
  cx: number;
  cy: number;
}

export interface TrackSummary {
  track_id: number;
  class_name?: string;
  first_seen_frame: number;
  last_seen_frame: number;
  first_seen_sec: number;
  last_seen_sec: number;
  total_hits: number;
  confidence: number;
  trajectory: TrajectoryPoint[];
}

export interface JobMetadata {
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  duration_sec: number;
  processing_time_sec: number;
  processing_fps: number;
  tracker_mode: string;
  cmc_enabled: boolean;
  cmc_fallbacks: number;
  detector_backend: string;
  total_tracks: number;
}

export interface TrackJobResponse {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress: number;
  processed_frames: number;
  total_frames: number;
  message: string;
  error: string | null;
  original_video_url: string | null;
  annotated_video_url: string | null;
  metadata: JobMetadata | null;
  tracks: TrackSummary[] | null;
}

export interface HealthResponse {
  status: string;
  ready: boolean;
  version: string;
  tracker: string;
  tracker_mode: string;
  detector: string;
  detector_backend: string;
}

export interface SampleInfo {
  name: string;
  size_bytes: number;
}
