"""Main TrackGuard multi-object tracker orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from trackguard.config import TrackerConfig
from trackguard.tracker.association import AssociationResult, associate_tracks_to_detections
from trackguard.tracker.geometry import Detection
from trackguard.tracker.kalman import BoxKalmanFilter
from trackguard.tracker.track import Track, TrackHistoryPoint, TrackState


class CameraMotionEstimatorProtocol(Protocol):
    """Protocol for pluggable camera motion compensation."""

    def estimate(
        self,
        frame: np.ndarray | None,
        foreground_boxes_tlwh: list[np.ndarray],
        coord_scale: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[np.ndarray, dict]: ...


@dataclass
class FrameDiagnostics:
    """Optional per-frame tracking diagnostics for evaluation and ID-switch debugging."""

    frame_idx: int
    num_detections: int
    num_active_tracks: int
    confirmed_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    tentative_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    created_track_ids: list[int] = field(default_factory=list)
    deleted_track_ids: list[int] = field(default_factory=list)
    cmc_info: dict = field(default_factory=dict)


class TrackGuardTracker:
    """Motion-aware Multi-Object Tracker with optional Camera Motion Compensation."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        cmc_estimator: CameraMotionEstimatorProtocol | None = None,
    ) -> None:
        self.config = config or TrackerConfig()
        self.kf = BoxKalmanFilter(self.config.kalman)
        self.cmc_estimator = cmc_estimator
        self._next_id = 1
        self.tracks: list[Track] = []
        self.archive: dict[int, Track] = {}
        self.frame_diagnostics: list[FrameDiagnostics] = []

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _create_track(self, detection: Detection, frame_idx: int) -> Track:
        mean, cov = self.kf.initiate(detection.bbox_cxcywh)
        tid = self._allocate_id()
        tlwh = [round(float(v), 2) for v in detection.bbox_tlwh.tolist()]
        track = Track(
            track_id=tid,
            mean=mean,
            cov=cov,
            first_frame=frame_idx,
            last_frame=frame_idx,
            confidence=float(detection.confidence),
            class_id=detection.class_id,
            hits=1,
            age=1,
            time_since_update=0,
            state=(
                TrackState.CONFIRMED
                if self.config.lifecycle.min_hits_to_confirm <= 1
                else TrackState.TENTATIVE
            ),
            confirmed_at_frame=(
                frame_idx if self.config.lifecycle.min_hits_to_confirm <= 1 else None
            ),
            history=[
                TrackHistoryPoint(
                    frame_idx=frame_idx,
                    bbox_tlwh=tlwh,
                    predicted_tlwh=tlwh,
                    confidence=round(float(detection.confidence), 4),
                    matched=True,
                )
            ],
        )
        self.archive[tid] = track
        return track

    def step(
        self,
        detections: list[Detection],
        frame_idx: int,
        frame: np.ndarray | None = None,
        dt: float = 1.0,
        coord_scale: tuple[float, float] = (1.0, 1.0),
        record_diagnostics: bool = False,
    ) -> list[Track]:
        """Advance tracker by one frame and return currently confirmed active tracks.

        Args:
            detections: Raw detections for this frame (filtered by min_det_confidence).
            frame_idx: 1-based or 0-based frame index.
            frame: Optional BGR image frame used when CMC is enabled.
            dt: Elapsed time in nominal frame units (default 1.0).
            coord_scale: (seq_w / frame_w, seq_h / frame_h) scaling from image pixels to box coordinates.
            record_diagnostics: Whether to store per-frame matching diagnostics.
        """
        filtered_dets = [
            d
            for d in detections
            if d.confidence >= self.config.association.min_det_confidence
            and d.bbox_tlwh[2] > 1.0
            and d.bbox_tlwh[3] > 1.0
        ]

        # 1. Kalman motion prediction for all active tracks
        for track in self.tracks:
            track.predict(self.kf, dt=dt)

        # 2. Optional Camera Motion Compensation (Version B)
        cmc_info: dict = {"enabled": False, "used_fallback": False}
        if self.config.cmc.enabled and self.cmc_estimator is not None:
            fg_boxes = [d.bbox_tlwh for d in filtered_dets]
            affine_2x3, cmc_info = self.cmc_estimator.estimate(
                frame=frame,
                foreground_boxes_tlwh=fg_boxes,
                coord_scale=coord_scale,
            )
            if not cmc_info.get("used_fallback", False):
                for track in self.tracks:
                    track.apply_camera_motion(affine_2x3)

        # 3. Two-stage custom association: confirmed tracks first, then tentative tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed]
        tentative_tracks = [t for t in self.tracks if not t.is_confirmed]

        diag = FrameDiagnostics(
            frame_idx=frame_idx,
            num_detections=len(filtered_dets),
            num_active_tracks=len(self.tracks),
            cmc_info=cmc_info,
        )

        if self.config.association.confirmed_first:
            res_conf = associate_tracks_to_detections(
                confirmed_tracks, filtered_dets, self.config.association
            )
            for m in res_conf.matches:
                trk = confirmed_tracks[m.track_idx]
                det = filtered_dets[m.det_idx]
                trk.update(self.kf, det, frame_idx, self.config.lifecycle)
                if record_diagnostics:
                    diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

            for t_idx in res_conf.unmatched_track_indices:
                confirmed_tracks[t_idx].mark_missed(self.config.lifecycle)

            rem_dets = [filtered_dets[j] for j in res_conf.unmatched_det_indices]
            res_tent = associate_tracks_to_detections(
                tentative_tracks, rem_dets, self.config.association
            )
            for m in res_tent.matches:
                trk = tentative_tracks[m.track_idx]
                det = rem_dets[m.det_idx]
                orig_det_idx = res_conf.unmatched_det_indices[m.det_idx]
                trk.update(self.kf, det, frame_idx, self.config.lifecycle)
                if record_diagnostics:
                    diag.tentative_matches.append(
                        (trk.track_id, orig_det_idx, m.cost, m.iou)
                    )

            for t_idx in res_tent.unmatched_track_indices:
                tentative_tracks[t_idx].mark_missed(self.config.lifecycle)

            unmatched_det_Indices = [
                res_conf.unmatched_det_indices[j]
                for j in res_tent.unmatched_det_indices
            ]
        else:
            res_all: AssociationResult = associate_tracks_to_detections(
                self.tracks, filtered_dets, self.config.association
            )
            for m in res_all.matches:
                trk = self.tracks[m.track_idx]
                det = filtered_dets[m.det_idx]
                trk.update(self.kf, det, frame_idx, self.config.lifecycle)
                if record_diagnostics:
                    diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

            for t_idx in res_all.unmatched_track_indices:
                self.tracks[t_idx].mark_missed(self.config.lifecycle)

            unmatched_det_Indices = res_all.unmatched_det_indices

        # 4. Create tentative tracks for unmatched detections
        new_tracks: list[Track] = []
        for det_idx in unmatched_det_Indices:
            trk = self._create_track(filtered_dets[det_idx], frame_idx)
            new_tracks.append(trk)
            if record_diagnostics:
                diag.created_track_ids.append(trk.track_id)

        # 5. Prune deleted tracks
        deleted = [t.track_id for t in self.tracks if t.is_deleted]
        if record_diagnostics:
            diag.deleted_track_ids = deleted
            self.frame_diagnostics.append(diag)

        self.tracks = [t for t in self.tracks if not t.is_deleted] + new_tracks

        # Return confirmed tracks updated on this frame (or briefly occluded if desired;
        # standard MOT evaluation outputs active confirmed tracks updated on current frame)
        return [
            t
            for t in self.tracks
            if t.is_confirmed and t.time_since_update == 0
        ]

    def get_all_tracks_summary(self, fps: float = 30.0) -> list[dict]:
        """Return confirmed tracks (those that reached confirmation) with lifecycle metadata."""
        fps_safe = max(float(fps), 1e-3)
        summaries: list[dict] = []
        for tid in sorted(self.archive):
            t = self.archive[tid]
            if t.confirmed_at_frame is None:
                continue
            summaries.append(
                {
                    "track_id": t.track_id,
                    "first_seen_frame": t.first_frame,
                    "last_seen_frame": t.last_frame,
                    "first_seen_sec": round((t.first_frame - 1) / fps_safe, 2)
                    if t.first_frame >= 1
                    else 0.0,
                    "last_seen_sec": round((t.last_frame - 1) / fps_safe, 2)
                    if t.last_frame >= 1
                    else 0.0,
                    "total_hits": t.hits,
                    "confidence": round(t.confidence, 4),
                    "trajectory": [
                        {
                            "frame": pt.frame_idx,
                            "bbox": pt.bbox_tlwh,
                            "cx": round(pt.bbox_tlwh[0] + 0.5 * pt.bbox_tlwh[2], 2),
                            "cy": round(pt.bbox_tlwh[1] + 0.5 * pt.bbox_tlwh[3], 2),
                        }
                        for pt in t.history
                    ],
                }
            )
        return summaries
