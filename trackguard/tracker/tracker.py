"""Main TrackGuard multi-object tracker orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from trackguard.config import TrackerConfig
from trackguard.tracker.appearance import extract_clothing_histograms
from trackguard.tracker.association import (
    AssociationResult,
    associate_lost_tracks,
    associate_tracks_to_detections,
)
from trackguard.tracker.geometry import Detection, compute_iou_matrix, cxcywh_to_xyxy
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
    low_conf_candidates: int = 0
    low_conf_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    low_conf_rejected: int = 0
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
        self.low_conf_stats: dict[str, int] = {
            "candidates": 0,
            "matched": 0,
            "rejected": 0,
            "created_tracks": 0,
        }

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _create_track(
        self,
        detection: Detection,
        frame_idx: int,
        appearance_hist: np.ndarray | None = None,
    ) -> Track:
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
            appearance_hist=appearance_hist.copy() if appearance_hist is not None else None,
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
        frame_dt_sec: float | None = None,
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
        assoc_cfg = self.config.association
        valid_size_dets = [
            d for d in detections if d.bbox_tlwh[2] > 1.0 and d.bbox_tlwh[3] > 1.0
        ]
        filtered_dets = [
            d for d in valid_size_dets if d.confidence >= assoc_cfg.min_det_confidence
        ]
        low_dets = (
            [
                d
                for d in valid_size_dets
                if assoc_cfg.low_det_confidence <= d.confidence < assoc_cfg.min_det_confidence
            ]
            if assoc_cfg.enable_low_conf_pass
            else []
        )
        det_hists: list[np.ndarray | None] = (
            extract_clothing_histograms(
                frame,
                [d.bbox_tlwh for d in filtered_dets],
                coord_scale=coord_scale,
                v_weight=assoc_cfg.appearance_v_weight,
            )
            if assoc_cfg.enable_appearance
            else [None] * len(filtered_dets)
        )

        # 1. Kalman motion prediction for all active tracks
        for track in self.tracks:
            track.predict(self.kf, dt=dt, frame_dt_sec=frame_dt_sec)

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

        # 3. High-confidence association: confirmed tracks first, then tentative tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed]
        tentative_tracks = [t for t in self.tracks if not t.is_confirmed]

        diag = FrameDiagnostics(
            frame_idx=frame_idx,
            num_detections=len(filtered_dets),
            num_active_tracks=len(self.tracks),
            low_conf_candidates=len(low_dets),
            cmc_info=cmc_info,
        )

        unmatched_confirmed_tracks: list[Track] = []
        if assoc_cfg.confirmed_first:
            if assoc_cfg.enable_appearance or assoc_cfg.split_active_confirmed:
                # Stage 1a: active visible confirmed tracks (matched on previous frame) first
                active_conf = [t for t in confirmed_tracks if t.time_since_update <= 1]
                coasting_conf = [t for t in confirmed_tracks if t.time_since_update > 1]

                use_1a_app = assoc_cfg.enable_appearance and assoc_cfg.stage1a_refuse_thresh > 0.0
                res_act = associate_tracks_to_detections(
                    active_conf,
                    filtered_dets,
                    assoc_cfg,
                    det_hists=det_hists if use_1a_app else None,
                )
                for m in res_act.matches:
                    trk = active_conf[m.track_idx]
                    det = filtered_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[m.det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

                rem_idx_1a = res_act.unmatched_det_indices
                rem_dets_1a = [filtered_dets[j] for j in rem_idx_1a]
                rem_hists_1a = [det_hists[j] for j in rem_idx_1a]

                # Stage 1b: coasting/lost confirmed tracks with appearance veto & re-ID
                res_lost = associate_lost_tracks(
                    coasting_conf, rem_dets_1a, assoc_cfg, det_hists=rem_hists_1a
                )
                for m in res_lost.matches:
                    trk = coasting_conf[m.track_idx]
                    det = rem_dets_1a[m.det_idx]
                    orig_det_idx = rem_idx_1a[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[orig_det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, orig_det_idx, m.cost, m.iou))

                unmatched_confirmed_tracks = [
                    active_conf[i] for i in res_act.unmatched_track_indices
                ] + [
                    coasting_conf[i] for i in res_lost.unmatched_track_indices
                ]
                rem_after_conf_indices = [rem_idx_1a[j] for j in res_lost.unmatched_det_indices]
            else:
                res_conf = associate_tracks_to_detections(
                    confirmed_tracks, filtered_dets, assoc_cfg
                )
                for m in res_conf.matches:
                    trk = confirmed_tracks[m.track_idx]
                    det = filtered_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[m.det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

                unmatched_confirmed_tracks = [
                    confirmed_tracks[t_idx] for t_idx in res_conf.unmatched_track_indices
                ]
                rem_after_conf_indices = res_conf.unmatched_det_indices

            rem_dets = [filtered_dets[j] for j in rem_after_conf_indices]
            res_tent = associate_tracks_to_detections(
                tentative_tracks, rem_dets, assoc_cfg
            )
            for m in res_tent.matches:
                trk = tentative_tracks[m.track_idx]
                det = rem_dets[m.det_idx]
                orig_det_idx = rem_after_conf_indices[m.det_idx]
                trk.update(
                    self.kf,
                    det,
                    frame_idx,
                    self.config.lifecycle,
                    det_hist=det_hists[orig_det_idx],
                    appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                )
                if record_diagnostics:
                    diag.tentative_matches.append(
                        (trk.track_id, orig_det_idx, m.cost, m.iou)
                    )

            for t_idx in res_tent.unmatched_track_indices:
                tentative_tracks[t_idx].mark_missed(self.config.lifecycle)

            unmatched_det_Indices = [
                rem_after_conf_indices[j]
                for j in res_tent.unmatched_det_indices
            ]
        else:
            res_all: AssociationResult = associate_tracks_to_detections(
                self.tracks, filtered_dets, assoc_cfg
            )
            for m in res_all.matches:
                trk = self.tracks[m.track_idx]
                det = filtered_dets[m.det_idx]
                trk.update(
                    self.kf,
                    det,
                    frame_idx,
                    self.config.lifecycle,
                    det_hist=det_hists[m.det_idx],
                    appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                )
                if record_diagnostics:
                    diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

            for t_idx in res_all.unmatched_track_indices:
                trk = self.tracks[t_idx]
                if trk.is_confirmed:
                    unmatched_confirmed_tracks.append(trk)
                else:
                    trk.mark_missed(self.config.lifecycle)

            unmatched_det_Indices = res_all.unmatched_det_indices

        # 3b. Optional second-pass matching: low-confidence dets ONLY vs unmatched confirmed tracks
        matched_low_track_ids: set[int] = set()
        if assoc_cfg.enable_low_conf_pass:
            self.low_conf_stats["candidates"] += len(low_dets)
            if assoc_cfg.enable_low_conf_guard:
                eligible_low_tracks: list[Track] = []
                for trk in unmatched_confirmed_tracks:
                    consec_ok = (
                        assoc_cfg.low_pass_max_consecutive <= 0
                        or trk.consecutive_low_conf_updates < assoc_cfg.low_pass_max_consecutive
                    )
                    age_ok = (
                        assoc_cfg.low_pass_max_age_since_high <= 0
                        or trk.time_since_update <= assoc_cfg.low_pass_max_age_since_high
                    )
                    if consec_ok and age_ok:
                        eligible_low_tracks.append(trk)
                    else:
                        trk.mark_missed(self.config.lifecycle)
            else:
                eligible_low_tracks = unmatched_confirmed_tracks

            if eligible_low_tracks and low_dets:
                res_low = associate_tracks_to_detections(
                    eligible_low_tracks,
                    low_dets,
                    assoc_cfg,
                    min_iou_override=assoc_cfg.low_pass_min_iou,
                    strict_iou_only=True,
                )
                matched_low_t_indices = {m.track_idx for m in res_low.matches}
                for m in res_low.matches:
                    trk = eligible_low_tracks[m.track_idx]
                    det = low_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        is_low_conf=True,
                        reset_time_since_update=not assoc_cfg.enable_low_conf_guard,
                    )
                    matched_low_track_ids.add(trk.track_id)
                    if record_diagnostics:
                        diag.low_conf_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))
                for idx, trk in enumerate(eligible_low_tracks):
                    if idx not in matched_low_t_indices:
                        trk.mark_missed(self.config.lifecycle)
                num_matched = len(res_low.matches)
            else:
                for trk in eligible_low_tracks:
                    trk.mark_missed(self.config.lifecycle)
                num_matched = 0

            num_rejected = len(low_dets) - num_matched
            self.low_conf_stats["matched"] += num_matched
            self.low_conf_stats["rejected"] += num_rejected
            if record_diagnostics:
                diag.low_conf_rejected = num_rejected
        else:
            for trk in unmatched_confirmed_tracks:
                trk.mark_missed(self.config.lifecycle)

        # 4. Create tentative tracks ONLY from unmatched high-confidence detections,
        #    suppressing duplicate boxes that substantially overlap an active confirmed track
        new_tracks: list[Track] = []
        matched_confirmed = (
            [t for t in self.tracks if t.is_confirmed and not t.is_deleted and t.time_since_update == 0]
            if assoc_cfg.dup_init_iou_thresh > 0.0
            else []
        )
        matched_conf_xyxy = (
            cxcywh_to_xyxy(np.stack([t.predicted_cxcywh for t in matched_confirmed], axis=0))
            if matched_confirmed
            else None
        )
        for det_idx in unmatched_det_Indices:
            det = filtered_dets[det_idx]
            if matched_conf_xyxy is not None:
                d_xyxy = det.bbox_xyxy[None, :]
                ious = compute_iou_matrix(d_xyxy, matched_conf_xyxy)[0]
                if assoc_cfg.enforce_class_match and det.class_id >= 0:
                    compat = np.array(
                        [t.class_id < 0 or t.class_id == det.class_id for t in matched_confirmed],
                        dtype=bool,
                    )
                    ious = np.where(compat, ious, 0.0)
                best_idx = int(np.argmax(ious))
                if float(ious[best_idx]) >= assoc_cfg.dup_init_iou_thresh:
                    best_trk = matched_confirmed[best_idx]
                    bx1, by1, bx2, by2 = matched_conf_xyxy[best_idx]
                    dx1, dy1, dx2, dy2 = det.bbox_xyxy
                    inter_w = max(0.0, min(float(dx2), float(bx2)) - max(float(dx1), float(bx1)))
                    inter_h = max(0.0, min(float(dy2), float(by2)) - max(float(dy1), float(by1)))
                    det_area = max((float(dx2) - float(dx1)) * (float(dy2) - float(dy1)), 1.0)
                    ioa = (inter_w * inter_h) / det_area
                    d_hist = det_hists[det_idx]
                    if d_hist is not None and best_trk.appearance_hist is not None:
                        sim = float(np.clip(np.dot(d_hist, best_trk.appearance_hist), 0.0, 1.0))
                        is_dup = (
                            sim >= assoc_cfg.dup_init_sim_thresh
                            or ioa >= assoc_cfg.dup_init_ioa_thresh
                        )
                    else:
                        is_dup = True
                    if is_dup:
                        continue
            trk = self._create_track(
                det,
                frame_idx,
                appearance_hist=det_hists[det_idx],
            )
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
            if t.is_confirmed
            and (t.time_since_update == 0 or t.track_id in matched_low_track_ids)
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
                    "class_id": t.class_id,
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
