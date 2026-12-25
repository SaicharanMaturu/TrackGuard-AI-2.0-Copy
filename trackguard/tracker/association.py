"""Custom detection-to-track association cost calculation, gating, and Hungarian solver."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.config import AssociationConfig
from trackguard.tracker.appearance import compute_appearance_similarity_matrix
from trackguard.tracker.geometry import (
    Detection,
    compute_iou_matrix,
    compute_normalized_center_distance_matrix,
    compute_scale_ratio_matrix,
    cxcywh_to_xyxy,
)
from trackguard.tracker.track import Track

INVALID_COST = 1e6


def _class_compatibility_mask(
    tracks: list[Track],
    detections: list[Detection],
) -> np.ndarray:
    """Return boolean (N, M) mask permitting pairs that share a valid class ID (>= 0)."""
    t_cls = np.array([t.class_id for t in tracks], dtype=np.int64)[:, None]
    d_cls = np.array([d.class_id for d in detections], dtype=np.int64)[None, :]
    return (t_cls < 0) | (d_cls < 0) | (t_cls == d_cls)


@dataclass(frozen=True)
class MatchRecord:
    """Details of a single accepted track-detection assignment."""

    track_idx: int
    det_idx: int
    cost: float
    iou: float
    norm_center_dist: float
    scale_ratio: float


@dataclass
class AssociationResult:
    """Output of custom association step."""

    matches: list[MatchRecord] = field(default_factory=list)
    unmatched_track_indices: list[int] = field(default_factory=list)
    unmatched_det_indices: list[int] = field(default_factory=list)
    cost_matrix: np.ndarray | None = None
    iou_matrix: np.ndarray | None = None
    dist_matrix: np.ndarray | None = None


def build_cost_matrix(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    min_iou_override: float | None = None,
    strict_iou_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute composite cost matrix and gating mask for tracks vs detections.

    Cost formula:
        C[i, j] = w_iou * (1 - IoU[i, j])
                + w_dist * min(d[i, j] / d_gate, 1.0)
                + w_scale * scale_cost[i, j]

    Returns:
        (gated_cost_matrix, raw_cost_matrix, iou_matrix, dist_matrix, scale_ratio_matrix)
    """
    n = len(tracks)
    m = len(detections)
    if n == 0 or m == 0:
        empty = np.zeros((n, m), dtype=np.float64)
        return empty, empty, empty, empty, empty

    track_cxcywh = np.stack([t.predicted_cxcywh for t in tracks], axis=0)
    track_xyxy = cxcywh_to_xyxy(track_cxcywh)

    det_cxcywh = np.stack([d.bbox_cxcywh for d in detections], axis=0)
    det_xyxy = np.stack([d.bbox_xyxy for d in detections], axis=0)

    iou_mat = compute_iou_matrix(track_xyxy, det_xyxy)
    dist_mat = compute_normalized_center_distance_matrix(track_cxcywh, det_cxcywh)
    scale_cost_mat, scale_ratio_mat = compute_scale_ratio_matrix(track_cxcywh, det_cxcywh)

    d_gate = max(config.max_center_dist_gate, 1e-6)
    norm_dist_term = np.minimum(dist_mat / d_gate, 1.0)

    raw_cost = (
        config.iou_weight * (1.0 - iou_mat)
        + config.center_dist_weight * norm_dist_term
        + config.scale_weight * scale_cost_mat
    )

    # Hard geometric (and optional class compatibility) gating:
    # A pairing is admissible only if scale is compatible, classes match (when valid >= 0),
    # and either IoU meets the gate (within max center distance) or centers are very close.
    min_iou = config.min_iou_gate if min_iou_override is None else min_iou_override
    scale_ok = scale_ratio_mat <= config.max_scale_ratio_gate
    iou_ok = (iou_mat >= min_iou) & (dist_mat <= config.max_center_dist_gate)
    near_center_ok = False if strict_iou_only else (dist_mat <= (0.5 * config.max_center_dist_gate))
    cost_ok = raw_cost <= config.max_cost_gate
    if config.enforce_class_match:
        class_ok = _class_compatibility_mask(tracks, detections)
    else:
        class_ok = np.ones((n, m), dtype=bool)

    valid_mask = class_ok & scale_ok & (iou_ok | near_center_ok) & cost_ok
    gated_cost = np.where(valid_mask, raw_cost, INVALID_COST)
    return gated_cost, raw_cost, iou_mat, dist_mat, scale_ratio_mat


def associate_tracks_to_detections(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    min_iou_override: float | None = None,
    strict_iou_only: bool = False,
    det_hists: list[np.ndarray | None] | None = None,
) -> AssociationResult:
    """Solve optimal one-to-one assignment with custom gating + Hungarian algorithm."""
    n = len(tracks)
    m = len(detections)

    if n == 0 or m == 0:
        return AssociationResult(
            matches=[],
            unmatched_track_indices=list(range(n)),
            unmatched_det_indices=list(range(m)),
        )

    gated_cost, _, iou_mat, dist_mat, scale_ratio_mat = build_cost_matrix(
        tracks,
        detections,
        config,
        min_iou_override=min_iou_override,
        strict_iou_only=strict_iou_only,
    )

    if (
        config.enable_appearance
        and det_hists is not None
        and config.stage1a_refuse_thresh > 0.0
    ):
        t_hists = [t.appearance_hist for t in tracks]
        sim_mat, valid_sim = compute_appearance_similarity_matrix(t_hists, det_hists)
        veto = valid_sim & (sim_mat < config.stage1a_refuse_thresh)
        gated_cost = np.where(veto, INVALID_COST, gated_cost)

    row_ind, col_ind = linear_sum_assignment(gated_cost)

    matches: list[MatchRecord] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        cost_val = float(gated_cost[r, c])
        if cost_val >= INVALID_COST * 0.5 or cost_val > config.max_cost_gate:
            continue
        matches.append(
            MatchRecord(
                track_idx=r,
                det_idx=c,
                cost=cost_val,
                iou=float(iou_mat[r, c]),
                norm_center_dist=float(dist_mat[r, c]),
                scale_ratio=float(scale_ratio_mat[r, c]),
            )
        )
        matched_tracks.add(r)
        matched_dets.add(c)

    unmatched_tracks = [i for i in range(n) if i not in matched_tracks]
    unmatched_dets = [j for j in range(m) if j not in matched_dets]

    return AssociationResult(
        matches=matches,
        unmatched_track_indices=unmatched_tracks,
        unmatched_det_indices=unmatched_dets,
        cost_matrix=gated_cost,
        iou_matrix=iou_mat,
        dist_matrix=dist_mat,
    )


def associate_lost_tracks(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    det_hists: list[np.ndarray | None] | None = None,
) -> AssociationResult:
    """Associate coasting/lost confirmed tracks using geometry + HSV appearance gating.

    Pass A: Geometric assignment (`build_cost_matrix`) with appearance veto (`sim >= refuse_thresh`).
    Pass B: Wide-radius re-ID for remaining tracks/dets where `sim >= accept_thresh` and
            center distance <= growing body-height reach with tight height-ratio consistency.
    """
    n = len(tracks)
    m = len(detections)
    if n == 0 or m == 0:
        return AssociationResult(
            matches=[],
            unmatched_track_indices=list(range(n)),
            unmatched_det_indices=list(range(m)),
        )

    gated_cost, _, iou_mat, dist_mat, scale_ratio_mat = build_cost_matrix(
        tracks, detections, config
    )

    sim_mat = np.ones((n, m), dtype=np.float64)
    valid_sim = np.zeros((n, m), dtype=bool)
    if config.enable_appearance and det_hists is not None:
        t_hists = [t.appearance_hist for t in tracks]
        sim_mat, valid_sim = compute_appearance_similarity_matrix(t_hists, det_hists)
        if config.appearance_recency_sec > 0.0:
            t_lost_sec = np.array(
                [max(t.lost_seconds, t.time_since_update / 30.0) for t in tracks],
                dtype=np.float64,
            )[:, None]
            relaxed_mask = (t_lost_sec <= config.appearance_recency_sec) & (
                iou_mat >= config.appearance_strong_iou_gate
            )
            relaxed_floor = min(
                config.appearance_refuse_thresh, config.appearance_strong_iou_refuse_thresh
            )
            eff_refuse = np.where(relaxed_mask, relaxed_floor, config.appearance_refuse_thresh)
        else:
            eff_refuse = config.appearance_refuse_thresh
        veto = valid_sim & (sim_mat < eff_refuse)
        gated_cost = np.where(veto, INVALID_COST, gated_cost)
        if config.appearance_pass_a_weight > 0.0:
            valid_entry = gated_cost < INVALID_COST * 0.5
            app_pen = np.where(
                valid_sim, config.appearance_pass_a_weight * (1.0 - sim_mat), 0.0
            )
            gated_cost = np.where(
                valid_entry,
                np.minimum(gated_cost + app_pen, config.max_cost_gate),
                gated_cost,
            )

    row_ind, col_ind = linear_sum_assignment(gated_cost)
    matches: list[MatchRecord] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        cost_val = float(gated_cost[r, c])
        if cost_val >= INVALID_COST * 0.5 or cost_val > config.max_cost_gate:
            continue
        matches.append(
            MatchRecord(
                track_idx=r,
                det_idx=c,
                cost=cost_val,
                iou=float(iou_mat[r, c]),
                norm_center_dist=float(dist_mat[r, c]),
                scale_ratio=float(scale_ratio_mat[r, c]),
            )
        )
        matched_tracks.add(r)
        matched_dets.add(c)

    # Pass B: Wide-radius appearance rescue for lost targets beyond normal IoU/distance gates
    rem_t = [i for i in range(n) if i not in matched_tracks]
    rem_d = [j for j in range(m) if j not in matched_dets]
    if config.enable_appearance and det_hists is not None and rem_t and rem_d:
        t_boxes = np.stack([tracks[i].predicted_cxcywh for i in rem_t], axis=0)
        d_boxes = np.stack([detections[j].bbox_cxcywh for j in rem_d], axis=0)
        t_h = np.maximum(t_boxes[:, 3], 4.0)
        d_h = np.maximum(d_boxes[:, 3], 4.0)

        gap = t_boxes[:, None, :2] - d_boxes[None, :, :2]
        dist_h = np.linalg.norm(gap, axis=2) / t_h[:, None]
        h_ratio = np.maximum(t_h[:, None] / d_h[None, :], d_h[None, :] / t_h[:, None])
        lost_s = np.array(
            [max(tracks[i].lost_seconds, tracks[i].time_since_update / 30.0) for i in rem_t],
            dtype=np.float64,
        )
        reach = np.minimum(0.5 + 0.5 * lost_s, config.appearance_max_reid_dist_heights)

        sub_sim = sim_mat[np.ix_(rem_t, rem_d)]
        sub_valid = valid_sim[np.ix_(rem_t, rem_d)]
        if config.enforce_class_match:
            sub_class_ok = _class_compatibility_mask(
                [tracks[i] for i in rem_t],
                [detections[j] for j in rem_d],
            )
        else:
            sub_class_ok = np.ones((len(rem_t), len(rem_d)), dtype=bool)
        allowed = (
            sub_class_ok
            & sub_valid
            & (sub_sim >= config.appearance_accept_thresh)
            & (dist_h <= reach[:, None])
            & (h_ratio <= config.appearance_max_scale_ratio)
        )
        if np.any(allowed):
            if config.appearance_far_abs_dist:
                d_norm = dist_h / max(config.appearance_max_reid_dist_heights, 1e-3)
            else:
                d_norm = dist_h / np.maximum(reach[:, None], 1e-3)
            age_term = (
                config.appearance_far_age_weight * np.minimum(lost_s[:, None] / 4.0, 1.0)
                if config.appearance_far_age_weight > 0.0
                else 0.0
            )
            far_cost = np.where(
                allowed,
                (1.0 - sub_sim) + config.appearance_far_dist_weight * d_norm + age_term,
                INVALID_COST,
            )
            r_far, c_far = linear_sum_assignment(far_cost)
            for rr, cc in zip(r_far.tolist(), c_far.tolist()):
                if far_cost[rr, cc] >= INVALID_COST * 0.5:
                    continue
                ti = rem_t[rr]
                dj = rem_d[cc]
                matches.append(
                    MatchRecord(
                        track_idx=ti,
                        det_idx=dj,
                        cost=float(far_cost[rr, cc]),
                        iou=float(iou_mat[ti, dj]),
                        norm_center_dist=float(dist_mat[ti, dj]),
                        scale_ratio=float(scale_ratio_mat[ti, dj]),
                    )
                )
                matched_tracks.add(ti)
                matched_dets.add(dj)

    return AssociationResult(
        matches=matches,
        unmatched_track_indices=[i for i in range(n) if i not in matched_tracks],
        unmatched_det_indices=[j for j in range(m) if j not in matched_dets],
        cost_matrix=gated_cost,
        iou_matrix=iou_mat,
        dist_matrix=dist_mat,
    )
