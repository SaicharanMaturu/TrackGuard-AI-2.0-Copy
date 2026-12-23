"""Custom detection-to-track association cost calculation, gating, and Hungarian solver."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.config import AssociationConfig
from trackguard.tracker.geometry import (
    Detection,
    compute_iou_matrix,
    compute_normalized_center_distance_matrix,
    compute_scale_ratio_matrix,
    cxcywh_to_xyxy,
)
from trackguard.tracker.track import Track

INVALID_COST = 1e6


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

    # Hard geometric gating:
    # A pairing is admissible only if scale is compatible AND either IoU meets the gate
    # (within max center distance) or centers are very close (half-diagonal) for near-miss recovery.
    scale_ok = scale_ratio_mat <= config.max_scale_ratio_gate
    iou_ok = (iou_mat >= config.min_iou_gate) & (dist_mat <= config.max_center_dist_gate)
    near_center_ok = dist_mat <= (0.5 * config.max_center_dist_gate)
    cost_ok = raw_cost <= config.max_cost_gate

    valid_mask = scale_ok & (iou_ok | near_center_ok) & cost_ok
    gated_cost = np.where(valid_mask, raw_cost, INVALID_COST)
    return gated_cost, raw_cost, iou_mat, dist_mat, scale_ratio_mat


def associate_tracks_to_detections(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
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
        tracks, detections, config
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
