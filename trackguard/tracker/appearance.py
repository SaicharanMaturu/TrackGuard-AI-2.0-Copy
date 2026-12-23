"""Lightweight dual-region HSV clothing-colour appearance descriptor for lost-track re-ID."""

from __future__ import annotations

import math

import cv2
import numpy as np

# Vertical splits (fraction of bounding-box height): torso & legs, excluding head/feet
BODY_PARTS: tuple[tuple[float, float], ...] = ((0.15, 0.50), (0.50, 0.90))
SIDE_MARGIN_FRAC: float = 0.20  # Trim 20% left/right to focus on central clothing, less background

HUE_BINS: int = 8
SAT_BINS: int = 4
VAL_BINS: int = 4
PART_DIM: int = HUE_BINS * SAT_BINS + VAL_BINS  # 36 dims per body part -> 72 total


def _part_histogram(crop_hsv: np.ndarray, v_weight: float) -> np.ndarray:
    """Compute L1-normalized [H*S, V] histogram for one HSV crop."""
    hs_dim = HUE_BINS * SAT_BINS
    if crop_hsv.size == 0 or crop_hsv.shape[0] < 2 or crop_hsv.shape[1] < 2:
        out = np.empty(PART_DIM, dtype=np.float32)
        out[:hs_dim] = (1.0 - v_weight) / hs_dim
        out[hs_dim:] = v_weight / VAL_BINS
        return out

    hs = cv2.calcHist(
        [crop_hsv], [0, 1], None, [HUE_BINS, SAT_BINS], [0, 180, 0, 256]
    ).ravel().astype(np.float32)
    hs_sum = float(hs.sum())
    if hs_sum > 0:
        hs /= hs_sum
    else:
        hs.fill(1.0 / hs_dim)

    val = cv2.calcHist([crop_hsv], [2], None, [VAL_BINS], [0, 256]).ravel().astype(np.float32)
    val_sum = float(val.sum())
    if val_sum > 0:
        val /= val_sum
    else:
        val.fill(1.0 / VAL_BINS)

    w_v = float(np.clip(v_weight, 0.0, 0.5))
    w_hs = 1.0 - w_v
    return np.concatenate([hs * w_hs, val * w_v]).astype(np.float32)


def extract_clothing_histograms(
    frame_bgr: np.ndarray | None,
    boxes_tlwh: list[np.ndarray],
    coord_scale: tuple[float, float] = (1.0, 1.0),
    v_weight: float = 0.15,
) -> list[np.ndarray | None]:
    """Extract unit-L2 Bhattacharyya HSV embeddings (upper + lower body) for each box.

    Returns a list of None if `frame_bgr` is unavailable.
    """
    if frame_bgr is None or frame_bgr.size == 0 or not boxes_tlwh:
        return [None] * len(boxes_tlwh)

    fh, fw = frame_bgr.shape[:2]
    sx = max(float(coord_scale[0]), 1e-6)
    sy = max(float(coord_scale[1]), 1e-6)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    embeddings: list[np.ndarray | None] = []
    for box in boxes_tlwh:
        bx, by, bw, bh = [float(v) for v in box]
        x1 = bx / sx
        y1 = by / sy
        w = bw / sx
        h = bh / sy

        cx1 = max(0, int(math.floor(x1 + SIDE_MARGIN_FRAC * w)))
        cx2 = min(fw, int(math.ceil(x1 + (1.0 - SIDE_MARGIN_FRAC) * w)))
        parts: list[np.ndarray] = []
        for top_f, bot_f in BODY_PARTS:
            ry1 = max(0, int(math.floor(y1 + top_f * h)))
            ry2 = min(fh, int(math.ceil(y1 + bot_f * h)))
            if cx2 > cx1 and ry2 > ry1:
                crop = hsv[ry1:ry2, cx1:cx2]
            else:
                crop = np.empty((0, 0, 3), dtype=np.uint8)
            parts.append(_part_histogram(crop, v_weight=v_weight))

        raw = np.concatenate(parts) / float(len(BODY_PARTS))
        # Sqrt turns dot product into exact Bhattacharyya coefficient in [0, 1]
        emb = np.sqrt(np.maximum(raw, 0.0)).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb /= norm
        embeddings.append(emb)
    return embeddings


def blend_appearance(
    prev_hist: np.ndarray | None,
    new_hist: np.ndarray | None,
    alpha: float = 0.10,
) -> np.ndarray | None:
    """EMA update with explicit L2 renormalization so self-similarity remains 1.0."""
    if new_hist is None:
        return prev_hist
    if prev_hist is None:
        return new_hist.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - a) * prev_hist + a * new_hist
    norm = float(np.linalg.norm(blended))
    if norm > 1e-8:
        blended /= norm
    return blended.astype(np.float32)


def compute_appearance_similarity_matrix(
    track_hists: list[np.ndarray | None],
    det_hists: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (similarity_matrix [N, M], valid_mask [N, M]) via Bhattacharyya dot product."""
    n = len(track_hists)
    m = len(det_hists)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64), np.zeros((n, m), dtype=bool)

    sim = np.ones((n, m), dtype=np.float64)
    valid = np.zeros((n, m), dtype=bool)

    t_valid_idx = [i for i, h in enumerate(track_hists) if h is not None]
    d_valid_idx = [j for j, h in enumerate(det_hists) if h is not None]
    if not t_valid_idx or not d_valid_idx:
        return sim, valid

    t_mat = np.stack([track_hists[i] for i in t_valid_idx], axis=0).astype(np.float64)
    d_mat = np.stack([det_hists[j] for j in d_valid_idx], axis=0).astype(np.float64)
    dots = np.clip(t_mat @ d_mat.T, 0.0, 1.0)

    for ii, i in enumerate(t_valid_idx):
        for jj, j in enumerate(d_valid_idx):
            sim[i, j] = float(dots[ii, jj])
            valid[i, j] = True
    return sim, valid
