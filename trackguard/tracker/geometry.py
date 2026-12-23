"""Bounding-box geometry utilities and vectorized pairwise similarity metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection in a video frame."""

    bbox_tlwh: np.ndarray  # [x_top_left, y_top_left, width, height]
    confidence: float
    class_id: int = 0

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return tlwh_to_xyxy(self.bbox_tlwh)

    @property
    def bbox_cxcywh(self) -> np.ndarray:
        return tlwh_to_cxcywh(self.bbox_tlwh)


def tlwh_to_xyxy(tlwh: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] -> [x1, y1, x2, y2]."""
    arr = np.asarray(tlwh, dtype=np.float64)
    out = arr.copy()
    out[..., 2] = arr[..., 0] + arr[..., 2]
    out[..., 3] = arr[..., 1] + arr[..., 3]
    return out


def xyxy_to_tlwh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] -> [x, y, w, h]."""
    arr = np.asarray(xyxy, dtype=np.float64)
    out = arr.copy()
    out[..., 2] = np.maximum(0.0, arr[..., 2] - arr[..., 0])
    out[..., 3] = np.maximum(0.0, arr[..., 3] - arr[..., 1])
    return out


def tlwh_to_cxcywh(tlwh: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] -> [cx, cy, w, h]."""
    arr = np.asarray(tlwh, dtype=np.float64)
    out = arr.copy()
    out[..., 0] = arr[..., 0] + 0.5 * arr[..., 2]
    out[..., 1] = arr[..., 1] + 0.5 * arr[..., 3]
    return out


def cxcywh_to_tlwh(cxcywh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] -> [x, y, w, h]."""
    arr = np.asarray(cxcywh, dtype=np.float64)
    out = arr.copy()
    out[..., 0] = arr[..., 0] - 0.5 * arr[..., 2]
    out[..., 1] = arr[..., 1] - 0.5 * arr[..., 3]
    return out


def cxcywh_to_xyxy(cxcywh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] -> [x1, y1, x2, y2]."""
    return tlwh_to_xyxy(cxcywh_to_tlwh(cxcywh))


def compute_iou_matrix(boxes_a_xyxy: np.ndarray, boxes_b_xyxy: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection-over-Union matrix of shape (N, M)."""
    n = boxes_a_xyxy.shape[0]
    m = boxes_b_xyxy.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    a = boxes_a_xyxy[:, None, :]  # (N, 1, 4)
    b = boxes_b_xyxy[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])

    union = area_a + area_b - inter_area
    return np.where(union > 1e-9, inter_area / np.maximum(union, 1e-9), 0.0)


def compute_normalized_center_distance_matrix(
    boxes_a_cxcywh: np.ndarray, boxes_b_cxcywh: np.ndarray
) -> np.ndarray:
    """Compute Euclidean center distance normalized by track diagonal sqrt(w^2 + h^2)."""
    n = boxes_a_cxcywh.shape[0]
    m = boxes_b_cxcywh.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    dx = boxes_a_cxcywh[:, None, 0] - boxes_b_cxcywh[None, :, 0]
    dy = boxes_a_cxcywh[:, None, 1] - boxes_b_cxcywh[None, :, 1]
    dist = np.hypot(dx, dy)

    diag_a = np.hypot(
        np.maximum(boxes_a_cxcywh[:, None, 2], 1.0),
        np.maximum(boxes_a_cxcywh[:, None, 3], 1.0),
    )
    return dist / diag_a


def compute_scale_ratio_matrix(
    boxes_a_cxcywh: np.ndarray, boxes_b_cxcywh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric scale diff (0..1) and max aspect/size ratio for gating."""
    n = boxes_a_cxcywh.shape[0]
    m = boxes_b_cxcywh.shape[0]
    if n == 0 or m == 0:
        empty = np.zeros((n, m), dtype=np.float64)
        return empty, empty

    wa = np.maximum(boxes_a_cxcywh[:, None, 2], 1.0)
    ha = np.maximum(boxes_a_cxcywh[:, None, 3], 1.0)
    wb = np.maximum(boxes_b_cxcywh[None, :, 2], 1.0)
    hb = np.maximum(boxes_b_cxcywh[None, :, 3], 1.0)

    rw = np.maximum(wa / wb, wb / wa)
    rh = np.maximum(ha / hb, hb / ha)
    max_ratio = np.maximum(rw, rh)

    # Normalized bounded scale penalty in [0, 1)
    scale_cost = 1.0 - 0.5 * (np.minimum(wa, wb) / np.maximum(wa, wb) + np.minimum(ha, hb) / np.maximum(ha, hb))
    return scale_cost, max_ratio
