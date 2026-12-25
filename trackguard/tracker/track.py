"""Track state representation and lifecycle management."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from trackguard.config import LifecycleConfig
from trackguard.tracker.appearance import blend_appearance
from trackguard.tracker.geometry import Detection, cxcywh_to_tlwh
from trackguard.tracker.kalman import BoxKalmanFilter


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DELETED = "deleted"


@dataclass
class TrackHistoryPoint:
    """Single observed or predicted state in a track's trajectory."""

    frame_idx: int
    bbox_tlwh: list[float]
    predicted_tlwh: list[float]
    confidence: float
    matched: bool


@dataclass
class Track:
    """Single tracked object with Kalman state, lifecycle counters, and history."""

    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    first_frame: int
    last_frame: int
    confidence: float
    class_id: int = 0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    lost_seconds: float = 0.0
    consecutive_low_conf_updates: int = 0
    appearance_hist: np.ndarray | None = None
    state: TrackState = TrackState.TENTATIVE
    confirmed_at_frame: int | None = None
    history: list[TrackHistoryPoint] = field(default_factory=list)
    _last_predicted_cxcywh: np.ndarray = field(init=False)
    _last_dt_sec: float = field(default=1.0 / 30.0, init=False)

    def __post_init__(self) -> None:
        self._last_predicted_cxcywh = self.mean[:4].copy()

    @property
    def predicted_cxcywh(self) -> np.ndarray:
        return self.mean[:4].copy()

    @property
    def bbox_tlwh(self) -> np.ndarray:
        return cxcywh_to_tlwh(self.mean[:4])

    @property
    def is_confirmed(self) -> bool:
        return self.state == TrackState.CONFIRMED

    @property
    def is_deleted(self) -> bool:
        return self.state == TrackState.DELETED

    def predict(
        self,
        kf: BoxKalmanFilter,
        dt: float = 1.0,
        frame_dt_sec: float | None = None,
    ) -> None:
        """Advance Kalman state by dt frames."""
        self.mean, self.cov = kf.predict(self.mean, self.cov, dt=dt)
        self.age += 1
        self.time_since_update += 1
        dt_sec = float(frame_dt_sec) if frame_dt_sec is not None else (float(dt) / 30.0)
        self._last_dt_sec = max(dt_sec, 0.0)
        self.lost_seconds += dt_sec
        self._last_predicted_cxcywh = self.mean[:4].copy()

    def apply_camera_motion(self, affine_2x3: np.ndarray) -> None:
        """Warp predicted position, scale, and velocity using 2x3 affine matrix."""
        a = affine_2x3[:, :2]  # 2x2 linear part (rotation + scale)
        t = affine_2x3[:, 2]   # 2D translation

        # Transform box center [cx, cy]
        cx_cy = self.mean[:2]
        self.mean[:2] = a @ cx_cy + t

        # Transform linear velocity [vx, vy] by linear part A (no translation)
        self.mean[4:6] = a @ self.mean[4:6]

        # Isotropic scale factor = sqrt(|det(A)|), clamped for safety
        det = abs(float(np.linalg.det(a)))
        scale = float(np.clip(np.sqrt(max(det, 1e-6)), 0.75, 1.35))
        self.mean[2] = max(4.0, self.mean[2] * scale)
        self.mean[3] = max(4.0, self.mean[3] * scale)
        self.mean[6] *= scale
        self.mean[7] *= scale

        # Propagate linear covariance transformation for position and velocity blocks
        r8 = np.eye(8, dtype=np.float64)
        r8[0:2, 0:2] = a
        r8[4:6, 4:6] = a
        r8[2, 2] = scale
        r8[3, 3] = scale
        r8[6, 6] = scale
        r8[7, 7] = scale
        self.cov = r8 @ self.cov @ r8.T
        self.cov = 0.5 * (self.cov + self.cov.T)

        self._last_predicted_cxcywh = self.mean[:4].copy()

    def update(
        self,
        kf: BoxKalmanFilter,
        detection: Detection,
        frame_idx: int,
        lifecycle_cfg: LifecycleConfig,
        is_low_conf: bool = False,
        reset_time_since_update: bool = True,
        det_hist: np.ndarray | None = None,
        appearance_ema_alpha: float = 0.10,
    ) -> None:
        """Update track state with matched detection and record history."""
        self.mean, self.cov = kf.update(
            self.mean,
            self.cov,
            detection.bbox_cxcywh,
            confidence=detection.confidence,
        )
        self.hits += 1
        if reset_time_since_update:
            self.time_since_update = 0
            self.lost_seconds = 0.0
        if is_low_conf:
            self.consecutive_low_conf_updates += 1
        else:
            self.consecutive_low_conf_updates = 0
        if det_hist is not None and not is_low_conf:
            self.appearance_hist = blend_appearance(
                self.appearance_hist, det_hist, alpha=appearance_ema_alpha
            )
        self.last_frame = frame_idx
        self.confidence = float(detection.confidence)
        if self.class_id < 0 and detection.class_id >= 0:
            self.class_id = int(detection.class_id)

        if (
            self.state == TrackState.TENTATIVE
            and self.hits >= lifecycle_cfg.min_hits_to_confirm
        ):
            self.state = TrackState.CONFIRMED
            self.confirmed_at_frame = frame_idx

        pred_tlwh = cxcywh_to_tlwh(self._last_predicted_cxcywh).tolist()
        obs_tlwh = detection.bbox_tlwh.tolist()
        self.history.append(
            TrackHistoryPoint(
                frame_idx=frame_idx,
                bbox_tlwh=[round(float(v), 2) for v in obs_tlwh],
                predicted_tlwh=[round(float(v), 2) for v in pred_tlwh],
                confidence=round(float(detection.confidence), 4),
                matched=True,
            )
        )

    def mark_missed(
        self, lifecycle_cfg: LifecycleConfig, frame_dt_sec: float | None = None
    ) -> None:
        """Handle missed detection, freeze/damp velocity cleanly, and age out expired tracks."""
        if lifecycle_cfg.freeze_size_on_miss:
            self.mean[6] = 0.0
            self.mean[7] = 0.0
        if (
            self.state == TrackState.CONFIRMED
            and lifecycle_cfg.velocity_damp_tau_sec is not None
            and lifecycle_cfg.velocity_damp_tau_sec > 0.0
        ):
            grace = float(lifecycle_cfg.velocity_damp_after_sec or 0.0)
            if self.lost_seconds > grace:
                dt_sec = float(frame_dt_sec) if frame_dt_sec is not None else self._last_dt_sec
                decay = math.exp(-max(dt_sec, 0.0) / lifecycle_cfg.velocity_damp_tau_sec)
                self.mean[4] *= decay
                self.mean[5] *= decay
        if self.state == TrackState.TENTATIVE:
            if self.time_since_update > lifecycle_cfg.tentative_max_age:
                self.state = TrackState.DELETED
        elif self.state == TrackState.CONFIRMED:
            if (
                lifecycle_cfg.max_lost_seconds is not None
                and lifecycle_cfg.max_lost_seconds > 0.0
            ):
                if self.lost_seconds > lifecycle_cfg.max_lost_seconds + 1e-6:
                    self.state = TrackState.DELETED
            elif self.time_since_update > lifecycle_cfg.max_age:
                self.state = TrackState.DELETED
