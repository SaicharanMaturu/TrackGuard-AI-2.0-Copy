"""Centralized configuration parameters for TrackGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KalmanConfig:
    """Linear constant-velocity Kalman filter parameters."""

    # Standard deviation scaling factors relative to bounding box width/height
    std_weight_position: float = 0.05
    std_weight_velocity: float = 0.00625
    std_weight_meas: float = 0.05
    # Minimum noise floor (in pixels) to prevent singular covariance on tiny boxes
    min_position_std: float = 1.0
    min_velocity_std: float = 0.25
    min_meas_std: float = 1.0


@dataclass(frozen=True)
class AssociationConfig:
    """Detection-to-track association cost and gating parameters."""

    # Composite cost weights: cost = w_iou * (1 - IoU) + w_dist * norm_dist + w_scale * scale_diff
    iou_weight: float = 0.65
    center_dist_weight: float = 0.25
    scale_weight: float = 0.10

    # Hard gates to eliminate physically implausible matches before Hungarian assignment
    min_iou_gate: float = 0.15
    max_center_dist_gate: float = 1.25  # Normalized by sqrt(w^2 + h^2) of track box
    max_scale_ratio_gate: float = 2.5   # Max max(w1/w2, w2/w1) or height ratio
    max_cost_gate: float = 0.85

    # Two-stage matching: confirm tracks matched first, then remaining detections vs tentative tracks
    confirmed_first: bool = True

    # Association gates & weights
    min_det_confidence: float = 0.50


@dataclass(frozen=True)
class LifecycleConfig:
    """Track creation, confirmation, occlusion, and deletion parameters."""

    min_hits_to_confirm: int = 2
    max_age: int = 30            # Frames to retain an unmatched confirmed track (~1s at 30fps)
    tentative_max_age: int = 3   # Unconfirmed tentative tracks deleted quickly if missed


@dataclass(frozen=True)
class CMCConfig:
    """Camera Motion Compensation (Version B) parameters and safety fallback gates."""

    enabled: bool = False

    # Shi-Tomasi corner detection on background (outside foreground detections)
    max_corners: int = 300
    quality_level: float = 0.01
    min_distance: int = 12
    block_size: int = 7
    fg_mask_margin: int = 6

    # Pyramidal Lucas-Kanade optical flow
    lk_win_size: tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    fb_error_threshold: float = 2.5  # Forward-backward optical flow consistency (px)

    # RANSAC partial affine estimation + safety fallback thresholds
    ransac_reproj_threshold: float = 3.0
    min_tracked_points: int = 12
    min_inliers: int = 8
    min_inlier_ratio: float = 0.45
    max_translation_ratio: float = 0.20  # Max inter-frame shift as fraction of frame diag
    min_scale: float = 0.85
    max_scale: float = 1.15
    max_rotation_deg: float = 8.0
    max_median_residual_px: float = 4.0
    static_deadband_px: float = 0.4  # Ignore sub-pixel noise on stationary cameras

    # Downscale width for fast CPU optical flow (0 = native resolution)
    process_width: int = 640


@dataclass(frozen=True)
class TrackerConfig:
    """Complete configuration for TrackGuard MOT."""

    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    cmc: CMCConfig = field(default_factory=CMCConfig)
    version: str = "1.0.0"

    @property
    def mode_name(self) -> str:
        return "improved_cmc" if self.cmc.enabled else "baseline"
