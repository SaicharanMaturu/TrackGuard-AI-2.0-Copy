"""Centralized configuration parameters for TrackGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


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
    # Confidence-adaptive NSA measurement noise scaling (opt-in; disabled by default)
    use_nsa_conf: bool = False
    nsa_conf_min: float = 0.05
    nsa_noise_floor: float = 1.0
    nsa_noise_scale: float = 4.0
    nsa_conf_threshold: float | None = 0.50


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

    # Optional second-pass matching over low-confidence detections (disabled by default)
    enable_low_conf_pass: bool = False
    low_det_confidence: float = 0.15
    low_pass_min_iou: float = 0.25

    # Optional recency/coasting guard for Stage 3b low-confidence updates (disabled by default)
    enable_low_conf_guard: bool = False
    low_pass_max_consecutive: int = 2
    low_pass_max_age_since_high: int = 5

    # TrackGuard 2.0 clothing-colour appearance re-ID for lost/coasting confirmed tracks (disabled by default)
    enable_appearance: bool = False
    split_active_confirmed: bool = False
    appearance_v_weight: float = 0.15
    appearance_ema_alpha: float = 0.10
    appearance_refuse_thresh: float = 0.75
    appearance_accept_thresh: float = 0.85
    appearance_max_reid_dist_heights: float = 2.0
    appearance_max_scale_ratio: float = 1.35
    # P2 Pass-A/B refinements (disabled/neutral defaults for backward parity; enabled in v2())
    appearance_recency_sec: float = 0.0
    appearance_strong_iou_gate: float = 0.45
    appearance_strong_iou_refuse_thresh: float = 0.45
    appearance_pass_a_weight: float = 0.0
    appearance_far_dist_weight: float = 0.05
    appearance_far_age_weight: float = 0.0
    appearance_far_abs_dist: bool = False
    # P4 Step-4 duplicate track initialization suppression (0.0 = disabled for 1.0 parity)
    dup_init_iou_thresh: float = 0.0
    dup_init_sim_thresh: float = 0.85
    dup_init_ioa_thresh: float = 0.80
    # Isolated Stage-1a appearance crossing-hijack veto (0.0 = disabled by default)
    stage1a_refuse_thresh: float = 0.0
    # Enforce same-class matching when both track and detection carry valid (>= 0) class IDs
    enforce_class_match: bool = True


@dataclass(frozen=True)
class LifecycleConfig:
    """Track creation, confirmation, occlusion, and deletion parameters."""

    min_hits_to_confirm: int = 2
    max_age: int = 30            # Frames to retain an unmatched confirmed track (~1s at 30fps)
    tentative_max_age: int = 3   # Unconfirmed tentative tracks deleted quickly if missed
    # TrackGuard 2.0 lifecycle options (disabled / None by default for 1.0 parity)
    freeze_size_on_miss: bool = False
    max_lost_seconds: float | None = None
    # P3 controlled velocity damping during missed frames (None by default for 1.0 parity)
    velocity_damp_after_sec: float | None = None
    velocity_damp_tau_sec: float | None = None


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

    # TrackGuard 2.0 fast CMC options (disabled by default for 1.0 parity)
    fast_mode: bool = False
    skip_bwd_inlier_ratio: float = 0.70
    skip_bwd_residual_px: float = 1.5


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

    @classmethod
    def v2(cls) -> "TrackerConfig":
        """TrackGuard AI 2.0 frozen benchmark baseline (fast CMC + freeze_size + 4s retention + HSV appearance)."""
        return cls(
            association=AssociationConfig(
                enable_appearance=True,
                appearance_v_weight=0.10,
            ),
            lifecycle=LifecycleConfig(
                freeze_size_on_miss=True,
                max_lost_seconds=4.0,
            ),
            cmc=CMCConfig(
                enabled=True,
                fast_mode=True,
            ),
            version="2.0.0",
        )

    @classmethod
    def v2_video_baseline(cls) -> "TrackerConfig":
        """Original uploaded-video baseline (2.0 + P1 guarded low-conf + P4 duplicate suppression)."""
        base = cls.v2()
        return replace(
            base,
            association=replace(
                base.association,
                enable_low_conf_pass=True,
                low_det_confidence=0.20,
                low_pass_min_iou=0.40,
                enable_low_conf_guard=True,
                low_pass_max_consecutive=3,
                low_pass_max_age_since_high=0,
                dup_init_iou_thresh=0.38,
                dup_init_sim_thresh=0.85,
                dup_init_ioa_thresh=0.80,
            ),
        )

    @classmethod
    def v2_video_a6(cls) -> "TrackerConfig":
        """Candidate B uploaded-video fallback (P1 + P4 + A6 Stage-1a appearance veto)."""
        base = cls.v2_video_baseline()
        return replace(
            base,
            association=replace(base.association, stage1a_refuse_thresh=0.65),
        )

    @classmethod
    def v2_video(cls) -> "TrackerConfig":
        """TrackGuard AI 2.0 uploaded-video default (Candidate E: P1 + P4 + A6 + low-conf NSA < 0.50)."""
        base = cls.v2_video_a6()
        return replace(
            base,
            kalman=replace(
                base.kalman,
                use_nsa_conf=True,
                nsa_conf_threshold=0.50,
            ),
        )

    @classmethod
    def v2_candidate(cls) -> "TrackerConfig":
        """Isolated dev-verified TrackGuard 2.0 candidate adding Stage-1a appearance hijack veto (0.65)."""
        base = cls.v2()
        return replace(
            base,
            association=replace(base.association, stage1a_refuse_thresh=0.65),
        )
