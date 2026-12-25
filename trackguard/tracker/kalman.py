"""Constant-velocity 8-state Kalman filter for bounding-box tracking."""

from __future__ import annotations

import numpy as np

from trackguard.config import KalmanConfig


class BoxKalmanFilter:
    """Linear Kalman filter with state [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.cfg = config or KalmanConfig()
        # Observation matrix H maps 8D state -> 4D [cx, cy, w, h]
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)

    def _motion_matrix(self, dt: float) -> np.ndarray:
        f = np.eye(8, dtype=np.float64)
        for i in range(4):
            f[i, i + 4] = dt
        return f

    def initiate(self, measurement_cxcywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize state mean and covariance from first detection [cx, cy, w, h]."""
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement_cxcywh

        w = max(float(measurement_cxcywh[2]), 1.0)
        h = max(float(measurement_cxcywh[3]), 1.0)
        ref = max(w, h)

        std = np.array(
            [
                max(2.0 * self.cfg.std_weight_position * w, self.cfg.min_position_std),
                max(2.0 * self.cfg.std_weight_position * h, self.cfg.min_position_std),
                max(2.0 * self.cfg.std_weight_position * w, self.cfg.min_position_std),
                max(2.0 * self.cfg.std_weight_position * h, self.cfg.min_position_std),
                max(10.0 * self.cfg.std_weight_velocity * ref, self.cfg.min_velocity_std),
                max(10.0 * self.cfg.std_weight_velocity * ref, self.cfg.min_velocity_std),
                max(10.0 * self.cfg.std_weight_velocity * w, self.cfg.min_velocity_std),
                max(10.0 * self.cfg.std_weight_velocity * h, self.cfg.min_velocity_std),
            ],
            dtype=np.float64,
        )
        cov = np.diag(np.square(std))
        return mean, cov

    def predict(
        self, mean: np.ndarray, cov: np.ndarray, dt: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict next state and covariance over step dt (in frame units)."""
        dt = max(float(dt), 1e-3)
        f = self._motion_matrix(dt)

        w = max(float(mean[2]), 1.0)
        h = max(float(mean[3]), 1.0)

        std_pos = np.array(
            [
                max(self.cfg.std_weight_position * w * dt, self.cfg.min_position_std * dt),
                max(self.cfg.std_weight_position * h * dt, self.cfg.min_position_std * dt),
                max(self.cfg.std_weight_position * w * dt, self.cfg.min_position_std * dt),
                max(self.cfg.std_weight_position * h * dt, self.cfg.min_position_std * dt),
            ],
            dtype=np.float64,
        )
        std_vel = np.array(
            [
                max(self.cfg.std_weight_velocity * w * dt, self.cfg.min_velocity_std * dt),
                max(self.cfg.std_weight_velocity * h * dt, self.cfg.min_velocity_std * dt),
                max(self.cfg.std_weight_velocity * w * dt, self.cfg.min_velocity_std * dt),
                max(self.cfg.std_weight_velocity * h * dt, self.cfg.min_velocity_std * dt),
            ],
            dtype=np.float64,
        )
        q = np.diag(np.square(np.concatenate([std_pos, std_vel])))

        next_mean = f @ mean
        # Prevent degenerate negative or zero box dimensions during long occlusions
        next_mean[2] = max(next_mean[2], 4.0)
        next_mean[3] = max(next_mean[3], 4.0)

        next_cov = f @ cov @ f.T + q
        return next_mean, next_cov

    def _measurement_cov(
        self, mean: np.ndarray, confidence: float | None = None
    ) -> np.ndarray:
        """Build 4x4 measurement noise covariance R, optionally scaled by confidence (NSA)."""
        w = max(float(mean[2]), 1.0)
        h = max(float(mean[3]), 1.0)
        std = np.array(
            [
                max(self.cfg.std_weight_meas * w, self.cfg.min_meas_std),
                max(self.cfg.std_weight_meas * h, self.cfg.min_meas_std),
                max(self.cfg.std_weight_meas * w, self.cfg.min_meas_std),
                max(self.cfg.std_weight_meas * h, self.cfg.min_meas_std),
            ],
            dtype=np.float64,
        )
        r = np.diag(np.square(std))
        if self.cfg.use_nsa_conf and confidence is not None:
            conf_val = float(confidence)
            if not np.isfinite(conf_val):
                conf_val = self.cfg.nsa_conf_min if (np.isnan(conf_val) or conf_val < 0.0) else 1.0
            thresh = self.cfg.nsa_conf_threshold
            if thresh is None or conf_val < float(thresh):
                c = float(np.clip(conf_val, self.cfg.nsa_conf_min, 1.0))
                nsa_factor = max(
                    float(self.cfg.nsa_noise_floor)
                    + float(self.cfg.nsa_noise_scale) * ((1.0 - c) ** 2),
                    1e-4,
                )
                r = r * nsa_factor
        return r

    def project(
        self, mean: np.ndarray, cov: np.ndarray, confidence: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project state distribution to measurement space [cx, cy, w, h]."""
        r = self._measurement_cov(mean, confidence=confidence)
        proj_mean = self._H @ mean
        proj_cov = self._H @ cov @ self._H.T + r
        return proj_mean, proj_cov

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement_cxcywh: np.ndarray,
        confidence: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform Kalman measurement update using Joseph form for stability."""
        r = self._measurement_cov(mean, confidence=confidence)
        proj_mean = self._H @ mean
        proj_cov = self._H @ cov @ self._H.T + r
        # Solve S * K^T = H * P  =>  K = P * H^T * S^{-1}
        kalman_gain = np.linalg.solve(proj_cov, self._H @ cov).T
        innovation = measurement_cxcywh - proj_mean

        updated_mean = mean + kalman_gain @ innovation
        updated_mean[2] = max(updated_mean[2], 4.0)
        updated_mean[3] = max(updated_mean[3], 4.0)

        i_kh = np.eye(8, dtype=np.float64) - kalman_gain @ self._H
        updated_cov = i_kh @ cov @ i_kh.T + kalman_gain @ r @ kalman_gain.T
        # Enforce symmetry
        updated_cov = 0.5 * (updated_cov + updated_cov.T)
        return updated_mean, updated_cov
