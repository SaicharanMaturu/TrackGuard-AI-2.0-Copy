"""CPU-friendly Camera Motion Compensation using background optical flow and RANSAC."""

from __future__ import annotations

import math

import cv2
import numpy as np

from trackguard.config import CMCConfig


class CameraMotionEstimator:
    """Estimates global inter-frame 2D affine camera motion with strict safety fallbacks."""

    def __init__(self, config: CMCConfig | None = None) -> None:
        self.cfg = config or CMCConfig(enabled=True)
        self._prev_gray: np.ndarray | None = None
        self._prev_mask: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._frames_since_reseed: int = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_mask = None
        self._prev_pts = None
        self._frames_since_reseed = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_mask = None

    def _prepare_gray_and_mask(
        self,
        frame: np.ndarray,
        foreground_boxes_tlwh: list[np.ndarray],
        coord_scale: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Convert frame to downscaled grayscale and build background mask."""
        fh, fw = frame.shape[:2]
        if self.cfg.process_width > 0 and fw > self.cfg.process_width:
            proc_w = self.cfg.process_width
            proc_h = max(1, int(round(fh * (proc_w / fw))))
            resized = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            proc_w, proc_h = fw, fh
            resized = frame

        gray = (
            cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            if resized.ndim == 3
            else resized.copy()
        )

        # Total scale from proc_gray coords -> tracker/detection coords
        total_sx = (fw / proc_w) * coord_scale[0]
        total_sy = (fh / proc_h) * coord_scale[1]

        mask = np.full((proc_h, proc_w), 255, dtype=np.uint8)
        margin = self.cfg.fg_mask_margin
        for box in foreground_boxes_tlwh:
            bx, by, bw, bh = [float(v) for v in box]
            x1 = max(0, int(math.floor(bx / total_sx)) - margin)
            y1 = max(0, int(math.floor(by / total_sy)) - margin)
            x2 = min(proc_w, int(math.ceil((bx + bw) / total_sx)) + margin)
            y2 = min(proc_h, int(math.ceil((by + bh) / total_sy)) + margin)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0

        # If foreground masks almost the entire image, relax mask so background features can still be found
        if np.count_nonzero(mask) < 0.08 * proc_w * proc_h:
            mask.fill(255)

        return gray, mask, total_sx, total_sy

    @staticmethod
    def _identity_info(reason: str, **extra: object) -> tuple[np.ndarray, dict]:
        info = {"enabled": True, "used_fallback": True, "reason": reason}
        info.update(extra)
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), info

    def estimate(
        self,
        frame: np.ndarray | None,
        foreground_boxes_tlwh: list[np.ndarray],
        coord_scale: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[np.ndarray, dict]:
        """Estimate 2x3 affine transformation mapping prev frame coords -> current frame coords."""
        if frame is None or frame.size == 0:
            return self._identity_info("missing_frame")

        curr_gray, curr_mask, total_sx, total_sy = self._prepare_gray_and_mask(
            frame, foreground_boxes_tlwh, coord_scale
        )

        if self._prev_gray is None or self._prev_gray.shape != curr_gray.shape:
            self._prev_gray = curr_gray
            self._prev_mask = curr_mask
            self._prev_pts = None
            self._frames_since_reseed = 0
            return self._identity_info("initial_frame")

        prev_gray = self._prev_gray
        prev_mask = self._prev_mask
        cached_pts = self._prev_pts

        # Update stored frame for next iteration regardless of early fallback
        self._prev_gray = curr_gray
        self._prev_mask = curr_mask
        self._prev_pts = None

        pts_prev: np.ndarray | None = None
        reused_pts = False
        if (
            self.cfg.fast_mode
            and cached_pts is not None
            and len(cached_pts) > 0
            and self._frames_since_reseed < 10
        ):
            xy = cached_pts.reshape(-1, 2)
            xi = np.rint(xy[:, 0]).astype(int)
            yi = np.rint(xy[:, 1]).astype(int)
            ph, pw = prev_mask.shape[:2]
            in_b = (xi >= 0) & (xi < pw) & (yi >= 0) & (yi < ph)
            valid_idx = np.where(in_b)[0]
            if len(valid_idx) > 0:
                bg_ok = prev_mask[yi[valid_idx], xi[valid_idx]] > 0
                kept = xy[valid_idx[bg_ok]]
                min_reuse = max(self.cfg.min_tracked_points, int(0.45 * self.cfg.max_corners))
                if len(kept) >= min_reuse:
                    pts_prev = kept.reshape(-1, 1, 2).astype(np.float32)
                    reused_pts = True
                    self._frames_since_reseed += 1

        if pts_prev is None:
            pts_prev = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=self.cfg.max_corners,
                qualityLevel=self.cfg.quality_level,
                minDistance=self.cfg.min_distance,
                mask=prev_mask,
                blockSize=self.cfg.block_size,
            )
            self._frames_since_reseed = 0

        if pts_prev is None or len(pts_prev) < self.cfg.min_tracked_points:
            n_found = 0 if pts_prev is None else len(pts_prev)
            return self._identity_info("insufficient_features", num_features=n_found)

        lk_params = dict(
            winSize=self.cfg.lk_win_size,
            maxLevel=self.cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        pts_curr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts_prev, None, **lk_params
        )
        if pts_curr is None or st_fwd is None:
            return self._identity_info("optical_flow_failed")

        used_bwd = True
        affine_proc = None
        inliers = None
        src = np.empty((0, 2), dtype=np.float32)
        dst = np.empty((0, 2), dtype=np.float32)
        num_inliers = 0
        inlier_ratio = 0.0

        if self.cfg.fast_mode:
            fwd_valid = st_fwd.reshape(-1) == 1
            src_fwd = pts_prev.reshape(-1, 2)[fwd_valid]
            dst_fwd = pts_curr.reshape(-1, 2)[fwd_valid]
            if len(src_fwd) >= self.cfg.min_tracked_points:
                aff_fwd, inl_fwd = cv2.estimateAffinePartial2D(
                    src_fwd,
                    dst_fwd,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.cfg.ransac_reproj_threshold,
                    maxIters=2000,
                    confidence=0.99,
                )
                if aff_fwd is not None and np.all(np.isfinite(aff_fwd)):
                    mask_fwd = (
                        inl_fwd.reshape(-1).astype(bool)
                        if inl_fwd is not None
                        else np.ones(len(src_fwd), dtype=bool)
                    )
                    n_inl_fwd = int(np.count_nonzero(mask_fwd))
                    rat_fwd = n_inl_fwd / max(len(src_fwd), 1)
                    if n_inl_fwd >= self.cfg.min_inliers and rat_fwd >= self.cfg.skip_bwd_inlier_ratio:
                        pred_fwd = (aff_fwd[:, :2] @ src_fwd[mask_fwd].T).T + aff_fwd[:, 2]
                        med_fwd = float(np.median(np.linalg.norm(pred_fwd - dst_fwd[mask_fwd], axis=1)))
                        if med_fwd <= self.cfg.skip_bwd_residual_px:
                            used_bwd = False
                            affine_proc = aff_fwd
                            inliers = mask_fwd
                            src = src_fwd
                            dst = dst_fwd
                            num_inliers = n_inl_fwd
                            inlier_ratio = rat_fwd

        if used_bwd:
            pts_bwd, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray, prev_gray, pts_curr, None, **lk_params
            )
            if pts_bwd is None or st_bwd is None:
                return self._identity_info("backward_flow_failed")

            fb_err = np.linalg.norm(
                pts_prev.reshape(-1, 2) - pts_bwd.reshape(-1, 2), axis=1
            )
            valid = (
                (st_fwd.reshape(-1) == 1)
                & (st_bwd.reshape(-1) == 1)
                & (fb_err <= self.cfg.fb_error_threshold)
            )

            src = pts_prev.reshape(-1, 2)[valid]
            dst = pts_curr.reshape(-1, 2)[valid]

            if len(src) < self.cfg.min_tracked_points:
                return self._identity_info(
                    "insufficient_consistent_matches", num_matches=int(len(src))
                )

            affine_proc, inliers_mask = cv2.estimateAffinePartial2D(
                src,
                dst,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.cfg.ransac_reproj_threshold,
                maxIters=2000,
                confidence=0.99,
            )
            if affine_proc is None or not np.all(np.isfinite(affine_proc)):
                return self._identity_info("ransac_failed")

            inliers = (
                inliers_mask.reshape(-1).astype(bool)
                if inliers_mask is not None
                else np.ones(len(src), dtype=bool)
            )
            num_inliers = int(np.count_nonzero(inliers))
            inlier_ratio = num_inliers / max(len(src), 1)

        if (
            num_inliers < self.cfg.min_inliers
            or inlier_ratio < self.cfg.min_inlier_ratio
        ):
            return self._identity_info(
                "low_inlier_support",
                num_inliers=num_inliers,
                inlier_ratio=round(inlier_ratio, 3),
            )

        # Check median reprojection residual on inliers
        src_in = src[inliers]
        dst_in = dst[inliers]
        pred_in = (affine_proc[:, :2] @ src_in.T).T + affine_proc[:, 2]
        residuals = np.linalg.norm(pred_in - dst_in, axis=1)
        median_res = float(np.median(residuals)) if len(residuals) > 0 else 999.0
        if median_res > self.cfg.max_median_residual_px:
            return self._identity_info(
                "high_reprojection_residual", median_residual_px=round(median_res, 3)
            )

        # Validate physical bounds (scale, rotation, translation)
        a = affine_proc[:, :2]
        det = float(np.linalg.det(a))
        if det <= 0:
            return self._identity_info("degenerate_determinant", det=det)
        scale = math.sqrt(det)
        if not (self.cfg.min_scale <= scale <= self.cfg.max_scale):
            return self._identity_info("scale_out_of_bounds", scale=round(scale, 4))

        rot_deg = abs(math.degrees(math.atan2(float(a[1, 0]), float(a[0, 0]))))
        if rot_deg > self.cfg.max_rotation_deg:
            return self._identity_info("rotation_out_of_bounds", rot_deg=round(rot_deg, 3))

        proc_h, proc_w = curr_gray.shape[:2]
        proc_diag = math.hypot(proc_w, proc_h)
        trans_norm = float(np.linalg.norm(affine_proc[:, 2]))
        if trans_norm > self.cfg.max_translation_ratio * proc_diag:
            return self._identity_info(
                "translation_out_of_bounds", trans_px=round(trans_norm, 2)
            )

        if self.cfg.fast_mode and len(dst_in) > 0:
            self._prev_pts = dst_in.reshape(-1, 1, 2).astype(np.float32)

        if (
            trans_norm < self.cfg.static_deadband_px
            and rot_deg < 0.05
            and abs(scale - 1.0) < 0.002
        ):
            return self._identity_info(
                "static_camera_deadband", trans_px=round(trans_norm, 3)
            )

        # Map affine matrix from proc_gray coordinates -> tracker/detection coordinates
        s_mat = np.diag([total_sx, total_sy])
        s_inv = np.diag([1.0 / total_sx, 1.0 / total_sy])
        affine_seq = np.zeros((2, 3), dtype=np.float64)
        affine_seq[:, :2] = s_mat @ affine_proc[:, :2] @ s_inv
        affine_seq[:, 2] = s_mat @ affine_proc[:, 2]

        return affine_seq, {
            "enabled": True,
            "used_fallback": False,
            "num_features": int(len(pts_prev)),
            "num_matches": int(len(src)),
            "num_inliers": num_inliers,
            "inlier_ratio": round(inlier_ratio, 3),
            "median_residual_px": round(median_res, 3),
            "tx_seq": round(float(affine_seq[0, 2]), 2),
            "ty_seq": round(float(affine_seq[1, 2]), 2),
            "scale": round(scale, 4),
            "rot_deg": round(rot_deg, 3),
            "used_backward_flow": used_bwd,
            "reused_features": reused_pts,
        }
