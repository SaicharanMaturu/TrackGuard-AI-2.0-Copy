# TrackGuard AI — Five Official Scaling Answers

*All answers are grounded in measured TrackGuard AI benchmarks on an Intel Core i7-12650H (10 cores / 16 threads, 16 GB RAM, CPU-only).*

---

## 1. Crowded Scene (20 to 500 Targets)
From 20 to 500 targets ($25\times$), `associate_tracks_to_detections` (`trackguard/tracker/association.py`) grows fastest. `build_cost_matrix` computes dense $N \times M$ pairwise IoU, center-distance, and scale matrices ($\mathcal{O}(N^2)$: $25^2 = 625\times$, growing from $400$ to $250{,}000$ entries), while `scipy.optimize.linear_sum_assignment` (Hungarian solver) scales up to $\mathcal{O}(N^3)$ worst-case ($25^3 = 15{,}625\times$). Empirically, baseline tracking takes $3.0\text{ ms/frame}$ on `MOT17-11` ($\sim 6.7$ detections/frame) versus $11.4\text{ ms/frame}$ on `MOT17-04` ($\sim 27$ detections/frame); at 500 targets, dense matching would exceed the real-time frame budget and dominate CPU time.

To keep up: (1) Replace the dense all-pairs scan with a spatial grid index so each track only evaluates detections within `max_center_dist_gate`, cutting candidate edges from $250{,}000$ to $\sim 2{,}000$ ($\mathcal{O}(N)$ average). (2) Decompose the gated bipartite graph into connected components before calling `linear_sum_assignment` per small cluster instead of one $500 \times 500$ matrix. (3) Vectorize `BoxKalmanFilter.predict` across all tracks in batched NumPy arrays rather than per-track Python loops. Trade-off: slight implementation complexity and approximate gating if spatial bins are too coarse.

---

## 2. Many Streams (40 Cameras at 15 FPS on One Machine)
Forty cameras at 15 FPS require $600\text{ FPS}$ aggregate throughput ($1.67\text{ ms/frame}$). On our 16-thread CPU, one `YOLOX-Nano + CMC + Tracker` stream runs at $39.8\text{ FPS}$ ($25.1\text{ ms/frame}$, $6.76\text{ MB}$ Python heap); naive serial/40-worker execution would saturate CPU by $\sim 10$–$15$ streams.

**Shared / batched:** Share one read-only ONNX model session (or small worker pool) across streams and batch detections ($B = 8$–$16$ frames) to amortize inference overhead; downscale/quantize (INT8/OpenVINO) or offload detection to an edge accelerator.
**Must stay strictly in order per camera:** Frame timestamps, `BoxKalmanFilter` state updates, `CameraMotionEstimator._prev_gray` buffer, and `TrackGuardTracker.tracks` ID registry—reordering frames corrupts optical flow and velocity estimates.
**Slow-stream isolation:** Give each `camera_id` an independent lightweight state actor fed by a bounded ring-buffer queue (capacity 2–3 frames, drop-oldest on backpressure) and separate worker threads/processes with per-camera timeouts. Trade-off: dropping queued frames under overload preserves real-time latency for healthy cameras at the cost of coarser temporal sampling on the lagging stream.

---

## 3. Uneven Frames (2–15 FPS and Late Frames)
Our current code assumes constant inter-frame spacing (`dt = 1.0` in `tracker.step`). Three settings break under 2–15 FPS and late arrivals:
1. **Frame-count lifecycle (`max_age=30`, `tentative_max_age=3`):** At 15 FPS `max_age=30` retains tracks for $2.0\text{ s}$, but at 2 FPS it stretches to $15.0\text{ s}$, keeping stale ghost boxes alive.
2. **Fixed-step Kalman & CMC gates (`dt=1.0`, `max_translation_ratio=0.20`, `fb_error_threshold=2.5`):** At 2 FPS ($\Delta t = 0.5\text{ s}$, $7.5\times$ longer than 15 FPS), target and camera motion per step grow $7.5\times$, causing baseline `IoU=0` gate misses and triggering false `translation_out_of_bounds` CMC fallbacks.
3. **Late frames:** Feeding an older timestamp after a newer frame produces negative motion and corrupts `CMC._prev_gray`.

**Changes:** Convert `max_age_sec = 2.0` and `min_confirm_sec` to wall-clock seconds; pass true normalized `dt = (t_curr - t_prev) * nominal_fps` into `kf.predict(..., dt)` and scale `CMC.max_translation_ratio` by `dt` (clamped at $0.45$); add a bounded $150$–$250\text{ ms}$ jitter buffer and drop frames with `timestamp <= last_processed_ts`. Trade-off: adding a $200\text{ ms}$ reorder buffer slightly increases live display latency.

---

## 4. Same Vessel, Two Overlapping Cameras (0.5s Clock Skew)
**Pass between cameras:** Never pass raw video. Transmit lightweight per-track state packets (`camera_id`, corrected `timestamp`, `local_track_id`, sea-plane world coordinates $(X, Y)$ and velocity $(V_x, V_y)$ projected via calibrated camera-to-world homography, physical box size, confidence, and an optional compact 128-D L2-normalized appearance vector).

**Handle 0.5s clock skew:** At $10\text{ m/s}$ vessel speed, $0.5\text{ s}$ skew causes $5\text{ m}$ matching error. Synchronize clocks via NTP/PTP where available; otherwise estimate the residual offset $\Delta t_{AB}$ continuously from matched stationary/moving anchor trajectories across the overlap zone. Before cross-camera Hungarian association, time-align Camera A's track state to Camera B's frame timestamp using Kalman motion extrapolation:
$$\hat{\mathbf{p}}_A(t_B) = \mathbf{p}_A(t_A) + \mathbf{v}_A \cdot (t_B - t_A - \Delta t_{AB})$$
and inflate covariance by $(t_B - t_A - \Delta t_{AB})^2 Q$ so fast-turning targets receive wider spatial gates while slow targets remain tightly matched. Trade-off: cross-camera handoff accuracy depends on homography calibration quality in coastal wave pitch/roll.

---

## 5. Air-Gapped Site Reporting ID Swaps in Heavy Rain
**Save locally (no video):** Log structured non-visual telemetry (`track_diag.jsonl`): per-frame detection counts and confidence percentiles, CMC health (`num_features`, `num_inliers`, `inlier_ratio`, `median_residual_px`, fallback reason), association cost/IoU margins between the top-2 Hungarian candidates, track birth/death gap durations, and CPU/RAM metrics. In heavy rain, low `num_features` / `low_inlier_support` CMC fallbacks and dropped detector confidence immediately pinpoint whether failure stems from detector flicker, optical-flow rain streaks, or tight IoU gates.

**Who reviews:** Site operators export the sanitized JSONL telemetry bundle (plus weather/rain timestamps) via approved removable media/data diode; RSKD CV engineers analyze failure distributions offline without viewing site video.

**Deliver & prove fix:** Reproduce the telemetry regime offline using synthetic rain-augmented clips, tune detector/CMC fallback or association parameters, verify on regression suites, and ship a signed offline Docker image tarball (`docker save`) with SHA-256 checksums. On-site verification runs the container against a local site test clip and outputs only scalar summary metrics (ID switches, track fragmentations, CMC fallback rate) to confirm improvement before operational cutover.
