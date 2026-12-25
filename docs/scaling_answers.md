# TrackGuard AI 2.0 — Five Official Scaling Answers

*Measured references below come from CPU-only TrackGuard AI 2.0 benchmarks (16-thread Intel CPU, Python 3.12) and live Docker pipeline checks.*

---

## Question 1 — Scaling from 20 to 500 Targets

From 20 to 500 targets ($25\times$), data association (`associate_tracks_to_detections` and `associate_lost_tracks` in `trackguard/tracker/association.py`) grows fastest. `build_cost_matrix` evaluates dense $N \times M$ pairwise IoU, normalized center-distance, and scale matrices ($\mathcal{O}(NM)$: $400 \to 250{,}000$ entries, $625\times$), while `extract_clothing_histograms` crops and builds 72-D HSV histograms per detection and `scipy.optimize.linear_sum_assignment` scales up to $\mathcal{O}(N^3)$ worst-case ($15{,}625\times$ operations). In TrackGuard 2.0 benchmarks, dense `MOT17-04` ($\sim 27$ detections/frame) runs at `29.91 FPS` versus `60.03 FPS` on sparser `MOT17-11` ($\sim 6.7$ detections/frame); at 500 targets, dense matching and per-box histogramming would exceed real-time budgets.

**Proposed changes (future work):** Replace the all-pairs matrix build with a spatial grid/bucket index scoped to `max_center_dist_gate` so candidate pairs scale near $\mathcal{O}(N)$, extract HSV histograms lazily only for tracks entering Stage 1b or Step 4 overlap checks rather than every frame, split the gated bipartite graph into connected components before calling Hungarian assignment per small cluster, and vectorize `BoxKalmanFilter.predict` across tracks. *Trade-off:* modest code complexity and slight boundary approximation if spatial grid cells are too coarse.

---

## Question 2 — Forty Simultaneous Camera Streams

Supporting 40 cameras at 15 FPS requires $600\text{ FPS}$ aggregate throughput ($1.67\text{ ms/frame}$ budget). On our 16-thread CPU, one uploaded-video stream (`YOLOX-Nano + Fast CMC + Candidate E`) runs at `32.25–36.93 FPS` on 8 s `MOT17-05` (`28.72 FPS` on `960x540` `MOT17-09`), so naive per-stream execution saturates CPU cores well before 40 streams.

**Proposed architecture:** Share one read-only ONNX Runtime detector model session (or thread-pinned inference worker pool) across streams, batching resized $416 \times 416$ frames ($B = 8$–$16$) and/or quantizing to INT8/OpenVINO to amortize inference overhead. Each `camera_id` keeps a strictly ordered, isolated tracker state machine (`BoxKalmanFilter`, `CameraMotionEstimator._prev_gray`, `TrackGuardTracker.tracks`, and ID counter) because out-of-order frames corrupt optical flow and velocity estimates. Isolate slow cameras using per-stream bounded queues (capacity 2–3 frames, drop-oldest backpressure), worker timeouts, and health counters so one lagging RTSP decoder cannot stall healthy streams. *Trade-off:* frame dropping under load preserves system latency at the expense of coarser temporal updates on the overloaded stream.

---

## Question 3 — Uneven and Late Frames

TrackGuard 2.0 already tracks `lost_seconds` via `frame_dt_sec` (`LifecycleConfig.max_lost_seconds = 4.0`) so track expiration stays time-consistent across 14 FPS (`MOT17-05`) and 30 FPS (`MOT17-04/11`) sequences. However, three components still break under irregular 2–15 FPS rates and late arrivals: (1) `process_video()` hardcodes Kalman `dt = 1.0` nominal frames (`processor.py`), causing `BoxKalmanFilter.predict` to under-predict across 0.5 s gaps at 2 FPS; (2) `CMCConfig.max_translation_ratio = 0.20` and `fb_error_threshold = 2.5 px` assume single-frame motion, causing false `translation_out_of_bounds` fallbacks when inter-frame displacement grows $7.5\times$; and (3) late-arriving frames invert optical flow in `CameraMotionEstimator._prev_gray` and inject backward velocity.

**Proposed fixes:** Drive `kf.predict(..., dt)` from normalized frame timestamps `(t_curr - t_prev) * nominal_fps`, scale `CMCConfig.max_translation_ratio` with elapsed $\Delta t$ (capped near `0.45`) and force bidirectional LK checking when $\Delta t$ exceeds $2\times$ nominal spacing, and insert a bounded `150–250 ms` timestamp jitter buffer that drops any frame with `pts <= last_processed_ts`. *Trade-off:* slight display latency equal to the reorder window.

---

## Question 4 — Same Vessel Appearing in Two Cameras

Cross-camera identity association is **not currently implemented** in TrackGuard AI 2.0 (tracks are camera-local today) and is proposed here as multi-camera future work.

**What to pass:** Never stream raw video between cameras. Publish compact JSON/Protobuf track-state packets containing `camera_id`, UTC timestamp, local `track_id`, sea-plane world coordinates $(X, Y)$ and velocity $(V_x, V_y)$ projected via calibrated camera-to-sea-plane homography, box dimensions, detection confidence, and a compact L2-normalized appearance descriptor (HSV or lightweight ReID embedding).

**Handling 0.5 s clock skew:** At `10 m/s`, `0.5 s` skew introduces a `5 m` localization error, breaking nearest-neighbor handoffs. Synchronize cameras with NTP/PTP where possible; otherwise estimate residual offset $\Delta t_{AB}$ continuously from co-observed vessel crossings in the overlap zone. Time-align Camera A's state to Camera B's timestamp before Hungarian matching via kinematic extrapolation:

$$\hat{\mathbf{p}}_A(t_B) = \mathbf{p}_A(t_A) + \mathbf{v}_A(t_B - t_A - \Delta t_{AB})$$

expanding positional covariance proportionally to $(t_B - t_A - \Delta t_{AB})^2$ and enforcing a global union-find identity registry so track births stay atomic across overlap zones. *Trade-off:* accuracy degrades if uncalibrated vessel pitch shifts the homography plane.

---

## Question 5 — Air-Gapped Deployment and Field Failures

TrackGuard 2.0 already supports offline packaging: `backend/Dockerfile` pre-bakes CPU-only dependencies, `ffmpeg`, and `yolox_nano.onnx` weights (`3.66 MB`) during image build so runtime containers require zero internet access, and `FrameDiagnostics` records per-frame match and CMC telemetry in memory.

**Operating air-gapped & diagnosing rain ID swaps:** Export an offline Docker image tarball (`docker save`) verified with SHA-256 checksums, plus a structured telemetry writer emitting non-visual JSONL logs (`frame_idx`, detection count/confidence percentiles, CMC `num_inliers`, `inlier_ratio`, `median_residual_px`, fallback reason, top-2 Hungarian cost margins, track-gap histograms, CPU/RAM usage). In heavy rain, elevated `low_inlier_support` CMC fallbacks versus low detection counts immediately distinguish rain-streak optical-flow corruption from detector confidence drops without exporting restricted video.

**Review, fix, and verification:** Site operators sanitize and transfer JSONL telemetry via approved removable media to CV engineers for offline diagnosis and rain-augmented regression testing. Verified updates ship back as signed Docker image tarballs verified on-site via `/health` readiness checks, container memory/CPU watchdogs, and local replay outputting only scalar metrics (ID switches, fragmentations, CMC fallback rate). *Trade-off:* telemetry-only debugging slows rare visual edge-case root-causing compared with direct video access.
