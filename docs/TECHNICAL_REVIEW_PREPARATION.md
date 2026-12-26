# TrackGuard AI 2.0 — Technical Review & Interview Preparation Guide (RSKD Labs CV-2)

*Prepared for the 45-minute RSKD Labs CV-2 technical review call. Every code reference, symbol name, and number below is labeled `[VERIFIED]` from workspace inspection/execution or `[PROPOSED]` for discussion of future/unbuilt changes.*

---

## 1. End-to-End Architecture (`[VERIFIED]`)

```text
Browser (http://localhost:8081)
  └─ gateway/nginx.conf (:8081 -> :80, client_max_body_size 110M, proxy_buffering off)
       ├─ /                  -> frontend/ (React 18 + Vite + TS SPA)
       └─ /health, /track, /samples -> tracker:8000 (backend/app/main.py)
            ├─ POST /track             -> size <= 100 MB, validate_video_file() (<= 20s) -> HTTP 202 job_id
            ├─ JobManager (_jobs + STORAGE_DIR/jobs/{job_id}.json + FIFO max_stored_jobs=50, 2 workers)
            └─ process_video() [trackguard/video/processor.py]
                 ├─ YOLOXOnnxDetector (416x416 CPU ONNX Runtime, per-class NMS, conf >= 0.20)
                 ├─ TrackGuardTracker.step() using TrackerConfig.v2_video() (Candidate E)
                 ├─ _draw_annotations()
                 └─ _transcode_browser_mp4() (ffmpeg libx264 yuv420p +faststart)
```

**Frontend components ([`frontend/src/`](../frontend/src/)):**
- `App.tsx`, `components/TopNav.tsx`: Health polling, workspace vs `ArchitectureView.tsx` routing.
- `components/UploadStudio.tsx`: Drag/drop validation, sample selection (`GET /samples`), `mode="cmc"|"baseline"`.
- `components/ProcessingTracker.tsx`: Polls `GET /track/{job_id}` every `500 ms`.
- `components/VideoResultsStage.tsx`, `AnalyticsWorkbench.tsx`, `AnalyticsCharts.tsx`, `IdentityRegistry.tsx`, `TrajectoryViewer.tsx`, `SelectedTrackPanel.tsx`: Synchronized playback, KPI cards, presence timeline, searchable table (`first_seen_*` / `last_seen_*`), and zoomable trajectory inspector.

---

## 2. Tracking Mathematics & Core Modules (`[VERIFIED]`)

### A. Kalman Filter & Low-Conf NSA ([`trackguard/tracker/kalman.py`](../trackguard/tracker/kalman.py))
- **State (`8-D`):** $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$ in pixel units per nominal frame (`dt = 1.0`), $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$.
- **Prediction (`BoxKalmanFilter.predict`, lines 50–86):** Constant-velocity $\mathbf{F}(dt)$, bounding-box widths/heights clamped `>= 4.0`, box-scaled process noise $\mathbf{Q}$.
- **Joseph Covariance Update (`BoxKalmanFilter.update`, lines 128–151):** Uses $\mathbf{P}_{k|k} = (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}_{k|k-1}(\mathbf{I}-\mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$ and explicit symmetrization `0.5 * (P + P.T)` so $\mathbf{P}$ remains positive semidefinite across long float chains.
- **Confidence-Adaptive NSA (`_measurement_cov`, lines 88–117):** When `use_nsa_conf=True` and `conf < nsa_conf_threshold` (`0.50` in Candidate E `v2_video()`), $\mathbf{R}$ is scaled by $\text{floor} + \text{scale}\cdot(1-c)^2$ (`1.0 + 4.0*(1-c)^2`) so noisy `[0.20, 0.50)` partial detections tug position/velocity more softly; high-confidence (`>= 0.50`) boxes use unmodified $\mathbf{R}_0$.
- **Fixed `dt=1.0` limitation:** `process_video()` calls `tracker.step(..., dt=1.0, frame_dt_sec=1.0/meta.fps)`. Thus `max_lost_seconds = 4.0` scales accurately by FPS, while variable-FPS / dropped-packet timestamp jitter would under-predict in Kalman until `dt` is driven from frame timestamps (`[PROPOSED]` in Scaling Q3).

### B. Composite Cost, Gating & Hungarian Assignment ([`trackguard/tracker/association.py`](../trackguard/tracker/association.py))
- **Cost formula (`build_cost_matrix`, lines 58–115):**
  $$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{1.25},\, 1.0\right) + 0.10\,s_{ij}$$
  where $d_{ij}$ is Euclidean center offset normalized by $\sqrt{w_t h_t}$ and $s_{ij}$ is height/width scale cost.
- **Hard admissibility gates:** `_class_compatibility_mask` (`enforce_class_match=True`), `scale_ratio <= 2.5`, `(iou >= 0.15 & dist <= 1.25) | (dist <= 0.625)`, `raw_cost <= 0.85`. Invalid pairs receive `INVALID_COST = 1e6`.
- **Stage-1a `A6` appearance hijack veto (lines 145–153):** When `stage1a_refuse_thresh > 0.0` (`0.65`), `valid_sim & (sim_mat < 0.65)` sets entries to `INVALID_COST` before `scipy.optimize.linear_sum_assignment`.
- **Stage-1b Lost Re-ID (`associate_lost_tracks`, lines 191–345):** Runs **Pass A** (geometric matching + `appearance_refuse_thresh = 0.75` veto) followed by **Pass B** (wide-radius rescue up to $\min(0.5 + 0.5 \cdot \text{lost\_s},\, 2.0)$ body heights when `sim >= 0.85` and `h_ratio <= 1.35`).

### C. Camera Motion Compensation ([`trackguard/tracker/cmc.py`](../trackguard/tracker/cmc.py), [`track.py`](../trackguard/tracker/track.py#L91-L122))
1. Downscale to `process_width = 640`, zero out foreground detections (`+ 6 px` margin; relaxes if `< 8%` background remains).
2. `fast_mode=True` reuses cached Shi-Tomasi inlier corners up to 10 frames before reseeding (`cv2.goodFeaturesToTrack`).
3. Runs forward `cv2.calcOpticalFlowPyrLK`; skips backward LK pass only if forward RANSAC (`estimateAffinePartial2D`, 4-DOF) achieves `inliers >= 8`, `inlier_ratio >= 0.70`, and `median_residual <= 1.5 px` (saves 1 flow pass/frame without losing fallback checks).
4. Enforces **7 safety fallbacks** (`insufficient_features`, `optical_flow_failed`, `backward_flow_failed`, `insufficient_consistent_matches`, `ransac_failed`, `low_inlier_support`, `high_reprojection_residual`, plus determinant/scale `[0.85, 1.15]`, rotation `<= 8°`, translation `<= 0.20 * diag`), and `static_camera_deadband_px = 0.4` (`trans < 0.4 px & rot < 0.05° & |scale-1| < 0.002` returns identity).
5. `Track.apply_camera_motion()` warps $[c_x, c_y]$, $[v_x, v_y]$, box size scale $\sqrt{|\det(A)|}$, and block covariance $R_8 \mathbf{P} R_8^T$.

### D. Appearance Model & Track Lifecycle ([`appearance.py`](../trackguard/tracker/appearance.py), [`track.py`](../trackguard/tracker/track.py), [`tracker.py`](../trackguard/tracker/tracker.py))
- **72-D HSV descriptor:** Crops torso `(15%-50%)` & legs `(50%-90%)` trimmed `20%` left/right; `8x4` `(H, S)` + `4` `(V)` (`v_weight=0.10`), square-rooted & L2-normalized so dot product = exact Bhattacharyya coefficient $\in [0, 1]$, EMA-blended (`alpha=0.10`) only on high-conf updates (`not is_low_conf`).
- **Priority Pipeline (`TrackGuardTracker.step`):** `Stage 1a` (active confirmed `tsu <= 1`) -> `Stage 1b` (coasting `tsu > 1`) -> `Stage 2` (tentative) -> `Stage 3b` (`P1`: unmatched confirmed only vs `[0.20, 0.50)`, `low_pass_min_iou = 0.40`, `strict_iou_only=True`, capped at `3` consecutive updates while preserving `time_since_update` when `enable_low_conf_guard=True`) -> `Step 4` (`P4`: suppresses new tentative births overlapping active confirmed same-class tracks by `IoU >= 0.38` + `sim >= 0.85 | ioa >= 0.80`) -> `Step 5` (`TENTATIVE` dropped after `3` misses; `CONFIRMED` kept up to `max_lost_seconds = 4.0`, with `freeze_size_on_miss = True`).

---

## 3. Metrics & Experimental Methodology (`[VERIFIED]`)

- **HOTA** balances detection (`DetA`) and long-horizon association (`AssA`), making it the cleanest holistic MOT metric; **IDF1** measures global identity preservation over entire trajectories; **MOTA** heavily weights FP/FN and penalizes IDSW cleanly; **IDSW** counts ground-truth identity handoffs per TrackEval/MOTChallenge; **Frag** (`Fragmentations`) counts trajectory interruptions where a tracked GT target becomes untracked and later re-detected (`167` in `v2()`, `168` in `v2_candidate()` FRCNN; `347` in `Candidate E` YOLOX-dev vs `348` baseline `A`); **Detection Recall** bounds everything downstream (`YOLOX-Nano 416x416` at `0.20` gets `60.71%` recall on `MOT17-05` vs dense `FRCNN`, causing higher dev FN).
- **Primary 4-Row Experiment (Cleanest Single-Variable CMC Proof — TrackGuard 1.0 FRCNN, [`results/test_comparison.json`](../results/test_comparison.json)):**
  - `No CMC -> +CMC` on `MOT17-04` (Still): `47.63 HOTA / 53.66 IDF1 / 53.71 MOTA / 68 IDSW` unchanged (deadband active).
  - `No CMC -> +CMC` on `MOT17-11` (Moving): `39.38 -> 40.60 HOTA (+1.22)`, `41.91 -> 41.36 IDF1 (-0.55)`, `56.02 -> 55.98 MOTA`, `74 IDSW` (parallax limitation reported honestly; planar panning `MOT17-05` gained `33.03 -> 35.44 HOTA`, `-5 IDSW`).
- **Subsequent Iterations (Disclosed Multi-Round `04/11` Reuse — Not Blind Tests):**
  - `TrackerConfig.v2()`: Combined `50.92 HOTA | 56.87 IDF1 | 54.31 MOTA | 80 IDSW`.
  - `TrackerConfig.v2_candidate()` (`A6 = 0.65`): Combined `53.02 HOTA | 60.11 IDF1 | 54.37 MOTA | 60 IDSW`.
  - **`TrackerConfig.v2_video()` (`Candidate E`):** Evaluated on `YOLOX-Nano` MOT17-dev (`05, 09, 10`) -> **`32.99 HOTA | 42.65 IDF1 | 34.33 MOTA | 144 IDSW`** (vs `30.34 / 38.20 / 33.88 / 175` baseline `A`). **Not evaluated on FRCNN `04/11`.**
- **Rejected / Opt-In-Only Experiments (And Why):**
  - `P2` (`appearance_pass_a_weight` / Stage-1b tweaks) & removing `Pass B` (`24` good vs `46` bad dev swaps): removing `Pass B` actually *reduced* `MOT17-10` HOTA (`46.31 -> 45.64`) and combined IDF1 (`53.14 -> 52.31`), so `Pass B` stayed.
  - `P3` (velocity damping): helped `MOT17-10`, regressed `14 FPS` `MOT17-05` (`38.18 -> 36.87–37.01`), so left disabled (`None`).
  - Unrestricted `NSA` alone (`C`): increased dev IDSW (`175 -> 187`, especially `MOT17-05` `83 -> 100`), fixed by gating `NSA` below `0.50` alongside `A6`.

---

## 4. Three ID-Switch Cases (`[VERIFIED]` in [`evidence/id_switch_summary.md`](../evidence/id_switch_summary.md))
1. **`MOT17-04-FRCNN` (`v2()`, `GT 85`, `F36->F53`: `19->31`):** Stage-1a geometry kept `ID 19` on occluder `GT 89`. Diagnostic `v2_video()` re-check confirms `GT 85` still switches `19->31` (similar clothing).
2. **`MOT17-11-FRCNN` (`v2()`, `GT 14`, `F314->F338`: `10->24`):** Passing shopper stole `ID 10` in Stage 1a despite accurate CMC (`0.236 px`). Aggregate `MOT17-11` IDSW drops `48->31` in `v2_candidate()`, though diagnostic `v2_video()` still switches `GT 14` (`10->25`) under sustained occlusion.
3. **`MOT17-05-FRCNN` (`v2_video_baseline()`, `GT 36`, `F305->F311`: `22->24`):** High-conf neighbor `GT 33` matched `ID 22` in Stage 1a before `P1` Stage 3b ran. Aggregate dev IDSW drops `175->144` under `v2_video()`, though `GT 36` itself still switches (`22->24` FRCNN, `45->46` YOLOX) when re-run under `v2_video()`.

---

## 5. Realistic Live-Coding Change & Interview Q&A

### Example Live Coding Change (~10–15 min during review call)
**Task:** *"Make `TrackGuardTracker` compute velocity in actual seconds or pass dynamic frame intervals `dt` in `process_video()` when frames are dropped."*
1. Open [`trackguard/video/processor.py`](../trackguard/video/processor.py#L234-L248): compute `pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)`, convert elapsed time between consecutive read frames `delta_sec = (pts_ms - prev_pts_ms) / 1000.0` (fallback `1.0 / meta.fps` if non-positive), set `dt = delta_sec * meta.fps`, and pass `dt=dt, frame_dt_sec=delta_sec` into `tracker.step(...)`.
2. Open [`tests/test_tracker.py`](../tests/test_tracker.py): call `tracker.step(..., dt=3.0, frame_dt_sec=0.1)` across a simulated 2-frame drop and assert both predicted center displacement `3 * vx` and `lost_seconds` advance accurately. Run `pytest -v`.

### High-Probability Interview Questions & Pointer Answers
1. **"Why did CMC barely help `MOT17-11` (`+1.22` HOTA, `-0.55` IDF1) while helping `MOT17-05` (`+2.41` HOTA)?"**
   - `MOT17-05` (`14 FPS`, side pan) fits 2D partial affine background motion well; `MOT17-11` moves *forward* down a corridor with strong 3D foreground depth parallax where a single 2D matrix over/under-warps nearby vs far shoppers (`trackguard/tracker/cmc.py:171-303`).
2. **"Why separate Stage 1a (`time_since_update <= 1`) from Stage 1b (`> 1`)?"**
   - Active tracks sit tight to predictions (`Stage 1a` relies on geometry + `0.65` A6 hijack veto); coasting targets accumulate uncertainty and require stronger appearance checks (`0.75` Pass A veto) and wide-radius `Pass B` recovery (`tracker.py:198-251`, `association.py:191-345`).
3. **"Why does `P1` Stage 3b NOT reset `time_since_update` when `enable_low_conf_guard=True`?"**
   - Resetting `time_since_update = 0` on `[0.20, 0.50)` noise allowed background false positives to keep phantom tracks alive indefinitely; preserving `time_since_update` and capping `consecutive_low_conf_updates < 3` prevents zombie tracks (`tracker.py:334-371`, `track.py:143-149`).
4. **"Why is `v2_video()` (`Candidate E`) evaluated on `MOT17-dev` with `YOLOX-Nano` instead of FRCNN `04/11`?"**
   - `P1` uses `[0.20, 0.50)` boxes and `YOLOX-Nano` (`416x416`, per-class) has totally different score/recall distributions than FRCNN `det.txt`. Keeping FRCNN `v2()` / `v2_candidate()` separate prevents invalid cross-detector comparisons (`config.py:154-222`).
5. **"How do you stop a slow client upload or container restart from breaking tracking?"**
   - Nginx buffers up to `110M`; FastAPI caps `100 MB` + `20s`, enqueues on `ThreadPoolExecutor(max_workers=2)` returning `202` immediately, persists `STORAGE_DIR/jobs/{id}.json` + prunes `> 50` jobs (`job_manager.py`, `main.py`).
6. **"Why Joseph covariance form instead of `(I - KH)P`?"**
   - Floating-point cancellation during tiny `R` or large `P` can break symmetry/positive-definiteness of `(I - KH)P`; `(I-KH)P(I-KH)^T + KRK^T` is guaranteed PSD (`kalman.py:147-150`).
7. **"What breaks your 72-D HSV appearance model first?"**
   - Uniform dark coats / lighting changes (`0.9+` Bhattacharyya overlap between distinct people), which is why Pass B alone caused `46` wrong vs `24` right transitions (`appearance.py:14-95`, `advanced_identity_improvement_report.md:28`).
8. **"How do `Claude + Keep the ID` and `Antigravity + TrackGuard AI` relate in your development history?"**
   - I built and compared two workflows — `Claude + Keep the ID` and `Antigravity + TrackGuard AI` — evaluated both cleanly without mixing their metrics, and brought validated `Keep the ID` lessons (`freeze_size_on_miss`, `max_lost_seconds`, lost-only dual-region HSV, fast optical-flow corner reuse, `job.json` persistence + FIFO pruning) into `Antigravity + TrackGuard AI` to produce `TrackGuard AI 2.0`, while keeping TrackGuard's Joseph Kalman, 7-gate CMC deadband, `A6`, `P1`, `P4`, and low-conf `NSA` ([`WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`](../WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md)).
9. **"Why not run a deep CNN Re-ID model inside Docker, and how do CPU / Docker choices affect deployment?"**
   - CPU-only constraint skips multi-GB PyTorch/CUDA and runs `YOLOX-Nano` (`3.66 MB` `onnxruntime`, `4` intra-op threads) + NumPy/OpenCV behind Nginx (`:8081`), `frontend` (Nginx static SPA), and `tracker` (`python:3.12-slim` + `ffmpeg`). Even `72-D` HSV (`appearance.py`) takes `<1 ms`, keeping 8s `640x480` clips at `~32–37 FPS` in Docker.
10. **"What limits your current system from 500 targets or 40 camera streams?"**
   - All-pairs dense cost matrix $\mathcal{O}(NM)$ + `linear_sum_assignment` $\mathcal{O}(N^3)$ worst-case + per-frame `extract_clothing_histograms`, single-frame `dt=1.0` Kalman assumption on VFR drops, and `~29–37 FPS` CPU single-stream ceiling; concrete scaling plans are quantified in [`docs/scaling_answers.md`](scaling_answers.md).
