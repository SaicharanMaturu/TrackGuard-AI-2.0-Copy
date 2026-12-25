# TrackGuard AI 2.0 — Deep MOT Research & Improvement Roadmap

---

## 1. Deep Research Critique Across All Six Technical Sub-Domains

### 1.1 Motion Modelling (`BoxKalmanFilter` & `Track`)
- **Current weaknesses observed in code (`trackguard/tracker/kalman.py`, `track.py`):**
  1. `dt` in `process_video` (`processor.py:244`) and `mot17.py` (`146`) is hardcoded to `1.0` nominal frame, ignoring variable frame intervals, dropped frames, or 14 vs 30 FPS physical scaling inside Kalman prediction/process noise `Q`.
  2. `BoxKalmanFilter.project()` and `update()` scale measurement noise `R` using `mean[2:4]` linearly without detection-confidence weighting (NSA Kalman idea from NSA/StrongSORT: noisy `0.22` detections get the exact same measurement trust `R` as `0.99` detections!).
  3. During multi-second occlusions, constant linear velocity `(vx, vy)` overshoots (seen in `13.38s` street clip handoffs and `MOT17-10`), while uniform exponential damping (`P3`) hurt constant-panning/walking targets at `14 FPS` (`MOT17-05 -1.17 HOTA`).
- **Promising algorithmic upgrades (CPU-only feasible):**
  - **NSA Confidence-Weighted Measurement Noise:** Scale `R_k` inversely by confidence `R_k *= (1 - conf_k + eps)` (or NSA formula `(1 - c) * R`). Addresses Stage `3b` P1 FP/FN jitter (`MOT17-10 +116 FP` in `v2_video`) at `0` extra runtime (`O(1)` arithmetic in `kalman.py`). *Risk:* minimal; verify calibration across FRCNN (`0.50–1.0`) vs YOLOX (`0.20–0.99`).
  - **OC-SORT Observation-Centric Virtual Trajectory + Velocity Direction Consistency (ORU + OCM):** Instead of blind Kalman prediction drift during misses, linearly interpolate virtual trajectory across occlusion re-connection and include angular velocity consistency in association cost (`0` matrix inversions added beyond `2D` atan2). Directly addresses nonlinear crossings and fast re-turns where linear KF lags. *Fair test:* run `MOT17-05/09/10` first, then DanceTrack/MOT20.

### 1.2 Data Association (`association.py`, `tracker.py`)
- **Current weaknesses:**
  1. **Class-agnostic matching & NMS (`yolox_onnx.py:157`, `tracker.py`):** `person` (class `0`) can geometrically match a `bicycle` (`1`) or `car` (`2`) overlap inside `build_cost_matrix()`. Adding a strict class-compatibility gate (`det.class_id == track.class_id` or soft penalty for non-person pairs) prevents cross-class ID steals at zero cost.
  2. **Stage-1a hard veto (`A6`, `0.65`) vs. soft calibration & Mahalanobis gating:** `A6` cut held-out switches `80 -> 60`, yet dropped `1` frame (`CLR_FN +26` on night `MOT17-10`) whenever lighting dropped HSV `sim` to `0.62`. Furthermore, `build_cost_matrix` checks Euclidean normalized center distance `||dc|| / diag` (isotropic circle) rather than Kalman innovation Mahalanobis distance `d^2_M = (z - Hx)^T S^{-1} (z - Hx)`, ignoring the anisotropy of `(P_xx, P_yy)` during coasting!
  3. **Fixed priority order (`Stage 1a` -> `Stage 1b` -> `Stage 2` -> `Stage 3b`):** Case 3 (`MOT17-05 GT 36`) proved Stage 1a can steal a high-conf neighbor onto an active track whose true low-conf (`0.79` IoU) detection hasn't even been seen yet! Testing `Stage 1a` with `A6` veto + optional IoU-guarded tie-breaking against `low_dets` or uncertainty-aware Mahalanobis gating resolves that failure mode.

### 1.3 Appearance & Re-Identification (`appearance.py`)
- **Current weaknesses:**
  1. **72-D HSV histograms lack structural/spatial discriminability:** Two people wearing dark coats (`MOT17-04` and `MOT17-10` crowds) collide near `sim = 0.85–0.95`. Conversely, `8` Hue bins x `4` Sat bins + `4` Val bins still drift under harsh backlight/night shadows.
  2. **Per-frame extraction overhead on dense scenes:** `tracker.py:155` extracts HSV histograms for **every** high-conf detection on **every** frame (`28,406` detections in `MOT17-04`, causing `-8.03%` Tracker FPS drop even though `Pass A/B` only run for coasting tracks and `A6` uses only existing active tracks!). Lazy/cached extraction (`extract_clothing_histograms` on demand or quantized numpy lookup) eliminates wasted crops.
- **Selective Lightweight Deep Re-ID (Highest-Value Architectural Step):**
  - Instead of HSV alone OR running a CNN on every box on every frame (`~27` boxes x `10 ms` = unusable `270 ms/frame` on CPU), adopt **Selective / On-Demand ONNX Re-ID (`OSNet-x0.25` INT8/FP32 ONNX, `~0.2M`–`0.6M` params)**:
    - Keep `0 ms` geometric + fast HSV Stage 1a for **unambiguous isolated tracks** (`overlap == 0` / single plausible match in gate).
    - Run `OSNet-x0.25` ONNX batched inference **only** on: (a) ambiguous overlapping clusters (`>= 2` tracks/dets sharing gates), (b) newly appearing `TENTATIVE` births / Stage-1b coasting recoveries (`time_since_update > 1`), and (c) throttled gallery refreshes every `K = 10` frames.
    - Expected load on sparse/moderate scenes: `1–4` cropped `256x128` forward passes per frame (`~4–12 ms` batch on 4-thread CPU ONNX Runtime) vs `0 ms` without conflict. Addresses the remaining `60` identical-clothing switches in `A6` cleanly. *Disadvantage:* Adds ~`1–3 MB` ONNX model weights & complexity; must fallback gracefully in offline/missing-model tests.

### 1.4 Occlusion Handling & Track Continuity
- **Current weaknesses:**
  - `TrackState.DELETED` destroys the active list reference at `4.0s`, with no lightweight dormant Re-ID gallery (say `4.0s–12.0s` passive archive searchable only via strict appearance + plausible motion speed `dist / dt <= v_max`).
  - `Pass B` (`associate_lost_tracks`) yielded `46` false vs `24` true transitions on `MOT17-05/09/10` because circular `dist_h <= 2.0` + HSV `sim >= 0.85` matches dark-coated strangers; tightening `Pass B` with a **deep Re-ID embedding** + `Kalman uncertainty ellipse` gate turns `Pass B` from noisy to high-precision.

### 1.5 Camera Motion Compensation (`cmc.py`)
- **Current assessment:** `fast_mode=True` already slashed fallback/runtime bottleneck dramatically (`MOT17-10`: `20.84 -> 62.75 FPS`; `MOT17-11`: `0` backward passes, `7/900` fallbacks).
- **Remaining gaps:**
  1. **3D Forward Parallax (`MOT17-11`):** One global 4-DOF 2D partial affine (`tx, ty, theta, s`) assumes planar scene depth. Foreground shoppers moving toward a forward-moving corridor camera (`MOT17-11`) experience strong radial optical expansion + depth parallax compared with distant walls. *Possible upgrade:* Test **sparse local affine / 2x2 grid or perspective Homography (`cv2.findHomography` RANSAC, 8-DOF)** vs 4-DOF partial affine with strict perspective sanity bounds (condition number / Jacobian area ratio `[0.7, 1.4]`), checking whether `MOT17-11` improves without static jitter.
  2. **Unmasked coasting tracks (`tracker.py:173`):** Passing `[d.bbox_tlwh for d in filtered_dets]` only masks detected boxes; passing **high-confidence active + recently coasting predicted boxes** prevents missed-detection pedestrians from polluting Shi-Tomasi background corners.
  3. **Duplicate `reset()` bug (`cmc.py:23-32`):** Clean trivial fix.

### 1.6 Detection & CPU Performance
- **YOLOX-Nano `416x416` limits:** Tiny/distant pedestrians (`< 24 px` tall) and dense overlaps (`MOT17` vs `Pexels 13s`) drop detections (`YOLOX-Nano` is only `0.9M` params). Evaluating **YOLOX-Tiny** or **YOLOX-S (INT8 ONNX)** vs `YOLOX-Nano` quantifies the exact speed-vs-recall pareto frontier on 8–16 GB CPU Docker.
- **Lazy Histogram Extraction + Spatial Grid Indexing:** Cuts `MOT17-04` and 500-target association cost from quadratic $\mathcal{O}(NM)$ / dense 28k histograms to sparse spatial neighborhoods (`scaling_answers.md` Q1).

---

## 2. Relevant MOT Literature & Verified Technical Mapping

| Paper & Citation | Core Contribution | What Problem It Solves | Already in TrackGuard 2.0? | What to Adapt Independently | Practical on CPU? |
|---|---|---|---|---|---|
| **SORT** — Bewley et al., *Simple Online and Realtime Tracking*, ICIP 2016 ([arXiv:1602.00763](https://arxiv.org/abs/1602.00763)) | Linear KF (`u,v,s,r`) + IoU + Hungarian | Fast frame-to-frame online MOT | Yes (rebuilt cleanly with 8-state `[cx,cy,w,h,...]`, Joseph KF, composite cost) | Foundation already exceeded by TrackGuard | Trivial |
| **DeepSORT** — Wojke et al., *Simple Online and Realtime Tracking with a Deep Association Metric*, ICIP 2017 ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402)) | Deep CNN cosine distance + Mahalanobis cascade matching | Crossing swaps & multi-frame occlusions | Cascade priority (`1a->1b->2`) + HSV (no deep CNN or Mahalanobis yet) | Cascade matching + **Mahalanobis gating** + gallery cosine matching | Yes with selective/sparse Re-ID |
| **OSNet** — Zhou et al., *Omni-Scale Feature Learning for Person Re-Identification*, ICCV 2019 ([arXiv:1905.00953](https://arxiv.org/abs/1905.00953)) | Ultra-lightweight multi-scale CNN (`OSNet-x0.25`) | Separating similarly dressed pedestrians under viewpoint changes | No (only `72-D` HSV histograms) | Selective ONNX CPU inference strictly on conflicted/lost boxes | **Yes** (`~0.2M`–`0.6M` params, batched on demand) |
| **ByteTrack** — Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864)) | Two-stage high + low confidence box matching | Occluded partial detections `< 0.50` | Yes (`Stage 3b` `P1` in `v2_video()` with coasting guard; disabled on MOT17 benchmark `v2()`) | **Combine Stage 3b with NSA confidence-scaled `R` & `stage1a` veto** | Zero extra cost |
| **StrongSORT** — Du et al., *StrongSORT: Make DeepSORT Great Again*, IEEE TMM 2023 ([arXiv:2202.13514](https://arxiv.org/abs/2202.13514)) | ECC CMC + **NSA Kalman** (noise scaled by `1 - conf`) + EMA embedding + AFLink | Detection jitter (`P1` FP drift) & noisy appearance updates | Partial (`EMA alpha=0.10`, LK CMC; no NSA Kalman) | **NSA Kalman confidence scaling** inside `BoxKalmanFilter.update` | **Yes** (2 lines of math) |
| **OC-SORT** — Cao et al., *Observation-Centric SORT: Rethinking SORT for Occlusion-Robust MOT*, CVPR 2023 ([arXiv:2203.14360](https://arxiv.org/abs/2203.14360)) | ORU (Observation-Centric Re-Update across missing gaps) & OCM (directional momentum) | Accumulated KF drift during nonlinear misses | Partial (`freeze_size` only stops size drift) | ORU virtual trajectory update on lost recovery + momentum term | **Yes** (pure numpy geometry) |
| **BoT-SORT** — Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022 ([arXiv:2206.14651](https://arxiv.org/abs/2206.14651)) | Direct `[x,y,w,h]` KF + sparse-flow/RANSAC CMC + IoU-ReID minimum fusion | Moving cameras + coupled camera/box state drift | Yes (`BoxKalmanFilter`, 2D affine CMC, HSV `Stage 1b`) | **BoT-SORT min(IoU, ReID) / ambiguity gating** & foreground masking of active tracks | Yes |

---

## 3. Prioritized Master Improvement Roadmap

### Priority 1 — Essential (Correctness, Reliability & Submission Readiness)
| Task | Problem Addressed | Proposed Solution | Files | Dependencies | Validation & Success Criteria | Risk | Effort |
|---|---|---|---|---|---|---|---|
| **P1-1: Fix `cmc.py` duplicate `reset()` & doc drift** | Shadowed `reset()` leaves `_prev_pts` stale; `walkthrough_script.md` references old `8080` / `max_age=30`; host port `8081` vs `8080` ambiguity | Merge `reset()` in `cmc.py:23-32`; update `walkthrough_script.md`; decide `8080` vs `8081` intentionally before submission | `cmc.py`, `walkthrough_script.md`, `docker-compose.yml` | None | `pytest` passes; clean single-command UX check | Very Low | 1 hour |
| **P1-2: Class-aware NMS/matching & `job.json` persistence** | Person/bicycle/car cross-class steals + in-memory `JobManager` loses job history on container restart (`404`) + unbounded disk growth | Per-class NMS (`yolox_onnx.py`), class-ID gate (`association.py`), disk `job.json` + LRU cap (`KEEP_JOBS=50`), `cv2.dnn` lock | `yolox_onnx.py`, `association.py`, `job_manager.py` | None | Unit tests pass; container restart preserves `/track/{id}` | Low | 0.5 day |
| **P1-3: Record 5–8 min RSKD Walkthrough Video & Evaluate `A6` Promotion Decision** | Submission lacks recorded video; validated `A6` (`53.02` HOTA) is still disabled by default | Record video; approve whether `TrackerConfig.v2()` / `v2_video()` promotes `stage1a_refuse_thresh = 0.65` (with `YOLOX-Nano` clip + MOT17 test) | `config.py`, `docs/walkthrough_script.md` | User recording tool | All RSKD deliverables verified | Low | 0.5 day |

### Priority 2 — High-Value Research Improvements (Identity Consistency & Metrics)
| Task | Problem Addressed | Proposed Solution | Files | Experiment Design & Success Criteria | Risk | Effort |
|---|---|---|---|---|---|---|
| **P2-1: Selective `OSNet-x0.25` ONNX Re-ID for Conflicts & Stage 1b** | Similar-clothing swaps (`60` residual switches in `A6`), `Pass B` lookalike mistakes (`46/70` dev transitions wrong), HSV shadow sensitivity | Batch `OSNet-x0.25` ONNX strictly for overlapping Stage-1a clusters + Stage-1b lost tracks + dormant `8s` gallery | New `trackguard/tracker/reid_onnx.py`, `association.py`, `tracker.py` | Compare on `MOT17-05/09/10` + unseen MOT20/DanceTrack-val: target `IDSW -25%`, `IDF1 +2.5`, FPS `>= 20` | Moderate (CPU cost if unthrottled) | 2–3 days |
| **P2-2: NSA Confidence Kalman + Dynamic `dt` + Masking Coasting Tracks** | P1 low-conf jitter (`MOT17-10 +116 FP`), non-30fps step scaling, unmasked coasting tracks in CMC | Scale `R_k` by `(1 - conf)` (StrongSORT), pass `frame_dt_sec` cleanly into `Q`, include `time_since_update <= 5` tracks in CMC `fg_boxes` | `kalman.py`, `tracker.py`, `cmc.py`, `processor.py` | Dev `MOT17-05/09/10` FRCNN + `YOLOX-Nano` MOT17-dev harness: lower P1 `CLR_FP` & improved variable-FPS stability | Low | 1–2 days |
| **P2-3: Build MOT17 `YOLOX-Nano` Evaluation Harness + Pristine External Split** | `v2_video()` has no quantitative GT benchmark metrics | Add `eval_yolox_mot17.py` comparing `v2()` vs `v2_video()` vs `A6` on `05/09/10` + DanceTrack/MOT20 | New `scripts/evaluate_yolox.py` | Quantitative HOTA/IDF1/IDSW proof for `P1+P4` and `A6` under `YOLOX-Nano` | Zero regression | 0.5 day |

### Priority 3 — Advanced Research Directions (Longer-Term MOT Architecture)
| Task | Problem Addressed | Proposed Solution | Success Criteria & Feasibility | Effort |
|---|---|---|---|---|
| **P3-1: OC-SORT Observation-Centric Re-Update (ORU) + Motion Direction Cost** | Velocity overshoot & Case-2/3非线性 crossings without hurting 14 FPS linear tracks (`P3` weakness) | On re-linking a lost track, run virtual linear trajectory smoothing + angular direction check (`OCM`) | Outperforms `0_Orig_2_0` on **both** `MOT17-05` (`>= 38.18` HOTA) and `MOT17-10` (`>= 48.0` HOTA) simultaneously | 2 days |
| **P3-2: Multi-Scale Perspective / Regional CMC for Forward 3D Parallax** | Single 4-DOF affine fails on radial corridor expansion (`MOT17-11`) | Compare 8-DOF RANSAC Homography (Jacobian-clamped) or 2x2 quad affine vs 4-DOF on moving camera splits | Measurable `AssA`/`IDF1` lift on `MOT17-11` / forward camera clips at `< 5 ms` added CPU time | 3 days |
| **P3-3: Spatial Grid Gating + Batched ONNX Inference (`40` Streams / `500` Targets)** | Quadratic $\mathcal{O}(NM)$ matching and per-frame single-image ONNX calls break above `~200` targets / `~1`–`2` HD streams | Spatial bucket candidate filter + connected-component Hungarian + INT8 batched detector (`scaling_answers.md` Q1–Q2) | `< 10 ms/frame` tracker time at `N = 500` targets | 4–5 days |
