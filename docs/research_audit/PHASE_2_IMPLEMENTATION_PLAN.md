# TrackGuard AI 2.0 — Phase 2: Advanced Research & Implementation Blueprint

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0` @ commit `ae06ce2`)  
**Protected Reference:** `D:\Documents\Trackguard AI` (TrackGuard AI 1.0 `main` @ `7b1e389`)  
**Baseline Documents Audited:** All 8 audit reports in `docs/research_audit/`  
**Phase Constraint:** Research and implementation planning **only**. Zero source code, configuration, dataset split, or saved benchmark files were modified during Phase 2.

---

## Evaluation Protocol Guardrails (Mandatory Before Any Phase 2 Code Changes)

1. **Frozen Held-Out Exclusion:** `MOT17-04-FRCNN` and `MOT17-11-FRCNN` have already been evaluated across 4 historical rounds (`1.0`, `guard_c3_unlim`, `2.0`, `A6`) plus diagnostic case studies (`Case 1 & Case 2`). **Do NOT tune, threshold-sweep, or select candidate features using `MOT17-04` or `MOT17-11`.** Preserve `results/v2/heldout_1_0_vs_2_0/` and `results/v2/final_candidate_heldout_validation.json` verbatim.
2. **Development Tuning Set (FRCNN & YOLOX-Nano):** Conduct all parameter sweeps and isolated ablations exclusively on `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN` (`2,016` frames, `216` GT IDs). Build a **separate** `YOLOX-Nano` MOT17-dev harness so `v2_video()` (`P1 + P4`) changes are measured quantitatively on GT labels without ever mixing FRCNN numbers with YOLOX-Nano numbers.
3. **Pristine Unseen Final Test:** After freezing Phase 2 candidates, perform single-shot final generalization verification on **previously unseen datasets** (e.g., **DanceTrack-val** for uniform outfits/nonlinear crossings and **MOT20-train** / official **MOT17 test server**), keeping `MOT17-04/11` solely as an optional one-shot legacy regression check with pre-registered parameters.

---

## PART 1 — Deep Audit of Existing System Weaknesses & Root Causes of ID Switches

Audit of `trackguard/config.py`, `kalman.py`, `geometry.py`, `association.py`, `cmc.py`, `appearance.py`, `track.py`, `tracker.py`, `yolox_onnx.py`, `video/processor.py`, `backend/app/`, and `188` dev trace transitions (`docs/advanced_identity_improvement_report.md`):

### 1.1 Kalman Filter Prediction & Measurement Updates (`kalman.py`, `track.py`)
- **Unscaled nominal `dt = 1.0`:** Both `process_video()` (`processor.py:244`) and `run_tracker_on_sequence()` (`mot17.py:146`) pass `dt = 1.0` into `Track.predict()`, leaving `vx, vy, vw, vh` and process noise `Q` in frame units rather than seconds. Dropped frames, VFR uploads, or `14 FPS` vs `30 FPS` streams distort predicted displacement and covariance expansion.
- **Confidence-blind measurement noise `R`:** `BoxKalmanFilter.project()` (`kalman.py:94-103`) sets `R = diag((0.05*w)^2, (0.05*h)^2, ...)` regardless of detection confidence. In `v2_video()` (`P1`), a noisy `[0.20, 0.49]` partial box shifts Kalman velocity identically to a crisp `0.98` box—causing posterior drift (contributing to `MOT17-10 +116 CLR_FP` and `+25 IDSW` under P1).
- **Linear constant-velocity coasting drift vs. blunt exponential damping:** Un-damped `[vx, vy]` overshoots during multi-second stops/turns (`13.38s` Pexels clip & `MOT17-10`), while uniform time-decay damping (`P3` `1.0s/0.75s` and `D1–D3`) damaged genuine linear motion at `14 FPS` (`MOT17-05` dropped `38.18 -> 36.87–37.01` HOTA).
- **Stale `mean[2:4]` used in `update()`:** `BoxKalmanFilter.update()` (`kalman.py:122-133`) recomputes `r` using pre-update `mean[2], mean[3]` rather than passing `r` cleanly from `project()` (or post-NSA weighting), risking minor inconsistency when box size changes fast.

### 1.2 Association Cost & Hungarian Matching (`association.py`, `tracker.py`)
- **Stage-1a appearance blindness (`tracker.py:202`):** In default `v2()` and `v2_video()`, `stage1a_refuse_thresh = 0.0`, so `det_hists` are extracted every frame (`tracker.py:155`) **and then ignored** for all active tracks (`time_since_update <= 1`). This directly caused **`120 / 188` (`63.8%`)** of dev switches plus all 3 verified ID-switch panels (`Case 1: MOT17-04 GT 85`, `Case 2: MOT17-11 GT 14`, `Case 3: MOT17-05 GT 36`).
- **Stage priority stealing over low-confidence boxes (`v2_video()`):** Stage `1a` consumes all `>= 0.50` boxes before Stage `3b` inspects `[0.20, 0.50)`. In `Case 3` (`MOT17-05 F306`), `GT 36` had an accurate `0.79`-IoU detection at `< 0.50`, but active `ID 22` jumped onto overlapping `GT 33` (`IoU=0.82`) in Stage `1a` before Stage `3b` ever executed.
- **Isotropic normalized center distance without uncertainty ellipse:** `build_cost_matrix` (`association.py:78,96`) gates by Euclidean distance normalized by static box diagonal `d / diag`, ignoring diagonal/off-diagonal Kalman prediction uncertainty $\mathbf{S} = \mathbf{H}\mathbf{P}\mathbf{H}^T + \mathbf{R}$ accumulated during misses.
- **Class-agnostic matching & NMS (`yolox_onnx.py:157`, `association.py`):** `TRACKABLE_COCO_CLASSES` spans 8 classes (`person, bicycle, car, motorcycle, bus, train, truck, boat`), yet NMS and `build_cost_matrix` never filter by `class_id`, allowing cross-class ID transfers in mixed traffic.

### 1.3 Confidence-Aware Matching & Detection Recovery (`tracker.py`, `track.py`)
- **FRCNN clutter vs. YOLOX partial occlusions (`P1` dichotomy):** On MOT17 FRCNN, `[0.20, 0.50)` contains dense nighttime clutter (`~66%` FPs on `MOT17-10`), causing `+116` FP and `+25` IDSW in `P1`, whereas on `YOLOX-Nano` street video `P1` cut gaps `126 -> 80`. Without confidence-modulated association weighting or confidence-scaled Kalman trust, a single low-pass rule behaves unevenly across detectors.
- **No low-conf appearance verification:** Stage `3b` (`tracker.py:155,353`) passes `det_hists=None` (`strict_iou_only=True`), so partial `[0.20, 0.49]` detections never check whether a neighbor's low-confidence box shares the coasting track's appearance.

### 1.4 Camera Motion Compensation (`cmc.py`)
- **Pure 4-DOF global planar assumption (`MOT17-11` 3D parallax):** Single global `estimateAffinePartial2D` cannot represent radial depth parallax between near-field foreground shoppers and distant mall backgrounds during forward ego-motion (`MOT17-11`).
- **Unmasked coasting tracks (`tracker.py:173`):** `fg_boxes` only passes `[d.bbox_tlwh for d in filtered_dets]`; confirmed coasting tracks missed by the detector for `1–3` frames remain unmasked (`255`) so background corners can latch onto moving pedestrians.
- **Residual `reset()` bug (`cmc.py:23-32`):** Duplicate `def reset(self)` shadows `_prev_pts = None` and `_frames_since_reseed = 0`.
- **Single-frame pixel deadband / bounds (`static_deadband_px=0.4`, `max_translation_ratio=0.20`):** Assumes constant `dt = 1` frame spacing; slow frame rates (`2–5 FPS`) or variable drops inflate inter-frame shifts and falsely trigger `translation_out_of_bounds` (`docs/scaling_answers.md` Q3).

### 1.5 Clothing-Colour Appearance Association (`appearance.py`, `association.py`)
- **Fundamental 72-D HSV ambiguity:** `8x4` `(H, S)` + `4` `(V)` fails whenever crossing pedestrians wear dark/neutral coats (`60` remaining switches in held-out `A6`), and `Pass B` wide-radius rescue produced **`46` wrong swaps vs. `24` correct rescues** on dev sequences (`docs/advanced_identity_improvement_report.md`).
- **No background/occluder segmentation & un-gated EMA (`track.py:145`):** Bounding-box `[0.20, 0.80]` width crop still captures occluders; unconditional `alpha=0.10` EMA corrupts the track template during overlaps (though naive `E1_EMA_MinIoU_045` alone yielded `0.00` net dev HOTA).
- **Wasted per-frame CPU work on dense scenes (`tracker.py:155`):** Extracting `72-D` histograms for all `28,406` detections in `MOT17-04` dropped `Tracker FPS` `32.52 -> 29.91` (`-8.03%`) even for isolated tracks never involved in overlap or coasting recovery.

### 1.6 Occlusion Handling, Track Lifecycle & Duplicate Suppression (`track.py`, `tracker.py`)
- **Hard `4.0 s` disappearance ceiling (`TrackState.DELETED`):** Tracks beyond `max_lost_seconds = 4.0` vanish permanently with zero dormant Re-ID gallery recovery.
- **Stage-1b `Pass A` `0.75` rigidity vs. dark lighting:** Minor shadow dips (`sim = 0.72–0.74`, `IoU = 0.61–0.80`) accounted for **`24 / 188` (`12.8%`)** of dev switches when `Pass A` rejected valid high-IoU matches.
- **Step-4 P4 duplicate suppression gaps (`tracker.py:420-430`):** In `v2_video()`, when `d_hist is None or best_trk.appearance_hist is None`, `is_dup` defaults unconditionally to `True`, potentially suppressing valid newborn tracks if `frame=None` (synthetic/det-only runs). Also, Step 4 checks only against `matched_confirmed` on the current frame (`tsu == 0`), missing duplicates overlapping newly confirmed tracks or tentative tracks (`hits=1`).

### 1.7 CPU Performance & Memory (`mot17.py`, `processor.py`, `association.py`, `job_manager.py`)
- **O(N^2) dense pairwise numpy + O(N^3) Hungarian:** Scales poorly above `200–500` targets (`scaling_answers.md` Q1).
- **Unbounded in-memory `Track.history` and `JobManager._jobs`:** `TrackGuardTracker.archive` keeps full per-frame history in RAM for every track ever created (`MOT17-04` `~23.55 MB`); FastAPI `JobManager` never prunes completed `TrackJob`s or uploaded/output MP4 files on disk and loses job state on restart.
- **Two-pass video encoding (`processor.py:213,274`):** Writes uncompressed/mp4v `.raw.mp4` to disk before re-reading and encoding via `ffmpeg` rather than piping raw frames directly.

---

## PART 2 — Deep Technical Research on Advanced MOT Improvements

### A. Lightweight Person Re-Identification (Selective CNN ONNX + Gallery)
- **Exact problem addressed:** Eliminates the `~60` remaining similar-outfit switches (`Case 1/2`-style overlaps where HSV fails) and fixes `Stage 1b Pass B`'s `46/70` lookalike false swaps.
- **Why current HSV struggles:** Color histograms discard spatial texture, edge/body structure, logos, bags, and shoes, collapsing dark jackets (`R~G~B`) into indistinguishable bins.
- **Mathematical formulation:** Map person crop $I_p \in \mathbb{R}^{256 \times 128 \times 3}$ (RGB ImageNet-normalized) through quantized/FP32 **`OSNet-x0.25`** (`~0.2M` params, `512`-D output) to unit vector $\mathbf{f} = \frac{\Phi(I_p)}{\|\Phi(I_p)\|_2}$. Similarity $s_{\text{reid}}(i, j) = \langle \mathbf{f}_i^{\text{ema}}, \mathbf{f}_j \rangle \in [-1, 1]$ (or $\tfrac{1 + \langle \cdot,\cdot \rangle}{2} \in [0, 1]$). Track template updates via confidence-and-visibility-gated EMA:
  $$\mathbf{f}_i^{(t)} \leftarrow \text{norm}\!\left((1 - \alpha_t)\,\mathbf{f}_i^{(t-1)} + \alpha_t\,\mathbf{f}_j\right), \qquad \alpha_t = \alpha_0 \cdot \text{conf}_j \cdot \mathbb{I}[\text{IoU}_{ij} \ge 0.45 \land \max_{k \ne i}\text{IoU}_{kj} < 0.15]$$
  gating out EMA corruption during multi-person overlap (building beyond naive `E1_EMA_MinIoU_045` by checking neighbor overlap!).
- **CPU-Feasible Selective Inference Strategy (Critical):** Never run CNN Re-ID on every detection every frame. Trigger batched ONNX `CPUExecutionProvider` (`256x128` batch) **only when needed**:
  1. **Spatial Conflict Cluster:** Track $i$ or detection $j$ has $\ge 2$ geometric candidates inside `build_cost_matrix` valid gates (`valid_mask.sum(axis) >= 2`).
  2. **Lost / Coasting Transition:** Stage `1b` tracks (`time_since_update > 1`) or dormant gallery (`4.0s < lost_s <= 10.0s`) candidates.
  3. **Birth / Gallery Refresh:** Unmatched candidate detections initializing tracks, or confirmed isolated tracks every $K = 15$ frames (`0 ms` on the other 14 frames!).
- **Computational cost:** Empty/isolated frame = `0 ms` overhead; conflicted frame (`2–6` crops batched) $\approx 6\text{–}15\text{ ms}$ on i7-1265H (`onnxruntime` INT8/FP32) vs `~80–120 ms` if run naively on all 27 boxes of `MOT17-04`. Memory `+4–12 MB`.
- **Disadvantages & failure cases:** Severe full-body occlusion or back-to-front turn changes CNN embeddings; `1–3 MB` `.onnx` model must auto-download or remain gracefully optional (`if reid_model_available`).
- **Fair evaluation:** Compare `v2` + `A6 (HSV)` vs `v2` + `Selective OSNet-x0.25` (plus hybrid HSV Stage-1a + selective OSNet) on `MOT17-05/09/10` (measuring HOTA, AssA, IDSW, CPU ms/frame) and **DanceTrack-val** (uniform clothing stress test).

### B. Uncertainty-Aware Tracking (NSA Kalman + Mahalanobis + Adaptive Fusion)
- **Exact problem addressed:** Stops Stage `3b` (`P1`) low-confidence jitter from corrupting velocity/location (`MOT17-10 +116 FP`), replaces isotropic pixel diagonal gates with covariance-aware gates, and dynamically adjusts appearance/motion weighting.
- **Why current code struggles:** Fixed `R` over-trusts `conf = 0.22` boxes; Euclidean normalized distance treats `3.0s` coasted vertical/horizontal variance identically to crisp `1`-frame tracks.
- **Mathematics:**
  1. **NSA Confidence-Scaled Measurement Noise (`StrongSORT` / `GIAOTracker`):**
     $$\tilde{\mathbf{R}}_k = \big(1 - \tilde{c}_k\big)\,\mathbf{R}_k, \quad \tilde{c}_k = \text{clip}(c_k,\, c_{\min},\, 0.99), \quad \text{or additive floor: } \tilde{\mathbf{R}}_k = \left(\lambda_0 + \lambda_1 (1 - c_k)^2\right)\mathbf{R}_k$$
     *(Safer variant with floor guarantees high `c=0.95` keeps baseline `R_k`, while low `c=0.22` scales variance up `~3–6x`, shrinking Kalman gain `K` so low-conf P1 boxes prevent expiry without hijacking velocity!)*
  2. **Mahalanobis Innovation Gate:** Using `proj_mean, proj_cov` (`S = H P H^T + R`) already computed inside `BoxKalmanFilter.project()`, compute 4-D or 2-D `(cx, cy)` squared Mahalanobis distance $d_M^2 = (\mathbf{z}_{xy} - \hat{\mathbf{x}}_{xy})^T \mathbf{S}_{xy}^{-1} (\mathbf{z}_{xy} - \hat{\mathbf{x}}_{xy})$, gated at $\chi^2_{2, 0.95} = 5.991$ (or $\chi^2_{4, 0.95} = 9.488$) as a soft penalty + hard ceiling alongside `min_iou_gate`.
  3. **Confidence-Adaptive Appearance Weight (`Deep OC-SORT` concept):** Scale appearance fusion weight smoothly by $\min(c_i^{\text{trk}}, c_j^{\text{det}}) \cdot \exp(-\gamma\,\text{overlap})$ instead of binary hard veto `0.65` alone, avoiding `MOT17-10` 1-frame misses (`CLR_FN +26`) when low light causes $0.62 < 0.65$.
- **Computational cost:** Negligible (`< 0.2 ms/frame` scalar arithmetic + `2x2` matrix inverse for `N` tracks).
- **Failure cases:** If detector confidence calibration differs sharply between FRCNN (`[0.5, 1.0]`) and YOLOX (`[0.2, 0.95]`), raw `(1 - c)` scales unevenly—must normalize `c` or keep a parameterized floor tuned on dev FRCNN vs dev YOLOX separately.
- **Fair evaluation:** Isolated `NSA_Kalman` vs `Mahalanobis_Gate` vs `NSA+Mahal` on `MOT17-05/09/10` (both baseline and `P1` Stage `3b`).

### C. Observation-Centric Motion (`OC-SORT` OCM/ORU + True Continuous-Time `dt`)
- **Exact problem addressed:** Fixes velocity drift/overshoot during multi-second occlusions without breaking `14 FPS` linear tracks (solving the exact `P3` dilemma where `1.0s/0.75s` exponential damping gained `+2.27` HOTA on `MOT17-10` but lost `-0.99` HOTA on `MOT17-05`).
- **Why current code struggles:** Standard KF updates state covariance even across `30–120` missed frames using linear extrapolated velocity; when a track misses `20` frames while decelerating or turning, error grows quadratically, whereas arbitrary exponential velocity decay stalls targets moving steadily across `14 FPS` panning footage.
- **Mathematics:**
  1. **Observation-Centric Re-Update (ORU, Cao et al.):** Store last real observed frame & box $(t_1, \mathbf{z}_1)$. When a lost track re-links to observation $(t_2, \mathbf{z}_2)$ after gap $\Delta k = t_2 - t_1 > 1$, generate virtual linear anchor observations for intermediate steps $t \in (t_1, t_2)$:
     $$\tilde{\mathbf{z}}_t = \mathbf{z}_1 + \frac{t - t_1}{t_2 - t_1}\,(\mathbf{z}_2 - \mathbf{z}_1)$$
     and replay Kalman predict/update over the virtual path to re-align $(v_x, v_y)$ and covariance $\mathbf{P}$ directly to reality rather than coasted prediction errors!
  2. **Observation-Centric Momentum (OCM) + Speed Alignment (`Hybrid-SORT` / `OC-SORT`):** Compute observed unit direction vector $\hat{\mathbf{u}}_{\text{trk}} = \frac{\mathbf{c}_{t} - \mathbf{c}_{t-\Delta}}{\|\mathbf{c}_t - \mathbf{c}_{t-\Delta}\|_2}$ from actual matched detections (not noisy KF velocity) and candidate detection direction $\hat{\mathbf{u}}_{\text{cand}} = \frac{\mathbf{c}_j^{\text{det}} - \mathbf{c}_{t}^{\text{obs}}}{\|\cdot\|_2}$; add bounded angular direction cost $w_{\theta}(1 - \langle \hat{\mathbf{u}}_{\text{trk}}, \hat{\mathbf{u}}_{\text{cand}} \rangle) / 2$ gated cleanly by track displacement speed (`only when displacement > 0.15 * h` so stationary pedestrians have zero noisy angle!).
  3. **True Time-Consistent Prediction `dt`:** Drive `kf.predict(dt = dt_sec * 30.0)` and continuous white-noise process matrix $Q(\Delta t)$ (`Claude + Keep the ID` workflow insight adapted properly with Joseph update), ensuring identical physical motion regardless of `2, 14, 25, or 30 FPS`.
- **Computational cost:** Pure NumPy arithmetic on matched lost tracks (`< 0.3 ms/frame`, zero GPU).
- **Failure cases:** ORU linear interpolation slightly misestimates velocity only if an occluded pedestrian made an abrupt U-turn completely unseen behind an obstacle (still far better than corrupted coasting `P`), and OCM angle noise hurts if applied to stationary targets (`v ~ 0`) without a minimum speed threshold.
- **Fair evaluation:** Compare `Orig_2_0` vs `+ORU` vs `+OCM(speed-gated)` vs `+ORU+OCM` across `MOT17-05/09/10` + `13.38s` Pexels clip + DanceTrack-val.

### D. Advanced Camera Motion Compensation (`cmc.py`)
- **Exact problem addressed:** Eliminates unmasked moving-person feature contamination, improves 3D forward-corridor parallax handling (`MOT17-11`), and makes physical bounds resilient to variable FPS (`dt`).
- **Mathematics & Algorithmic Upgrades:**
  1. **Coast-Aware Foreground Masking:** Mask `[d.bbox_tlwh for d in filtered_dets]` **plus** active/shortly coasted tracks (`[t.bbox_tlwh for t in self.tracks if t.is_confirmed and t.time_since_update <= 5]`) so dropped detections don't donate foreground pedestrian corners to background RANSAC.
  2. **2x2 Grid Weighted Affine vs. Jacobian-Guarded Homography (`cv2.findHomography`):** Compare 4-DOF partial affine against 8-DOF homography (`RANSAC`, validated via projective distortion check: corner Jacobian determinant ratio $\det \mathbf{J}(x, y) \in [0.75, 1.35]$ across frame corners and perspective terms $|h_{20}|, |h_{21}| < 10^{-3}$) or a 2x2 spatial grid of median flow translations interpolated smoothly per track center $(c_x, c_y)$.
  3. **True Wall-Clock Bounds (`dt` scaling):** Scale `max_translation_ratio`, `fb_error_threshold` mildly with normalized frame step $\min(\Delta t / \Delta t_{\text{nom}}, 3.0)$, and bypass single-pass `fast_mode` whenever $\Delta t > 1.8\,\Delta t_{\text{nom}}$ (always enforce FB flow on dropped/low-FPS frames).
- **Computational cost:** Masking coasted tracks adds `0 ms`; 8-DOF Homography adds `< 0.5 ms`; 2x2 grid interpolation adds `< 1 ms`.
- **Failure cases:** Homography can hallucinate wild keystoning if RANSAC inliers cluster on one planar wall on one side of a street (`condition number` / corner Jacobian guard is mandatory!).
- **Fair evaluation:** Test foreground-mask fix + Jacobian-guarded Homography vs 4-DOF affine on `MOT17-05/09/10` + `MOT17-13` (comparison-only 1.0 parity baseline check) before any final benchmark.

### E. Better Data Association (`association.py`, `tracker.py`)
- **Exact problem addressed:** Prevents Stage-1a high-conf priority steals (`Case 3`), reduces night-light `CLR_FN` dips in `A6`, and avoids cross-class ID merges.
- **Algorithmic Upgrades:**
  1. **Class-Compatibility Hard Gate:** If `track.class_id != det.class_id` (for multi-class detector inputs), set `INVALID_COST`.
  2. **Unified Two-Tier Confidence-Aware Active Matching (`ByteTrack` + `A6` interaction):** Before committing `Stage 1a` matches where an unmatched/competing active track has **strong appearance mismatch (`sim < 0.65`)** with a neighboring high-conf detection, **do not force wrong high-conf swaps** (`A6` already unlocks this!); add `Stage 3b` guarded low-conf matching *with* NSA Kalman `R_k` scaling **and** appearance verification (`if det_hists` extracted lazily for unmatched `[0.20, 0.50)` candidates whose IoU with a coasting track `>= 0.40`, block low-conf match if `sim < 0.55`).
  3. **Crossing / Crowd Ambiguity Switcher (`BoT-SORT` / `Hybrid-SORT`):** When IoU distributions overlap heavily (`top1_iou - top2_iou < 0.15`), elevate height/footpoint-distance weight & appearance similarity weight locally for that ambiguous sub-cluster without distorting isolated tracking!
- **Computational cost:** `< 0.2 ms/frame` vectorized checks; extracting histograms lazily only for ambiguous/Stage-1b/low-conf candidates actually **speeds up** `MOT17-04` back above `32 FPS`.

---

## PART 3 — Verified MOT Research Literature & Selective Extraction Matrix

| Paper | Authors, Venue & Verified Link | Primary Contribution | What TrackGuard 2.0 Already Has | Specific Independent Component Worth Integrating | Why NOT Copy Whole Tracker |
|---|---|---|---|---|---|
| **SORT** | A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, *ICIP 2016* — [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) | KF + IoU + Hungarian tracking-by-detection | Surpassed cleanly (Joseph KF, 8-D `[cx,cy,w,h]`, composite cost, CMC) | None left to take | Baseline already improved |
| **DeepSORT** | N. Wojke, A. Bewley, D. Paulus, *ICIP 2017* — [arXiv:1703.07402](https://arxiv.org/abs/1703.07402) | Deep Re-ID cosine + Mahalanobis + matching cascade | Cascade stages (`1a->1b->2`), HSV only | **2D/4D Mahalanobis gating + gallery Re-ID cosine matching** | DeepSORT runs slow dense CNN per box every frame and lacks CMC + low-conf handling |
| **OSNet** | K. Zhou, Y. Yang, A. Cavallaro, T. Xiang, *ICCV 2019* — [arXiv:1905.00953](https://arxiv.org/abs/1905.00953) | Lightweight multi-scale Re-ID CNN (`OSNet-x0.25`) | Not integrated yet (`72-D` HSV only) | **Selective conflict/lost-only ONNX `OSNet-x0.25` inference** | Not a tracker — a compact feature extractor ideal for CPU ONNX Runtime |
| **ByteTrack** | Y. Zhang, P. Sun, Y. Jiang et al., *ECCV 2022* — [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) | Associating high + low confidence boxes in 2 stages | `Stage 3b` `P1` (in `v2_video` with coasting guard) | Pair Stage `3b` with **NSA confidence scaling + Stage-1a veto + low-conf appearance check** | Pure ByteTrack has no CMC or appearance features, causing crossing swaps |
| **GIAOTracker (NSA Kalman)** & **StrongSORT** | Y. Du et al., [arXiv:2202.11983](https://arxiv.org/abs/2202.11983) & *IEEE TMM 2023* ([arXiv:2202.13514](https://arxiv.org/abs/2202.13514)) | Confidence-adaptive **NSA Kalman**, EMA features, ECC CMC, AFLink | Constant EMA `0.10`, faster LK CMC | **NSA measurement covariance scaling `(1 - conf)` + gated EMA** | StrongSORT's dense ResNeSt/BoT CNN + offline AFLink interpolation violate CPU-only online API constraints |
| **OC-SORT** | J. Cao, J. Pang, X. Weng, R. Khirodkar, K. Kitani, *CVPR 2023* — [arXiv:2203.14360](https://arxiv.org/abs/2203.14360) | Observation-Centric Re-Update (**ORU**) & Momentum (**OCM**) | Only `freeze_size_on_miss` | **ORU virtual linear update on lost recovery + speed-gated OCM direction cost** | Pure OC-SORT ignores appearance and misses low-light/long occlusion IDs without Re-ID |
| **BoT-SORT** | N. Aharon, R. Orfaig, B.-Z. Bobrovsky, *2022* — [arXiv:2206.14651](https://arxiv.org/abs/2206.14651) | Direct `[w,h]` KF + sparse-flow CMC + minimum IoU/Re-ID fusion | `[cx,cy,w,h]` KF, LK+RANSAC CMC | **Confidence/overlap-gated minimum IoU-ReID cost & coasting-track CMC mask** | BoT-SORT uses heavyweight FastReID ResNeSt-50 (~100M+ FLOPs) unsuitable for 8GB CPU Docker |
| **Deep OC-SORT** | G. Maggiolino, A. Ahmad, J. Cao, K. Kitani, *ICIP 2023* — [arXiv:2302.11813](https://arxiv.org/abs/2302.11813) | Dynamic adaptive appearance weighting + camera-aware OC-SORT | Static thresholds (`0.65`, `0.75`, `0.85`) | **Dynamic confidence/ambiguity appearance weight modulation** | Heavy dense Re-ID runtime per box on CPU |
| **Hybrid-SORT** | M. Yang et al., *AAAI 2024* — [arXiv:2308.00783](https://arxiv.org/abs/2308.00783) | Weak cues: confidence state, height overlap (HMIoU), velocity direction | Scale ratio + center distance only | **Height-modulated IoU / confidence continuity tie-breaker in crowded crossings** | Extra hyperparameter surface; adopt only height-aware weak cue if justified on dev |
| **UCMCTrack** | K. Yi et al., *AAAI 2024* — [arXiv:2312.08952](https://arxiv.org/abs/2312.08952) | Mapped Mahalanobis Distance & ground-plane compensation parameters | `norm_center_dist` Euclidean | **Covariance-normalized Mahalanobis distance (`S^-1`)** in association gating | Ground-plane homography calibration assumes calibrated camera intrinsics unavailable in arbitrary user video uploads |

---

## PART 4 — Controlled Development Experiment Matrix

All experiments run under **one frozen, reproducible protocol**: CPU-only `MOT17-05 + 09 + 10` (`2,016` frames, `216` GT IDs) evaluated cleanly **without** touching `MOT17-04/11`.
Report all 12 metrics identically per run: `HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `Frag`, `CLR_FP`, `CLR_FN`, `Tracker FPS`, `End-to-End FPS`, `Peak Python Mem (MB)` (+ CPU utilization).

### Track A — MOT17 `-FRCNN` Development Matrix (`det/det.txt`, `min_det_confidence = 0.50`)
| Exp ID | Base Config | Isolated Experimental Change | Specific Hypothesis & Success Metric |
|---|---|---|---|
| **E0** | `TrackerConfig.v2()` | None (Locked Baseline) | Reproduces `44.72 HOTA / 53.14 IDF1 / 182 IDSW` |
| **E1** | `TrackerConfig.v2_candidate()` | `stage1a_refuse_thresh = 0.65` (**A6**) | Reproduces `46.63 HOTA / 55.57 IDF1 / 173 IDSW` |
| **E2** | `E1 (A6)` | **Engineering Fix Bundle:** clean `cmc.reset()`, mask coasting tracks (`tsu <= 5`), lazy HSV extraction | Neutral accuracy parity (`+-0.05` HOTA) + measurable FPS boost on `MOT17-09/10/05` (`>= +15%` tracker FPS on dense frames) |
| **E3** | `E1 + E2` | **NSA Kalman** confidence-scaled `R_k` (`floor + (1 - conf)^2` scale) | Stabilizes `MOT17-10` jitter (`AssA >= +0.3`, no regression on `05`) |
| **E4** | `E1 + E2` | **OC-SORT ORU** (virtual trajectory re-update on lost recovery) + speed-gated **OCM** angle cost | Fixes `MOT17-10` nonlinear drift **without** `MOT17-05` `14 FPS` regression (target: `MOT17-05 HOTA >= 41.11`, combined `HOTA >= 47.0`) |
| **E5** | `E1 + E2` | **Mahalanobis Innovation Gate** (`xy` $\chi^2$ + adaptive weighting) | Tightens elongated uncertainty gates during occlusions (`IDF1 >= +0.5`, fewer IDSW on `05/10`) |
| **E6** | `E1 + E2` | **Selective `OSNet-x0.25` ONNX Re-ID** (triggered only on multi-candidate overlap clusters, Stage 1b, & 15-frame refresh) + overlap-gated EMA | Separates dark-coat swaps (`IDSW <= 145`, `IDF1 >= 57.5`) while staying `>= 20 FPS` CPU |
| **E7** | `E1 + E2` | **8-DOF Jacobian-Guarded Homography CMC** vs 4-DOF Partial Affine | Tests perspective warp robustness on moving `MOT17-05` & night `10` |
| **E8** | Best of `{E3,E4,E5,E6}` | Combined winning modular additions (additive step-by-step ablation) | Must beat best single `E_k` on combined `HOTA`, `AssA`, `IDF1`, `IDSW` |

### Track B — Separate Product `YOLOX-Nano` MOT17-Dev Matrix (`conf >= 0.20`, NEVER mixed with Track A)
*(Requires adding a clean standalone dev harness `scripts/eval_yolox_dev.py` running `YOLOXOnnxDetector(conf_threshold=0.20)` on `MOT17-05/09/10` — NEVER run on `MOT17-04/11` until final verification on DanceTrack/MOT20.)*
| Exp ID | Config Evaluated | Purpose | Key Metrics Watched |
|---|---|---|---|
| **Y0** | `v2()` (`P1=False, P4=False`) | Baseline `2.0` under live CPU `YOLOX-Nano` (`0.50` filter) | Quantifies baseline `HOTA/IDF1/MOTA/IDSW/FP/FN` on real detector |
| **Y1** | `v2_video()` (`P1 + P4`, `A6=False`) | Measures actual GT effect of currently shipped live video config | Confirms if `P1+P4` improves GT HOTA/IDSW over `Y0` under `YOLOX-Nano` |
| **Y2** | `v2_video() + A6 (0.65)` | Checks if Stage-1a `0.65` veto fixes Case-3 steals under `YOLOX-Nano` | Expects `IDSW` drop (`Case 3` resolved) without severe `FN` bump |
| **Y3** | `Y2 + NSA Kalman + Class Gate + Per-Class NMS` | Tames P1 low-confidence YOLOX FPs (`MOT17-10`) & cross-class jumps | Target: lower `CLR_FP` and `IDSW` vs `Y1`, higher `HOTA/IDF1` |

---

## PART 5 — Concrete Engineering Fixes Audit Specification

| Severity | Finding | Exact File & Lines | Proposed Surgical Fix | Required Automated Tests | Acceptance Criteria |
|---|---|---|---|---|---|
| **High / Bug** | **Duplicate shadowed `reset()` in CMC** | `trackguard/tracker/cmc.py:23-32` | Delete lines `29-32` so the single `reset()` clears `_prev_gray`, `_prev_mask`, `_prev_pts`, and `_frames_since_reseed = 0`. | Add `test_cmc_reset_clears_cached_points()` in `tests/test_cmc.py`: feed 3 frames so `_prev_pts` is populated, call `reset()`, assert all 4 attrs reset cleanly. | `reset()` clears 100% of temporal state; zero leftover keypoints. |
| **Medium** | **Class-agnostic NMS & association** | `trackguard/detector/yolox_onnx.py:157-162`, `association.py:99,131` | Replace `cv2.dnn.NMSBoxes` with `cv2.dnn.NMSBoxesBatched(..., class_ids=cls_k)` (or per-class NMS loop); add optional `enforce_class_match: bool = True` gate in `build_cost_matrix` (`INVALID_COST` if `t.class_id != d.class_id` when class IDs are valid `>= 0`). | Add `test_per_class_nms_keeps_overlapping_person_and_bike()` and `test_association_blocks_cross_class_match()` (`person` id `0` cannot jump to `car` id `2`). | Overlapping `person` and `bicycle`/`car` never suppress each other in NMS or swap IDs in tracker. |
| **Medium** | **Volatile `JobManager` & unbounded storage** | `backend/app/job_manager.py:40-158` | Persist each `TrackJob` metadata snapshot to `{storage_dir}/jobs/{job_id}.json` atomically (`tmp -> replace`) on create/complete/fail; reload completed/failed jobs on startup (`_load_persisted_jobs`); add `MAX_STORED_JOBS = 50` FIFO eviction deleting oldest upload/output/json files cleanly; wrap `cv2.dnn` forward in `_dnn_lock` if `ort_session is None`. | Add `test_job_manager_persists_across_restart()` (instantiate second `JobManager` on same `storage_dir`, verify `get_job()` succeeds) and `test_job_manager_prunes_oldest_jobs()`. | Restarting API preserves completed job queries/videos; disk usage stays bounded under repeated uploads. |
| **Medium** | **Port `8081` vs `8080` & stale `walkthrough_script.md`** | `docker-compose.yml:31`, `docs/walkthrough_script.md:10-43`, `frontend/Dockerfile:4-5` | Update `docs/walkthrough_script.md` for `TrackGuard 2.0` (accurate `4.0s` retention, HSV appearance, `v2_video()` P1+P4, `34 tests`, held-out `50.92` HOTA, consistent port); decide cleanly whether RSKD final package uses `8080:80` or keeps `8081:80`; update `frontend/Dockerfile` to `COPY package*.json ./ && RUN npm ci` + add `.dockerignore`. | Inspect `git clone` into temp clean directory and run `docker compose up --build -d` + `/health` + sample upload smoke test. | Clean fresh-clone Docker build passes with zero manual steps; docs match live ports & code 100%. |
| **Medium (Submission)** | **Missing walkthrough video & `v2_video` UI label clarity** | `docs/walkthrough_script.md`, `frontend/src/App.tsx:233-235` | Update UI dropdown wording (`TrackGuard 2.0 + CMC` vs `TrackGuard 2.0 No-CMC`) so users aren't misled that `mode=baseline` is 1.0 Baseline; record final 5–8 min voiceover screen video. | Verify video plays cleanly and matches updated `walkthrough_script.md`. | Walkthrough video uploaded/linked; all RSKD rubric sections complete. |

---

## PART 6 — Prioritized Phase 2 Implementation Roadmap

### Priority 1 — Critical Engineering & Correctness Fixes (Do First)
| ID | Item | Technical Summary & Code | Expected Benefit | Cost (CPU / RAM) | Risks & Rollback | Validation & Acceptance Criteria |
|---|---|---|---|---|---|---|
| **P1-A** | Fix `cmc.reset()`, add `.dockerignore`, deterministic `npm ci` | Remove duplicate `reset()` in `cmc.py`; add `.dockerignore`; copy `package-lock.json` cleanly | Eliminates state leak, stabilizes frontend Docker rebuilds | `0` runtime overhead | Zero algorithmic risk; `git revert` | `test_cmc_reset_clears_cached_points` passes; clean Docker build succeeds |
| **P1-B** | Class-aware NMS & association + `cv2.dnn` thread lock | `NMSBoxesBatched` in `yolox_onnx.py`; `class_id` gate in `association.py`; `_dnn_lock` | Eliminates person-to-vehicle ID swaps on live video | `< 0.05 ms` | None on MOT17 (all `class_id=1`); rollback via config bool | New multi-class unit tests + `pytest` all pass |
| **P1-C** | Persistent `JobManager` (`job.json`) & storage FIFO pruning | Serialize `TrackJob` to `jobs/{id}.json`, reload at startup, prune oldest `>50` | Container restarts no longer return `404`; bounds disk growth | `< 1 ms/job` JSON write | Must handle interrupted `processing` jobs (`mark failed` on boot) | Restart persistence & eviction unit tests pass |

### Priority 2 — High-Value Tracking Algorithm Improvements (Dev-Tuned Only)
| ID | Item | Technical Summary & Code | Expected Benefit | Cost | Risks & Experiment / Rollback | Success Criteria |
|---|---|---|---|---|---|---|
| **P2-A** | **Build `YOLOX-Nano` MOT17-Dev Harness + Lazy Appearance Extraction** | New `scripts/eval_yolox_dev.py` (`05,09,10`); defer HSV extraction (`tracker.py`) strictly to tracks/dets needed by `1a/1b/Step4` | Gives ground-truth visibility into `v2_video()`; eliminates wasted dense HSV crops (`MOT17-04` speed back `> 32 FPS`) | **Saves CPU (`-15%` tracker time on dense scenes)** | Lazy extraction must match eager outputs **bit-for-bit**; rollback flag | E2 matches E1 FRCNN metrics **100% identically** with higher FPS |
| **P2-B** | **NSA Confidence Kalman + Mahalanobis Gate (`kalman.py`, `association.py`)** | Confidence-scaled measurement variance `R_k` (floor + `(1-c)^2`); 2D/4D Mahalanobis gating alongside normalized distance | Cuts P1 low-conf FPs (`MOT17-10`) & sharpens elongated occlusion gates without 14 FPS velocity stalls | `< 0.2 ms/frame`, `0 MB` extra RAM | Badly scaled `R` floor could soften crisp `0.60` FRCNN updates; config-gated | E3/E5 improves combined `MOT17-05/09/10` `HOTA` & `IDSW` under **both** FRCNN and `YOLOX-Nano` (`Y3`) |
| **P2-C** | **OC-SORT `ORU` Virtual Update + Speed-Gated `OCM` Motion Cost** | Replay KF across re-linked occlusion virtual anchor path + angular direction tie-breaker (`v > 0.15h`) | Reduces nonlinear drift & crossing swaps while preserving `14 FPS` linear tracks (`P3` weakness solved) | `< 0.3 ms/frame`, `+1 KB/track` | False turn angles if speed threshold too low; opt-in `LifecycleConfig` flag | Beats `Orig_2_0` on **both** `MOT17-05` (`>=41.11`) and `MOT17-10` (`>=48.20`) |
| **P2-D** | **Evaluate Promotion of `A6` (`stage1a_refuse_thresh = 0.65`) / Soft Calibration into `v2_video()`** | Test `stage1a_refuse_thresh` (`0.60/0.65`) + NSA Kalman on **YOLOX-Nano dev `Y2/Y3`** | Fixes Case-3 priority steals & crossing swaps inside uploaded-video product | `< 0.1 ms/frame` | Possible 1-frame `FN` dip in dark video; isolated via `v2_video` config | `Y2/Y3` beats `Y1` (`v2_video`) on `HOTA`, `IDF1`, and `IDSW` |

### Priority 3 — Advanced Research Improvements (Major Structural Leap)
| ID | Item | Technical Summary & Code | Expected Benefit | Cost | Risks & Experiment / Rollback | Success Criteria |
|---|---|---|---|---|---|---|
| **P3-A** | **Selective `OSNet-x0.25` ONNX Re-ID + Overlap-Gated EMA + `8s` Dormant Gallery** | New `trackguard/tracker/reid_onnx.py` running `OSNet-x0.25` ONNX batched **strictly on conflicts, lost Stage 1b, & 15-frame refresh**, plus passive deleted-track gallery up to `8.0s` | Breaks the `72-D` HSV dark-coat ceiling (`60` remaining IDSW in `A6` & `46/70` `Pass B` errors) | `0 ms` isolated / `~6–15 ms` conflicted frames; `+3–12 MB` RAM | CPU spike if triggered naively in ultra-dense `50`+ person overlaps (`cap max batch <= 16/frame` prioritizing coasting/ambiguous pairs) | Combined `MOT17-dev` `IDSW <= 145` (`-16%+` over `A6`), `IDF1 >= 57.5`, tracker FPS `>= 20`, AND strong gains on **DanceTrack-val** |
| **P3-B** | **Coasting-Masked + Jacobian-Guarded Homography / 2x2 Grid CMC** | Include `tsu <= 5` tracks in `fg_boxes`; compare 4-DOF vs Jacobian-clamped Homography (`findHomography`) & `dt`-scaled bounds | Cleaner foreground isolation and improved forward 3D corridor parallax estimation | `+0.5–1.0 ms/frame` | Perspective warping instability under sparse corner distributions; strict fallback to 4-DOF or identity | Improves moving-camera `MOT17-05/10` (`AssA`) and variable-FPS synthetic tests cleanly |

### Priority 4 — Product, Performance & Submission Polish
| ID | Item | Technical Summary & Code | Expected Benefit | Cost | Acceptance Criteria |
|---|---|---|---|---|---|
| **P4-A** | **True Frame Timestamp `dt` + 1-Pass `imageio-ffmpeg` Pipe** | Propagate `(t_curr - t_prev)` from video timestamps into `kf.predict` & CMC; optionally stream BGR frames into `ffmpeg` stdin instead of `.raw.mp4` temp disk write | Handles VFR/choppy uploads cleanly; saves ~50% disk I/O & encode wall-clock latency | Lower latency & disk usage | API tests + VFR synthetic clip pass cleanly |
| **P4-B** | **Fresh-Clone Verification, Docs Sync & Walkthrough Recording** | Align `docker-compose.yml` port (`8080` vs `8081`), sync `walkthrough_script.md`, verify `git clone` Docker build on clean folder, record 5–8 min video | Eliminates live demo/scoring friction for RSKD reviewers | Engineering time only | Clean sterile Docker smoke test PASS + video recorded |

---

## PART 7 — Recommended Immediate Execution Summary

1. **Three Best Experiments to Conduct First (After P1 Fixes):**
   - **Exp 1 (`E2` / `Y0–Y1`):** Implement lazy appearance extraction + `scripts/eval_yolox_dev.py` so we have quantitative `HOTA/IDF1/IDSW` metrics for live `YOLOX-Nano` (`v2_video`) and eliminate dense `MOT17-04` histogram overhead.
   - **Exp 2 (`E3` + `Y2/Y3`):** Evaluate **NSA Confidence-Scaled Kalman (`R_k`)** paired with **`stage1a_refuse_thresh` (`0.60–0.65`)** on `MOT17-05/09/10` under both FRCNN and `YOLOX-Nano` (`0 ms` overhead, directly tackles Case-3 swaps & P1 night FPs).
   - **Exp 3 (`E4`):** Evaluate **OC-SORT Observation-Centric Re-Update (`ORU`) + Speed-Gated `OCM`** on `MOT17-05/09/10` to solve coasting drift without repeating `P3`'s `14 FPS` regression on `MOT17-05`.

2. **Single Most Promising Long-Term Research Direction:**
   **Selective Conflict-Triggered `OSNet-x0.25` ONNX Re-ID (`P3-A`) + Dormant Re-ID Gallery**, combined with overlap-gated EMA and **Deep OC-SORT**-style confidence/ambiguity fusion. Across all failure diagnostics, raw geometric cost and `72-D` HSV histograms have nearly hit their theoretical ceiling (`~60` remaining uniform/dark-coat crossings in held-out `A6`); sparse conflict-only CNN embeddings deliver deep structural discrimination within strict CPU budgets.

3. **Critical Engineering Fixes to Complete BEFORE Any Algorithm Changes:**
   1. Delete the shadowed duplicate `def reset(self)` in `trackguard/tracker/cmc.py:23-32`.
   2. Enforce per-class NMS (`yolox_onnx.py`) and cross-class association gating (`association.py`) + thread lock around OpenCV DNN fallback.
   3. Persist `JobManager` metadata (`job.json`), bound storage (`<= 50` jobs), add `.dockerignore` + deterministic `npm ci`, and synchronize port documentation (`8080` vs `8081`) + `walkthrough_script.md`.

4. **Exact Recommended Implementation Order:**
   1. **Phase 2A (Engineering Hygiene):** `P1-A` (`cmc.py` + Dockerfiles/`.dockerignore`) -> `P1-B` (class-aware NMS/matching + DNN lock) -> `P1-C` (`JobManager` persistence/pruning) + full `pytest` verification.
   2. **Phase 2B (Measurement Foundation):** `P2-A` (`eval_yolox_dev.py` + lazy HSV parity check on dev).
   3. **Phase 2C (Zero-Model Motion & Uncertainty Gains):** `P2-B` (`NSA Kalman` + `Mahalanobis Gate`) -> `P2-C` (`ORU` + speed-gated `OCM`) -> `P2-D` (`A6` inside `v2_video` verification on `Y2/Y3`).
   4. **Phase 2D (Selective Deep Re-ID & CMC Upgrade):** `P3-A` (`OSNet-x0.25` selective ONNX + overlap-gated EMA + `8s` gallery) -> `P3-B` (coasting CMC mask + Jacobian Homography check) on dev + **unseen DanceTrack-val / MOT20 single-shot validation**.
   5. **Phase 2E (Final Packaging):** `P4-A` (true `dt` + 1-pass `ffmpeg` pipe) -> `P4-B` (sterile fresh-clone `docker compose up --build` verification + final walkthrough video recording).
