# Technical Comparison: Keep the ID (`ArisettiSaiSindhu/keep-the-id`) vs. TrackGuard AI

> **Scope & Compliance:** Read-only architectural, algorithmic, experimental, and product comparison between **TrackGuard AI** and [`ArisettiSaiSindhu/keep-the-id`](https://github.com/ArisettiSaiSindhu/keep-the-id). No TrackGuard AI code, configuration defaults, frozen sequence splits, or benchmark results were altered, and no code was copied.

---

## 1. Architecture Comparison

| Layer | Friend (`keep-the-id`) | TrackGuard AI (`trackguard`) |
|---|---|---|
| **Core Tracker Package** | `keepid/` — 6 concise files (`tracker.py`, `motion.py`, `camera.py`, `association.py`, `appearance.py`, `geometry.py`) | `trackguard/tracker/` — 7 modular files (`config.py`, `tracker.py`, `track.py`, `kalman.py`, `cmc.py`, `association.py`, `geometry.py`) |
| **Frame Pipeline (`process` / `process_video`)** | `YOLOX-nano` (`score >= 0.4`) $\rightarrow$ `CameraMotion.update()` $\rightarrow$ `appearance.describe()` $\rightarrow$ `Tracker.update(..., dt=1/fps)` $\rightarrow$ draw boxes $\rightarrow$ `imageio-ffmpeg` pipe to H.264 MP4 | `YOLOXOnnxDetector` (`conf >= 0.35` raw, `>= 0.50` tracker filter) $\rightarrow$ `TrackGuardTracker.step()` (`Kalman predict` $\rightarrow$ `CameraMotionEstimator.estimate()` $\rightarrow$ 2-stage association) $\rightarrow$ draw boxes + trajectories $\rightarrow$ `VideoWriter` + `ffmpeg` transcode |
| **State & Diagnostics** | Minimal dataclasses (`Track`, `TrackedBox`), `tracker.predicted` debug snapshot | Rich `Track` with `TrackHistoryPoint` trajectory list, `archive` map, `FrameDiagnostics`, `low_conf_stats` |
| **Configuration Model** | `TrackerConfig` + `tracker_config.json` (MOT17) overridden in `service/video.py` via env vars | Centralized frozen nested dataclasses (`KalmanConfig`, `AssociationConfig`, `LifecycleConfig`, `CMCConfig`, `TrackerConfig`) |
| **Web Service & Queue** | FastAPI `service/app.py` (`POST /track`, `GET /track/{job_id}`, `GET /track/{job_id}/video`, `GET /health`), `queue.Queue(10)` + 1 worker thread, `job.json` persistence on disk (`KEEP_JOBS=50`) | FastAPI `backend/app/main.py` (`POST /track` with `mode` selector `cmc`/`baseline`, `GET /track/{job_id}`, `/input`, `/video`, `/health`), `ThreadPoolExecutor(2)`, in-memory `TrackJob` map + disk video artifacts |
| **Frontend & Gateway** | Zero-build vanilla HTML/CSS/JS (`web/`) behind Nginx gateway (`:8080`) with clickable seek timeline | React + TypeScript + Vite (`frontend/`) in Nginx container behind Nginx gateway (`:8080`), dual original/annotated video playback, mode switch, trajectory canvas |
| **Container Topology** | 3 containers (`gateway`, `tracker`, `web`); single `Dockerfile` (`python:3.12-slim` + `ffmpeg` via `imageio-ffmpeg`) | 3 containers (`gateway`, `tracker`, `frontend`); separate Dockerfiles (`backend/Dockerfile`, `frontend/Dockerfile`, `gateway/Dockerfile`) |

---

## 2. Feature-by-Feature Comparison Matrix

| Feature | Friend's Implementation (`keep-the-id`) | TrackGuard AI Implementation | What Is Technically Better or Different | Possible Benefit to TrackGuard AI | Risks & Implementation Difficulty |
|---|---|---|---|---|---|
| **Kalman Filter & Time Units** | Continuous-time `dt = 1/fps` seconds (`keepid/motion.py`), velocities in px/s, continuous-time white-noise `Q`, **calls `freeze_size()` (`vw=vh=0`) on miss**, standard `(I-KH)P` cov update | Frame-unit `dt = 1.0` default (`trackguard/tracker/kalman.py`), separate `w, h` scaling + pixel variance floors, **Joseph-form** `(I-KH)P(I-KH)^T + KRK^T` cov update | Friend handles mixed frame rates (`14` vs `30` FPS) uniformly in seconds and stops box dimensions drifting via `freeze_size()`; TrackGuard has superior Joseph-form PSD numerical stability and avoids tiny-box underflow | **High:** `freeze_size()` on missed detections & seconds-based `max_lost_s` natively solve mixed-FPS + size-drift issues (`MOT17-05` 14fps vs `MOT17-11` 30fps) | **Low:** `freeze_size()` is ~3 lines; seconds-based `dt` requires changing `dt` callers & re-scaling velocity stds (moderate refactor) |
| **Camera Motion Compensation** | Single-direction `calcOpticalFlowPyrLK` (`WORK_WIDTH=640`, `400` corners, `minDist=8`), RANSAC `2.0 px`, `MIN_INLIERS=12`, zoom `0.8–1.25`, no deadband (`keepid/camera.py`). ~2.7 ms/frame | Forward + **backward** optical flow FB-error check (`<= 2.5 px`), `fg_mask_margin=6` + `<8%` mask relaxation, 7 safety gates + **static-camera deadband** (`<0.4 px`, `<0.05 deg`, `<0.002` scale) (`trackguard/tracker/cmc.py`) | Friend's single-pass optical flow is **~2–3x faster** (`2.7 ms` vs TrackGuard's ~`10–30 ms` on CPU), **but** lacks static-camera deadband—hurting static `MOT17-02` (`IDF1 41.3 -> 40.6`, `IDSW 16 -> 17`). TrackGuard falls back cleanly on static cameras (`598/600` on `02`, `1050/1050` on `04`) | **Moderate:** Caching gray pyramids / reusing surviving corners or gating FB flow could halve CMC runtime cleanly | **Low–Moderate:** Dropping FB check saves ~50% flow cost but risks slightly noisier outliers on blur/night scenes |
| **Normal Detection Association** | Pure **IoU maximization** (`iou >= iou_min = 0.1` MOT17 / `0.3` default), 3 sequential groups: **`VISIBLE -> LOST -> TENTATIVE`** (`keepid/association.py`, `tracker.py`) | Composite cost `0.65*(1-IoU) + 0.25*norm_dist + 0.10*scale_diff`, 4 hard gates (`min_iou=0.15`, `center<=1.25`, `scale<=2.5`, `cost<=0.85`), 2 stages: **`CONFIRMED -> TENTATIVE`** | TrackGuard's center-distance + scale-ratio penalties avoid extreme box-size jumps; Friend splits `VISIBLE` ahead of `LOST` so coasting tracks cannot steal detections from active visible tracks (proven on `05/09/10`: `76 vs 87` IDSW) | **Low–Moderate:** Splitting `CONFIRMED` into active-first then coasting is worth checking against `CONFIRMED` joint competition | **Low:** Trivial change, though `VISIBLE`-first still caused `02_frame273` (`ID 19 -> ID 3`) when an overlapping neighbor hit `IoU >= 0.1` |
| **Appearance / Clothing Colour** | Dual-part HSV histograms (upper `15–50%`, legs `50–90%`, side crop `20%`), Bhattacharyya coefficient via dot product, used **only for `LOST` tracks** (`look_refuse=0.80` overlap veto, `look_accept=0.85` far match up to `2.0` body heights) (`keepid/appearance.py`) | Motion + geometry only (evaluated optional ByteTrack-style low-conf second pass; rejected after held-out regression) | Enables wide-radius occlusion re-ID (`0.5–2.0` heights without IoU!) and rejects wrong-coloured swaps on `LOST` tracks; adds negligible CPU (`<1 ms`). Breaks under dark lighting (`people.mp4`, `MOT17-10` YOLOX) | **High (if kept `LOST`-only & high-conf):** Directly addresses TrackGuard's `MOT17-11` long-occlusion gap & crossing swaps without heavy CNN ReID | **Moderate:** Requires frame crops & careful lighting/false-rejection gating (`people.mp4` failure where `0.59 < 0.80` broke valid ID) |
| **Detection Score Threshold & Lifecycle** | MOT17 FRCNN tuned to **`det_score_min=0.95`**, **`confirm_hits=1`**, **`max_lost_s=5.0 s`** (`150` frames at 30fps!). Product YOLOX uses `0.40` & `confirm_hits=3` (`service/video.py`) | Unified conservative **`min_det_confidence=0.50`**, **`min_hits_to_confirm=2`**, **`max_age=30` frames** (`1.0 s` at 30fps). Product YOLOX `conf_threshold=0.35` -> tracker filters `<0.50` | **Single largest driver of MOT17 score differences:** `det_score_min=0.95` + `5.0 s` retention cut her MOT17 baseline+CMC IDSW dramatically (`12` vs `74` on `11`, `26` vs `68` on `04`) at a small `MOTA` cost (`53.1` vs `53.71` on `04`, `30.5` vs `31.97` on `02`) | **High:** Extending `max_age` beyond `30` frames (`1.0 s` -> `2.0–3.0 s` with `freeze_size()`) bridges multi-second occlusions (`MOT17-11 GT 13` 53-frame gap); raising FRCNN threshold filters noisy mid-conf clutter | **Low:** Config change only, **but** TrackGuard's frozen held-out evaluation is already complete—do not change submitted numbers post-hoc |
| **Sequence Split Discipline** | Strictly separated: Tune (`09, 10`) $\rightarrow$ Test (`02, 13`), then Follow-up Dev (`05, 09, 10`) $\rightarrow$ Pre-registered Follow-up Test (`04, 11`) with explicit pass/fail rules (`SEQUENCES.md`) | Strictly separated: Tune (`02, 05`) $\rightarrow$ Test (`04, 11`), Comparison-only (`13`), Follow-up Dev (`05, 09, 10`) $\rightarrow$ Held-out test (`04, 11`) (`experiments/sequence_split.md`) | Both repositories follow rigorous leakage-free experimental hygiene, save separate artifacts, and honestly report failures (`id_warnings.py` in hers; `heldout_guard_c3_unlim` regression in ours) | Reference validation of our shared RSKD empirical rigor | N/A |
| **API, Streaming & UI** | Raw-body or multipart `POST /track`, `imageio-ffmpeg` inline H.264 pipe (1-pass encode), `job.json` restart recovery, disk cleanup (`KEEP_JOBS=50`), timeline bar click-to-seek | React+TS professional dashboard with original + annotated side-by-side player, mode toggle (`cmc`/`baseline`), track table + trajectory canvas visualization, `/track/{id}/input` + `/video` | Friend's 1-pass `ffmpeg` pipe avoids writing an intermediate raw `.mp4`; `job.json` persistence survives container restarts. TrackGuard's React UI has richer inspection (side-by-side player, mode switch, trajectory plots) | **Moderate (engineering):** Direct `imageio-ffmpeg` piping + disk `job.json` persistence are clean production upgrades | **Low:** Isolated to `backend/` + `trackguard/video/processor.py` |

---

## 3. Most Interesting Technical Differences (Why Scores Differed)

The most striking empirical observation when reading both repositories side-by-side is why the friend's **camera-motion-only** configuration (even *before* adding clothing colour) scored higher `HOTA`/`IDF1` and far fewer `IDSW` on MOT17 than TrackGuard AI's baseline+CMC:

| Sequence (with CMC, no appearance) | Friend `keep-the-id` (`det>=0.95, iou>=0.1, confirm=1, lost<=5.0s`) | TrackGuard AI (`det>=0.50, iou>=0.15, confirm=2, age<=30f`) | Primary Cause of Gap |
|---|---|---|---|
| **MOT17-04** (still) | HOTA **53.0** / IDF1 **60.7** / MOTA 53.1 / IDSW **26** | HOTA 47.63 / IDF1 53.66 / MOTA **53.71** / IDSW 68 | `0.95` cutoff drops noisy mid-confidence FRCNN jitter; `5.0 s` (`150` frames) survives long occlusions vs `1.0 s` (`30` frames) |
| **MOT17-11** (moving) | HOTA **53.8** / IDF1 **62.9** / MOTA **56.4** / IDSW **12** | HOTA 40.60 / IDF1 41.36 / MOTA 55.98 / IDSW 74 | `5.0 s` (`150` frames) + `freeze_size()` bridges corridor occlusions cleanly (`IDSW 74 -> 12`) |
| **MOT17-05** (moving, 14fps) | HOTA **43.0** / IDF1 **53.9** / MOTA **47.0** / IDSW **19** | HOTA 35.44 / IDF1 41.18 / MOTA 46.96 / IDSW 63 | At `14 FPS`, `max_lost_s = 5.0` = `70` frames vs `30` frames + `det>=0.95` drops crowd noise |
| **MOT17-10** (moving night) | HOTA **44.1** / IDF1 **52.2** / MOTA 51.3 / IDSW **44** | HOTA 38.32 / IDF1 43.38 / MOTA **51.95** / IDSW 166 | In `results/tuning.csv`, raising `det_score_min` `0.5 -> 0.95` cut `MOT17-10` IDSW from `209 -> 91`, and lowering `iou_min` `0.3 -> 0.1` + `max_lost_s = 5.0s` took it to `44` |
| **MOT17-02** (still) | HOTA **34.8** / IDF1 **40.6** / MOTA 30.5 / IDSW **17** | HOTA 31.32 / IDF1 34.54 / MOTA **31.97** / IDSW 88 | High `det_score_min=0.95` improves identity continuity (`40.6` vs `34.54`) while losing ~`1.5` MOTA on sparse/dim targets |
| **MOT17-13** (turning bus) | HOTA **47.9** / IDF1 **56.6** / MOTA **49.0** / IDSW **41** | HOTA 45.17 / IDF1 52.34 / MOTA 48.52 / IDSW 190 | Long `5.0 s` retention + `det>=0.95` + `iou>=0.1` handles severe bus turns & brief occlusion gaps |

**Crucial insight:** Notice that on TrackGuard AI's live **YOLOX-nano** product setup, the friend had to revert to `DETECTOR_SCORE_MIN = 0.4` and `CONFIRM_HITS = 3` (`results/product_check.md`), where her scores (`MOT17-05/09/10` mean `HOTA 36.0 -> 36.2`, `IDF1 47.5 -> 48.3`, `MOTA 39.8 -> 40.0`, `IDSW 112 -> 95`) reflect realistic small-detector performance rather than the idealized `FRCNN >= 0.95` regime. Meanwhile, **TrackGuard AI's CMC module itself is technically safer on static cameras** (`0` degradation on `MOT17-02` and `04` thanks to the 7-gate fallback and static deadband, whereas hers hurt `MOT17-02`).

---

## 4. Deep Dive: Clothing-Colour Matching Explained Simply

### In Simple English
When a person is walking in plain view, the tracker already knows where they are frame-to-frame using their bounding-box overlap—no colour check is needed. Clothing colour is **only pulled out as a tie-breaker or wide-area search tool when a track goes missing ("LOST")** behind a pillar, another pedestrian, or a missed detection:

1. **Take a torso-and-legs snapshot:** Cut out the middle `60%` width of the person's box (ignoring background around their arms/head/feet) and split it into two halves: **shirt/upper body** (`15%–50%` height) and **trousers/legs** (`50%–90%` height).
2. **Count basic colour buckets:** For each half, count pixels into an intentionally small HSV colour table (`8` hues $\times$ `4` saturation levels + `8` brightness buckets = `40` buckets per half, `80` total). Small buckets mean even blurry `30px` pedestrians produce stable histograms.
3. **Compare two snapshots:** Take the dot product of the square-rooted histograms (the **Bhattacharyya coefficient**, `0.0` = completely different outfits, `1.0` = identical). As a person walks, slowly blend new frames (`90% old + 10% new`) so one bad frame behind a pole does not erase their real shirt colour.
4. **Refuse or rescue a returning target (`associate_lost`):**
   - If a new box **overlaps** a `LOST` prediction (`IoU >= 0.1`), **refuse** the match if colour similarity is `< 0.80` (stopping an occluded person's box from grabbing a passing pedestrian in a different-coloured jacket).
   - If the `LOST` prediction has **no overlap** (drifted or long occlusion), search within a growing circle (`0.5` up to `2.0` body heights, same approximate height within `1.3x`) and **accept** a match if colour similarity reaches `>= 0.85`.

### Detailed Technical Answers

- **Feature extraction (`keepid/appearance.py`):** Converts BGR crop to HSV; extracts two crops (`(0.15, 0.50)` and `(0.50, 0.90)` of height, `[0.2, 0.8]` of width); computes L1-normalized `8x4` `(H, S)` + `8`-bin `V` histograms concatenated to `80` floats, divided by `2`, and transformed via `np.sqrt(looks / 2)`. Handles out-of-frame/empty crops with uniform `1/80` (wait: `1/40` per `SIZE=40` part, then `sqrt(0.5/40)`).
- **Similarity calculation:** `similarity(a, b) = a @ b.T` computes the exact Bhattacharyya coefficient $\frac{1}{2}\sum_{p\in\{\text{top},\text{bottom}\}} \sum_i \sqrt{h_{a,p,i} h_{b,p,i}} \in [0, 1]$ across all pairs in one vectorized BLAS matrix multiply.
- **Combination with motion & IoU (`keepid/association.py`):** Never mixes colour linearly into normal `VISIBLE` costs; uses **hard conditional gating strictly on `LOST` tracks** (`near` pass: `IoU >= iou_min & alike >= 0.80` optimizing IoU; `far` pass: `dist < min(0.5 + 0.5*lost_s, 2.0)` heights & `height_ratio < 1.3 & alike >= 0.85` optimizing `alike`).
- **Avoiding matching people wearing similar clothes:** Three safeguards: (1) **`VISIBLE` tracks match first**, so a `LOST` track cannot steal a detection from an already-tracked twin; (2) **spatial + scale caps** (`<= 2.0` body heights, `< 1.3x` height change) reject lookalikes elsewhere in the frame; (3) high thresholds (`0.80` / `0.85`). Still fails when two identically dressed people cross or stand within `2` body heights (`README.md` line 147).
- **Sensitivity to lighting, occlusion, and missed detections:** Because `V` (brightness) is explicitly part of the `80`-D histogram (`8/40` = 20% weight per body part) and partial occlusions include the occluder's pixels inside the central `60%` crop, shadows or brief occlusions can drop similarity below `0.80`—documented honestly in the friend's own `samples/people.mp4` failure (woman in black drops to `0.59` after 2 missed frames and receives a new ID) and in `product_check.md` on dark-night `MOT17-10` (colour slightly hurt `HOTA 26.0 -> 24.5`, `IDF1 32.5 -> 31.8`).
- **What the reported experiments actually demonstrate:**
  1. On clean `FRCNN >= 0.95` detections with `5.0 s` `LOST` persistence, adding clothing colour genuinely improved identity preservation across both development (`05, 09, 10`: mean HOTA `45.9 -> 47.4`, IDF1 `56.7 -> 60.2`, IDSW `76 -> 74`) and held-out sequences (`04, 11`: mean HOTA `53.4 -> 54.5`, IDF1 `61.8 -> 63.4`, IDSW `38 -> 37`, passing all 4 pre-registered criteria).
  2. On noisy `YOLOX-nano >= 0.40` product detections, the net benefit shrank substantially (mean HOTA `+0.2`, IDF1 `+0.8`, IDSW `112 -> 95`) and regressed on night scene `MOT17-10`.

---

## 5. Strengths and Weaknesses of Both Trackers

### Friend's Tracker (`keep-the-id`)
- **Strengths:**
  - Time-aware seconds-based Kalman filter (`dt = 1/fps`) + `freeze_size()` keeps box scale stable across long gaps and mixed-FPS videos.
  - Ultra-fast single-pass CPU CMC (`~2.7 ms/frame` at `640` width) + vectorized `80`-D HSV Bhattacharyya matching (`< 1 ms`).
  - Simple, cohesive `LOST`-only appearance design that achieved strong held-out identity gains (`HOTA 53.7 / 55.3`, `IDF1 62.9 / 64.0`) when paired with `det>=0.95` and `max_lost_s=5.0s`.
  - Clean product touches: direct `imageio-ffmpeg` pipe encoding, `job.json` restart recovery, timeline seek UI, and transparent negative-result logging (`id_warnings.py`, `people.mp4` caveat).
- **Weaknesses:**
  - **No static-camera deadband or FB optical flow check in CMC** — degrades still-camera `MOT17-02` (`IDSW 16 -> 17`, `IDF1 41.3 -> 40.6`).
  - **`confirm_hits = 1` + `det_score_min = 0.95` in MOT17 vs `confirm_hits = 3` + `0.40` in app** — benchmark scores rely heavily on FRCNN having crisp `>= 0.95` boxes (`MOT17-02` MOTA drops to `30.5`).
  - **No Joseph-form covariance update** and `look` EMA (`0.9 * a + 0.1 * b`) is not re-normalized after blending.
  - Light-sensitive HSV brightness bins cause false rejections on dark targets (`people.mp4` `0.59` drop) and dark scenes (`MOT17-10` with YOLOX).

### TrackGuard AI
- **Strengths:**
  - Robust **7-gate CMC safety fallback + static-camera deadband** (`0` static-camera regressions on `MOT17-02` and `MOT17-04`, clean `MOT17-13` improvement `HOTA 44.51 -> 45.17`, `IDSW 196 -> 190`).
  - Numerically rock-solid **Joseph-form Kalman filter** with tiny-box variance floors (`min_*_std`) and rich geometric association (`IoU + center distance + scale ratio`).
  - **Unified threshold discipline** (`min_det_confidence=0.50`, `min_hits_to_confirm=2`) giving stronger detection coverage (`MOTA 53.71` on `04`, `51.95` on `10`, `31.97` on `02`) without throwing away mid-confidence pedestrians.
  - Superior **observability, test depth, and product UI**: React+TS dashboard with side-by-side original/annotated video, trajectory plotting, `FrameDiagnostics`, Docker Compose healthchecks, and **23 automated tests** plus systematic ablations (including negative held-out test reporting).
- **Weaknesses:**
  - **Short `max_age = 30` frames (`1.0 s`) + no `freeze_size()`** permanently deletes valid targets during 1.5–5.0 s occlusions (`MOT17-11 GT 13` 53-frame gap).
  - **Zero appearance features** — crossing targets with overlapping geometry swap IDs (`MOT17-02 GT 62`).
  - **Higher CPU CMC cost** (~`13–30 ms` on 1080p previews vs ~`2.7 ms`) due to running bidirectional optical flow (`calcOpticalFlowPyrLK` forward + backward) on every frame.
  - Lower FRCNN score cutoff (`0.50`) + `max_age=30` yields higher `IDSW` on FRCNN (`74` on `11`, `68` on `04`, `166` on `10`) compared to `det>=0.95` + `5.0s` retention.

---

## 6. Ideas Worth Considering vs. Ideas to Reject (Future Work)

### Worth Considering (Post-Submission / Future Iteration)
1. **Freeze box size velocities on miss (`vw = vh = 0` in `Track.mark_missed`):** 2–3 lines, zero risk to visible tracking, directly prevents bounding-box collapse/expansion during long occlusions.
2. **Extend `LOST` retention in seconds (`2.5–4.0 s`) + `LOST`-only Hue-Saturation appearance veto (`V` excluded or down-weighted):** Combining `trackguard`'s safer CMC with `keepid`'s lightweight HSV histogram restricted **strictly to `LOST` tracks**—and trimming or down-weighting `V` brightness bins to resist lighting flicker—is the single highest-leverage future upgrade for fixing TrackGuard's `MOT17-11 GT 13` and `MOT17-02 GT 62` switches on CPU.
3. **Optical flow speed optimization (`trackguard/tracker/cmc.py`):** Pre-building/reusing image pyramids (`cv2.buildOpticalFlowPyramid`) or skipping backward flow unless forward median residual is elevated would bring CMC closer to ~`3–5 ms/frame` while keeping static-camera deadband protection.
4. **Engineering polish (`service`):** One-pass `imageio-ffmpeg` pipe encoding and persisting job metadata (`job.json`) across API restarts cleanly strengthen container reliability.

### Ideas We Should Reject (and Why)
1. **Adopting `det_score_min = 0.95` & `confirm_hits = 1` globally:** Artificially tailored to FRCNN's calibration curve (`0.95` drops valid `0.50–0.94` people and already had to be abandoned to `0.40 / 3` inside the friend's own live YOLOX product). TrackGuard's `0.50 / 2` policy is far more consistent across detectors.
2. **Removing TrackGuard's static-camera deadband or bidirectional FB check without replacement:** Her own `MOT17-02` regression (`HOTA 35.6 -> 34.8`, `IDF1 41.3 -> 40.6`, `IDSW 16 -> 17`) proves that raw single-pass RANSAC warps stationary cameras negatively.
3. **Replacing TrackGuard's composite association cost (`IoU + center_dist + scale`) with pure `IoU >= 0.1`:** Pure `0.1` IoU lets misaligned boxes of wildly mismatched scale match without geometric distance regularization.
4. **Blindly copying `look_refuse = 0.80` with `V`-channel sensitivity:** Without brightness normalization or a higher fallback margin, dark coats in varying light suffer spurious new IDs (proven by `people.mp4` and `MOT17-10`).
5. **Re-tuning TrackGuard AI on held-out `MOT17-04` and `MOT17-11` now:** Held-out sequences have already been evaluated; mutating parameters using held-out outcomes would violate RSKD experimental integrity.

---

## 7. Final Recommendation for Our RSKD Labs Submission

**Keep TrackGuard AI's current frozen CMC Baseline (`enable_low_conf_pass = False`, `enable_low_conf_guard = False`) untouched for submission.**

Why this is the strongest, most defensible RSKD Labs submission position:
1. **Scientific integrity beats metric-chasing:** We ran clean, leakage-free ablations—including our honest negative result where the guarded low-confidence pass improved dev (`05, 09, 10`) but regressed on held-out moving camera `MOT17-11` (`HOTA -0.54`, `IDF1 -0.34`, `IDSW +4`, `FP +38`)—and rightly rejected adopting it by default. That experimental discipline directly mirrors what RSKD Labs values most in a senior engineering review.
2. **Strong, explainable product & engineering foundation:** TrackGuard AI already delivers verified Docker deployment, 23 passing unit/integration tests, static-safe CMC with 7-gate fallback, Joseph-form Kalman stability, a polished React dashboard, and deep ID-switch diagnostics.
3. **Ready for the 45-minute live review discussion:** Understanding `keep-the-id` gives us crisp, concrete engineering answers when asked *"How would you push TrackGuard AI's `IDF1` and fix `MOT17-11` 53-frame occlusion next?"*: extend coasting with `freeze_size()`, add a lightweight `LOST`-only Hue-Saturation histogram veto/re-ID pass (learning from the `V`-bin lighting caveat), and optimize optical-flow pyramid caching—without overfitting thresholds like `det >= 0.95` to MOT17 FRCNN.
