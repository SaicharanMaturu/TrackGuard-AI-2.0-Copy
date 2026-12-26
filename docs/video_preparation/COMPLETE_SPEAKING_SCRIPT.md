# TrackGuard AI 2.0 — Complete Word-for-Word Speaking Script

**Total Planned Duration:** ~`7:10` (`~1,000` words at calm conversational pace)  
**Voice & Framing:** Simple, clear final-year B.Tech engineering English in first person. No hype; every claim matches verified repository files.

---

## `0:00 – 0:35` | Segment 1: Introduction & Objective

> Hi, I'm Saicharan Maturu, a final-year B.Tech student, and this is TrackGuard AI 2.0, my submission for RSKD Labs CV-2: "Keep the ID: tracking from a moving camera."
>
> When a camera pans or shakes, people who are walking slowly or standing still shift across pixel coordinates every frame. Overlap-based matching drops quickly, and occlusions cause detection confidence to flicker. My goal was to build a custom, CPU-only multi-object tracker packaged inside a real one-command web product that preserves target IDs reliably and explains every failure clearly.

---

## `0:35 – 1:20` | Segment 2: Fresh Clone, Docker Startup & `/health`

> The entire project runs cleanly from a fresh public clone of `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0` on branch `trackguard-2.0`. Starting it takes one command: `docker compose up --build -d`.
>
> Here I have the pre-built CPU containers running cleanly with `docker compose up -d` and `docker compose ps` — an Nginx gateway on port `8081`, which avoids colliding with TrackGuard `1.0` on `8080`, a React frontend, and a FastAPI tracking worker. Hitting `/health` returns `ready: true`, version `2.0.0`, our promoted `Candidate E` tracker mode, and `YOLOX-Nano` running on `onnxruntime`. In the browser at `http://localhost:8081`, the top-right status pill confirms `Connected`.

---

## `1:20 – 2:40` | Segment 3: Upload & Run Sample Video

> Let's track an actual moving-camera video. For demonstration, I'll select our bundled `8`-second street clip from `MOT17-05` — well within the assignment's `20`-second limit — using the default `TRACKGUARD AI 2.0 — CMC ENABLED` mode, and click `Start Tracking`.
>
> Notice the interface stays completely responsive. The upload returns HTTP `202` immediately while a background `ThreadPoolExecutor` worker processes frames asynchronously and the UI polls `/track/{job_id}` every half second, taking roughly three to four seconds on CPU for all `112` frames.

---

## `2:40 – 3:35` | Segment 4: Annotated Playback, IDs & Identity Registry

> Now let's play the annotated H.264 output in `Annotated Hero`. We can also toggle `Side-by-Side Sync` to inspect the raw video next to our tracked boxes and motion trails.
>
> Below the video, the analytics summary reports processing speed, how many frames received Camera Motion Compensation versus safety fallbacks, and how many low-confidence boxes were recovered.
>
> Scrolling down to the Identity Registry, every confirmed target lists its class, hit count, and `first_seen` and `last_seen` frame and timestamp. For example, pedestrians `#1` and `#3` keep their IDs all the way from frame `1` to frame `112`. Clicking a track row highlights its path in the zoomable Trajectory Viewer and lets you download MP4, CSV, or JSON results.

---

## `3:35 – 4:50` | Segment 5: Architecture & Core Tracker Code

> Switching briefly to the `Pipeline & Engine Architecture` tab, and then opening the code in VS Code:
>
> Requests enter Nginx, hit `POST /track` in `backend/app/main.py` — which enforces the `100 MB` and `20`-second caps — and queue in `backend/app/job_manager.py`, which also persists JSON job state on disk and prunes storage after `50` jobs so restarts don't lose completed runs.
>
> In `processor.py`, `YOLOX-Nano` runs at `416x416` with per-class NMS down to `0.20` confidence. Then in `kalman.py`, each track uses an `8`-dimensional `[cx, cy, w, h, vx, vy, vw, vh]` state with a Joseph covariance update for numerical symmetry, plus low-confidence `NSA`: when confidence is below `0.50`, `_measurement_cov` scales up measurement noise `R` so noisy boxes nudge velocity softly.
>
> In `cmc.py`, background Shi-Tomasi corners are tracked with Lucas-Kanade optical flow outside foreground boxes, fit with `4`-DOF RANSAC, guarded by seven fallback checks and a `0.4`-pixel static-camera deadband before warping Kalman states.
>
> In `association.py`, `build_cost_matrix` blends IoU (`0.65`), normalized center distance (`0.25`), and scale ratio (`0.10`) under same-class gates and solves one-to-one Hungarian matching. In `tracker.py`, `step()` runs Stage 1a with the `0.65` `A6` appearance veto using `72`-D HSV torso-and-legs histograms, Stage 1b coasting with `4.0`-second retention and frozen box sizes on misses, Stage 2 tentative matching, guarded `P1` Stage-3b recovery, and `P4` duplicate suppression.

---

## `4:50 – 5:50` | Segment 6: Benchmarks, Workflow Comparison & ID Switches

> Before any tuning, I locked `experiments/sequence_split.md` in commit `dc9bdb3` (`MOT17-02, 05` for tuning; `04, 11` held out).
>
> In `README.md`, our official four-row `FRCNN` comparison isolates pure `CMC`: `MOT17-04` still camera stays identically safe at `47.63 HOTA`, while moving `MOT17-11` rises from `39.38` to `40.60 HOTA`, with `IDF1` dipping `41.91` to `41.36` from `3D` forward parallax.
>
> During development, I also built and compared two workflows in `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`: **`Claude + Keep the ID`** and **`Antigravity + TrackGuard AI`**. `Keep the ID` explored `5.0`-second retention, `freeze_size`, lost-only HSV, and `det>=0.95` on FRCNN, whereas `TrackGuard AI` had stronger Joseph Kalman stability and a static-safe CMC deadband (`0` regressions on `MOT17-02`). I integrated the best ideas from `Claude + Keep the ID` into `TrackGuard AI 2.0`.
>
> Keeping follow-up results clearly separated: on `FRCNN` `04/11` — which are now multi-round validations rather than blind tests — `v2()` reached `50.92 HOTA` and `v2_candidate()` with `A6` reached `53.02 HOTA` and `60` ID switches. Separately, on `YOLOX-Nano` dev clips (`05, 09, 10`), promoted `Candidate E` (`v2_video()`) improved HOTA from `30.34` to `32.99` and cut ID switches from `175` to `144`, though `Candidate E` itself has not been evaluated on `FRCNN` `04/11`.
>
> Finally, `evidence/id_switch_summary.md` shows three verified ID switches — `MOT17-04 GT 85` (`19->31`), `MOT17-11 GT 14` (`10->24`), and `MOT17-05 GT 36` (`22->24`) — caused by crossing geometry hijacks and low-conf timing. Even with `A6`, total ID switches fell, though diagnostic re-runs confirm those three specific ground-truth targets still switch under `v2_video()`.

---

## `5:50 – 6:35` | Segment 7: Invalid Input & Automated Verification

> Let's quickly check bad-input handling and automated tests. In the browser Upload Studio, dropping `samples/invalid_not_a_video.txt` immediately raises `Unsupported file type (.txt)` and keeps `Start Tracking` disabled. On the backend, corrupt files, empty files, `> 20s` clips, and `> 100 MB` uploads return clean `400` or `413` JSON errors. Let's click `Remove`.
>
> Switching to PowerShell and running `pytest -q` confirms all `51` tracker, CMC, NSA, class-aware, and API persistence tests pass cleanly with zero local storage pollution, alongside passing TypeScript checks, Vite builds, and a verified anonymous fresh public clone.

---

## `6:35 – 7:10` | Segment 8: AI Workflows, Limitations & Conclusion

> To be transparent on tooling: I developed this project across my two AI-assisted workflows — **`Claude + Keep the ID`** and **`Antigravity + TrackGuard AI`** — using them to help structure code, React UI, and diagnostics, and independently verifying every tracking and product change through `pytest`, `TrackEval`, Docker restarts, and live browser tests.
>
> Looking ahead, key limitations remain: `72`-D HSV struggles when crossing people wear dark coats, `2D` affine CMC cannot solve strong `3D` parallax, targets lost over `4.0` seconds retire permanently, `YOLOX-Nano` `416x416` misses distant small pedestrians, and `process_video()` uses fixed `dt = 1.0`. Next, I would add a tiny CPU ONNX ReID head for ambiguous crossings and drive Kalman `dt` from real frame timestamps. Thank you.
