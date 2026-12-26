# TrackGuard AI 2.0 — Complete Independent Technical Review Package

> **Generated:** 2026-12-24  
> **Repository Root:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, isolated from TrackGuard AI 1.0 on `D:\Documents\Trackguard AI`)  
> **Purpose:** Single self-contained technical document compiling original assignment specifications, complete README, project tree, verbatim core source code, complete experimental history, all saved TrackEval benchmarks, application architecture, known limitations/future directions, and submission status for independent engineering review.

---

## Table of Contents

1. [Original Assignment Instructions](#1-original-assignment-instructions)
2. [Complete README](#2-complete-readme)
3. [Project Structure](#3-project-structure)
4. [Core Source Code](#4-core-source-code)
5. [Experimental History](#5-experimental-history)
6. [Complete Evaluation Results](#6-complete-evaluation-results)
7. [Architecture and Application](#7-architecture-and-application)
8. [Known Issues and Future Opportunities](#8-known-issues-and-future-opportunities)
9. [Final Project Status](#9-final-project-status)

---

## 1. Original Assignment Instructions
### 1.1 Verbatim Text — `RSKD_Intern_Task_CV-2.pdf`
#### Page 1 of 5

```text
C O M P U T E R V I S I O N · T A S K C V - 2
Keep the ID: tracking from a moving camera
Write the part of a tracker that decides which box belongs to which target, then serve it as a tool that can
track a new video.
AT A GLANCE
TIME
Submit within 5 days of receiving this. The task is sized for 3-5 days with AI tools.
WHAT YOU HAND IN
A product we can start with one command, a 5-8 minute video, and answers to
five scaling questions.
TRAINING
None needed.
RUNNING IT
On an ordinary laptop with a CPU and 8 GB of memory.
DOWNLOADS
About 60 MB in total. Fine on a laptop.
AFTER THAT
A 45-minute review call, with one small live change to your own code.
WHY THIS MATTERS
On a small boat the camera moves as much as the target does. A tracker that loses a vessel and gives it a
new number has, for the operator, lost the vessel. Public vessel video with good labels is scarce, so you will
use pedestrian video, where the problem is the same and the ground truth is reliable.
WHAT THIS TASK SHOWS US
Algorithms and geometry
The matching logic is yours and you can draw it on paper.
Controlled experiments
One change at a time, tested on sequences you did not tune on.
Debugging from evidence
You can trace an ID switch to a line of logic.
Handling slow work in a product
A long clip does not freeze the page.
WHAT TO BUILD
We want a finished product that someone else can start and use.
Upload a clip of up to 20 seconds and get it back with a box and an ID on each target.
A web page that plays the result and lists each ID with when it was first and last seen.
A message or progress bar while a clip is being processed.
Package it so that one docker compose up starts everything: a local API gateway (one address that
serves the page and passes requests on), the tracking service and the web page.
I N T E R N T A K E - H O M E T A S K · A M R I T A 2 0 2 7
1 5 D E C E M B E R 2 0 2 6
1 2 . 9 1 ° N — 7 7 . 6 4 ° E
```
#### Page 2 of 5

```text
Please keep these addresses, because we test every submission the same way. You may add more.
POST /track
A short clip. Returns a job ID.
GET /track/{job_id}
Progress, then the annotated clip and the list of tracks.
GET /health
Tracker version and whether the service is ready.
Finished means: it works from a fresh clone with no manual fixes, includes sample inputs you are allowed
to share, fetches or includes any files it needs, and shows a clear message when given bad input.
DATA
SOURCE
WHAT IT IS
SIZE
MOT17 labels
motchallenge.net/data/MOT17Labels.
zip
Ground truth and ready-made detections, no
images
10 MB
MOT17 preview videos
motchallenge.net/sequenceVideos/MO
T17-05-FRCNN-raw.webm
One small video per sequence (02, 04, 05, 09, 10,
11, 13)
5-13 MB each
TrackEval
github.com/JonathonLuiten/TrackEva
l
The standard scoring code
Small
Do not download the full 5.9 GB MOT17 image set. The labels and preview videos are enough.
Change the number in the video link to get the other sequences. Some previews are smaller than the
original video, so compare the size with seqinfo.ini and scale the boxes if you need to.
Use the detections in the folders ending -FRCNN . Sequences 05, 10, 11 and 13 have a moving camera; 02,
04 and 09 are still.
RUNNING ON A CPU
You do not need a GPU. Your tracker and a small pretrained detector run on a CPU.
For the detector, choose the smallest version. A short wait for a 20-second clip is fine.
In Docker, install the CPU-only build of PyTorch, or use ONNX Runtime. The default PyTorch install adds
several gigabytes you do not need.
STEPS
1. Choose your sequences first. Pick two to tune on and two to test on, with a moving camera in each pair.
Commit this choice before you tune anything.
2. Build a baseline tracker. Write the association yourself: predict where each target will be, score each
pairing, match them, and decide when a track starts and ends. You may use libraries for the Kalman filter
and the Hungarian solver.
3. Score it. Use TrackEval to report HOTA, IDF1, MOTA and ID switches for each test sequence.
1 2 . 9 1 ° N — 7 7 . 6 4 ° E
```
#### Page 3 of 5

```text
4. Make one improvement. Choose one: correct for camera motion, compare appearance, or make a
second pass over low-score detections. Measure it against your baseline. If it does not help, say so and
explain why.
5. Explain three ID switches. Show the frames before and after, and say what your tracker got wrong.
6. Serve it. Put any small pretrained detector in front of your tracker so it works on a video it has never
seen, then build the page.
A PLAN THAT FITS
DAY 1
Get the data and look at it. Build the baseline and the measurement.
DAYS 2-3
Train or build the main part. Get a simple version of the product running end to
end early.
DAY 4
Finish the product, then test it from a fresh clone.
DAY 5
Write the README, record the video and answer the questions.
If you run short of time, finish a smaller version that works from end to end and tell us what you cut.
RESULTS TABLE
Copy this into your README and fill it in. Use the same columns so that we can compare fairly. Name the
computer you measured on.
VERSION
SEQUENCE
HOTA
IDF1
MOTA
ID SWITCHES
Baseline
still camera




Baseline
moving camera




With your improvement
still camera




With your improvement
moving camera




WHAT GOOD WORK LOOKS LIKE
You know which metric matters for keeping an identity, and why.
Your improvement is reported fairly even if it made something worse.
You can say what happens when a target is hidden for two seconds.
An honest poor result beats a high number we cannot reproduce.
WHAT YOU CAN LEAVE OUT
Training a detector or an appearance model.
A full multi-camera system.
Live streaming video.
1 2 . 9 1 ° N — 7 7 . 6 4 ° E
```
#### Page 4 of 5

```text
WALKTHROUGH VIDEO
Required. Record your screen for 5-8 minutes with your own voice. You do not have to show your face.
Upload it somewhere we can open without asking for access, such as an unlisted YouTube video. Cover
these five points:
1. Start it. From a fresh clone, run the one command on screen.
2. Use it. Show a normal input, then one that goes wrong.
3. How it works. Follow one request from the page to the result, showing the code as you go.
4. What you did. Your main decisions, your results, what AI tools wrote, and how you checked it.
5. What still fails. And what you would do next.
SCALING QUESTIONS
These ask how your product would grow beyond this task. You do not have to build any of it. Answer in the
form (up to 200 words each) or in up to ten extra minutes of video; if you use the video, give the
time of each answer in the form. Use your own measurements, show your arithmetic and state your
assumptions. Air-gapped means a network that is never connected to the internet.
1. Crowded scene. The scene grows from 20 targets to 500. Which step of your tracker grows fastest, and
by roughly how much? What would you change so that it keeps up?
2. Many streams. Forty cameras run at 15 frames per second on one machine. Which work can be shared
or batched, which must stay in order for each camera, and how do you stop one slow stream from
delaying the rest?
3. Uneven frames. The link is poor, so frames arrive at anything from 2 to 15 per second and some arrive
late. Which of your settings break, and how would you rewrite them?
4. Same vessel, two cameras. Two cameras with overlapping views now need one shared ID per vessel.
What information would you pass between them, and how would you handle two clocks that differ by
half a second?
5. Air-gapped site. Tracking runs at a site with no internet, and operators report that IDs swap in heavy
rain. You cannot remote in, and video may not leave the site. What would you have the system save, who
reviews it, and how do you deliver and prove a fix?
1 2 . 9 1 ° N — 7 7 . 6 4 ° E
```
#### Page 5 of 5

```text
HOW WE SCORE IT
PART
POINTS
FULL MARKS WHEN
Finished product
25
Starts with one command from a fresh clone, does what this
document says on an input we choose, and handles bad input
clearly.
Tracker
25
The association logic is your own, is correct, and handles missed
detections and lost tracks sensibly.
Measurement
20
Tuning and test sequences are kept apart, standard metrics are
reported, and the improvement is measured fairly.
Walkthrough video
10
Covers all five points. You explain your own decisions clearly.
Scaling questions
10
Specific to your product, backed by your own numbers, and clear
about what each change costs.
Code and README
10
Readable code, a useful test, real commit history, and a README
someone else can follow.
Total
100
Partial work earns partial points.
WHAT TO SUBMIT
Git repository link. Real commit history, not one upload at the end.
README, about one page. The run command, an example API call, the results table, one decision and
what it cost, and what still fails.
A file naming your tuning and test sequences, committed before tuning.
Before-and-after images for three ID switches.
Video link and your scaling answers.
GROUND RULES
AI tools are allowed and expected. You must be able to explain and change every part yourself. The
review call checks this.
Work alone. Say where you used someone else's code.
Use public or self-made data only. Do not include confidential work from a past internship, and do not
put full datasets in your repository.
No paid services. Everything here can be done for free.
No room for Docker on your laptop? GitHub Codespaces has a free monthly allowance and can run it.
Colab cannot run Docker.
Stuck on something outside the task, such as a dead link? Reply to the email this came with. It will not
count against you.
1 2 . 9 1 ° N — 7 7 . 6 4 ° E
```
### 1.2 Verbatim Text — `RSKD_Labs_Internship_JDs_Amrita_2027.pdf` (Terms & CV Role 01)
#### Page 1 of 4

```text
T O : P L A C E M E N T C E L L · A M R I T A V I S H W A V I D Y A P E E T H A M
2 7 N O V E M B E R 2 0 2 6
Internship Job Descriptions
RSKD Labs is hiring one final-semester intern for each of three roles: Computer Vision, Audio & Speech, and
Full-Stack. We are a Bengaluru-based company building maritime surveillance and unmanned surface
vessel (USV) systems for government and defence end users. Interns work on real problems from our
systems, own a defined deliverable and review progress weekly with the founders.
T E R M S F O R A L L T H R E E R O L E S
TYPE
Internship, final semester
POSITIONS
1 per role (3 in total)
LOCATION
Remote; company based in HSR Layout, Bengaluru
STIPEND
₹25,000 per month
AFTER THE INTERNSHIP
Interns who perform well will be considered for a full-time pre-placement offer
(PPO) of about ₹8 lakh per annum
CGPA
No minimum cut-off
ARREARS
No active (standing) arrears
NATIONALITY
Indian nationals only
CONFIDENTIALITY
Selected interns sign a non-disclosure agreement (NDA) before starting
SELECTION PROCESS
1. CV and application screening against the role's requirements
2. Role-specific online test (45–60 min – optional); any coding section is also
optional. No general aptitude test.
3. 30-min interview on Microsoft Teams about a project you built
4. Take-home assignment (about 3 days) and a 45-min review call, including a
small live change to your own code
Each round shortlists for the next. About 3–4 weeks from the application
deadline to offers.
H O W T O A P P L Y
Through the Amrita placement cell, with your CV and a short application form:
1. The one role you are applying for
2. A link to one project you built yourself (GitHub or similar)
3. In 3–4 lines: one technical decision you made in that project, and why
Applications without a project link and a written answer will not be considered.
We care most about work you can explain. In every interview we ask candidates to walk through their own
projects and code in depth. Using AI tools is fine, as long as you understand and can defend what you
submit.
INTERNSHIP JOB DESCRIPTIONS · 2027
```
#### Page 2 of 4

```text
R O L E 0 1
Deep Learning Intern – Computer Vision (Image & Video)
P O S I T I O N S : 1 · R E M O T E · F I N A L S E M E S T E R
You will fine-tune and evaluate deep learning models that detect, re-identify and track vessels in camera
video. You will own one model end to end: from data to a measured result that runs fast enough for real use.
W H A T Y O U W I L L D O
M U S T H A V E
G O O D T O H A V E
Eligible programmes: B.Tech CSE, CSE-AI, CCE, ELC, EAC, ECE, Robotics & AI; B.Tech minors in AI & ML or Data
Science; M.Tech AI, AI & Data Sciences, AIML, CSE, Data Science.
Online test covers: questions on reading training curves, spotting data leakage and choosing evaluation
metrics, plus optional Python and NumPy coding.
INTERNSHIP JOB DESCRIPTIONS · 2027
Fine-tune pretrained detection, re-identification (ReID) and tracking models on public and in-house
image and video data
Build train, validation and test splits that measure honestly, and report results with standard metrics
(mAP, Rank-1, HOTA, IDF1, MOTA)
Run experiments that answer a clear question: ablations, cross-dataset tests and error analysis on real
failure cases
Associate tracks across multiple cameras using appearance and geometry (calibration, homography)
Export trained models to ONNX or TensorRT and measure speed and accuracy after export
Strong Python and hands-on PyTorch
At least one project where you trained or fine-tuned a CNN or vision transformer yourself and can explain
every choice
Working knowledge of OpenCV and NumPy
Solid basics: loss functions, overfitting, data augmentation, transfer learning, evaluation metrics
Git and comfort working on Linux
Object detection (YOLO family, DETR), multi-object tracking (ByteTrack, BoT-SORT, DeepSORT) or ReID
(OSNet, TransReID; torchreid or FastReID)
Experience with datasets such as MOT17/20, Market-1501, MSMT17, AI City or Singapore Maritime
Training on limited GPU memory (mixed precision, gradient accumulation)
Experiment tracking (MLflow or Weights & Biases)
```

---

## 2. Complete README

*Verbatim content of `README.md`:*

````markdown
# TrackGuard AI 2.0 — Motion-Aware Multi-Object Tracking and Identity Preservation System

**RSKD Labs Computer Vision Internship Assessment (CV-2)**

> **Core Research Question:** Can CPU-friendly global Camera Motion Compensation (CMC), paired with seconds-based track retention and dual-region clothing-colour association, preserve target identities across moving cameras and occlusions better than an uncompensated baseline tracker?

---

## Table of Contents

1. [Problem Statement & Overview](#1-problem-statement--overview)
2. [System Capabilities & End-to-End Workflow](#2-system-capabilities--end-to-end-workflow)
3. [System Architecture](#3-system-architecture)
4. [Tracking Engine — Technical & Mathematical Foundations](#4-tracking-engine--technical--mathematical-foundations)
5. [Development Improvements P1–P4 & Configuration Separation](#5-development-improvements-p1p4--configuration-separation)
6. [Benchmark Methodology & MOT17 Held-Out Results](#6-benchmark-methodology--mot17-held-out-results)
7. [Identity-Switch Evidence](#7-identity-switch-evidence)
8. [API Documentation](#8-api-documentation)
9. [Installation & Deployment](#9-installation--deployment)
10. [Limitations & Future Work](#10-limitations--future-work)
11. [Repository Structure & Additional Deliverables](#11-repository-structure--additional-deliverables)

---

## 1. Problem Statement & Overview

Object detection answers **what** is in a single image frame and **where** it is located, producing an independent set of unordered bounding boxes on every frame. **Multi-Object Tracking (MOT)** goes a step further: it links detections across time into coherent temporal trajectories, assigning each real-world object a unique, persistent identity (`track_id`) from entry to exit.

Maintaining persistent IDs across video frames is difficult for three coupled reasons:

- **Camera ego-motion:** On handheld cameras or moving platforms (such as small vessels), platform pan, tilt, and translation shift every stationary background object in image coordinates. At lower frame rates, an entire pedestrian width can vanish between consecutive frames, causing image-space overlap (`IoU`) to drop to zero even when the object never moved in the real world.
- **Occlusion and detector dropout:** Targets frequently pass behind foreground objects, railings, or each other. Detectors produce partial boxes, confidence drops below high-confidence thresholds, or complete frame misses.
- **Identity switches:** When a tracker loses continuity during an occlusion or camera pan—or when two targets cross paths—the tracker either spawns a **brand-new track ID** on re-emergence or **swaps IDs** between adjacent targets. In maritime situational awareness, robotics, or safety monitoring, an identity switch silently breaks velocity estimation, dwell-time analytics, and obstacle avoidance state.

**TrackGuard AI 2.0** implements an original, transparent, CPU-only tracking engine from scratch (8-state linear Kalman filter, composite geometric association cost, Hungarian assignment, two-stage confirmed/coasting lifecycle, optical-flow RANSAC CMC, and HSV clothing-colour re-identification) delivered inside a containerized FastAPI + React + Nginx application.

---

## 2. System Capabilities & End-to-End Workflow

When a user submits a video through the web dashboard or REST API, the system executes the following pipeline:

1. **Upload:** The React + TypeScript UI (or `curl` client) sends a multipart MP4/WebM/AVI/MOV/MKV/M4V clip (`<= 20s`, `<= 100 MB`) to `POST /track` via the Nginx gateway.
2. **Backend Validation & Queueing:** FastAPI (`backend/app/main.py`) validates extension, size, decodable frames, and duration (`<= 20.0s`), creates a non-blocking job in `JobManager` (`ThreadPoolExecutor`, 2 workers), and returns HTTP `202` with a `job_id`.
3. **Detection (`trackguard/detector/yolox_onnx.py`):** Each decoded BGR frame is letterboxed to `416x416` and run through quantized CPU `YOLOX-Nano` ONNX Runtime (with an OpenCV DNN fallback), retaining detections at `conf_threshold = 0.20` (`person` and vehicle COCO classes).
4. **Motion Prediction & CMC (`kalman.py`, `cmc.py`):** Active tracks advance via the 8-state Kalman filter. When CMC is enabled (`mode=cmc`), global 2D affine camera motion is estimated from background features outside foreground boxes and applied to warp predicted track centers, sizes, velocities, and covariances.
5. **Custom Data Association (`association.py`, `appearance.py`):** Confirmed active tracks match first, followed by coasting/lost confirmed tracks (with dual-region HSV colour veto & rescue), tentative tracks, and—in the uploaded-video preset (`TrackerConfig.v2_video()`)—a guarded second pass over `[0.20, 0.50)` detections plus Step-4 duplicate birth suppression.
6. **Identity Lifecycle (`track.py`, `tracker.py`):** Tracks transition cleanly through `TENTATIVE -> CONFIRMED -> DELETED` using monotonic integer IDs, retaining occluded targets up to `max_lost_seconds = 4.0s`.
7. **Live Progress Reporting:** As frames complete, `JobManager` updates percentage progress and frame counts readable via `GET /track/{job_id}`.
8. **Annotated Output & Trajectory Export:** Trailing paths, color-coded bounding boxes, and HUD telemetry are rendered onto each frame, transcoded with `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for browser playback, and returned alongside per-track `first_seen`, `last_seen`, confidence, class name, and trajectory history.

| Capability | Implementation |
|---|---|
| **Tracker Engine** | Custom `TrackGuardTracker` (`BoxKalmanFilter`, composite cost + gating, `linear_sum_assignment`, lifecycle state machine) |
| **Benchmark vs. Video Presets** | `TrackerConfig.v2()` (frozen Original 2.0 MOT17 baseline) & `TrackerConfig.v2_video()` (P1 + P4 enabled for live uploaded video) |
| **Camera Motion Compensation** | Masked Shi-Tomasi corners + pyramidal LK optical flow + RANSAC 2D partial affine + `fast_mode` feature reuse & conditional single-pass verification + 7 safety fallbacks |
| **Appearance Descriptor** | Dual-region 72-D unit-L2 HSV Bhattacharyya histogram (torso & legs, EMA smoothed) used for coasting/lost track veto & wide-radius re-ID |
| **Pretrained Detector (App Only)** | `YOLOX-Nano` ONNX (`3.66 MB` weights, CPU ONNX Runtime / OpenCV DNN fallback) |
| **Web Stack & Deployment** | React 18 + Vite + TypeScript UI, FastAPI async job API, Nginx single-origin gateway, CPU-only Docker Compose (`http://localhost:8081`) |

---

## 3. System Architecture

TrackGuard AI 2.0 uses three Docker services behind one Nginx gateway, with synchronous HTTP ingestion decoupled from CPU-bound video processing through an in-memory `ThreadPoolExecutor` (`JobManager`). No external database or message broker is required.

```text
Browser / Client (http://localhost:8081)
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ gateway (Nginx :8081 -> :80)                                            │
│   /                      ──▶ frontend:80 (React + TypeScript + Vite)    │
│   /health                ──▶ tracker:8000/health                        │
│   /track, /track/{id}*   ──▶ tracker:8000 (FastAPI, buffering off)      │
│   /samples               ──▶ tracker:8000/samples                       │
└─────────────────────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ tracker (FastAPI + Uvicorn + JobManager ThreadPoolExecutor)             │
│   POST /track              ─▶ validate_video_file() ─▶ HTTP 202 job_id  │
│   GET  /track/{job_id}     ─▶ progress (0–100%), metadata, track list   │
│   GET  /track/{job_id}/video ─▶ browser-ready H.264 MP4 stream          │
│                                                                         │
│   Per-Frame Processing (trackguard/video/processor.py):                 │
│     Frame BGR ─▶ YOLOXOnnxDetector (416x416 CPU, conf >= 0.20)          │
│               ─▶ BoxKalmanFilter.predict()                              │
│               ─▶ CameraMotionEstimator (640px LK Flow + RANSAC + Gate)  │
│               ─▶ TrackGuardTracker.step() [Stage 1a ─▶ Stage 1b ─▶      │
│                    Stage 2 ─▶ Stage 3b (P1) ─▶ Step 4 (P4)]             │
│               ─▶ _draw_annotations() ─▶ ffmpeg libx264 MP4              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Component Summary

- **Frontend (`frontend/src/App.tsx`, `types.ts`):** Lets users drag-and-drop a video or run a bundled sample clip, select `CMC` vs. `Baseline`, monitor live progress, compare original and annotated MP4s, inspect track first-seen/last-seen tables, and view rendered trajectory paths. Internal `P1–P4` knobs are **not** exposed to end users.
- **API & Job Manager (`backend/app/main.py`, `job_manager.py`):** Loads one shared `YOLOXOnnxDetector` instance at startup (`conf_threshold=0.20`), serves `/health`, `/track`, `/track/{job_id}`, `/track/{job_id}/video`, `/track/{job_id}/input`, and `/samples`, and manages job states (`queued -> processing -> completed | failed`).
- **Video Processor (`trackguard/video/processor.py`):** Validates uploaded clips (`MAX_VIDEO_DURATION_SEC = 20.0`), executes `TrackerConfig.v2_video()` frame-by-frame, renders overlays (`_draw_annotations`), and transcodes to `yuv420p` H.264 via `ffmpeg` (`_transcode_browser_mp4`).
- **Benchmark Harness (`trackguard/eval/mot17.py`, `scripts/evaluate_mot17.py`):** Evaluates `TrackerConfig()` (`1.0`) or `TrackerConfig.v2()` (`2.0`) strictly on official MOT17 FRCNN detections (`det.txt`) and `TrackEval`, never calling `process_video()`.

---

## 4. Tracking Engine — Technical & Mathematical Foundations

All core tracking components live under [`trackguard/tracker/`](trackguard/tracker/) and are parameterized centrally in [`trackguard/config.py`](trackguard/config.py).

### A. Kalman Filter (`trackguard/tracker/kalman.py`)

Each object is modeled in image coordinates by an 8-dimensional constant-velocity Gaussian state vector:

$$\mathbf{x} = \begin{bmatrix} c_x & c_y & w & h & v_x & v_y & v_w & v_h \end{bmatrix}^T \in \mathbb{R}^8$$

where $(c_x, c_y)$ is the bounding-box center, $(w, h)$ are box width and height, and $(v_x, v_y, v_w, v_h)$ are their per-frame rates of change. During prediction over step $\Delta t$:

$$\hat{\mathbf{x}}_{k|k-1} = \mathbf{F}(\Delta t)\,\mathbf{x}_{k-1|k-1}, \qquad \mathbf{P}_{k|k-1} = \mathbf{F}(\Delta t)\,\mathbf{P}_{k-1|k-1}\,\mathbf{F}(\Delta t)^T + \mathbf{Q}(\Delta t)$$

where $\mathbf{F}(\Delta t) = \begin{bmatrix} \mathbf{I}_4 & \Delta t\,\mathbf{I}_4 \\ \mathbf{0}_4 & \mathbf{I}_4 \end{bmatrix}$ and $\mathbf{Q}(\Delta t)$ scales position and velocity standard deviations proportionally to object dimensions $w, h$ (`std_weight_position = 0.05`, `std_weight_velocity = 0.00625`) floored by `(min_position_std=1.0, min_velocity_std=0.25)` to avoid singular matrices on small boxes. Predicted dimensions $(w, h)$ are clamped to $\ge 4.0\text{ px}$ to prevent degenerate collapse across missed frames.

Measurement updates project the 8-D state to 4-D observation space $\mathbf{z} = [c_x, c_y, w, h]^T$ via $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$ and compute covariance using the **Joseph stabilized form** (`BoxKalmanFilter.update`, lines 121–137):

$$\mathbf{K} = \mathbf{P}\mathbf{H}^T(\mathbf{H}\mathbf{P}\mathbf{H}^T + \mathbf{R})^{-1}$$

$$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}_{k|k-1}\,(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$$

followed by explicit symmetrization $\mathbf{P} \leftarrow \tfrac{1}{2}(\mathbf{P} + \mathbf{P}^T)$. Unlike the naive $(\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}$ update, the sum of two symmetric positive semi-definite congruence terms prevents negative-eigenvalue drift from floating-point rounding over long trajectories.

When detections miss on a frame, `predict()` continues propagating center coordinates and expanding uncertainty $\mathbf{P}_{k|k-1}$, allowing tracks to bridge brief occlusions and widen spatial capture smoothly without manual resets.

---

### B. Detection-to-Track Association (`trackguard/tracker/association.py`)

High-confidence detections ($c \ge 0.50$, excluding sub-pixel boxes $w \le 1$ or $h \le 1$) are scored against predicted tracks using a weighted composite pairwise cost matrix (`build_cost_matrix`):

$$C_{ij} = 0.65\,(1 - \text{IoU}_{ij}) + 0.25\,\min\!\left(\frac{d_{ij}}{d_{\text{gate}}},\, 1.0\right) + 0.10\,s_{ij}$$

where:
- $\text{IoU}_{ij}$ measures intersection-over-union overlap (`iou_weight = 0.65`).
- $d_{ij} = \|\mathbf{c}_i - \mathbf{c}_j\|_2 / \sqrt{w_i^2 + h_i^2}$ is the Euclidean distance between predicted and detected box centers normalized by track diagonal length (`center_dist_weight = 0.25`, `d_gate = 1.25`). Normalizing by diagonal prevents large foreground boxes and small distant pedestrians from requiring different pixel thresholds.
- $s_{ij} = \tfrac{1}{2}\big[(r_{w,ij} - 1) + (r_{h,ij} - 1)\big]$, where $r_{w,ij} = \max(w_i/w_j, w_j/w_i)$ and $r_{h,ij} = \max(h_i/h_j, h_j/h_i)$, penalizes sudden aspect/scale distortion (`scale_weight = 0.10`).

Before assignment, **hard geometric gates** reject physically implausible pairings by writing `INVALID_COST = 1e6`:
1. Both width and height scale ratios must satisfy $\max(r_{w,ij}, r_{h,ij}) \le 2.5$ (`max_scale_ratio_gate`).
2. Either $(\text{IoU}_{ij} \ge 0.15 \land d_{ij} \le 1.25)$, or—when `strict_iou_only=False`—centers lie very close ($d_{ij} \le 0.5 \times 1.25 = 0.625$), allowing small fast boxes with $0$ pixel overlap to remain eligible if centroids align closely.
3. Composite cost must satisfy $C_{ij} \le 0.85$ (`max_cost_gate`).

#### Dual-Region Clothing-Colour Appearance (`trackguard/tracker/appearance.py`)
TrackGuard AI 2.0 extracts a compact `72`-D appearance vector per high-confidence box:
- Splits each box vertically into **torso** (`15%–50%` height) and **legs** (`50%–90%` height), trimming `20%` off left/right edges to suppress background clutter.
- Computes an `8 x 4` `(Hue, Saturation)` + `4`-bin `(Value)` histogram per part (`v_weight = 0.10` softly down-weights brightness to tolerate shadow/illumination changes).
- Concatenates both parts, applies element-wise $\sqrt{\cdot}$, and L2-normalizes so the dot product $\langle \mathbf{e}_i, \mathbf{e}_j \rangle \in [0, 1]$ equals the exact **Bhattacharyya coefficient**. Track embeddings update on high-confidence matches via L2-renormalized EMA (`alpha = 0.10`).

Appearance is invoked **only** in **Stage 1b** (`associate_lost_tracks`) for coasting/lost confirmed tracks (`time_since_update > 1`):
- **Pass A (Overlap Veto):** Blocks geometric matches when `similarity < 0.75` (`appearance_refuse_thresh`).
- **Pass B (Wide-Radius Re-ID):** Matches remaining lost tracks and detections when `similarity >= 0.85` (`appearance_accept_thresh`), center gap lies within a growing search radius $\min(0.5 + 0.5\,\text{lost\_s},\, 2.0)$ body heights, and height ratio $\le 1.35$.

---

### C. Hungarian Assignment

`associate_tracks_to_detections` and `associate_lost_tracks` solve the masked bipartite matrix with `scipy.optimize.linear_sum_assignment` (Jonker-Volgenant / Hungarian algorithm) and discard any assigned pair with cost $\ge \text{INVALID\_COST}/2$ or $> 0.85$.

Solving the **global sum-of-costs** optimization prevents the classic greedy nearest-neighbor failure where Track A takes a slightly close Detection 1 even though Detection 1 is the *only* feasible box for Track B (forcing Track B onto a false ID switch). Using `INVALID_COST = 1e6` instead of `np.inf` also guarantees `linear_sum_assignment` never encounters an infeasible subproblem; invalid pairs are pruned cleanly after assignment.

---

### D. Track Lifecycle & Identity Management (`track.py`, `tracker.py`)

`TrackGuardTracker.step()` enforces strict priority stages so noisy detections cannot steal established IDs:

```text
High-conf dets (>= 0.50)
   ├──▶ Stage 1a: Active Confirmed (time_since_update <= 1)     [Geometry + Hungarian]
   ├──▶ Stage 1b: Coasting Confirmed (time_since_update > 1)    [Pass A Veto + Pass B Re-ID]
   ├──▶ Stage 2:  Tentative Tracks (hits < 2)                   [Geometry + Hungarian]
   ├──▶ Stage 3b (v2_video only): [0.20, 0.50) Low-Conf Dets vs. Unmatched Confirmed (strict IoU >= 0.40 + guard)
   └──▶ Step 4: Remaining High-Conf Dets ──▶ Dup Suppression (v2_video only) ──▶ New TENTATIVE ID
```

- **Creation & Confirmation:** Every remaining high-confidence detection calls `_allocate_id()` (strictly increasing integer ID) and creates a `TENTATIVE` track (`hits = 1`). Promoting to `CONFIRMED` requires `min_hits_to_confirm = 2` hits; only confirmed tracks are emitted to evaluation or rendered video overlays, suppressing single-frame detector glitches.
- **Missed Frames & Size Freeze:** In TrackGuard 2.0 (`freeze_size_on_miss = True`), `Track.mark_missed()` zeroes `vw` and `vh` (`mean[6:8] = 0`) whenever a frame misses, freezing box dimensions at the last reliable observation instead of letting linear size velocity shrink or explode a coasting box during occlusion.
- **Retention & Termination:** `TENTATIVE` tracks delete quickly after `tentative_max_age = 3` missed frames. `CONFIRMED` tracks track elapsed wall-clock `lost_seconds` (`frame_dt_sec = 1 / fps`) and remain recoverable up to `max_lost_seconds = 4.0s` regardless of video frame rate before transitioning permanently to `TrackState.DELETED`.
- **Duplicate Birth Suppression (Step 4 in `v2_video`):** Before initializing a new track in crowded scenes, unmatched detections that substantially overlap an already matched active confirmed track (`IoU >= 0.38`) are suppressed if their appearance matches (`sim >= 0.85`) or the detection is mostly contained inside the track box (`IoA >= 0.80`).

---

### E. Camera Motion Compensation (`trackguard/tracker/cmc.py`)

When a camera pans by displacement $\mathbf{t}$, stationary objects shift by $\mathbf{t}$ in pixel space—something per-object linear velocity cannot predict when camera acceleration or missed frames intervene. Before data association, `CameraMotionEstimator.estimate()` models inter-frame global background motion as a 4-DOF partial 2D affine matrix $\mathbf{M} = [\mathbf{A} \mid \mathbf{t}] \in \mathbb{R}^{2 \times 3}$ (translation, isotropic scale, in-plane rotation):

1. **Background Isolation:** Downscales the frame to `process_width = 640 px` and masks out current high-confidence foreground boxes plus a `6 px` margin (`fg_mask_margin`, relaxed if $< 8\%$ background remains) so moving pedestrians never corrupt the background motion estimate.
2. **Fast Feature Tracking (`fast_mode = True`):** Detects Shi-Tomasi corners (`max_corners = 300`) and propagates them via pyramidal Lucas-Kanade optical flow (`winSize = 21x21`, `3` pyramid levels). To cut CPU cost, surviving RANSAC inlier points are cached and reused across up to `10` frames (whenever $\ge 45\%$ remain in background), and the expensive backward LK pass is skipped whenever forward RANSAC consensus reaches `inlier_ratio >= 0.70` and `median_residual <= 1.5 px` (falling back to full bidirectional FB filtering `<= 2.5 px` otherwise).
3. **Physical Safety Gates & Static Deadband:** Reverts safely to identity motion ($\mathbf{A}=\mathbf{I}, \mathbf{t}=\mathbf{0}$) on any failure: initial/missing frame, `< 12` features or matches, `< 8` inliers or `< 45%` inlier ratio, median residual `> 4.0 px`, scale outside `[0.85, 1.15]`, rotation `> 8°`, translation `> 20%` of frame diagonal, or stationary camera jitter below deadband (`< 0.4 px` translation, `< 0.05°` rotation, `< 0.002` scale drift).
4. **Coordinate Scaling & Kalman Warping (`Track.apply_camera_motion`):** Scales $\mathbf{M}$ cleanly by `coord_scale` when video preview resolution differs from detection space (e.g., `2.0x` on `MOT17-04/11`), then transforms predicted state and covariance prior to association:

$$\mathbf{c}' = \mathbf{A}\mathbf{c} + \mathbf{t}, \quad \mathbf{v}'_{xy} = \mathbf{A}\mathbf{v}_{xy}, \quad (w', h', v'_w, v'_h) = s\,(w, h, v_w, v_h), \quad \mathbf{P}' = \mathbf{R}_8\,\mathbf{P}\,\mathbf{R}_8^T$$

where $s = \text{clip}(\sqrt{|\det \mathbf{A}|},\, 0.75,\, 1.35)$ and $\mathbf{R}_8 = \text{diag}(\mathbf{A}, s, s, \mathbf{A}, s, s)$.

---

## 5. Development Improvements P1–P4 & Configuration Separation

Following TrackGuard AI 2.0's held-out MOT17 verification, four targeted refinements (**P1–P4**) were investigated to address gaps observed on real street video clips (`13.38s`, `401` frames, `YOLOX-Nano conf >= 0.20`): temporary low-confidence box dropouts, partial-occlusion color dips in Stage 1b, unbounded velocity drift during missed frames, and overlapping duplicate track births.

To prevent overfitting or silent metric regressions, all combinations were isolated on the MOT17 development sequences (`MOT17-05`, `MOT17-09`, `MOT17-10`, `2,016` frames) **and** on the `13.38s` street video without touching held-out MOT17 test sequences (`MOT17-04`, `MOT17-11`).

### Summary of Improvements P1–P4

| ID | Improvement | Problem Addressed & Mechanism | MOT17 Dev Ablation vs. `Orig_2_0` | Live Video Effect (`13.38s` Street Clip) | Final Decision |
|---|---|---|---|---|---|
| **P1** | **Guarded low-confidence recovery** | Bridges brief occlusion dips using `[0.20, 0.50)` dets in Stage 3b (`IoU >= 0.40`), capped at `<= 3` consecutive low-conf frames without resetting `time_since_update` or updating `appearance_hist` | HOTA `44.72` (neutral), IDF1 `-0.39` (`52.75`), FN `-154` (`11,137`), FP `+116`, IDSW `+25` | Short clutter tracks `7 -> 1`, gaps `126 -> 80`, visible frames `4,477 -> 4,751` | **Enabled in `v2_video()`**; disabled in `v2()` |
| **P2** | **Stage-1b appearance refinement** | Relaxes Pass-A refuse threshold (`0.75 -> 0.45`) for `<= 1.5s` when `IoU >= 0.45` and adds proximity tie-breakers in Pass B (`accept_thresh=0.84`) | **Regressed:** HOTA `-0.50` (`44.22`), IDF1 `-1.61` (`51.53`), IDSW `+4` (`186`) | Fixed one re-ID case, left duplicate births & caused MOT17-10 swaps | **Disabled everywhere** (`default=False/0.0`) |
| **P3** | **Kalman velocity damping** | Decays `vx, vy` (`exp(-dt/0.75s)`) after a `1.0s` coasting grace period to limit drift during long misses | Improved dev HOTA `+1.02` (`45.74`), IDF1 `+0.61` (`53.75`) | Fixed 2 coasting-drift handoffs when paired with P1+P2+P4 | **Kept separate/disabled** pending dedicated held-out evaluation |
| **P4** | **Duplicate initialization suppression** | Suppresses new tentative births in Step 4 if `IoU >= 0.38` with an active confirmed track and `(sim >= 0.85 or IoA >= 0.80)` | Neutral on FRCNN (`44.72 / 53.14` exact parity), preserves IDs against detector double-boxes | Eliminated overlapping duplicate boxes (`tracks 27 -> 22`, short tracks `0` in P4 alone; `1` in P1+P4, gaps `73`) | **Enabled in `v2_video()`**; disabled in `v2()` |

### Controlled 9-Way MOT17 Development Isolation (`MOT17-05 + MOT17-09 + MOT17-10`)

| Configuration | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1_Orig_2_0` (Frozen `TrackerConfig.v2()`)** | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 26.21 |
| `2_Orig_plus_P1` | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 25.26 |
| `3_Orig_plus_P2` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 32.46 |
| `4_Orig_plus_P3` | **45.74** | **53.75** | 51.58 | 184 | 436 | 671 | 11,288 | 26.01 |
| `5_Orig_plus_P4` | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 14.88 |
| **`6_P1_plus_P4` (Selected `TrackerConfig.v2_video()`)** | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 16.53 |
| `7_P2_plus_P4` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 12.37 |
| `8_P3_plus_P4` | 45.74 | 53.75 | 51.58 | 184 | 436 | 671 | 11,288 | 10.46 |
| `9_Combined_P1_P4` | 44.17 | 51.56 | 51.67 | 204 | 448 | 787 | 11,130 | 14.13 |

### Why Benchmark (`v2()`) and Uploaded-Video (`v2_video()`) Presets Are Separated

- **FRCNN MOT17 detections vs. CPU YOLOX-Nano:** On MOT17 FRCNN (`min_det_confidence=0.50`), low-confidence `[0.20, 0.50)` boxes contain background false positives (notably on `MOT17-10`) that raise IDSW/FP slightly without improving HOTA (`44.72` -> `44.72`). Conversely, on real CPU YOLOX-Nano (`416x416`) videos with dense overlap, partially occluded pedestrians frequently dip into `[0.20, 0.49]` confidence and trigger duplicate YOLO predictions.
- **Resulting separation in [`trackguard/config.py`](trackguard/config.py#L144-L180):**
  - `TrackerConfig.v2()` stays untouched as the frozen Original TrackGuard 2.0 benchmark configuration (`P1–P4` disabled).
  - `TrackerConfig.v2_video()` is used exclusively by `process_video()` ([`processor.py`](trackguard/video/processor.py#L203)), enabling **P1 + P4** on top of `v2()` while keeping **P2 and P3** disabled.

---

## 6. Benchmark Methodology & MOT17 Held-Out Results

### Evaluation Protocol & Frozen Split ([`experiments/sequence_split.md`](experiments/sequence_split.md))

Controlled tracking benchmarks use official MOT17 ground-truth labels and pre-computed `-FRCNN` detections (`det.txt`) paired with official preview `.webm` videos and `TrackEval` (avoiding the 5.9 GB raw image archive). **Zero held-out leakage** was enforced by committing [`experiments/sequence_split.md`](experiments/sequence_split.md) to Git before any parameter tuning:

| Split | Sequence | Camera Motion | `seqinfo.ini` | Preview Video | Scale | Frames | FPS | Purpose |
|---|---|---|---|---|---|---|---|---|
| **Tuning** | `MOT17-02-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 600 | 30 | Baseline Kalman, gating & deadband |
| **Tuning** | `MOT17-05-FRCNN` | Moving (Pan) | `640x480` | `640x480` | `1.0x` | 837 | 14 | Moving-camera CMC tuning & dev ablation |
| **Held-Out Test** | `MOT17-04-FRCNN` | Still (Dense) | `1920x1080` | `960x540` | `2.0x` | 1,050 | 30 | Frozen still-camera generalization test |
| **Held-Out Test** | `MOT17-11-FRCNN` | Moving (Corridor) | `1920x1080` | `960x540` | `2.0x` | 900 | 30 | Frozen moving-camera generalization test |

### Evaluation Metrics Explained

- **HOTA (Higher Order Tracking Accuracy):** Balances detection accuracy (`DetA`) and association accuracy (`AssA`) via geometric mean across IoU thresholds—the most informative single score for identity preservation, though insensitive to latency/runtime.
- **IDF1 (Identity F1):** Ratio of correctly identified detections to average ground-truth and predicted track detections—strongly penalizes long ID swaps and missed recoveries, though thresholded at `IoU >= 0.50`.
- **MOTA (Multi-Object Tracking Accuracy):** $1 - (\text{FN} + \text{FP} + \text{IDSW})/\text{GT}$—useful for detection/false-positive accounting, but dominated by detection errors (`FN = 25,832` vs. `IDSW = 80`) and relatively insensitive to long-range identity swaps.
- **IDSW / Frag / CLR_FP / CLR_FN:** Exact counts of identity switches, trajectory interruptions (fragmentations), false positive boxes, and missed detections under CLEAR-MOT.
- **Tracker FPS vs. End-to-End FPS:** Isolates pure algorithmic tracker cost from video decoding / file I/O overhead.

### Historical TrackGuard AI 1.0 vs. Frozen Held-Out TrackGuard AI 2.0 (`MOT17-04 + MOT17-11`)

*Historical TrackEval results (`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`) measured on Windows 11, 16-thread Intel CPU, Python 3.12.5, CPU-only:*

| Metric | TrackGuard AI 1.0 (Historical Baseline) | TrackGuard AI 2.0 (`TrackerConfig.v2()`) | Change (`2.0 vs. 1.0`) |
|---|---:|---:|---:|
| **HOTA** | 46.54 | **50.92** | **+4.38** |
| **IDF1** | 51.56 | **56.87** | **+5.31** |
| **MOTA** | 54.08 | **54.31** | **+0.23** |
| **ID Switches** | 142 | **80** | **-62 (-43.7%)** |
| **Fragmentations** | 181 | **167** | **-14** |
| **False Positives (`CLR_FP`)** | 159 | **129** | **-30** |
| **False Negatives (`CLR_FN`)** | 25,868 | **25,832** | **-36** |
| **Tracker FPS** | **40.53** | 38.93 | -1.60 (-3.9%) |
| **End-to-End Runner FPS** | **36.10** | 35.07 | -1.03 (-2.9%) |

#### Per-Sequence Held-Out Breakdown

| Sequence | Version | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-04-FRCNN` (Still) | TrackGuard AI 1.0 | 47.63 | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | **32.52** (28.83) |
| `MOT17-04-FRCNN` (Still) | **TrackGuard AI 2.0** | **51.91** | **58.49** | **53.86** | **32** | **104** | **17** | **21,892** | 29.91 (27.06) |
| `MOT17-11-FRCNN` (Moving) | TrackGuard AI 1.0 | 40.60 | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 (51.16) |
| `MOT17-11-FRCNN` (Moving) | **TrackGuard AI 2.0** | **45.59** | **48.95** | **56.55** | **48** | **63** | **112** | **3,940** | **60.03** (53.56) |

*Note:* Benchmark results above use `TrackerConfig.v2()` on FRCNN detections and are kept strictly separate from live application smoke tests run with `TrackerConfig.v2_video()` + `YOLOX-Nano`.

---

## 7. Identity-Switch Evidence

Three genuine TrackGuard AI 2.0 ID-switch cases—verified directly against official MOT17 ground truth (`gt/gt.txt`)—are documented in [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md) with side-by-side screenshots (yellow = GT box, green = previous ID, red = reassigned ID):

1. **Case 1 — Stage-1a Crossing Hijack on Held-Out Still Camera (`MOT17-04-FRCNN`, `TrackerConfig.v2()`, Frames `36 -> 53`, `GT 85`: `ID 19 -> ID 31`):**  
   When `GT 85` dipped behind overlapping `GT 89` (`F37–F51`), Stage 1a (`time_since_update <= 1`) matched purely on geometry without an appearance veto, allowing `ID 19` to lock onto `GT 89` (`IoU = 0.89`) and forcing `GT 85` to confirm as `ID 31` (`IoU = 0.907`) upon re-emergence.  
   ![Case 1 MOT17-04 GT 85](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)

2. **Case 2 — Moving-Camera Foreground Passing Swap (`MOT17-11-FRCNN`, `TrackerConfig.v2()`, Frames `314 -> 338`, `GT 14`: `ID 10 -> ID 24`):**  
   Although fast CMC tracked background motion cleanly (`180` inliers, `0.236 px` residual), when `GT 14`'s confidence dropped below `0.50` at Frame 315 while a passerby crossed, Stage 1a carried active `ID 10` onto `GT 25` (`IoU = 0.94` by F337), spawning `ID 24` (`IoU = 0.963`) when `GT 14` returned.  
   ![Case 2 MOT17-11 GT 14](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)

3. **Case 3 — Stage-1a Priority Steal Over Low-Confidence Recovery (`MOT17-05-FRCNN`, `v2_video` / `P1 + P4`, Frames `305 -> 311`, `GT 36`: `ID 22 -> ID 24`, gap = `6` frames / `0.43s`):**  
   When `GT 36` dipped into `[0.20, 0.50)` confidence at Frame 306 (`IoU = 0.79`), Stage 1a matched active `ID 22` onto an overlapping high-confidence neighbor (`GT 33`, `IoU = 0.82`) before `P1` Stage 3b could recover `ID 22`, spawning `ID 24` (`IoU = 0.892`) upon re-acquisition while `ID 22` remained alive (`lost_seconds == 0.0`).  
   ![Case 3 MOT17-05 GT 36](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)

*(See [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md) for frame-by-frame diagnostics and the separate visually assessed non-GT check on the `13.38s` user-uploaded clip.)*

---

## 8. API Documentation

The backend preserves the required endpoint paths (`/track`, `/track/{job_id}`, `/health`) via [backend/app/main.py](backend/app/main.py) and [gateway/nginx.conf](gateway/nginx.conf):

| Endpoint | Method | Success Status | Description |
|---|---|---|---|
| `/health` | `GET` | `200` | Returns readiness, tracker class, `version`, active `tracker_mode`, detector & ONNX backend |
| `/track` | `POST` | `202` | Multipart upload (`file`, optional `mode=cmc\|baseline`, `<= 20s`, `<= 100 MB`) returning `job_id` |
| `/track/{job_id}` | `GET` | `200` | Returns `status`, `progress` (`0–100`), `processed_frames`, `metadata`, `annotated_video_url`, and confirmed `tracks` |
| `/track/{job_id}/video` | `GET` | `200` | Streams the annotated H.264 MP4 output (`409` if still queued/failed, `404` if unknown) |
| `/track/{job_id}/input` | `GET` | `200` | Streams the uploaded input video for side-by-side comparison |
| `/samples` | `GET` | `200` | Lists bundled public test videos under `samples/` |
| `/track/sample/{name}` | `POST` | `202` | Enqueues a bundled sample video (`?mode=cmc\|baseline`) |

**Error Handling:** Empty uploads, unsupported extensions (allowed: `.mp4`, `.webm`, `.avi`, `.mov`, `.mkv`, `.m4v`), corrupted streams, durations `> 20.0s`, and invalid `mode` values return HTTP `400` with explicit detail messages; missing `file` returns `422`; uploads `> 100 MB` return `413`; unknown job IDs return `404`; unexpected worker errors transition `status` to `"failed"` with `error` populated.

### Verified Examples (Live Docker Stack on Port `8081`)

**Health check:**
```bash
curl http://localhost:8081/health
```
```json
{
  "status": "ready",
  "ready": true,
  "version": "2.0.0",
  "tracker": "TrackGuardTracker",
  "tracker_mode": "v2_video_cmc_appearance_p1_p4",
  "detector": "yolox_nano_onnx",
  "detector_backend": "onnxruntime"
}
```

**Submit video & poll result:**
```bash
curl -X POST http://localhost:8081/track \
  -F "file=@samples/mot17_05_moving_8s.mp4" \
  -F "mode=cmc"
# -> 202 Accepted: {"job_id": "e15177afeacf", "status": "queued", ...}

curl http://localhost:8081/track/e15177afeacf
```
Completed response excerpt (observed on `samples/mot17_05_moving_8s.mp4`, 112 frames, 14.0 FPS):
```json
{
  "job_id": "e15177afeacf",
  "status": "completed",
  "progress": 100,
  "metadata": {
    "width": 640,
    "height": 480,
    "fps": 14.0,
    "total_frames": 112,
    "duration_sec": 8.0,
    "processing_time_sec": 3.48,
    "processing_fps": 32.14,
    "tracker_mode": "improved_cmc",
    "cmc_enabled": true,
    "cmc_fallbacks": 30,
    "detector_backend": "onnxruntime",
    "total_tracks": 11
  },
  "tracks": [
    {
      "track_id": 1,
      "first_seen_frame": 1,
      "last_seen_frame": 112,
      "first_seen_sec": 0.0,
      "last_seen_sec": 7.93,
      "total_hits": 112,
      "confidence": 0.902,
      "class_name": "person"
    }
  ]
}
```

**Download annotated MP4:**
```bash
curl -o trackguard_output.mp4 http://localhost:8081/track/e15177afeacf/video
```

---

## 9. Installation & Deployment

### Prerequisites
- **Docker path:** Docker Engine + Docker Compose v2 (`>= 4 GB` RAM, CPU-only; no NVIDIA GPU required). Internet access during image build downloads `python:3.12-slim`, `node:22-alpine`, `nginx:1.27-alpine`, Python/npm packages, and `yolox_nano.onnx` (`3.66 MB`).
- **Local Python/Node path:** Python `3.12+`, Node `22+`, `ffmpeg` on PATH.

### One-Command Docker Deployment (Recommended)

```bash
git clone <private-repo-url> trackguard-ai-2.0
cd trackguard-ai-2.0
docker compose up --build -d
```

- **Web Application & Gateway:** `http://localhost:8081` *(Note: TrackGuard AI 2.0 binds host port `8081` in [`docker-compose.yml`](docker-compose.yml) so it can coexist alongside TrackGuard AI 1.0 on `8080`.)*
- **Verify health:** `curl http://localhost:8081/health`
- **Process bundled sample video:** `curl -X POST "http://localhost:8081/track/sample/mot17_05_moving_8s.mp4?mode=cmc"`
- **Shutdown:** `docker compose down`

### Local Development & Test Suite

```bash
pip install -r requirements-dev.txt
pytest -v

# Start API locally:
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# In a second terminal (optional frontend dev server):
cd frontend && npm install && npm run dev
```

*Troubleshooting:* If browser `<video>` playback fails on a local Windows/Linux host without Docker, install `ffmpeg` so `_transcode_browser_mp4` encodes H.264 `yuv420p`; inside Docker, `ffmpeg` is pre-installed in `backend/Dockerfile`.

---

## 10. Limitations & Future Work

### Observed System Limitations
- **Crossing targets without Stage-1a appearance gating:** As shown in Cases 1, 2, and 3, active tracks (`time_since_update <= 1`) use geometric cost only (and execute before `P1` Stage 3b), allowing adjacent crossings or foreground passersby to hijack an existing ID when the target's high-confidence box briefly drops.
- **Full occlusions beyond `4.0s`:** Once `lost_seconds > max_lost_seconds`, deleted tracks are retired cleanly and not archived in a longer-term ReID gallery, preventing recovery across multi-second complete occlusions.
- **Global 2D affine CMC under 3D parallax:** A single 4-DOF affine matrix cannot separate near-camera parallax motion from distant backgrounds during strong forward movement (`MOT17-11`).
- **Similar clothing ambiguity:** Low-dimensional HSV histograms (`72-D`) help veto contrasting outfits but cannot separate two pedestrians wearing identical uniforms/dark coats without structural CNN embeddings.
- **Single-machine synchronous scale:** Running ONNX detection + optical flow + Python association sequentially per job in a 2-worker `ThreadPoolExecutor` handles single interactive uploads smoothly (`~18–35 FPS`) but is not designed for dozens of concurrent real-time RTSP feeds.

### Proposed Future Improvements (Not Yet Implemented)
- Lightweight quantized CNN ReID (`OSNet-x0.25` ONNX) plus Stage-1a appearance sanity checking and an archival deleted-track gallery.
- Spatial grid gating and connected-component decomposition for crowded `500+`-target association ([`docs/scaling_answers.md`](docs/scaling_answers.md)).
- Dynamic variable-FPS Kalman `dt` from frame timestamps + jitter reorder buffer + multi-camera homography projection for cross-camera ID sharing.
- Controlled held-out evaluation of P3 velocity damping (`velocity_damp_after_sec`, `velocity_damp_tau_sec`) on frozen benchmarks if promoted later.

---

## 11. Repository Structure & Additional Deliverables

```text
TrackGuard AI 2.0/
├── trackguard/
│   ├── config.py                 # KalmanConfig, AssociationConfig, LifecycleConfig, CMCConfig; v2() & v2_video()
│   ├── tracker/
│   │   ├── kalman.py             # 8-state linear Kalman filter + Joseph covariance update
│   │   ├── association.py        # Composite cost, hard gates, Hungarian matching, Stage-1b Pass A/B
│   │   ├── appearance.py         # 72-D dual-region HSV Bhattacharyya extractor & EMA blending
│   │   ├── cmc.py                # Masked optical flow + RANSAC partial affine + fast_mode + 7 fallbacks
│   │   ├── geometry.py           # IoU, normalized center distance, scale mismatch, box conversions
│   │   ├── track.py              # Track lifecycle, freeze_size_on_miss, max_lost_seconds, history
│   │   └── tracker.py            # TrackGuardTracker step orchestrator (Stage 1a/1b, 2, 3b, Step 4)
│   ├── detector/yolox_onnx.py    # CPU YOLOX-Nano ONNX Runtime / OpenCV DNN detector + auto-download
│   ├── video/processor.py        # Upload validation, TrackerConfig.v2_video() loop, ffmpeg H.264 output
│   └── eval/mot17.py             # MOT17 loader + TrackEval runner (strictly benchmark-only)
├── backend/
│   ├── Dockerfile                # Python 3.12-slim + ffmpeg + CPU ONNX Runtime + YOLOX weights bake-in
│   └── app/{main.py,job_manager.py}
├── frontend/                     # React + TypeScript + Vite dashboard & nginx static Dockerfile
├── gateway/                      # Nginx single-origin reverse proxy (port 8081 -> backend & frontend)
├── evidence/
│   ├── id_switch_summary.md      # Three GT-verified TrackGuard 2.0 ID-switch analyses + non-GT note
│   └── id_switch_examples/       # Before-and-after annotated MOT17 comparison PNGs
├── docs/
│   ├── scaling_answers.md        # Five official scaling answers (<= 200 words each)
│   ├── final_readiness_report.md # Input validation matrix & fresh-clone submission readiness check
│   └── FINAL_VERIFICATION_REPORT.md
├── experiments/sequence_split.md # Frozen tuning vs. held-out MOT17 split (committed before tuning)
├── results/                      # Historical MOT17 1.0, 2.0, ablation JSONs & reports
├── samples/                      # Bundled public test clips (mot17_05_moving_8s.mp4, invalid txt)
├── scripts/                      # MOT17 download, benchmark runner, ID-switch diagnostic extraction
└── tests/                        # 33 pytest unit & integration tests (tracker, CMC, P1–P4, API/video)
```

### Mandatory Assignment Deliverables & Documentation Links
- **Three Genuine ID-Switch Analyses & Visuals:** [`evidence/id_switch_summary.md`](evidence/id_switch_summary.md)
- **Five Scaling Answers (`<= 200` words each):** [`docs/scaling_answers.md`](docs/scaling_answers.md)
- **Frozen MOT17 Split Record:** [`experiments/sequence_split.md`](experiments/sequence_split.md)
- **TrackGuard 2.0 Development & Held-Out Comparison Report:** [`results/v2/TRACKGUARD_2_0_REPORT.md`](results/v2/TRACKGUARD_2_0_REPORT.md)
- **Input Validation & Fresh-Clone Readiness Audit:** [`docs/final_readiness_report.md`](docs/final_readiness_report.md)
````

---

## 3. Project Structure

*Excludes `node_modules/`, `data/`, `models/`, `__pycache__/`, `.pytest_cache/`, `backend/storage/`, `third_party/`, `frontend/dist/`, and `results/*/trackeval/`.*

```text
TrackGuard AI 2.0/
├── backend/
│   ├── app/
│   │   ├── __init__.py (41 B)
│   │   ├── job_manager.py (5918 B)
│   │   └── main.py (8005 B)
│   └── Dockerfile (1104 B)
├── docs/
│   ├── advanced_identity_improvement_report.md (17694 B)
│   ├── architecture_and_compliance.md (8051 B)
│   ├── final_candidate_heldout_validation.md (8400 B)
│   ├── final_readiness_report.md (6094 B)
│   ├── FINAL_VERIFICATION_REPORT.md (9026 B)
│   ├── scaling_answers.md (7156 B)
│   ├── v1_vs_v2_comparison.md (7819 B)
│   └── walkthrough_script.md (6041 B)
├── evidence/
│   ├── id_switch_examples/
│   │   ├── case1_mot17_04_gt85_id19_to_31.png (1.26 MB)
│   │   ├── case2_mot17_11_gt14_id10_to_24.png (1.35 MB)
│   │   └── case3_mot17_05_gt36_id22_to_24.png (919946 B)
│   └── id_switch_summary.md (8888 B)
├── experiments/
│   └── sequence_split.md (2448 B)
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── TrajectoryViewer.tsx (3324 B)
│   │   ├── App.tsx (15509 B)
│   │   ├── index.css (6695 B)
│   │   ├── main.tsx (246 B)
│   │   ├── types.ts (1387 B)
│   │   └── vite-env.d.ts (39 B)
│   ├── Dockerfile (328 B)
│   ├── index.html (351 B)
│   ├── nginx.conf (155 B)
│   ├── package-lock.json (60408 B)
│   ├── package.json (507 B)
│   ├── tsconfig.json (425 B)
│   └── vite.config.ts (329 B)
├── gateway/
│   ├── Dockerfile (83 B)
│   └── nginx.conf (992 B)
├── results/
│   ├── heldout_guard_c3_unlim/
│   │   ├── heldout_results.json (8636 B)
│   │   ├── REPORT.md (5329 B)
│   │   └── run_heldout_eval.py (8543 B)
│   ├── id_switches/
│   │   ├── analysis.md (5438 B)
│   │   ├── switch_1_mot17_02_crossing.png (1.37 MB)
│   │   ├── switch_2_mot17_05_camera_drift.png (798762 B)
│   │   └── switch_3_mot17_11_long_occlusion.png (1.46 MB)
│   ├── low_conf_experiment/
│   │   ├── low_conf_ablation.json (42820 B)
│   │   ├── REPORT.md (10168 B)
│   │   └── run_low_conf_ablation.py (7774 B)
│   ├── low_conf_guard_ablation/
│   │   ├── guard_ablation.json (31052 B)
│   │   ├── REPORT.md (9135 B)
│   │   └── run_guard_ablation.py (8191 B)
│   ├── low_conf_iou_ablation/
│   │   ├── diagnostics/
│   │   │   ├── clip_mot17_05_gt34_36_f303_336.mp4 (2.21 MB)
│   │   │   ├── clip_mot17_09_gt11_14_f445_475.mp4 (2.20 MB)
│   │   │   ├── clip_mot17_10_track28_gt7_f228_310.mp4 (5.02 MB)
│   │   │   ├── DIAGNOSTIC_REPORT.md (8478 B)
│   │   │   ├── panel_1_mot17_05_gt34_36.png (2.59 MB)
│   │   │   ├── panel_2_mot17_09_gt11_14.png (2.51 MB)
│   │   │   ├── panel_3_mot17_10_track28_gt7.png (2.85 MB)
│   │   │   ├── panel_4_mot17_10_gt41_crossing.png (2.13 MB)
│   │   │   └── panel_5_mot17_10_gt72_lowconf.png (2.14 MB)
│   │   ├── generate_diagnostics.py (11035 B)
│   │   ├── iou_ablation.json (20454 B)
│   │   ├── REPORT.md (7142 B)
│   │   └── run_iou_ablation.py (8008 B)
│   ├── v2/
│   │   ├── dev_p1_p4_validation/
│   │   │   └── dev_orig_vs_p1_p4.json (11771 B)
│   │   ├── heldout_1_0_vs_2_0/
│   │   │   └── heldout_1_0_vs_2_0.json (8742 B)
│   │   ├── step_a_cmc/
│   │   │   └── step_a_cmc.json (9564 B)
│   │   ├── step_bd_lifecycle/
│   │   │   └── step_bd_lifecycle.json (23711 B)
│   │   ├── step_c_and_combined/
│   │   │   └── step_c_and_combined.json (30592 B)
│   │   ├── adv_identity_ablation.json (98737 B)
│   │   ├── eval_common.py (7065 B)
│   │   ├── final_candidate_heldout_validation.json (10148 B)
│   │   └── TRACKGUARD_2_0_REPORT.md (9505 B)
│   ├── mot17_comparison_chart.png (110787 B)
│   ├── test_comparison.json (3611 B)
│   ├── tuning_baseline.json (1977 B)
│   └── tuning_comparison.json (3628 B)
├── samples/
│   ├── invalid_not_a_video.txt (90 B)
│   ├── mot17_05_moving_8s.mp4 (4.01 MB)
│   └── README.md (395 B)
├── scripts/
│   ├── analyze_id_switches.py (8210 B)
│   ├── download_mot17.py (2864 B)
│   ├── evaluate_mot17.py (3479 B)
│   ├── extract_id_switch_evidence.py (5914 B)
│   ├── inspect_mot17.py (1615 B)
│   ├── plot_results.py (4778 B)
│   └── tune_on_split.py (2749 B)
├── tests/
│   ├── test_api_and_video.py (6744 B)
│   ├── test_cmc.py (4177 B)
│   ├── test_low_conf_association.py (6043 B)
│   ├── test_low_conf_guard.py (8113 B)
│   ├── test_tracker.py (6166 B)
│   └── test_v2_improvements.py (22573 B)
├── trackguard/
│   ├── detector/
│   │   ├── __init__.py (59 B)
│   │   └── yolox_onnx.py (6671 B)
│   ├── eval/
│   │   ├── __init__.py (63 B)
│   │   └── mot17.py (9734 B)
│   ├── tracker/
│   │   ├── __init__.py (136 B)
│   │   ├── appearance.py (5142 B)
│   │   ├── association.py (12475 B)
│   │   ├── cmc.py (13233 B)
│   │   ├── geometry.py (4637 B)
│   │   ├── kalman.py (5914 B)
│   │   ├── track.py (7250 B)
│   │   └── tracker.py (21120 B)
│   ├── video/
│   │   ├── __init__.py (63 B)
│   │   └── processor.py (10862 B)
│   ├── __init__.py (112 B)
│   └── config.py (7486 B)
├── .git (68 B)
├── .gitignore (567 B)
├── docker-compose.yml (921 B)
├── WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md (23903 B)
├── pyproject.toml (239 B)
├── README.md (42065 B)
├── requirements-dev.txt (70 B)
└── requirements.txt (173 B)
```

---

## 4. Core Source Code

Complete verbatim implementations from `D:\Documents\TrackGuard AI 2.0`:

### 4.1 `trackguard/config.py` (Tracker Configuration)

**File:** `trackguard/config.py`

```python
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
    def v2_video(cls) -> "TrackerConfig":
        """TrackGuard AI 2.0 video-upload preset (Original 2.0 + P1 guarded low-conf + P4 duplicate suppression)."""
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
    def v2_candidate(cls) -> "TrackerConfig":
        """Isolated dev-verified TrackGuard 2.0 candidate adding Stage-1a appearance hijack veto (0.65)."""
        base = cls.v2()
        return replace(
            base,
            association=replace(base.association, stage1a_refuse_thresh=0.65),
        )
```

### 4.2 `trackguard/tracker/geometry.py` (Bounding-Box Geometry & Distance Matrices)

**File:** `trackguard/tracker/geometry.py`

```python
"""Bounding-box geometry utilities and vectorized pairwise similarity metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection in a video frame."""

    bbox_tlwh: np.ndarray  # [x_top_left, y_top_left, width, height]
    confidence: float
    class_id: int = 0

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return tlwh_to_xyxy(self.bbox_tlwh)

    @property
    def bbox_cxcywh(self) -> np.ndarray:
        return tlwh_to_cxcywh(self.bbox_tlwh)


def tlwh_to_xyxy(tlwh: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] -> [x1, y1, x2, y2]."""
    arr = np.asarray(tlwh, dtype=np.float64)
    out = arr.copy()
    out[..., 2] = arr[..., 0] + arr[..., 2]
    out[..., 3] = arr[..., 1] + arr[..., 3]
    return out


def xyxy_to_tlwh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] -> [x, y, w, h]."""
    arr = np.asarray(xyxy, dtype=np.float64)
    out = arr.copy()
    out[..., 2] = np.maximum(0.0, arr[..., 2] - arr[..., 0])
    out[..., 3] = np.maximum(0.0, arr[..., 3] - arr[..., 1])
    return out


def tlwh_to_cxcywh(tlwh: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] -> [cx, cy, w, h]."""
    arr = np.asarray(tlwh, dtype=np.float64)
    out = arr.copy()
    out[..., 0] = arr[..., 0] + 0.5 * arr[..., 2]
    out[..., 1] = arr[..., 1] + 0.5 * arr[..., 3]
    return out


def cxcywh_to_tlwh(cxcywh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] -> [x, y, w, h]."""
    arr = np.asarray(cxcywh, dtype=np.float64)
    out = arr.copy()
    out[..., 0] = arr[..., 0] - 0.5 * arr[..., 2]
    out[..., 1] = arr[..., 1] - 0.5 * arr[..., 3]
    return out


def cxcywh_to_xyxy(cxcywh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h] -> [x1, y1, x2, y2]."""
    return tlwh_to_xyxy(cxcywh_to_tlwh(cxcywh))


def compute_iou_matrix(boxes_a_xyxy: np.ndarray, boxes_b_xyxy: np.ndarray) -> np.ndarray:
    """Compute pairwise Intersection-over-Union matrix of shape (N, M)."""
    n = boxes_a_xyxy.shape[0]
    m = boxes_b_xyxy.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    a = boxes_a_xyxy[:, None, :]  # (N, 1, 4)
    b = boxes_b_xyxy[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])

    union = area_a + area_b - inter_area
    return np.where(union > 1e-9, inter_area / np.maximum(union, 1e-9), 0.0)


def compute_normalized_center_distance_matrix(
    boxes_a_cxcywh: np.ndarray, boxes_b_cxcywh: np.ndarray
) -> np.ndarray:
    """Compute Euclidean center distance normalized by track diagonal sqrt(w^2 + h^2)."""
    n = boxes_a_cxcywh.shape[0]
    m = boxes_b_cxcywh.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    dx = boxes_a_cxcywh[:, None, 0] - boxes_b_cxcywh[None, :, 0]
    dy = boxes_a_cxcywh[:, None, 1] - boxes_b_cxcywh[None, :, 1]
    dist = np.hypot(dx, dy)

    diag_a = np.hypot(
        np.maximum(boxes_a_cxcywh[:, None, 2], 1.0),
        np.maximum(boxes_a_cxcywh[:, None, 3], 1.0),
    )
    return dist / diag_a


def compute_scale_ratio_matrix(
    boxes_a_cxcywh: np.ndarray, boxes_b_cxcywh: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric scale diff (0..1) and max aspect/size ratio for gating."""
    n = boxes_a_cxcywh.shape[0]
    m = boxes_b_cxcywh.shape[0]
    if n == 0 or m == 0:
        empty = np.zeros((n, m), dtype=np.float64)
        return empty, empty

    wa = np.maximum(boxes_a_cxcywh[:, None, 2], 1.0)
    ha = np.maximum(boxes_a_cxcywh[:, None, 3], 1.0)
    wb = np.maximum(boxes_b_cxcywh[None, :, 2], 1.0)
    hb = np.maximum(boxes_b_cxcywh[None, :, 3], 1.0)

    rw = np.maximum(wa / wb, wb / wa)
    rh = np.maximum(ha / hb, hb / ha)
    max_ratio = np.maximum(rw, rh)

    # Normalized bounded scale penalty in [0, 1)
    scale_cost = 1.0 - 0.5 * (np.minimum(wa, wb) / np.maximum(wa, wb) + np.minimum(ha, hb) / np.maximum(ha, hb))
    return scale_cost, max_ratio
```

### 4.3 `trackguard/tracker/kalman.py` (8-State Linear Kalman Filter (Joseph Covariance Update))

**File:** `trackguard/tracker/kalman.py`

```python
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

    def project(
        self, mean: np.ndarray, cov: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project state distribution to measurement space [cx, cy, w, h]."""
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
        proj_mean = self._H @ mean
        proj_cov = self._H @ cov @ self._H.T + r
        return proj_mean, proj_cov

    def update(
        self, mean: np.ndarray, cov: np.ndarray, measurement_cxcywh: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform Kalman measurement update using Joseph form for stability."""
        proj_mean, proj_cov = self.project(mean, cov)
        # Solve S * K^T = H * P  =>  K = P * H^T * S^{-1}
        kalman_gain = np.linalg.solve(proj_cov, self._H @ cov).T
        innovation = measurement_cxcywh - proj_mean

        updated_mean = mean + kalman_gain @ innovation
        updated_mean[2] = max(updated_mean[2], 4.0)
        updated_mean[3] = max(updated_mean[3], 4.0)

        i_kh = np.eye(8, dtype=np.float64) - kalman_gain @ self._H
        w = max(float(mean[2]), 1.0)
        h = max(float(mean[3]), 1.0)
        r = np.diag(
            np.square(
                [
                    max(self.cfg.std_weight_meas * w, self.cfg.min_meas_std),
                    max(self.cfg.std_weight_meas * h, self.cfg.min_meas_std),
                    max(self.cfg.std_weight_meas * w, self.cfg.min_meas_std),
                    max(self.cfg.std_weight_meas * h, self.cfg.min_meas_std),
                ]
            )
        )
        updated_cov = i_kh @ cov @ i_kh.T + kalman_gain @ r @ kalman_gain.T
        # Enforce symmetry
        updated_cov = 0.5 * (updated_cov + updated_cov.T)
        return updated_mean, updated_cov
```

### 4.4 `trackguard/tracker/association.py` (Custom Association Cost, Gating, Hungarian & Stage-1b Re-ID)

**File:** `trackguard/tracker/association.py`

```python
"""Custom detection-to-track association cost calculation, gating, and Hungarian solver."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.config import AssociationConfig
from trackguard.tracker.appearance import compute_appearance_similarity_matrix
from trackguard.tracker.geometry import (
    Detection,
    compute_iou_matrix,
    compute_normalized_center_distance_matrix,
    compute_scale_ratio_matrix,
    cxcywh_to_xyxy,
)
from trackguard.tracker.track import Track

INVALID_COST = 1e6


@dataclass(frozen=True)
class MatchRecord:
    """Details of a single accepted track-detection assignment."""

    track_idx: int
    det_idx: int
    cost: float
    iou: float
    norm_center_dist: float
    scale_ratio: float


@dataclass
class AssociationResult:
    """Output of custom association step."""

    matches: list[MatchRecord] = field(default_factory=list)
    unmatched_track_indices: list[int] = field(default_factory=list)
    unmatched_det_indices: list[int] = field(default_factory=list)
    cost_matrix: np.ndarray | None = None
    iou_matrix: np.ndarray | None = None
    dist_matrix: np.ndarray | None = None


def build_cost_matrix(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    min_iou_override: float | None = None,
    strict_iou_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute composite cost matrix and gating mask for tracks vs detections.

    Cost formula:
        C[i, j] = w_iou * (1 - IoU[i, j])
                + w_dist * min(d[i, j] / d_gate, 1.0)
                + w_scale * scale_cost[i, j]

    Returns:
        (gated_cost_matrix, raw_cost_matrix, iou_matrix, dist_matrix, scale_ratio_matrix)
    """
    n = len(tracks)
    m = len(detections)
    if n == 0 or m == 0:
        empty = np.zeros((n, m), dtype=np.float64)
        return empty, empty, empty, empty, empty

    track_cxcywh = np.stack([t.predicted_cxcywh for t in tracks], axis=0)
    track_xyxy = cxcywh_to_xyxy(track_cxcywh)

    det_cxcywh = np.stack([d.bbox_cxcywh for d in detections], axis=0)
    det_xyxy = np.stack([d.bbox_xyxy for d in detections], axis=0)

    iou_mat = compute_iou_matrix(track_xyxy, det_xyxy)
    dist_mat = compute_normalized_center_distance_matrix(track_cxcywh, det_cxcywh)
    scale_cost_mat, scale_ratio_mat = compute_scale_ratio_matrix(track_cxcywh, det_cxcywh)

    d_gate = max(config.max_center_dist_gate, 1e-6)
    norm_dist_term = np.minimum(dist_mat / d_gate, 1.0)

    raw_cost = (
        config.iou_weight * (1.0 - iou_mat)
        + config.center_dist_weight * norm_dist_term
        + config.scale_weight * scale_cost_mat
    )

    # Hard geometric gating:
    # A pairing is admissible only if scale is compatible AND either IoU meets the gate
    # (within max center distance) or, when strict_iou_only is False, centers are very close.
    min_iou = config.min_iou_gate if min_iou_override is None else min_iou_override
    scale_ok = scale_ratio_mat <= config.max_scale_ratio_gate
    iou_ok = (iou_mat >= min_iou) & (dist_mat <= config.max_center_dist_gate)
    near_center_ok = False if strict_iou_only else (dist_mat <= (0.5 * config.max_center_dist_gate))
    cost_ok = raw_cost <= config.max_cost_gate

    valid_mask = scale_ok & (iou_ok | near_center_ok) & cost_ok
    gated_cost = np.where(valid_mask, raw_cost, INVALID_COST)
    return gated_cost, raw_cost, iou_mat, dist_mat, scale_ratio_mat


def associate_tracks_to_detections(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    min_iou_override: float | None = None,
    strict_iou_only: bool = False,
    det_hists: list[np.ndarray | None] | None = None,
) -> AssociationResult:
    """Solve optimal one-to-one assignment with custom gating + Hungarian algorithm."""
    n = len(tracks)
    m = len(detections)

    if n == 0 or m == 0:
        return AssociationResult(
            matches=[],
            unmatched_track_indices=list(range(n)),
            unmatched_det_indices=list(range(m)),
        )

    gated_cost, _, iou_mat, dist_mat, scale_ratio_mat = build_cost_matrix(
        tracks,
        detections,
        config,
        min_iou_override=min_iou_override,
        strict_iou_only=strict_iou_only,
    )

    if (
        config.enable_appearance
        and det_hists is not None
        and config.stage1a_refuse_thresh > 0.0
    ):
        t_hists = [t.appearance_hist for t in tracks]
        sim_mat, valid_sim = compute_appearance_similarity_matrix(t_hists, det_hists)
        veto = valid_sim & (sim_mat < config.stage1a_refuse_thresh)
        gated_cost = np.where(veto, INVALID_COST, gated_cost)

    row_ind, col_ind = linear_sum_assignment(gated_cost)

    matches: list[MatchRecord] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        cost_val = float(gated_cost[r, c])
        if cost_val >= INVALID_COST * 0.5 or cost_val > config.max_cost_gate:
            continue
        matches.append(
            MatchRecord(
                track_idx=r,
                det_idx=c,
                cost=cost_val,
                iou=float(iou_mat[r, c]),
                norm_center_dist=float(dist_mat[r, c]),
                scale_ratio=float(scale_ratio_mat[r, c]),
            )
        )
        matched_tracks.add(r)
        matched_dets.add(c)

    unmatched_tracks = [i for i in range(n) if i not in matched_tracks]
    unmatched_dets = [j for j in range(m) if j not in matched_dets]

    return AssociationResult(
        matches=matches,
        unmatched_track_indices=unmatched_tracks,
        unmatched_det_indices=unmatched_dets,
        cost_matrix=gated_cost,
        iou_matrix=iou_mat,
        dist_matrix=dist_mat,
    )


def associate_lost_tracks(
    tracks: list[Track],
    detections: list[Detection],
    config: AssociationConfig,
    det_hists: list[np.ndarray | None] | None = None,
) -> AssociationResult:
    """Associate coasting/lost confirmed tracks using geometry + HSV appearance gating.

    Pass A: Geometric assignment (`build_cost_matrix`) with appearance veto (`sim >= refuse_thresh`).
    Pass B: Wide-radius re-ID for remaining tracks/dets where `sim >= accept_thresh` and
            center distance <= growing body-height reach with tight height-ratio consistency.
    """
    n = len(tracks)
    m = len(detections)
    if n == 0 or m == 0:
        return AssociationResult(
            matches=[],
            unmatched_track_indices=list(range(n)),
            unmatched_det_indices=list(range(m)),
        )

    gated_cost, _, iou_mat, dist_mat, scale_ratio_mat = build_cost_matrix(
        tracks, detections, config
    )

    sim_mat = np.ones((n, m), dtype=np.float64)
    valid_sim = np.zeros((n, m), dtype=bool)
    if config.enable_appearance and det_hists is not None:
        t_hists = [t.appearance_hist for t in tracks]
        sim_mat, valid_sim = compute_appearance_similarity_matrix(t_hists, det_hists)
        if config.appearance_recency_sec > 0.0:
            t_lost_sec = np.array(
                [max(t.lost_seconds, t.time_since_update / 30.0) for t in tracks],
                dtype=np.float64,
            )[:, None]
            relaxed_mask = (t_lost_sec <= config.appearance_recency_sec) & (
                iou_mat >= config.appearance_strong_iou_gate
            )
            relaxed_floor = min(
                config.appearance_refuse_thresh, config.appearance_strong_iou_refuse_thresh
            )
            eff_refuse = np.where(relaxed_mask, relaxed_floor, config.appearance_refuse_thresh)
        else:
            eff_refuse = config.appearance_refuse_thresh
        veto = valid_sim & (sim_mat < eff_refuse)
        gated_cost = np.where(veto, INVALID_COST, gated_cost)
        if config.appearance_pass_a_weight > 0.0:
            valid_entry = gated_cost < INVALID_COST * 0.5
            app_pen = np.where(
                valid_sim, config.appearance_pass_a_weight * (1.0 - sim_mat), 0.0
            )
            gated_cost = np.where(
                valid_entry,
                np.minimum(gated_cost + app_pen, config.max_cost_gate),
                gated_cost,
            )

    row_ind, col_ind = linear_sum_assignment(gated_cost)
    matches: list[MatchRecord] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        cost_val = float(gated_cost[r, c])
        if cost_val >= INVALID_COST * 0.5 or cost_val > config.max_cost_gate:
            continue
        matches.append(
            MatchRecord(
                track_idx=r,
                det_idx=c,
                cost=cost_val,
                iou=float(iou_mat[r, c]),
                norm_center_dist=float(dist_mat[r, c]),
                scale_ratio=float(scale_ratio_mat[r, c]),
            )
        )
        matched_tracks.add(r)
        matched_dets.add(c)

    # Pass B: Wide-radius appearance rescue for lost targets beyond normal IoU/distance gates
    rem_t = [i for i in range(n) if i not in matched_tracks]
    rem_d = [j for j in range(m) if j not in matched_dets]
    if config.enable_appearance and det_hists is not None and rem_t and rem_d:
        t_boxes = np.stack([tracks[i].predicted_cxcywh for i in rem_t], axis=0)
        d_boxes = np.stack([detections[j].bbox_cxcywh for j in rem_d], axis=0)
        t_h = np.maximum(t_boxes[:, 3], 4.0)
        d_h = np.maximum(d_boxes[:, 3], 4.0)

        gap = t_boxes[:, None, :2] - d_boxes[None, :, :2]
        dist_h = np.linalg.norm(gap, axis=2) / t_h[:, None]
        h_ratio = np.maximum(t_h[:, None] / d_h[None, :], d_h[None, :] / t_h[:, None])
        lost_s = np.array(
            [max(tracks[i].lost_seconds, tracks[i].time_since_update / 30.0) for i in rem_t],
            dtype=np.float64,
        )
        reach = np.minimum(0.5 + 0.5 * lost_s, config.appearance_max_reid_dist_heights)

        sub_sim = sim_mat[np.ix_(rem_t, rem_d)]
        sub_valid = valid_sim[np.ix_(rem_t, rem_d)]
        allowed = (
            sub_valid
            & (sub_sim >= config.appearance_accept_thresh)
            & (dist_h <= reach[:, None])
            & (h_ratio <= config.appearance_max_scale_ratio)
        )
        if np.any(allowed):
            if config.appearance_far_abs_dist:
                d_norm = dist_h / max(config.appearance_max_reid_dist_heights, 1e-3)
            else:
                d_norm = dist_h / np.maximum(reach[:, None], 1e-3)
            age_term = (
                config.appearance_far_age_weight * np.minimum(lost_s[:, None] / 4.0, 1.0)
                if config.appearance_far_age_weight > 0.0
                else 0.0
            )
            far_cost = np.where(
                allowed,
                (1.0 - sub_sim) + config.appearance_far_dist_weight * d_norm + age_term,
                INVALID_COST,
            )
            r_far, c_far = linear_sum_assignment(far_cost)
            for rr, cc in zip(r_far.tolist(), c_far.tolist()):
                if far_cost[rr, cc] >= INVALID_COST * 0.5:
                    continue
                ti = rem_t[rr]
                dj = rem_d[cc]
                matches.append(
                    MatchRecord(
                        track_idx=ti,
                        det_idx=dj,
                        cost=float(far_cost[rr, cc]),
                        iou=float(iou_mat[ti, dj]),
                        norm_center_dist=float(dist_mat[ti, dj]),
                        scale_ratio=float(scale_ratio_mat[ti, dj]),
                    )
                )
                matched_tracks.add(ti)
                matched_dets.add(dj)

    return AssociationResult(
        matches=matches,
        unmatched_track_indices=[i for i in range(n) if i not in matched_tracks],
        unmatched_det_indices=[j for j in range(m) if j not in matched_dets],
        cost_matrix=gated_cost,
        iou_matrix=iou_mat,
        dist_matrix=dist_mat,
    )
```

### 4.5 `trackguard/tracker/cmc.py` (Camera Motion Compensation (Fast Optical Flow + RANSAC))

**File:** `trackguard/tracker/cmc.py`

```python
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
```

### 4.6 `trackguard/tracker/appearance.py` (Dual-Region 72-D HSV Clothing-Colour Descriptor)

**File:** `trackguard/tracker/appearance.py`

```python
"""Lightweight dual-region HSV clothing-colour appearance descriptor for lost-track re-ID."""

from __future__ import annotations

import math

import cv2
import numpy as np

# Vertical splits (fraction of bounding-box height): torso & legs, excluding head/feet
BODY_PARTS: tuple[tuple[float, float], ...] = ((0.15, 0.50), (0.50, 0.90))
SIDE_MARGIN_FRAC: float = 0.20  # Trim 20% left/right to focus on central clothing, less background

HUE_BINS: int = 8
SAT_BINS: int = 4
VAL_BINS: int = 4
PART_DIM: int = HUE_BINS * SAT_BINS + VAL_BINS  # 36 dims per body part -> 72 total


def _part_histogram(crop_hsv: np.ndarray, v_weight: float) -> np.ndarray:
    """Compute L1-normalized [H*S, V] histogram for one HSV crop."""
    hs_dim = HUE_BINS * SAT_BINS
    if crop_hsv.size == 0 or crop_hsv.shape[0] < 2 or crop_hsv.shape[1] < 2:
        out = np.empty(PART_DIM, dtype=np.float32)
        out[:hs_dim] = (1.0 - v_weight) / hs_dim
        out[hs_dim:] = v_weight / VAL_BINS
        return out

    hs = cv2.calcHist(
        [crop_hsv], [0, 1], None, [HUE_BINS, SAT_BINS], [0, 180, 0, 256]
    ).ravel().astype(np.float32)
    hs_sum = float(hs.sum())
    if hs_sum > 0:
        hs /= hs_sum
    else:
        hs.fill(1.0 / hs_dim)

    val = cv2.calcHist([crop_hsv], [2], None, [VAL_BINS], [0, 256]).ravel().astype(np.float32)
    val_sum = float(val.sum())
    if val_sum > 0:
        val /= val_sum
    else:
        val.fill(1.0 / VAL_BINS)

    w_v = float(np.clip(v_weight, 0.0, 0.5))
    w_hs = 1.0 - w_v
    return np.concatenate([hs * w_hs, val * w_v]).astype(np.float32)


def extract_clothing_histograms(
    frame_bgr: np.ndarray | None,
    boxes_tlwh: list[np.ndarray],
    coord_scale: tuple[float, float] = (1.0, 1.0),
    v_weight: float = 0.15,
) -> list[np.ndarray | None]:
    """Extract unit-L2 Bhattacharyya HSV embeddings (upper + lower body) for each box.

    Returns a list of None if `frame_bgr` is unavailable.
    """
    if frame_bgr is None or frame_bgr.size == 0 or not boxes_tlwh:
        return [None] * len(boxes_tlwh)

    fh, fw = frame_bgr.shape[:2]
    sx = max(float(coord_scale[0]), 1e-6)
    sy = max(float(coord_scale[1]), 1e-6)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    embeddings: list[np.ndarray | None] = []
    for box in boxes_tlwh:
        bx, by, bw, bh = [float(v) for v in box]
        x1 = bx / sx
        y1 = by / sy
        w = bw / sx
        h = bh / sy

        cx1 = max(0, int(math.floor(x1 + SIDE_MARGIN_FRAC * w)))
        cx2 = min(fw, int(math.ceil(x1 + (1.0 - SIDE_MARGIN_FRAC) * w)))
        parts: list[np.ndarray] = []
        for top_f, bot_f in BODY_PARTS:
            ry1 = max(0, int(math.floor(y1 + top_f * h)))
            ry2 = min(fh, int(math.ceil(y1 + bot_f * h)))
            if cx2 > cx1 and ry2 > ry1:
                crop = hsv[ry1:ry2, cx1:cx2]
            else:
                crop = np.empty((0, 0, 3), dtype=np.uint8)
            parts.append(_part_histogram(crop, v_weight=v_weight))

        raw = np.concatenate(parts) / float(len(BODY_PARTS))
        # Sqrt turns dot product into exact Bhattacharyya coefficient in [0, 1]
        emb = np.sqrt(np.maximum(raw, 0.0)).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb /= norm
        embeddings.append(emb)
    return embeddings


def blend_appearance(
    prev_hist: np.ndarray | None,
    new_hist: np.ndarray | None,
    alpha: float = 0.10,
) -> np.ndarray | None:
    """EMA update with explicit L2 renormalization so self-similarity remains 1.0."""
    if new_hist is None:
        return prev_hist
    if prev_hist is None:
        return new_hist.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - a) * prev_hist + a * new_hist
    norm = float(np.linalg.norm(blended))
    if norm > 1e-8:
        blended /= norm
    return blended.astype(np.float32)


def compute_appearance_similarity_matrix(
    track_hists: list[np.ndarray | None],
    det_hists: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (similarity_matrix [N, M], valid_mask [N, M]) via Bhattacharyya dot product."""
    n = len(track_hists)
    m = len(det_hists)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64), np.zeros((n, m), dtype=bool)

    sim = np.ones((n, m), dtype=np.float64)
    valid = np.zeros((n, m), dtype=bool)

    t_valid_idx = [i for i, h in enumerate(track_hists) if h is not None]
    d_valid_idx = [j for j, h in enumerate(det_hists) if h is not None]
    if not t_valid_idx or not d_valid_idx:
        return sim, valid

    t_mat = np.stack([track_hists[i] for i in t_valid_idx], axis=0).astype(np.float64)
    d_mat = np.stack([det_hists[j] for j in d_valid_idx], axis=0).astype(np.float64)
    dots = np.clip(t_mat @ d_mat.T, 0.0, 1.0)

    for ii, i in enumerate(t_valid_idx):
        for jj, j in enumerate(d_valid_idx):
            sim[i, j] = float(dots[ii, jj])
            valid[i, j] = True
    return sim, valid
```

### 4.7 `trackguard/tracker/track.py` (Track Representation & Lifecycle Management)

**File:** `trackguard/tracker/track.py`

```python
"""Track state representation and lifecycle management."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from trackguard.config import LifecycleConfig
from trackguard.tracker.appearance import blend_appearance
from trackguard.tracker.geometry import Detection, cxcywh_to_tlwh
from trackguard.tracker.kalman import BoxKalmanFilter


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DELETED = "deleted"


@dataclass
class TrackHistoryPoint:
    """Single observed or predicted state in a track's trajectory."""

    frame_idx: int
    bbox_tlwh: list[float]
    predicted_tlwh: list[float]
    confidence: float
    matched: bool


@dataclass
class Track:
    """Single tracked object with Kalman state, lifecycle counters, and history."""

    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    first_frame: int
    last_frame: int
    confidence: float
    class_id: int = 0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    lost_seconds: float = 0.0
    consecutive_low_conf_updates: int = 0
    appearance_hist: np.ndarray | None = None
    state: TrackState = TrackState.TENTATIVE
    confirmed_at_frame: int | None = None
    history: list[TrackHistoryPoint] = field(default_factory=list)
    _last_predicted_cxcywh: np.ndarray = field(init=False)
    _last_dt_sec: float = field(default=1.0 / 30.0, init=False)

    def __post_init__(self) -> None:
        self._last_predicted_cxcywh = self.mean[:4].copy()

    @property
    def predicted_cxcywh(self) -> np.ndarray:
        return self.mean[:4].copy()

    @property
    def bbox_tlwh(self) -> np.ndarray:
        return cxcywh_to_tlwh(self.mean[:4])

    @property
    def is_confirmed(self) -> bool:
        return self.state == TrackState.CONFIRMED

    @property
    def is_deleted(self) -> bool:
        return self.state == TrackState.DELETED

    def predict(
        self,
        kf: BoxKalmanFilter,
        dt: float = 1.0,
        frame_dt_sec: float | None = None,
    ) -> None:
        """Advance Kalman state by dt frames."""
        self.mean, self.cov = kf.predict(self.mean, self.cov, dt=dt)
        self.age += 1
        self.time_since_update += 1
        dt_sec = float(frame_dt_sec) if frame_dt_sec is not None else (float(dt) / 30.0)
        self._last_dt_sec = max(dt_sec, 0.0)
        self.lost_seconds += dt_sec
        self._last_predicted_cxcywh = self.mean[:4].copy()

    def apply_camera_motion(self, affine_2x3: np.ndarray) -> None:
        """Warp predicted position, scale, and velocity using 2x3 affine matrix."""
        a = affine_2x3[:, :2]  # 2x2 linear part (rotation + scale)
        t = affine_2x3[:, 2]   # 2D translation

        # Transform box center [cx, cy]
        cx_cy = self.mean[:2]
        self.mean[:2] = a @ cx_cy + t

        # Transform linear velocity [vx, vy] by linear part A (no translation)
        self.mean[4:6] = a @ self.mean[4:6]

        # Isotropic scale factor = sqrt(|det(A)|), clamped for safety
        det = abs(float(np.linalg.det(a)))
        scale = float(np.clip(np.sqrt(max(det, 1e-6)), 0.75, 1.35))
        self.mean[2] = max(4.0, self.mean[2] * scale)
        self.mean[3] = max(4.0, self.mean[3] * scale)
        self.mean[6] *= scale
        self.mean[7] *= scale

        # Propagate linear covariance transformation for position and velocity blocks
        r8 = np.eye(8, dtype=np.float64)
        r8[0:2, 0:2] = a
        r8[4:6, 4:6] = a
        r8[2, 2] = scale
        r8[3, 3] = scale
        r8[6, 6] = scale
        r8[7, 7] = scale
        self.cov = r8 @ self.cov @ r8.T
        self.cov = 0.5 * (self.cov + self.cov.T)

        self._last_predicted_cxcywh = self.mean[:4].copy()

    def update(
        self,
        kf: BoxKalmanFilter,
        detection: Detection,
        frame_idx: int,
        lifecycle_cfg: LifecycleConfig,
        is_low_conf: bool = False,
        reset_time_since_update: bool = True,
        det_hist: np.ndarray | None = None,
        appearance_ema_alpha: float = 0.10,
    ) -> None:
        """Update track state with matched detection and record history."""
        self.mean, self.cov = kf.update(self.mean, self.cov, detection.bbox_cxcywh)
        self.hits += 1
        if reset_time_since_update:
            self.time_since_update = 0
            self.lost_seconds = 0.0
        if is_low_conf:
            self.consecutive_low_conf_updates += 1
        else:
            self.consecutive_low_conf_updates = 0
        if det_hist is not None and not is_low_conf:
            self.appearance_hist = blend_appearance(
                self.appearance_hist, det_hist, alpha=appearance_ema_alpha
            )
        self.last_frame = frame_idx
        self.confidence = float(detection.confidence)

        if (
            self.state == TrackState.TENTATIVE
            and self.hits >= lifecycle_cfg.min_hits_to_confirm
        ):
            self.state = TrackState.CONFIRMED
            self.confirmed_at_frame = frame_idx

        pred_tlwh = cxcywh_to_tlwh(self._last_predicted_cxcywh).tolist()
        obs_tlwh = detection.bbox_tlwh.tolist()
        self.history.append(
            TrackHistoryPoint(
                frame_idx=frame_idx,
                bbox_tlwh=[round(float(v), 2) for v in obs_tlwh],
                predicted_tlwh=[round(float(v), 2) for v in pred_tlwh],
                confidence=round(float(detection.confidence), 4),
                matched=True,
            )
        )

    def mark_missed(
        self, lifecycle_cfg: LifecycleConfig, frame_dt_sec: float | None = None
    ) -> None:
        """Handle missed detection, freeze/damp velocity cleanly, and age out expired tracks."""
        if lifecycle_cfg.freeze_size_on_miss:
            self.mean[6] = 0.0
            self.mean[7] = 0.0
        if (
            self.state == TrackState.CONFIRMED
            and lifecycle_cfg.velocity_damp_tau_sec is not None
            and lifecycle_cfg.velocity_damp_tau_sec > 0.0
        ):
            grace = float(lifecycle_cfg.velocity_damp_after_sec or 0.0)
            if self.lost_seconds > grace:
                dt_sec = float(frame_dt_sec) if frame_dt_sec is not None else self._last_dt_sec
                decay = math.exp(-max(dt_sec, 0.0) / lifecycle_cfg.velocity_damp_tau_sec)
                self.mean[4] *= decay
                self.mean[5] *= decay
        if self.state == TrackState.TENTATIVE:
            if self.time_since_update > lifecycle_cfg.tentative_max_age:
                self.state = TrackState.DELETED
        elif self.state == TrackState.CONFIRMED:
            if (
                lifecycle_cfg.max_lost_seconds is not None
                and lifecycle_cfg.max_lost_seconds > 0.0
            ):
                if self.lost_seconds > lifecycle_cfg.max_lost_seconds + 1e-6:
                    self.state = TrackState.DELETED
            elif self.time_since_update > lifecycle_cfg.max_age:
                self.state = TrackState.DELETED
```

### 4.8 `trackguard/tracker/tracker.py` (Main Tracker Orchestrator)

**File:** `trackguard/tracker/tracker.py`

```python
"""Main TrackGuard multi-object tracker orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from trackguard.config import TrackerConfig
from trackguard.tracker.appearance import extract_clothing_histograms
from trackguard.tracker.association import (
    AssociationResult,
    associate_lost_tracks,
    associate_tracks_to_detections,
)
from trackguard.tracker.geometry import Detection, compute_iou_matrix, cxcywh_to_xyxy
from trackguard.tracker.kalman import BoxKalmanFilter
from trackguard.tracker.track import Track, TrackHistoryPoint, TrackState


class CameraMotionEstimatorProtocol(Protocol):
    """Protocol for pluggable camera motion compensation."""

    def estimate(
        self,
        frame: np.ndarray | None,
        foreground_boxes_tlwh: list[np.ndarray],
        coord_scale: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[np.ndarray, dict]: ...


@dataclass
class FrameDiagnostics:
    """Optional per-frame tracking diagnostics for evaluation and ID-switch debugging."""

    frame_idx: int
    num_detections: int
    num_active_tracks: int
    confirmed_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    tentative_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    low_conf_candidates: int = 0
    low_conf_matches: list[tuple[int, int, float, float]] = field(default_factory=list)
    low_conf_rejected: int = 0
    created_track_ids: list[int] = field(default_factory=list)
    deleted_track_ids: list[int] = field(default_factory=list)
    cmc_info: dict = field(default_factory=dict)


class TrackGuardTracker:
    """Motion-aware Multi-Object Tracker with optional Camera Motion Compensation."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        cmc_estimator: CameraMotionEstimatorProtocol | None = None,
    ) -> None:
        self.config = config or TrackerConfig()
        self.kf = BoxKalmanFilter(self.config.kalman)
        self.cmc_estimator = cmc_estimator
        self._next_id = 1
        self.tracks: list[Track] = []
        self.archive: dict[int, Track] = {}
        self.frame_diagnostics: list[FrameDiagnostics] = []
        self.low_conf_stats: dict[str, int] = {
            "candidates": 0,
            "matched": 0,
            "rejected": 0,
            "created_tracks": 0,
        }

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _create_track(
        self,
        detection: Detection,
        frame_idx: int,
        appearance_hist: np.ndarray | None = None,
    ) -> Track:
        mean, cov = self.kf.initiate(detection.bbox_cxcywh)
        tid = self._allocate_id()
        tlwh = [round(float(v), 2) for v in detection.bbox_tlwh.tolist()]
        track = Track(
            track_id=tid,
            mean=mean,
            cov=cov,
            first_frame=frame_idx,
            last_frame=frame_idx,
            confidence=float(detection.confidence),
            class_id=detection.class_id,
            hits=1,
            age=1,
            time_since_update=0,
            appearance_hist=appearance_hist.copy() if appearance_hist is not None else None,
            state=(
                TrackState.CONFIRMED
                if self.config.lifecycle.min_hits_to_confirm <= 1
                else TrackState.TENTATIVE
            ),
            confirmed_at_frame=(
                frame_idx if self.config.lifecycle.min_hits_to_confirm <= 1 else None
            ),
            history=[
                TrackHistoryPoint(
                    frame_idx=frame_idx,
                    bbox_tlwh=tlwh,
                    predicted_tlwh=tlwh,
                    confidence=round(float(detection.confidence), 4),
                    matched=True,
                )
            ],
        )
        self.archive[tid] = track
        return track

    def step(
        self,
        detections: list[Detection],
        frame_idx: int,
        frame: np.ndarray | None = None,
        dt: float = 1.0,
        coord_scale: tuple[float, float] = (1.0, 1.0),
        record_diagnostics: bool = False,
        frame_dt_sec: float | None = None,
    ) -> list[Track]:
        """Advance tracker by one frame and return currently confirmed active tracks.

        Args:
            detections: Raw detections for this frame (filtered by min_det_confidence).
            frame_idx: 1-based or 0-based frame index.
            frame: Optional BGR image frame used when CMC is enabled.
            dt: Elapsed time in nominal frame units (default 1.0).
            coord_scale: (seq_w / frame_w, seq_h / frame_h) scaling from image pixels to box coordinates.
            record_diagnostics: Whether to store per-frame matching diagnostics.
        """
        assoc_cfg = self.config.association
        valid_size_dets = [
            d for d in detections if d.bbox_tlwh[2] > 1.0 and d.bbox_tlwh[3] > 1.0
        ]
        filtered_dets = [
            d for d in valid_size_dets if d.confidence >= assoc_cfg.min_det_confidence
        ]
        low_dets = (
            [
                d
                for d in valid_size_dets
                if assoc_cfg.low_det_confidence <= d.confidence < assoc_cfg.min_det_confidence
            ]
            if assoc_cfg.enable_low_conf_pass
            else []
        )
        det_hists: list[np.ndarray | None] = (
            extract_clothing_histograms(
                frame,
                [d.bbox_tlwh for d in filtered_dets],
                coord_scale=coord_scale,
                v_weight=assoc_cfg.appearance_v_weight,
            )
            if assoc_cfg.enable_appearance
            else [None] * len(filtered_dets)
        )

        # 1. Kalman motion prediction for all active tracks
        for track in self.tracks:
            track.predict(self.kf, dt=dt, frame_dt_sec=frame_dt_sec)

        # 2. Optional Camera Motion Compensation (Version B)
        cmc_info: dict = {"enabled": False, "used_fallback": False}
        if self.config.cmc.enabled and self.cmc_estimator is not None:
            fg_boxes = [d.bbox_tlwh for d in filtered_dets]
            affine_2x3, cmc_info = self.cmc_estimator.estimate(
                frame=frame,
                foreground_boxes_tlwh=fg_boxes,
                coord_scale=coord_scale,
            )
            if not cmc_info.get("used_fallback", False):
                for track in self.tracks:
                    track.apply_camera_motion(affine_2x3)

        # 3. High-confidence association: confirmed tracks first, then tentative tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed]
        tentative_tracks = [t for t in self.tracks if not t.is_confirmed]

        diag = FrameDiagnostics(
            frame_idx=frame_idx,
            num_detections=len(filtered_dets),
            num_active_tracks=len(self.tracks),
            low_conf_candidates=len(low_dets),
            cmc_info=cmc_info,
        )

        unmatched_confirmed_tracks: list[Track] = []
        if assoc_cfg.confirmed_first:
            if assoc_cfg.enable_appearance or assoc_cfg.split_active_confirmed:
                # Stage 1a: active visible confirmed tracks (matched on previous frame) first
                active_conf = [t for t in confirmed_tracks if t.time_since_update <= 1]
                coasting_conf = [t for t in confirmed_tracks if t.time_since_update > 1]

                use_1a_app = assoc_cfg.enable_appearance and assoc_cfg.stage1a_refuse_thresh > 0.0
                res_act = associate_tracks_to_detections(
                    active_conf,
                    filtered_dets,
                    assoc_cfg,
                    det_hists=det_hists if use_1a_app else None,
                )
                for m in res_act.matches:
                    trk = active_conf[m.track_idx]
                    det = filtered_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[m.det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

                rem_idx_1a = res_act.unmatched_det_indices
                rem_dets_1a = [filtered_dets[j] for j in rem_idx_1a]
                rem_hists_1a = [det_hists[j] for j in rem_idx_1a]

                # Stage 1b: coasting/lost confirmed tracks with appearance veto & re-ID
                res_lost = associate_lost_tracks(
                    coasting_conf, rem_dets_1a, assoc_cfg, det_hists=rem_hists_1a
                )
                for m in res_lost.matches:
                    trk = coasting_conf[m.track_idx]
                    det = rem_dets_1a[m.det_idx]
                    orig_det_idx = rem_idx_1a[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[orig_det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, orig_det_idx, m.cost, m.iou))

                unmatched_confirmed_tracks = [
                    active_conf[i] for i in res_act.unmatched_track_indices
                ] + [
                    coasting_conf[i] for i in res_lost.unmatched_track_indices
                ]
                rem_after_conf_indices = [rem_idx_1a[j] for j in res_lost.unmatched_det_indices]
            else:
                res_conf = associate_tracks_to_detections(
                    confirmed_tracks, filtered_dets, assoc_cfg
                )
                for m in res_conf.matches:
                    trk = confirmed_tracks[m.track_idx]
                    det = filtered_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        det_hist=det_hists[m.det_idx],
                        appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                    )
                    if record_diagnostics:
                        diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

                unmatched_confirmed_tracks = [
                    confirmed_tracks[t_idx] for t_idx in res_conf.unmatched_track_indices
                ]
                rem_after_conf_indices = res_conf.unmatched_det_indices

            rem_dets = [filtered_dets[j] for j in rem_after_conf_indices]
            res_tent = associate_tracks_to_detections(
                tentative_tracks, rem_dets, assoc_cfg
            )
            for m in res_tent.matches:
                trk = tentative_tracks[m.track_idx]
                det = rem_dets[m.det_idx]
                orig_det_idx = rem_after_conf_indices[m.det_idx]
                trk.update(
                    self.kf,
                    det,
                    frame_idx,
                    self.config.lifecycle,
                    det_hist=det_hists[orig_det_idx],
                    appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                )
                if record_diagnostics:
                    diag.tentative_matches.append(
                        (trk.track_id, orig_det_idx, m.cost, m.iou)
                    )

            for t_idx in res_tent.unmatched_track_indices:
                tentative_tracks[t_idx].mark_missed(self.config.lifecycle)

            unmatched_det_Indices = [
                rem_after_conf_indices[j]
                for j in res_tent.unmatched_det_indices
            ]
        else:
            res_all: AssociationResult = associate_tracks_to_detections(
                self.tracks, filtered_dets, assoc_cfg
            )
            for m in res_all.matches:
                trk = self.tracks[m.track_idx]
                det = filtered_dets[m.det_idx]
                trk.update(
                    self.kf,
                    det,
                    frame_idx,
                    self.config.lifecycle,
                    det_hist=det_hists[m.det_idx],
                    appearance_ema_alpha=assoc_cfg.appearance_ema_alpha,
                )
                if record_diagnostics:
                    diag.confirmed_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))

            for t_idx in res_all.unmatched_track_indices:
                trk = self.tracks[t_idx]
                if trk.is_confirmed:
                    unmatched_confirmed_tracks.append(trk)
                else:
                    trk.mark_missed(self.config.lifecycle)

            unmatched_det_Indices = res_all.unmatched_det_indices

        # 3b. Optional second-pass matching: low-confidence dets ONLY vs unmatched confirmed tracks
        matched_low_track_ids: set[int] = set()
        if assoc_cfg.enable_low_conf_pass:
            self.low_conf_stats["candidates"] += len(low_dets)
            if assoc_cfg.enable_low_conf_guard:
                eligible_low_tracks: list[Track] = []
                for trk in unmatched_confirmed_tracks:
                    consec_ok = (
                        assoc_cfg.low_pass_max_consecutive <= 0
                        or trk.consecutive_low_conf_updates < assoc_cfg.low_pass_max_consecutive
                    )
                    age_ok = (
                        assoc_cfg.low_pass_max_age_since_high <= 0
                        or trk.time_since_update <= assoc_cfg.low_pass_max_age_since_high
                    )
                    if consec_ok and age_ok:
                        eligible_low_tracks.append(trk)
                    else:
                        trk.mark_missed(self.config.lifecycle)
            else:
                eligible_low_tracks = unmatched_confirmed_tracks

            if eligible_low_tracks and low_dets:
                res_low = associate_tracks_to_detections(
                    eligible_low_tracks,
                    low_dets,
                    assoc_cfg,
                    min_iou_override=assoc_cfg.low_pass_min_iou,
                    strict_iou_only=True,
                )
                matched_low_t_indices = {m.track_idx for m in res_low.matches}
                for m in res_low.matches:
                    trk = eligible_low_tracks[m.track_idx]
                    det = low_dets[m.det_idx]
                    trk.update(
                        self.kf,
                        det,
                        frame_idx,
                        self.config.lifecycle,
                        is_low_conf=True,
                        reset_time_since_update=not assoc_cfg.enable_low_conf_guard,
                    )
                    matched_low_track_ids.add(trk.track_id)
                    if record_diagnostics:
                        diag.low_conf_matches.append((trk.track_id, m.det_idx, m.cost, m.iou))
                for idx, trk in enumerate(eligible_low_tracks):
                    if idx not in matched_low_t_indices:
                        trk.mark_missed(self.config.lifecycle)
                num_matched = len(res_low.matches)
            else:
                for trk in eligible_low_tracks:
                    trk.mark_missed(self.config.lifecycle)
                num_matched = 0

            num_rejected = len(low_dets) - num_matched
            self.low_conf_stats["matched"] += num_matched
            self.low_conf_stats["rejected"] += num_rejected
            if record_diagnostics:
                diag.low_conf_rejected = num_rejected
        else:
            for trk in unmatched_confirmed_tracks:
                trk.mark_missed(self.config.lifecycle)

        # 4. Create tentative tracks ONLY from unmatched high-confidence detections,
        #    suppressing duplicate boxes that substantially overlap an active confirmed track
        new_tracks: list[Track] = []
        matched_confirmed = (
            [t for t in self.tracks if t.is_confirmed and not t.is_deleted and t.time_since_update == 0]
            if assoc_cfg.dup_init_iou_thresh > 0.0
            else []
        )
        matched_conf_xyxy = (
            cxcywh_to_xyxy(np.stack([t.predicted_cxcywh for t in matched_confirmed], axis=0))
            if matched_confirmed
            else None
        )
        for det_idx in unmatched_det_Indices:
            det = filtered_dets[det_idx]
            if matched_conf_xyxy is not None:
                d_xyxy = det.bbox_xyxy[None, :]
                ious = compute_iou_matrix(d_xyxy, matched_conf_xyxy)[0]
                best_idx = int(np.argmax(ious))
                if float(ious[best_idx]) >= assoc_cfg.dup_init_iou_thresh:
                    best_trk = matched_confirmed[best_idx]
                    bx1, by1, bx2, by2 = matched_conf_xyxy[best_idx]
                    dx1, dy1, dx2, dy2 = det.bbox_xyxy
                    inter_w = max(0.0, min(float(dx2), float(bx2)) - max(float(dx1), float(bx1)))
                    inter_h = max(0.0, min(float(dy2), float(by2)) - max(float(dy1), float(by1)))
                    det_area = max((float(dx2) - float(dx1)) * (float(dy2) - float(dy1)), 1.0)
                    ioa = (inter_w * inter_h) / det_area
                    d_hist = det_hists[det_idx]
                    if d_hist is not None and best_trk.appearance_hist is not None:
                        sim = float(np.clip(np.dot(d_hist, best_trk.appearance_hist), 0.0, 1.0))
                        is_dup = (
                            sim >= assoc_cfg.dup_init_sim_thresh
                            or ioa >= assoc_cfg.dup_init_ioa_thresh
                        )
                    else:
                        is_dup = True
                    if is_dup:
                        continue
            trk = self._create_track(
                det,
                frame_idx,
                appearance_hist=det_hists[det_idx],
            )
            new_tracks.append(trk)
            if record_diagnostics:
                diag.created_track_ids.append(trk.track_id)

        # 5. Prune deleted tracks
        deleted = [t.track_id for t in self.tracks if t.is_deleted]
        if record_diagnostics:
            diag.deleted_track_ids = deleted
            self.frame_diagnostics.append(diag)

        self.tracks = [t for t in self.tracks if not t.is_deleted] + new_tracks

        # Return confirmed tracks updated on this frame (or briefly occluded if desired;
        # standard MOT evaluation outputs active confirmed tracks updated on current frame)
        return [
            t
            for t in self.tracks
            if t.is_confirmed
            and (t.time_since_update == 0 or t.track_id in matched_low_track_ids)
        ]

    def get_all_tracks_summary(self, fps: float = 30.0) -> list[dict]:
        """Return confirmed tracks (those that reached confirmation) with lifecycle metadata."""
        fps_safe = max(float(fps), 1e-3)
        summaries: list[dict] = []
        for tid in sorted(self.archive):
            t = self.archive[tid]
            if t.confirmed_at_frame is None:
                continue
            summaries.append(
                {
                    "track_id": t.track_id,
                    "first_seen_frame": t.first_frame,
                    "last_seen_frame": t.last_frame,
                    "first_seen_sec": round((t.first_frame - 1) / fps_safe, 2)
                    if t.first_frame >= 1
                    else 0.0,
                    "last_seen_sec": round((t.last_frame - 1) / fps_safe, 2)
                    if t.last_frame >= 1
                    else 0.0,
                    "total_hits": t.hits,
                    "confidence": round(t.confidence, 4),
                    "trajectory": [
                        {
                            "frame": pt.frame_idx,
                            "bbox": pt.bbox_tlwh,
                            "cx": round(pt.bbox_tlwh[0] + 0.5 * pt.bbox_tlwh[2], 2),
                            "cy": round(pt.bbox_tlwh[1] + 0.5 * pt.bbox_tlwh[3], 2),
                        }
                        for pt in t.history
                    ],
                }
            )
        return summaries
```

### 4.9 `trackguard/detector/yolox_onnx.py` (YOLOX-Nano ONNX CPU Detector)

**File:** `trackguard/detector/yolox_onnx.py`

```python
"""Lightweight YOLOX-Nano ONNX CPU detector (3.66 MB, zero PyTorch dependency)."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from trackguard.tracker.geometry import Detection

logger = logging.getLogger(__name__)

YOLOX_NANO_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "yolox_nano.onnx"

# Trackable dynamic COCO classes (person, bicycle, car, motorcycle, bus, train, truck, boat)
TRACKABLE_COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
}


class YOLOXOnnxDetector:
    """CPU-friendly YOLOX-Nano detector backed by ONNX Runtime or OpenCV DNN."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        input_size: tuple[int, int] = (416, 416),
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        target_classes: dict[int, str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.target_classes = target_classes or TRACKABLE_COCO_CLASSES

        self._ensure_model()
        self._ort_session = None
        self._ort_input_name = None
        self._cv_net = None
        self._backend = "unknown"
        self._load_backend()
        self._grids, self._strides = self._build_grids(self.input_size)

    def _ensure_model(self) -> None:
        if self.model_path.exists() and self.model_path.stat().st_size > 100_000:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading YOLOX-Nano ONNX weights to %s ...", self.model_path)
        req = urllib.request.Request(YOLOX_NANO_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, self.model_path.open("wb") as f:
            while chunk := resp.read(1024 * 256):
                f.write(chunk)
        logger.info("Downloaded YOLOX-Nano ONNX (%d bytes)", self.model_path.stat().st_size)

    def _load_backend(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self._ort_session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self._backend = "onnxruntime"
        except Exception:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._backend = "opencv_dnn"
        logger.info("Loaded YOLOX-Nano detector using backend=%s", self._backend)

    @property
    def backend_name(self) -> str:
        return self._backend

    @staticmethod
    def _build_grids(input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        ih, iw = input_size
        grids, strides = [], []
        for s in (8, 16, 32):
            gh, gw = ih // s, iw // s
            yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(grid)
            strides.append(np.full((grid.shape[0], 1), s, dtype=np.float32))
        return np.concatenate(grids, axis=0).astype(np.float32), np.concatenate(strides, axis=0)

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        ih, iw = self.input_size
        fh, fw = frame_bgr.shape[:2]
        scale = min(ih / max(fh, 1), iw / max(fw, 1))
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))

        padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded[:nh, :nw] = resized

        # YOLOX expects NCHW float32 BGR in [0, 255]
        blob = np.transpose(padded, (2, 0, 1))[None, ...].astype(np.float32)
        return blob, scale

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run object detection on a single BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        fh, fw = frame_bgr.shape[:2]
        blob, scale = self._preprocess(frame_bgr)

        if self._ort_session is not None:
            raw = self._ort_session.run(None, {self._ort_input_name: blob})[0][0]
        else:
            assert self._cv_net is not None
            self._cv_net.setInput(blob)
            raw = self._cv_net.forward()[0]

        # Decode raw (N, 85): [tx, ty, tw, th, obj_conf, cls_0..cls_79]
        cxcy = (raw[:, :2] + self._grids) * self._strides
        wh = np.exp(np.clip(raw[:, 2:4], -10.0, 10.0)) * self._strides
        obj_conf = raw[:, 4:5]
        cls_scores = raw[:, 5:]

        cls_ids = np.argmax(cls_scores, axis=1)
        cls_conf = cls_scores[np.arange(len(raw)), cls_ids]
        scores = (obj_conf[:, 0] * cls_conf)

        allowed_mask = np.isin(cls_ids, list(self.target_classes.keys()))
        keep = (scores >= self.conf_threshold) & allowed_mask
        if not np.any(keep):
            return []

        cxcy = cxcy[keep] / scale
        wh = wh[keep] / scale
        scores_k = scores[keep]
        cls_k = cls_ids[keep]

        x1 = np.clip(cxcy[:, 0] - 0.5 * wh[:, 0], 0.0, float(fw))
        y1 = np.clip(cxcy[:, 1] - 0.5 * wh[:, 1], 0.0, float(fh))
        w = np.clip(wh[:, 0], 1.0, float(fw) - x1)
        h = np.clip(wh[:, 1], 1.0, float(fh) - y1)

        boxes_tlwh = np.stack([x1, y1, w, h], axis=1)
        indices = cv2.dnn.NMSBoxes(
            boxes_tlwh.tolist(),
            scores_k.tolist(),
            self.conf_threshold,
            self.nms_threshold,
        )
        if len(indices) == 0:
            return []

        flat_indices = np.array(indices).reshape(-1).tolist()
        detections: list[Detection] = []
        for idx in flat_indices:
            detections.append(
                Detection(
                    bbox_tlwh=boxes_tlwh[idx].astype(np.float64),
                    confidence=float(scores_k[idx]),
                    class_id=int(cls_k[idx]),
                )
            )
        return detections
```

### 4.10 `trackguard/video/processor.py` (Video Validation, Tracking Pipeline & H.264 Export)

**File:** `trackguard/video/processor.py`

```python
"""Video validation, CPU detection+tracking pipeline, and browser-safe MP4 rendering."""

from __future__ import annotations

import dataclasses
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from trackguard.config import TrackerConfig
from trackguard.detector.yolox_onnx import TRACKABLE_COCO_CLASSES, YOLOXOnnxDetector
from trackguard.tracker.cmc import CameraMotionEstimator
from trackguard.tracker.tracker import Track, TrackGuardTracker

logger = logging.getLogger(__name__)

MAX_VIDEO_DURATION_SEC = 20.0
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".m4v"}


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails format, integrity, or duration checks."""


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def _palette_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a track ID."""
    hue = (track_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def validate_video_file(
    video_path: Path, max_duration_sec: float = MAX_VIDEO_DURATION_SEC
) -> VideoMetadata:
    """Validate that the file is a decodable non-empty video <= max_duration_sec."""
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise VideoValidationError("Uploaded file is empty or missing.")

    if video_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported file extension '{video_path.suffix}'. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError("Unable to open video stream: corrupted or unsupported file.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, first_frame = cap.read()
        if not ok or first_frame is None or width <= 0 or height <= 0:
            raise VideoValidationError("Video contains no decodable frames.")

        if not np.isfinite(fps) or fps <= 0.1 or fps > 240.0:
            fps = 25.0

        # Guard against missing/inaccurate container frame count headers
        actual_frames = reported_frames
        if actual_frames <= 0:
            actual_frames = 1
            while cap.read()[0]:
                actual_frames += 1
                if actual_frames / fps > max_duration_sec + 1.0:
                    break

        duration_sec = actual_frames / fps
        if duration_sec > max_duration_sec + 0.25:
            raise VideoValidationError(
                f"Video duration ({duration_sec:.1f}s) exceeds the {max_duration_sec:.0f}s limit."
            )

        return VideoMetadata(
            width=width,
            height=height,
            fps=round(fps, 2),
            frame_count=actual_frames,
            duration_sec=round(duration_sec, 2),
        )
    finally:
        cap.release()


def _draw_annotations(
    frame: np.ndarray,
    active_tracks: list[Track],
    frame_idx: int,
    mode_label: str,
) -> np.ndarray:
    canvas = frame.copy()
    for trk in active_tracks:
        x, y, w, h = trk.bbox_tlwh.tolist()
        x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
        x2, y2 = min(canvas.shape[1] - 1, int(round(x + w))), min(
            canvas.shape[0] - 1, int(round(y + h))
        )
        color = _palette_color(trk.track_id)

        # Draw trailing path (last 20 observations)
        pts = [
            (
                int(round(pt.bbox_tlwh[0] + 0.5 * pt.bbox_tlwh[2])),
                int(round(pt.bbox_tlwh[1] + pt.bbox_tlwh[3])),
            )
            for pt in trk.history[-20:]
        ]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cls_name = TRACKABLE_COCO_CLASSES.get(trk.class_id, "target")
        label = f"ID {trk.track_id} | {cls_name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        by1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, by1), (min(canvas.shape[1] - 1, x1 + tw + 8), by1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, by1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    hud = f"TrackGuard AI [{mode_label}] | Frame {frame_idx} | Active IDs: {len(active_tracks)}"
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 520), 34), (18, 22, 30), -1)
    cv2.putText(
        canvas,
        hud,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 242, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _transcode_browser_mp4(raw_mp4: Path, final_mp4: Path) -> Path:
    """Convert raw MP4 to browser-compatible H.264 MP4 when ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
            raw_mp4.unlink(missing_ok=True)
            return final_mp4
        logger.warning("ffmpeg transcode failed (%s); falling back to OpenCV output.", proc.stderr)
    raw_mp4.replace(final_mp4)
    return final_mp4


def process_video(
    input_path: Path,
    output_path: Path,
    detector: YOLOXOnnxDetector,
    use_cmc: bool = True,
    progress_callback: Callable[[int, int, int, str], None] | None = None,
) -> dict:
    """Run full detection + tracking + annotation on a validated video file."""
    meta = validate_video_file(input_path)
    base_v2 = TrackerConfig.v2_video()
    cfg = dataclasses.replace(
        base_v2,
        cmc=dataclasses.replace(base_v2.cmc, enabled=use_cmc),
    )
    cmc = CameraMotionEstimator(cfg.cmc) if use_cmc else None
    tracker = TrackGuardTracker(config=cfg, cmc_estimator=cmc)

    cap = cv2.VideoCapture(str(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = output_path.with_suffix(".raw.mp4")

    # Prefer avc1 locally if ffmpeg isn't installed; else mp4v -> ffmpeg libx264
    ffmpeg_exists = shutil.which("ffmpeg") is not None
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ffmpeg_exists else "avc1"))
    writer = cv2.VideoWriter(str(raw_out), fourcc, meta.fps, (meta.width, meta.height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, (meta.width, meta.height)
        )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter for annotated output.")

    frame_idx = 0
    cmc_fallbacks = 0
    t0 = time.perf_counter()
    mode_label = "2.0 + CMC" if use_cmc else "2.0 No-CMC"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1

            dets = detector.detect(frame)
            active = tracker.step(
                detections=dets,
                frame_idx=frame_idx,
                frame=frame,
                dt=1.0,
                record_diagnostics=use_cmc,
                frame_dt_sec=1.0 / max(meta.fps, 1.0),
            )
            if use_cmc and tracker.frame_diagnostics:
                if tracker.frame_diagnostics[-1].cmc_info.get("used_fallback"):
                    cmc_fallbacks += 1

            annotated = _draw_annotations(frame, active, frame_idx, mode_label)
            writer.write(annotated)

            if progress_callback is not None and (frame_idx == 1 or frame_idx % 5 == 0 or frame_idx == meta.frame_count):
                pct = min(95, max(1, int(round(95.0 * frame_idx / max(meta.frame_count, 1)))))
                progress_callback(
                    pct,
                    frame_idx,
                    max(meta.frame_count, frame_idx),
                    f"Tracking frame {frame_idx}/{max(meta.frame_count, frame_idx)}...",
                )
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        raw_out.unlink(missing_ok=True)
        raise VideoValidationError("Video ended unexpectedly with 0 decoded frames.")

    if progress_callback is not None:
        progress_callback(97, frame_idx, frame_idx, "Finalizing annotated video encoding...")

    final_video = _transcode_browser_mp4(raw_out, output_path)
    elapsed = time.perf_counter() - t0
    tracks_summary = tracker.get_all_tracks_summary(fps=meta.fps)
    for item in tracks_summary:
        # Attach class label from archive
        trk_obj = tracker.archive.get(item["track_id"])
        cls_id = trk_obj.class_id if trk_obj else 0
        item["class_name"] = TRACKABLE_COCO_CLASSES.get(cls_id, "target")

    if progress_callback is not None:
        progress_callback(100, frame_idx, frame_idx, "Tracking complete.")

    return {
        "output_video_path": str(final_video),
        "metadata": {
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "total_frames": frame_idx,
            "duration_sec": round(frame_idx / meta.fps, 2),
            "processing_time_sec": round(elapsed, 2),
            "processing_fps": round(frame_idx / max(elapsed, 1e-6), 2),
            "tracker_mode": cfg.mode_name,
            "cmc_enabled": use_cmc,
            "cmc_fallbacks": cmc_fallbacks,
            "detector_backend": detector.backend_name,
            "total_tracks": len(tracks_summary),
        },
        "tracks": tracks_summary,
    }
```

### 4.11 `backend/app/main.py` (FastAPI Endpoints & Lifecycle)

**File:** `backend/app/main.py`

```python
"""FastAPI service exposing /health, /track, and /track/{job_id} endpoints."""

from __future__ import annotations

import logging
import os
import shutil
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.job_manager import JobManager
from trackguard.config import TrackerConfig
from trackguard.detector.yolox_onnx import YOLOXOnnxDetector
from trackguard.video.processor import VideoValidationError, validate_video_file

_V2_VERSION = TrackerConfig.v2_video().version

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("trackguard.api")

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB safety cap
STORAGE_DIR = Path(os.getenv("TRACKGUARD_STORAGE_DIR", str(ROOT / "backend" / "storage")))
SAMPLES_DIR = ROOT / "samples"
MODEL_PATH = Path(os.getenv("TRACKGUARD_MODEL_PATH", str(ROOT / "models" / "yolox_nano.onnx")))


def _init_services(app: FastAPI) -> None:
    if getattr(app.state, "job_manager", None) is not None:
        return
    # Lower detector floor (0.20) lets [0.20, 0.50) detections reach guarded Stage 3b recovery
    # while Stage 1 association and new track creation remain gated at min_det_confidence=0.50.
    detector = YOLOXOnnxDetector(model_path=MODEL_PATH, conf_threshold=0.20)
    app.state.detector = detector
    app.state.job_manager = JobManager(detector=detector, storage_dir=STORAGE_DIR)
    app.state.ready = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_services(app)
    yield
    jm: JobManager | None = getattr(app.state, "job_manager", None)
    if jm is not None:
        jm.shutdown()
        app.state.job_manager = None
        app.state.ready = False


app = FastAPI(
    title="TrackGuard AI 2.0 API",
    version=_V2_VERSION,
    description="Motion-Aware & Appearance-Preserving Multi-Object Tracking Service (v2.0)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_manager() -> JobManager:
    if getattr(app.state, "job_manager", None) is None:
        _init_services(app)
    return app.state.job_manager


@app.get("/health")
def health() -> dict:
    """Return tracker version and service readiness status."""
    ready = bool(getattr(app.state, "ready", False))
    if not ready:
        _init_services(app)
        ready = True
    detector: YOLOXOnnxDetector = app.state.detector
    return {
        "status": "ready" if ready else "initializing",
        "ready": ready,
        "version": _V2_VERSION,
        "tracker": "TrackGuardTracker",
        "tracker_mode": "v2_video_cmc_appearance_p1_p4",
        "detector": "yolox_nano_onnx",
        "detector_backend": detector.backend_name,
    }


@app.post("/track", status_code=202)
async def create_tracking_job(
    file: UploadFile = File(...),
    mode: str = Form("cmc"),
) -> dict:
    """Upload a video clip (<= 20s) and enqueue asynchronous tracking."""
    jm = _get_manager()
    if mode not in {"cmc", "baseline"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tracking mode '{mode}'. Use 'cmc' or 'baseline'.",
        )

    filename = Path(file.filename or "upload.mp4").name
    suffix = Path(filename).suffix.lower() or ".bin"
    saved_path = jm.uploads_dir / f"{uuid.uuid4().hex[:12]}{suffix}"

    total_bytes = 0
    try:
        with saved_path.open("wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded video exceeds the 100 MB file size limit.",
                    )
                out_f.write(chunk)
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    try:
        meta = await run_in_threadpool(validate_video_file, saved_path)
    except VideoValidationError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = jm.create_job(
        input_path=saved_path,
        use_cmc=(mode == "cmc"),
        total_frames=meta.frame_count,
    )
    return jm.serialize_job(job)


@app.get("/track/{job_id}")
def get_tracking_job(job_id: str) -> dict:
    """Get processing progress and, when complete, annotated video URL and track list."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Tracking job '{job_id}' not found.")
    return jm.serialize_job(job)


@app.get("/track/{job_id}/video")
def get_annotated_video(job_id: str) -> FileResponse:
    """Download/stream the annotated output video for a completed job."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Tracking job '{job_id}' not found.")
    if job.status != "completed" or not job.output_path.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Annotated video is not ready (current status: {job.status}).",
        )
    return FileResponse(
        path=job.output_path,
        media_type="video/mp4",
        filename=f"trackguard_{job_id}.mp4",
    )


@app.get("/track/{job_id}/input")
def get_original_video(job_id: str) -> FileResponse:
    """Serve the uploaded original clip for side-by-side comparison."""
    jm = _get_manager()
    job = jm.get_job(job_id)
    if job is None or not job.input_path.exists():
        raise HTTPException(status_code=404, detail=f"Input video for job '{job_id}' not found.")
    ext = job.input_path.suffix.lower()
    media_type = "video/webm" if ext == ".webm" else "video/mp4"
    return FileResponse(path=job.input_path, media_type=media_type)


@app.get("/samples")
def list_samples() -> dict:
    """List bundled public sample clips available for one-click testing."""
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    items = []
    for p in sorted(SAMPLES_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".mp4", ".webm", ".avi", ".mov"}:
            items.append({"name": p.name, "size_bytes": p.stat().st_size})
    return {"samples": items}


@app.post("/track/sample/{sample_name}", status_code=202)
async def track_bundled_sample(sample_name: str, mode: str = "cmc") -> dict:
    """Run tracking on an included public sample clip."""
    jm = _get_manager()
    safe_name = Path(sample_name).name
    src = SAMPLES_DIR / safe_name
    if not src.exists() or not src.is_file():
        raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
    if mode not in {"cmc", "baseline"}:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'.")

    dst = jm.uploads_dir / f"{uuid.uuid4().hex[:12]}_{safe_name}"
    shutil.copy2(src, dst)
    try:
        meta = await run_in_threadpool(validate_video_file, dst)
    except VideoValidationError as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = jm.create_job(input_path=dst, use_cmc=(mode == "cmc"), total_frames=meta.frame_count)
    return jm.serialize_job(job)
```

### 4.12 `backend/app/job_manager.py` (Asynchronous Job Manager)

**File:** `backend/app/job_manager.py`

```python
"""Non-blocking background job manager for asynchronous video tracking."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trackguard.detector.yolox_onnx import YOLOXOnnxDetector
from trackguard.video.processor import VideoValidationError, process_video

logger = logging.getLogger(__name__)


@dataclass
class TrackJob:
    job_id: str
    input_path: Path
    output_path: Path
    use_cmc: bool
    status: str = "queued"
    progress: int = 0
    processed_frames: int = 0
    total_frames: int = 0
    message: str = "Queued for processing"
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    completed_at: str | None = None
    metadata: dict[str, Any] | None = None
    tracks: list[dict[str, Any]] | None = None


class JobManager:
    """Manages async video processing jobs without blocking FastAPI's event loop."""

    def __init__(
        self,
        detector: YOLOXOnnxDetector,
        storage_dir: Path,
        max_workers: int = 2,
    ) -> None:
        self.detector = detector
        self.uploads_dir = storage_dir / "uploads"
        self.outputs_dir = storage_dir / "outputs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self._jobs: dict[str, TrackJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trackguard")

    def create_job(self, input_path: Path, use_cmc: bool = True, total_frames: int = 0) -> TrackJob:
        job_id = uuid.uuid4().hex[:12]
        output_path = self.outputs_dir / f"{job_id}_annotated.mp4"
        job = TrackJob(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            use_cmc=use_cmc,
            total_frames=total_frames,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_job, job_id)
        return job

    def _update_progress(
        self, job_id: str, progress: int, processed: int, total: int, message: str
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "processing"
            job.progress = progress
            job.processed_frames = processed
            job.total_frames = total
            job.message = message

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "processing"
            job.progress = 1
            job.message = "Initializing detector and tracker..."

        try:
            result = process_video(
                input_path=job.input_path,
                output_path=job.output_path,
                detector=self.detector,
                use_cmc=job.use_cmc,
                progress_callback=lambda pct, cur, tot, msg: self._update_progress(
                    job_id, pct, cur, tot, msg
                ),
            )
            with self._lock:
                job.status = "completed"
                job.progress = 100
                job.processed_frames = result["metadata"]["total_frames"]
                job.total_frames = result["metadata"]["total_frames"]
                job.message = (
                    f"Completed: {result['metadata']['total_tracks']} tracks across "
                    f"{result['metadata']['total_frames']} frames."
                )
                job.metadata = result["metadata"]
                job.tracks = result["tracks"]
                job.completed_at = datetime.now(timezone.utc).isoformat()
        except VideoValidationError as exc:
            logger.warning("Job %s rejected during validation: %s", job_id, exc)
            with self._lock:
                job.status = "failed"
                job.error = str(exc)
                job.message = f"Validation failed: {exc}"
                job.completed_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            logger.exception("Job %s failed unexpectedly", job_id)
            with self._lock:
                job.status = "failed"
                job.error = f"Processing failed: {exc}"
                job.message = "Processing failed due to an internal error."
                job.completed_at = datetime.now(timezone.utc).isoformat()

    def get_job(self, job_id: str) -> TrackJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def serialize_job(self, job: TrackJob) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "processed_frames": job.processed_frames,
            "total_frames": job.total_frames,
            "message": job.message,
            "error": job.error,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
            "original_video_url": f"/track/{job.job_id}/input" if job.input_path.exists() else None,
            "annotated_video_url": None,
            "metadata": None,
            "tracks": None,
        }
        if job.status == "completed":
            payload["annotated_video_url"] = f"/track/{job.job_id}/video"
            payload["metadata"] = job.metadata
            payload["tracks"] = job.tracks
        return payload

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
```

---

## 5. Experimental History
### 5.1 Frozen MOT17 Sequence Split (`experiments/sequence_split.md`)

# MOT17 Sequence Split Declaration

**Committed before any tracker parameter tuning or algorithm ablation.**

## Selected Split

| Role | Sequence | Camera Motion | Resolution (`seqinfo.ini`) | Preview Video Resolution | Scale Factor | Frames | FPS | FRCNN Detections | Reason for Selection |
|---|---|---|---|---|---|---|---|---|---|
| **Tuning (Still)** | `MOT17-02-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 600 | 30 | 8,186 | Static elevated street scene with moderate crowding and partial occlusions; used to tune baseline Kalman filter, association cost weights, gates, and track lifecycle. |
| **Tuning (Moving)** | `MOT17-05-FRCNN` | Moving | `640x480` | `640x480` | `1.0x` | 837 | 14 | 3,848 | Handheld moving camera at lower frame rate (14 FPS), producing significant inter-frame camera displacement; used to tune Camera Motion Compensation (CMC) optical flow and RANSAC fallback thresholds. |
| **Testing (Still)** | `MOT17-04-FRCNN` | Still | `1920x1080` | `960x540` | `2.0x` | 1,050 | 30 | 28,406 | Held-out static street scene with dense pedestrian traffic and long-duration occlusions. Never inspected or used during parameter tuning. |
| **Testing (Moving)** | `MOT17-11-FRCNN` | Moving | `1920x1080` | `960x540` | `2.0x` | 900 | 30 | 6,007 | Held-out forward-moving camera inside a busy shopping corridor with background parallax and scale changes. Never inspected or used during parameter tuning. |

## Experimental Discipline Rules

1. **Strict Separation:** All parameter selection and qualitative tuning decisions are made exclusively on `MOT17-02-FRCNN` and `MOT17-05-FRCNN`.
2. **Zero Test Leakage:** `MOT17-04-FRCNN` and `MOT17-11-FRCNN` are evaluated only once per frozen tracker configuration (`Baseline` and `Improved + CMC`) to obtain the unbiased held-out results table.
3. **Identical Conditions:** Both `Baseline` and `Improved + CMC` share the exact same FRCNN detections (`det/det.txt`), Kalman parameters, association weights/gates, and lifecycle thresholds. The only variable changed between Version A and Version B is enabling Camera Motion Compensation (`cmc.enabled = True`).
4. **Coordinate Alignment:** Preview `.webm` videos for `MOT17-02`, `MOT17-04`, and `MOT17-11` are `960x540` while `seqinfo.ini` and `det/det.txt` are `1920x1080` (2.0x scale). Foreground masks and estimated affine camera translations are scaled cleanly between video pixels and `seqinfo.ini` coordinates.

### 5.2 Chronological Development Milestones & Configuration Lineage

1. **TrackGuard AI 1.0 (Baseline vs. CMC — `main` branch @ `7b1e389`):**
   - Built custom 8-D `[cx, cy, w, h, vx, vy, vw, vh]` Kalman filter, composite weighted geometric cost (`0.65 IoU + 0.25 norm_dist + 0.10 scale`), hard gating (`min_iou=0.15`, `max_center_dist=1.25`, `max_scale=2.5`, `max_cost=0.85`), Hungarian assignment (`linear_sum_assignment`), 2-hit confirmation, and 30-frame retention (`max_age=30`).
   - Added global optical-flow + RANSAC 2D partial affine Camera Motion Compensation (`CMCConfig.enabled=True`, `process_width=640`, `static_deadband_px=0.4`, 7 safety fallbacks).
   - Validated on frozen tuning (`MOT17-02`, `MOT17-05`) and held-out (`MOT17-04`, `MOT17-11`) splits; also ran a comparison-only evaluation on `MOT17-13` (not used for tuning).

2. **P1 Low-Confidence Second-Pass Experiments (`low_conf_experiment`, `low_conf_iou_ablation`, `low_conf_guard_ablation`, `heldout_guard_c3_unlim`):**
   - **P1 Threshold Sweep (`0.15`, `0.20`, `0.25` @ `iou=0.25` on dev `05/09/10`):** `0.20` yielded best dev gain (`HOTA 39.30 -> 39.88`), but increased `IDSW` (`248 -> 253`) and `FP` (`717 -> 840`).
   - **P1 IoU Gate Ablation (`0.25`, `0.35`, `0.40` @ `low_det=0.20`):** Tightening to `0.40` reached `HOTA 40.25 / IDF1 45.67`, but visual inspection revealed `MOT17-10` Track `28` surviving indefinitely via repeated low-conf updates (`reset time_since_update = 0`).
   - **P1 Coasting/Consecutive Guard (`c2/c3` + `age` limits):** Added `enable_low_conf_guard=True`, `low_pass_max_consecutive=3`, `low_pass_max_age_since_high=0` (without resetting `time_since_update` or updating `appearance_hist`). Kept dev `HOTA` at `40.20`, `IDF1 45.31`.
   - **Held-Out Check (`MOT17-04 + 11`):** Guarded `c3_unlim` slightly regressed held-out metrics on `MOT17-11` (`HOTA 46.54 -> 46.48`, `IDSW 142 -> 149`, `FP 159 -> 209`), so `enable_low_conf_pass` remained **disabled (`False`)** for MOT17 FRCNN benchmarks.

3. **TrackGuard AI 2.0 Core Architecture Upgrades (`TrackerConfig.v2()`):**
   - **Step A (`fast_mode=True` in `cmc.py`):** Reuses surviving RANSAC inlier corners (up to 10 frames while `>=45%` remain background) and skips backward LK pass when forward consensus reaches `inlier_ratio >= 0.70` and `median_residual <= 1.5 px` (eliminating `896/896` backward passes on `MOT17-11` and lifting moving-camera tracker FPS `56.87 -> 60.03`).
   - **Step B (`freeze_size_on_miss=True` in `track.py`):** Zeroes `vw, vh` (`mean[6:8] = 0`) when missed so occluded boxes do not shrink/expand erratically.
   - **Step D (`max_lost_seconds=4.0` in `track.py`):** Replaces frame-count expiry with real wall-clock retention (`4.0 s`) so `14 FPS` and `30 FPS` clips expire consistently.
   - **Step C (Dual-region 72-D HSV Appearance + Stage 1a/1b Split):** Active tracks (`tsu <= 1`) match first; coasting tracks (`tsu > 1`) use Stage-1b Pass A (`refuse < 0.75`) + Pass B wide-radius rescue (`sim >= 0.85`, reach `<= 2.0` heights).
   - **Held-Out Validation (`heldout_1_0_vs_2_0.json`):** `HOTA 46.54 -> 50.92 (+4.38)`, `IDF1 51.56 -> 56.87 (+5.31)`, `IDSW 142 -> 80 (-43.7%)`.

4. **Street-Video Debugging & P1–P4 Isolation (`dev_9way_isolation.json`, `v2_video()`):**
   - Tested a `13.38 s` (`401`-frame) street video with YOLOX-Nano ONNX (`conf >= 0.20`), observing box dropouts, duplicate births, and velocity overshoot.
   - Designed four isolated additions: **P1** (guarded Stage 3b low-conf `[0.20, 0.50)` recovery), **P2** (Stage-1b Pass-A `0.45` high-IoU relaxation + Pass-B tie-break tuning), **P3** (`velocity_damp_after_sec=1.0, tau=0.75`), **P4** (`dup_init_iou_thresh=0.38` Step-4 duplicate suppression).
   - **9-Way MOT17-Dev Isolation Finding:** P2 **regressed** dev HOTA (`44.72 -> 44.22`) and IDF1 (`53.14 -> 51.53`), while P1+P4 improved real YOLOX-Nano video (`short tracks 7 -> 1`, `gaps 126 -> 73`, `4,477 -> 4,710` visible frames) without regressing dev MOT17 HOTA (`44.72`). Therefore:
     - `TrackerConfig.v2()` preserved Original 2.0 (`P1–P4` disabled) for MOT17 benchmarks.
     - `TrackerConfig.v2_video()` enabled **P1 + P4 only** (`process_video()`), leaving **P2 and P3 disabled**.

5. **Advanced Identity Consistency Investigation & A6 Candidate (`adv_identity_ablation.json`, `final_candidate_heldout_validation.json`):**
   - Stage-level failure tracing revealed `63.8%` (`120/188`) of dev ID switches occurred in **Stage 1a** (which discarded already-computed `det_hists`).
   - Tested **17 isolated variants** across Batches 1–4 (`B1/B2 Pass B`, `D1–D3` velocity damping, `C1` two-tier 1b, `E1` EMA IoU gate, `A1/A2` soft Stage-1a cost, and `A3..A9` `stage1a_refuse_thresh` sweep `0.50..0.70`).
   - Rejected `B1/B2/D1–D3/A1/C1/E1` (no net dev gain or sequence regressions).
   - **`A6_S1a_VetoOnly_065` (`stage1a_refuse_thresh = 0.65`)** peaked on dev (`HOTA 44.72 -> 46.63`, `IDF1 53.14 -> 55.57`, `IDSW 182 -> 173`, `Frag 436 -> 424`), isolated cleanly as `TrackerConfig.v2_candidate()`.
   - **Final Held-Out Validation (`MOT17-04 + 11`):** Confirmed generalization on BOTH held-out sequences (`HOTA 50.92 -> 53.02`, `AssA 52.56 -> 57.04`, `IDF1 56.87 -> 60.11`, `IDSW 80 -> 60`).

---

## 6. Complete Evaluation Results
### 6.1 TrackGuard AI 1.0 Baseline vs. CMC (Tuning & Held-Out)

| Split | Variant | Sequence | HOTA | IDF1 | MOTA | IDSW |
|---|---|---|---:|---:|---:|---:|
| Tuning | `TrackGuard_baseline_tuning` | `MOT17-02-FRCNN` | 31.31 | 34.54 | 31.97 | 88 |
| Tuning | `TrackGuard_baseline_tuning` | `MOT17-05-FRCNN` | 33.03 | 37.34 | 46.60 | 68 |
| Tuning | `TrackGuard_baseline_tuning` | `COMBINED_SEQ` | 31.89 | 35.37 | 35.94 | 156 |
| Tuning | `TrackGuard_cmc_tuning` | `MOT17-02-FRCNN` | 31.32 | 34.54 | 31.97 | 88 |
| Tuning | `TrackGuard_cmc_tuning` | `MOT17-05-FRCNN` | 35.44 | 41.18 | 46.96 | 63 |
| Tuning | `TrackGuard_cmc_tuning` | `COMBINED_SEQ` | 32.63 | 36.50 | 36.03 | 151 |
| Held-Out | `TrackGuard_baseline_test` | `MOT17-04-FRCNN` | 47.63 | 53.66 | 53.71 | 68 |
| Held-Out | `TrackGuard_baseline_test` | `MOT17-11-FRCNN` | 39.38 | 41.91 | 56.02 | 74 |
| Held-Out | `TrackGuard_baseline_test` | `COMBINED_SEQ` | 46.36 | 51.66 | 54.09 | 142 |
| Held-Out | `TrackGuard_cmc_test` | `MOT17-04-FRCNN` | 47.63 | 53.66 | 53.71 | 68 |
| Held-Out | `TrackGuard_cmc_test` | `MOT17-11-FRCNN` | 40.60 | 41.36 | 55.98 | 74 |
| Held-Out | `TrackGuard_cmc_test` | `COMBINED_SEQ` | 46.54 | 51.56 | 54.08 | 142 |

### 6.2 TrackGuard AI 2.0 Step-by-Step Ablation & 1.0 vs. 2.0 Held-Out Results (`results/v2/TRACKGUARD_2_0_REPORT.md`)

# TrackGuard AI 2.0 — Development, Ablation & Held-Out Comparison Report

**Branch:** `trackguard-2.0` (isolated from `main` @ `7b1e389`, TrackGuard AI 1.0 untouched)  
**Hardware:** Windows 11, Intel64 Family 6 Model 154 Stepping 3 (16 logical CPUs), Python 3.12.5, CPU-only execution.

---

## 1. Summary of Implemented Improvements (All Opt-In / 1.0 Parity Preserved)

1. **A. Faster Camera Motion Estimation (`CMCConfig.fast_mode=True`, `trackguard/tracker/cmc.py`):**
   - *Profiling discovery:* Benchmarking OpenCV 4.10 Python revealed `cv2.calcOpticalFlowPyrLK` rejects `cv2.buildOpticalFlowPyramid` tuple/list inputs directly, and `cv2.goodFeaturesToTrack(..., blockSize=7)` consumed `~9.35 ms/frame` vs `~2.46 ms/frame` for `calcOpticalFlowPyrLK`.
   - *Solution:* Reuses surviving background RANSAC inlier corners across frames (re-seeding via `goodFeaturesToTrack` every 10 frames or when usable background corners fall below `45%` of `max_corners`) and skips the backward `calcOpticalFlowPyrLK` pass when forward RANSAC consensus already reaches `inlier_ratio >= 0.70` and `median_residual <= 1.5 px` (falling back to bidirectional FB verification whenever forward consensus is weak). Preserves all 7 safety gates and `static_deadband_px = 0.4`.
2. **B. Freeze Bounding-Box Size Velocities on Miss (`LifecycleConfig.freeze_size_on_miss=True`, `trackguard/tracker/track.py`):**
   - Zeroes `mean[6] = 0.0` (`vw`) and `mean[7] = 0.0` (`vh`) in `Track.mark_missed()` so occluded tracks maintain stable dimensions instead of drifting/collapsing.
3. **C. Clothing-Colour HSV Appearance Matching (`trackguard/tracker/appearance.py`, `association.py`, `tracker.py`, `track.py`):**
   - Dual-region `72`-D unit-L2 Bhattacharyya embedding: torso (`0.15–0.50` height) & legs (`0.50–0.90` height) within `[0.20, 0.80]` box width (`8×4` `H×S` + `4`-bin `V` weighted softly at `v_weight=0.10`–`0.15` to resist lighting shifts), updated via L2-renormalized EMA (`alpha=0.10`).
   - Used **only** for coasting/lost confirmed tracks (`Stage 1b`: `time_since_update > 1`) after active frame-to-frame confirmed tracks (`Stage 1a`: `time_since_update <= 1`) have first pick:
     - *Overlap veto:* Rejects geometric matches when `similarity < appearance_refuse_thresh` (`0.75`).
     - *Wide-radius rescue:* Re-connects returning targets within `min(0.5 + 0.5 * lost_s, 2.0)` body heights and `< 1.35×` height ratio when `similarity >= appearance_accept_thresh` (`0.85`), breaking ties by closest spatial prediction.
4. **D. Seconds-Based Longer Occlusion Recovery (`LifecycleConfig.max_lost_seconds=4.0`, `track.py`, `tracker.py`, `mot17.py`, `processor.py`):**
   - Tracks `lost_seconds` via `frame_dt_sec = 1.0 / fps` separately from `BoxKalmanFilter`'s `dt=1.0` step math so `14 FPS` (`MOT17-05`), `30 FPS` (`04/09/10/11`), and variable-FPS clips behave uniformly in real seconds.

Frozen preset: `TrackerConfig.v2()` in `trackguard/config.py` (`CMCConfig(enabled=True, fast_mode=True)`, `LifecycleConfig(freeze_size_on_miss=True, max_lost_seconds=4.0)`, `AssociationConfig(enable_appearance=True, appearance_v_weight=0.10, appearance_refuse_thresh=0.75, appearance_accept_thresh=0.85)`). Default `TrackerConfig()` remains 1.0.

---

## 2. Step-by-Step Development Sequence Ablation (`MOT17-05 + MOT17-09 + MOT17-10`, 2,016 frames)

| Experiment Stage | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Combined) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TG_1_0_cmc` (TrackGuard 1.0 Baseline + CMC)** | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 | 28.11 – 55.24* |
| **Step A (`TG_2_0_fast_cmc`)** | 40.12 | 45.32 | 51.11 | 240 | 443 | 710 | 11,311 | 35.58 (`+26.6%` vs `28.11`; `3×` on `10`, `1.95×` on `09`) |
| **Step B (`TG_B_freeze`, `max_age=30`)** | 39.23 | 43.92 | 51.15 | 237 | 442 | 715 | 11,301 | 56.69 |
| **Step D (`TG_D_2s`, 2.0 s retention)** | 39.89 | 44.99 | 51.01 | 247 | 449 | 726 | 11,313 | 53.77 |
| **Step D (`TG_D_3s`, 3.0 s retention)** | 39.82 | 44.89 | 50.96 | 256 | 449 | 732 | 11,311 | 55.25 |
| **Step B+D (`TG_BD_3s`, without appearance)** | 39.96 | 44.47 | 51.18 | 248 | 447 | 722 | 11,275 | 53.90 |
| **Active/Coasting Split Only (`TG_split_only`)** | 42.74 | 48.87 | 51.29 | 208 | **432** | 691 | 11,319 | 54.11 |
| **Step C (`TG_C_app_only`, `v=0.15`, 1.0 life)** | 42.79 | 50.25 | 51.41 | 203 | 436 | 662 | 11,322 | 43.74 |
| **Step C (`TG_C_app_v05`, `v=0.05`, 1.0 life)** | 42.97 | 50.53 | 51.44 | 201 | 436 | **660** | 11,318 | 34.43 |
| **Combined A+B+C+D (`TG_ABCD_3s`)** | 44.62 | 52.78 | 51.56 | 184 | 434 | 673 | **11,291** | 22.96 |
| **Combined A+B+C+D (`TG_ABCD_4s` = Frozen 2.0)** | **44.72** | **53.14** | **51.59** | **182** | 436 | 669 | **11,291** | 19.13* |

*\*Note: Wall-clock laptop FPS varied between background batch runs (`TG_1_0_cmc` measured `28.11`, `55.24`, and `53.77` FPS across three runs); within `step_a_cmc.json`, `fast_mode=True` lifted `MOT17-09` `49.84 -> 97.12` FPS and `MOT17-10` `20.84 -> 62.75` FPS, while `appearance` extraction adds overhead on high-box-count frames.*

---

## 3. Final Frozen Held-Out Comparison (`MOT17-04-FRCNN` & `MOT17-11-FRCNN`)

`TrackGuard_1_0` parity verified **exact (`True` on `04`, `11`, `COMBINED_SEQ`)** against `results/test_comparison.json`.

### Combined Held-Out Split (`MOT17-04 + MOT17-11`, 1,950 frames, 158 GT IDs)

| Metric | TrackGuard AI 1.0 | TrackGuard AI 2.0 | Difference |
|---|---:|---:|---:|
| **HOTA** | 46.54 | **50.92** | **+4.38** |
| **IDF1** | 51.56 | **56.87** | **+5.31** |
| **MOTA** | 54.08 | **54.31** | **+0.23** |
| **ID switches** | 142 | **80** | **-62 (-43.7%)** |
| **Fragmentations** | 181 | **167** | **-14** |
| **False positives (`CLR_FP`)** | 159 | **129** | **-30** |
| **False negatives (`CLR_FN`)** | 25,868 | **25,832** | **-36** |
| **Tracker FPS** | **40.53** | 38.93 | -1.60 (-3.9%) |
| **End-to-end Runner FPS** | **36.10** | 35.07 | -1.03 (-2.9%) |

### Per-Sequence Held-Out Breakdown

| Sequence | Version | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS (Total) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-04-FRCNN` (Still) | TrackGuard AI 1.0 | 47.63 | 53.66 | 53.71 | 68 | 111 | 30 | 21,917 | **32.52** (28.83) |
| `MOT17-04-FRCNN` (Still) | **TrackGuard AI 2.0** | **51.91** | **58.49** | **53.86** | **32** | **104** | **17** | **21,892** | 29.91 (27.06) |
| `MOT17-11-FRCNN` (Moving) | TrackGuard AI 1.0 | 40.60 | 41.36 | 55.98 | 74 | 70 | 129 | 3,951 | 56.87 (51.16) |
| `MOT17-11-FRCNN` (Moving) | **TrackGuard AI 2.0** | **45.59** | **48.95** | **56.55** | **48** | **63** | **112** | **3,940** | **60.03** (53.56) |

---

## 4. Critical Engineering Conclusions

1. **Which improvements helped most:**
   - **Active-before-coasting split + `LOST`-only HSV appearance matching** delivered the largest identity jump (`IDSW 248 -> 201`, `IDF1 +6.28` on dev), stopping stale coasting tracks from stealing visible detections and allowing crossing/occluded targets to be vetoed or rescued by upper/lower-body colours.
   - **Combining `freeze_size_on_miss` + `4.0 s` `max_lost_seconds` + `LOST`-only HSV appearance (`TG_ABCD_4s`)** unlocked massive synergy: without appearance, `freeze + 3s` caused `MOT17-10` IDSW to jump (`166 -> 189`); *with* appearance, `4.0 s` + `freeze` dropped `MOT17-10` IDSW to `132` (`IDF1 43.38 -> 56.67`) and generalized cleanly to held-out `MOT17-04` (`IDSW 68 -> 32`) and `MOT17-11` (`IDSW 74 -> 48`).
   - **Fast CMC (`fast_mode=True`)** sped up `MOT17-09` (`2×`), `MOT17-10` (`3×`), and held-out `MOT17-11` (`56.87 -> 60.03` FPS, `0` backward passes) while preserving static deadband (`1050/1050` on `MOT17-04`).
2. **Which improvements showed mixed behavior alone / minor regressions:**
   - `freeze_size_on_miss` alone at `1.0 s` dipped `MOT17-09` IDF1 (`50.35 -> 47.24`) until paired with `max_lost_seconds + appearance`.
   - `max_lost_seconds = 3.0 s` alone increased `IDSW` (`248 -> 256`) without appearance gating.
   - `appearance` extraction cost ~`2.8 s` on dense 28k-box `MOT17-04` (`32.52 -> 29.91` tracker FPS), slightly outweighing CMC savings on that static sequence (`-1.60` FPS combined).
   - Previously tested Stage `3b` low-confidence pass (`0.20–0.50`) regressed on held-out `MOT17-11` (`HOTA -0.54, IDSW +4`) and remains disabled (`False`) in both `1.0` and `2.0`.
3. **Is TrackGuard AI 2.0 genuinely better than 1.0?**
   **Yes — decisively.** Across every single held-out accuracy and identity preservation metric (`HOTA +4.38`, `IDF1 +5.31`, `MOTA +0.23`, `IDSW -43.7%`, `Frag -14`, `FP -30`, `FN -36`) on both static (`04`) and moving (`11`) sequences, 2.0 outperforms 1.0 with zero held-out tuning.
4. **Is 2.0 safe to use for the RSKD submission?**
   **Yes, provided you choose intentionally how to package it:**
   - Right now on `trackguard-2.0`, `TrackerConfig()` still defaults to `1.0` (`TrackerConfig.v2()` holds the 2.0 preset), and `main` preserves `1.0` (`7b1e389`) intact with its existing Docker/README/ID-switch/walkthrough docs.
   - If you want **TrackGuard AI 2.0** to be the submitted default product, explicitly approve updating `processor.py` (`TrackerConfig.v2()`), `README.md`, Docker verification, and regenerating the 3 ID-switch visuals/walkthrough for `2.0` (or keep `1.0` on `main` as your baseline submission and showcase `trackguard-2.0` + this verified report alongside it).

### 6.3 Historical P1 Low-Confidence Ablations (On 1.0 Baseline + CMC, Combined Sequences)

| Stage / Variant | Sequences | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exp1 `TrackGuard_nocmc_baseline` | Dev (`05+09+10`) | 38.18 | 42.89 | 50.55 | 285 | 423 | 756 | 11,362 |
| Exp1 `TrackGuard_nocmc_low_0.15` | Dev (`05+09+10`) | 38.81 | 44.18 | 50.83 | 281 | 440 | 887 | 11,164 |
| Exp1 `TrackGuard_nocmc_low_0.20` | Dev (`05+09+10`) | 38.59 | 44.06 | 50.72 | 282 | 440 | 873 | 11,206 |
| Exp1 `TrackGuard_nocmc_low_0.25` | Dev (`05+09+10`) | 38.90 | 44.00 | 50.68 | 282 | 434 | 846 | 11,243 |
| Exp1 `TrackGuard_cmc_baseline` | Dev (`05+09+10`) | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 |
| Exp1 `TrackGuard_cmc_low_0.15` | Dev (`05+09+10`) | 39.72 | 44.47 | 51.10 | 250 | 450 | 873 | 11,141 |
| Exp1 `TrackGuard_cmc_low_0.20` | Dev (`05+09+10`) | 39.88 | 44.85 | 51.05 | 253 | 452 | 840 | 11,185 |
| Exp1 `TrackGuard_cmc_low_0.25` | Dev (`05+09+10`) | 39.22 | 44.01 | 50.95 | 264 | 448 | 821 | 11,217 |
| IoU Ablation `TrackGuard_cmc_baseline` | Dev (`05+09+10`) | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 |
| IoU Ablation `TrackGuard_cmc_low_0.20_iou_0.25` | Dev (`05+09+10`) | 39.88 | 44.85 | 51.05 | 253 | 452 | 840 | 11,185 |
| IoU Ablation `TrackGuard_cmc_low_0.20_iou_0.35` | Dev (`05+09+10`) | 39.96 | 45.13 | 51.15 | 250 | 447 | 818 | 11,184 |
| IoU Ablation `TrackGuard_cmc_low_0.20_iou_0.40` | Dev (`05+09+10`) | 40.25 | 45.67 | 51.12 | 254 | 447 | 816 | 11,189 |
| Guard Ablation `TrackGuard_cmc_baseline` | Dev (`05+09+10`) | 39.30 | 44.25 | 51.02 | 248 | 444 | 717 | 11,320 |
| Guard Ablation `TrackGuard_cmc_unguarded` | Dev (`05+09+10`) | 40.25 | 45.67 | 51.12 | 254 | 447 | 816 | 11,189 |
| Guard Ablation `TrackGuard_cmc_guard_c2_unlim` | Dev (`05+09+10`) | 40.19 | 45.30 | 51.13 | 254 | 451 | 807 | 11,195 |
| Guard Ablation `TrackGuard_cmc_guard_c3_unlim` | Dev (`05+09+10`) | 40.20 | 45.31 | 51.13 | 253 | 449 | 812 | 11,192 |
| Guard Ablation `TrackGuard_cmc_guard_c2_age5` | Dev (`05+09+10`) | 39.73 | 44.45 | 51.08 | 255 | 447 | 804 | 11,211 |
| Guard Ablation `TrackGuard_cmc_guard_c3_age8` | Dev (`05+09+10`) | 40.08 | 44.92 | 51.10 | 254 | 446 | 810 | 11,201 |
| Held-Out `TrackGuard_cmc_baseline` | Held-Out (`04+11`) | 46.54 | 51.56 | 54.08 | 142 | 181 | 159 | 25,868 |
| Held-Out `TrackGuard_cmc_guard_c3_unlim` | Held-Out (`04+11`) | 46.48 | 51.50 | 54.27 | 149 | 193 | 209 | 25,704 |

### 6.4 TrackGuard 2.0 9-Way P1–P4 Development Isolation (`MOT17-05 + 09 + 10`)

| Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_Orig_2_0` | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 26.21 |
| `2_Orig_plus_P1` | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 25.26 |
| `3_Orig_plus_P2` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 32.46 |
| `4_Orig_plus_P3` | 45.74 | 53.75 | 51.58 | 184 | 436 | 671 | 11,288 | 26.01 |
| `5_Orig_plus_P4` | 44.72 | 53.14 | 51.59 | 182 | 436 | 669 | 11,291 | 14.88 |
| `6_P1_plus_P4` | 44.72 | 52.75 | 51.64 | 207 | 447 | 785 | 11,137 | 16.53 |
| `7_P2_plus_P4` | 44.22 | 51.53 | 51.53 | 186 | 438 | 675 | 11,295 | 12.37 |
| `8_P3_plus_P4` | 45.74 | 53.75 | 51.58 | 184 | 436 | 671 | 11,288 | 10.46 |
| `9_Combined_P1_P4` | 44.17 | 51.56 | 51.67 | 204 | 448 | 787 | 11,130 | 14.13 |

### 6.5 Advanced Identity Consistency Development Ablations (17 Variants, `results/v2/adv_identity_ablation.json`)

# TrackGuard AI 2.0 — Advanced Tracking Improvement & Identity Consistency Research Report

*Controlled investigation and development evaluation on `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, and `MOT17-10-FRCNN`. Frozen held-out test sequences (`MOT17-04-FRCNN` and `MOT17-11-FRCNN`), TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`), and existing historical benchmarks remain completely untouched.*

---

## 1. Existing Baseline (`TrackerConfig.v2()`)

TrackGuard AI 2.0 improves substantially over 1.0 on held-out MOT17 (`HOTA 46.54 -> 50.92`, `IDF1 51.56 -> 56.87`, `IDSW 142 -> 80`), using:
- **Motion model (`kalman.py`):** 8-D linear constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]` with Joseph-form covariance update.
- **Association (`association.py`, `tracker.py`):**
  - **Stage 1a (`active_conf`, `time_since_update <= 1`):** Composite geometric cost (`0.65 IoU + 0.25 norm_dist + 0.10 scale`), hard geometric gates (`min_iou=0.15`, `max_center_dist=1.25`, `max_scale=2.5`, `max_cost=0.85`), Hungarian matching (`linear_sum_assignment`). **Ignores appearance similarity.**
  - **Stage 1b (`coasting_conf`, `time_since_update > 1`):** `associate_lost_tracks()` runs Pass A (geometry + `sim >= 0.75` appearance veto) followed by Pass B (wide-radius rescue up to `min(0.5 + 0.5*lost_s, 2.0)` body heights when `sim >= 0.85`).
  - **Stage 2 (`tentative`):** Unconfirmed tracks (`hits < 2`) matched geometrically.
- **Appearance (`appearance.py`):** 72-D dual-region HSV Bhattacharyya histogram (`v_weight=0.10`, EMA `alpha=0.10`), already extracted for every filtered high-confidence detection each frame.
- **CMC (`cmc.py`):** Fast masked Shi-Tomasi + LK optical flow + RANSAC 2D partial affine + `0.4 px` static deadband.
- **Configurations preserved untouched:** `TrackerConfig.v2()` (MOT17 benchmark baseline) and `TrackerConfig.v2_video()` (`v2()` + P1 + P4 for uploaded videos; P2 and P3 disabled).

---

## 2. Failure Analysis & Root Causes Identified (Development Set)

Diagnostic tracing across all `188` raw switch transitions on `Orig_TrackGuard_2_0` (`MOT17-05`, `09`, `10`, `2,016` frames) plus per-stage GT transition precision measured the following failure breakdown:

| Failure Type | Observed Evidence (`MOT17-05 / 09 / 10`) | Exact Root Cause | Responsible Code | Candidate Direction |
|---|---|---|---|---|
| **1. Active crossing hijacks (`120 / 188 = 63.8%` of switches)** | `MOT17-05`: `15/32`, `09`: `11/18`, `10`: `94/138`; Stage-1a swaps include severe outfit mismatches (`sim = 0.589`, `0.624`, `0.708`) + Held-Out Cases 1 & 2 | **Stage 1a computes pure geometry and ignores `det_hists`** even though histograms are already extracted each frame (`tracker.py:155`) | [`tracker.py`](../trackguard/tracker/tracker.py#L202), [`association.py`](../trackguard/tracker/association.py#L104) | **Stage-1a appearance crossing veto / soft penalty** |
| **2. Stage-1b `Pass B` wide-radius false re-IDs** | Transition precision: `Pass B` gave `24` correct vs **`46` wrong swaps** (`5` vs `24` on `05`, `3` vs `10` on `09`, `16` vs `12` on `10`) | `Pass B` (`dist_h <= 2.0`, `sim >= 0.85`) confuses lookalike dark outfits across long gaps | [`association.py`](../trackguard/tracker/association.py#L246-L304) | Tighter `Pass B` / disable `Pass B` / two-tier `1b` (**tested & analyzed**) |
| **3. Coasting high-IoU false rejections (`24 / 188 = 12.8%`)** | `MOT17-05 GT 75 (0.736, IoU 0.61)`, `09 GT 17 (0.740)`, `10 GT 27 (0.727, IoU 0.80)`, `GT 30 (0.723, IoU 0.71)` | `Pass A` `refuse_thresh = 0.75` rejects minor partial-occlusion dips just below `0.75`, allowing stale tracks in `Pass B` to steal the box (`ID 20 tsu=35` stealing from `ID 37 tsu=3`) | [`association.py`](../trackguard/tracker/association.py#L196-L211) | Mild `Pass A` strong-IoU grace (`0.68`) + two-tier `1b` (**tested**) |
| **4. Unbounded velocity drift on `MOT17-10`** | Old P3 (`1.0s / 0.75s`) gained `+2.27 HOTA` on `MOT17-10` but lost `-0.99 HOTA` on `14 FPS` `MOT17-05` | Constant `(vx, vy)` overshoots across `1.5–4.0s` nighttime misses (`04/10`), while aggressive damping stalls fast linear motion at `14 FPS` (`05`) | [`track.py`](../trackguard/tracker/track.py#L178-L188) | Tuned `velocity_damp` schedules (**tested**) |
| **5. Occluder EMA template corruption** | Overlapping crossings blend `10%` of the occluder/background into `track.appearance_hist` even at low `IoU` | `Track.update()` unconditionally updates EMA regardless of match `IoU` | [`tracker.py`](../trackguard/tracker/tracker.py#L208), [`track.py`](../trackguard/tracker/track.py#L145) | Gate EMA by `IoU >= 0.45` (**tested**) |
| **6. CMC fallbacks & optical flow** | `05`: `743 ok`, `90 deadband`, `3 low_inlier`; `09`: `522/525 deadband`; `10`: `649 ok`, `4 deadband` | **CMC is NOT failing** on `05/09/10`; errors stem from foreground crossings, not global camera estimation | [`cmc.py`](../trackguard/tracker/cmc.py) | Keep existing fast CMC untouched |
| **7. True lifecycle expiration (`3 / 188`)** | `1` on `05`, `2` on `09`, `0` on `10` | Occlusion exceeded `max_lost_seconds = 4.0 s` | [`track.py`](../trackguard/tracker/track.py#L193-L199) | Not the bottleneck; keep `4.0 s` |

Distinction verified: Across `14,665` normal Stage-1a matches on `05/09/10`, median HSV similarity is **`0.964–0.982`**, `p05 = 0.849–0.918`, `p01 = 0.712–0.810`, and only **`0.45%` (`66/14,665`)** fall below `0.65`—proving Stage 1a can safely reject gross outfit mismatches (`< 0.60–0.65`) without fragmenting real pedestrians!

---

## 3. Evaluation of Improvement Areas (Phase 3 Assessment)

- **A. Association strategy:** Adding a continuous soft appearance penalty (`0.25 * (1 - sim)`) in Stage 1a slightly **hurt** `IDF1` (`53.14 -> 52.91`) because small brightness fluctuations distorted geometric preference on `MOT17-10`. In contrast, a **hard outlier refusal gate** (`stage1a_refuse_thresh = 0.60–0.65`) left normal matching completely intact while cleanly blocking crossing takeovers.
- **B. Appearance consistency:** `72-D` HSV histograms have strong discrimination against contrasting outfits (`sim < 0.65`) in Stage 1a, but poor discrimination among similarly dressed dark coats (`sim > 0.85`). Appearance works best as a **mismatch veto (`< 0.65`)** rather than a soft weight or permissive `0.45` override.
- **C. Lost-track recovery:** Surprisingly, disabling `Pass B` (`B1_No_PassB`) or tightening it (`B2`) hurt `MOT17-10` enough (`46.31 -> 45.64`) to reduce combined dev HOTA (`44.72 -> 44.38`) and IDF1 (`53.14 -> 52.31`), confirming `Pass B` rescues real `MOT17-10` occlusions despite false swaps on `05`. Splitting Stage 1b recent-first (`C1`) slightly hurt `05` (`38.18 -> 37.41`).
- **D. Low-confidence detections (`P1`):** Verified previously (`6_P1_plus_P4` stays enabled ONLY for YOLOX-Nano `v2_video()` uploads, disabled on `v2()` FRCNN benchmarks).
- **E. Track lifecycle:** Gating EMA updates (`E1_EMA_MinIoU_045`) helped `MOT17-05` (`+0.39 HOTA`), hurt `MOT17-10` (`-0.16 HOTA, +8 IDSW`), and yielded zero combined HOTA gain (`44.72 -> 44.72`).
- **F. Motion & CMC:** Three milder velocity-damping schedules (`D1`, `D2`, `D3`) improved `MOT17-09` and `MOT17-10` slightly (`+0.2–0.33 HOTA`) while consistently regressing `14 FPS` `MOT17-05` (`38.18 -> 36.87–37.01`); fast CMC (`fast_mode=True`) had near-zero estimation failures (`3 / 2,016` frames across dev) and was kept untouched.

---

## 4. Actual Code Changes Implemented

All baseline presets remain untouched (`TrackerConfig()`, `TrackerConfig.v2()`, `TrackerConfig.v2_video()` all preserve `stage1a_refuse_thresh = 0.0`):

1. [`trackguard/config.py`](../trackguard/config.py#L74) & [`trackguard/config.py`](../trackguard/config.py#L181-L188): Added `stage1a_refuse_thresh: float = 0.0` on `AssociationConfig` and isolated candidate preset `TrackerConfig.v2_candidate()` setting `stage1a_refuse_thresh = 0.65` on top of `v2()`.
2. [`trackguard/tracker/association.py`](../trackguard/tracker/association.py#L104-L138): Added optional `det_hists` parameter to `associate_tracks_to_detections()`; when `enable_appearance` and `stage1a_refuse_thresh > 0.0`, entries with `valid_sim & (sim_mat < stage1a_refuse_thresh)` are masked to `INVALID_COST` before `linear_sum_assignment`.
3. [`trackguard/tracker/tracker.py`](../trackguard/tracker/tracker.py#L202-L210): Passes the already-extracted `det_hists` into Stage 1a (`associate_tracks_to_detections`) ONLY when `enable_appearance and stage1a_refuse_thresh > 0.0`.
4. [`tests/test_v2_improvements.py`](../tests/test_v2_improvements.py#L433-L458): Added `test_stage1a_appearance_veto_blocks_crossing_hijack_and_preserves_baselines` verifying baseline default parity and Stage-1a crossing hijack prevention. Full suite after final edit: **`34 passed, 1 warning in 14.38s`**.

*(All rejected intermediate code branches from Batch 2—`stage1a_appearance_weight`, `appearance_ema_min_iou`, `stage1b_recent_first_sec`—were cleanly removed before finalizing.)*

---

## 5. Controlled Experiments Conducted (`MOT17-05 + 09 + 10`)

Saved in [`results/v2/adv_identity_ablation.json`](../results/v2/adv_identity_ablation.json) (`17` isolated dev evaluations).

### Combined Development Results (All 17 Variants)

| Experiment | Isolated Hypothesis / Change | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN | Tracker FPS* | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`0_Orig_2_0`** | Frozen `TrackerConfig.v2()` baseline | 44.72 | 53.14 | **51.59** | 182 | 436 | 669 | 11,291 | *26.21\** | Baseline |
| `B1_No_PassB` | Disable `Pass B` (`accept = 1.01`) | 44.38 | 52.31 | 51.53 | 189 | 438 | 670 | 11,297 | 12.94 | Rejected (hurts `10`) |
| `B2_Tight_PassB` | Tighten `Pass B` (`0.91`, `1.25h`, `w=0.30`) | 44.38 | 52.31 | 51.53 | 189 | 438 | 670 | 11,297 | 13.98 | Rejected (hurts `10`) |
| `D1_Damp_1p5_1p0` | Velocity damp `after=1.5s, tau=1.0s` | 44.60 | 52.89 | 51.62 | 179 | 436 | 667 | **11,287** | 18.70 | Rejected (hurts `05`) |
| `D2_Damp_1p5_1p5` | Velocity damp `after=1.5s, tau=1.5s` | 44.64 | 52.88 | 51.62 | 179 | 436 | 667 | 11,288 | 16.42 | Rejected (hurts `05`) |
| `D3_Damp_0p5_1p5` | Velocity damp `after=0.5s, tau=1.5s` | 44.56 | 52.53 | 51.59 | 182 | 436 | 670 | 11,289 | 25.18 | Rejected (hurts `05`) |
| `A1_S1a_SoftApp_025` | Stage-1a soft cost weight `0.25` only | 44.71 | 52.91 | 51.55 | 178 | 432 | 673 | 11,300 | 22.29 | Rejected |
| `A2_S1a_Soft025_Veto055` | Soft `0.25` + Stage-1a veto `0.55` | 45.10 | 53.71 | 51.49 | 172 | 430 | 677 | 11,317 | 24.40 | Superseded by veto-only |
| `C1_TwoTier_1b` | Recent-first (`<= 1.0s`) Stage-1b split | 44.55 | 52.97 | 51.62 | 183 | 436 | 663 | 11,288 | 26.01 | Rejected (hurts `05`) |
| `E1_EMA_MinIoU_045` | Skip EMA update when `IoU < 0.45` | 44.72 | 53.02 | 51.57 | 190 | 436 | 664 | 11,293 | 25.43 | Rejected (hurts `10`) |
| `A3_S1a_VetoOnly_050` | Stage-1a veto `0.50` only | 44.84 | 52.92 | 51.50 | 183 | 435 | 674 | 11,308 | 29.51 | Too weak (`IDF1 -0.22`) |
| `A4_S1a_VetoOnly_055` | Stage-1a veto `0.55` only | 45.06 | 53.62 | 51.46 | 180 | 433 | 679 | 11,315 | 26.40 | Improved |
| **`A5_S1a_VetoOnly_060`** | Stage-1a veto `0.60` only | 46.14 | 54.89 | 51.56 | **170** | 428 | 671 | 11,309 | **28.46** | **Strong runner-up (lowest IDSW)** |
| **`A6_S1a_VetoOnly_065`** | **Stage-1a veto `0.65` only** | **46.63** | **55.57** | **51.58** | 173 | **424** | **665** | 11,307 | 18.51 | **Best HOTA/IDF1/Frag (`v2_candidate`)** |
| `A9_S1a_VetoOnly_070` | Stage-1a veto `0.70` only | 45.81 | 55.04 | 51.55 | 181 | 427 | 664 | 11,307 | 29.20 | Past peak (over-veto on `10`) |
| `A7_S1a_Veto060_Soft025` | `0.60` veto + `0.25` soft cost | 45.96 | 54.76 | **51.63** | **169** | **422** | **659** | 11,304 | 25.24 | Slightly below `A5` HOTA/IDF1 |
| `A8_S1a_060_PassA_Grace068` | `0.60` veto + Pass-A `0.68` grace | 46.22 | 54.81 | 51.53 | 171 | 427 | 674 | 11,311 | 27.85 | Negligible delta over `A5` |

*\*Runtime note: `0_Orig_2_0` in `batch1` hit a laptop sleep pause during `MOT17-09` (`0.29 FPS`); its clean dev-set FPS from the prior 9-way run is `26.21 FPS`. `A6` ran under brief background CPU load (`MOT17-05` `16.33` vs `A5` `60.27` and `A9` `33.72 FPS`); `stage1a_refuse_thresh` uses histograms already extracted by `Orig_2_0`, adding `< 0.1 ms/frame` matrix dot products.*

### Per-Sequence Breakdown (`Orig_2_0` vs. `A5_060` vs. `A6_065` vs. `A9_070`)

| Sequence | Variant | HOTA | IDF1 | MOTA | IDSW | Frag | CLR_FP | CLR_FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MOT17-05-FRCNN`** *(Moving Pan, 14 FPS)* | `0_Orig_2_0` | 38.18 | 44.49 | 48.20 | 32 | 85 | 58 | 3,493 |
| | `A5_S1a_VetoOnly_060` | 39.22 (+1.04) | 47.25 (+2.76) | 48.08 | 33 (+1) | 85 (0) | 60 | 3,498 |
| | **`A6_S1a_VetoOnly_065`** | **41.11 (+2.93)** | **50.15 (+5.66)** | **48.45 (+0.25)** | **25 (-7)** | **81 (-4)** | **52 (-6)** | **3,489 (-4)** |
| | `A9_S1a_VetoOnly_070` | 40.84 | 49.50 | 48.32 | 28 | 84 | 55 | 3,492 |
| **`MOT17-09-FRCNN`** *(Static)* | `0_Orig_2_0` | 47.90 | 55.09 | 54.01 | 18 | 46 | 13 | 2,418 |
| | `A5_S1a_VetoOnly_060` | **48.76 (+0.86)** | **56.75 (+1.66)** | **54.33 (+0.32)** | **11 (-7)** | **42 (-4)** | **9 (-4)** | **2,412 (-6)** |
| | **`A6_S1a_VetoOnly_065`** | **48.76 (+0.86)** | **56.75 (+1.66)** | **54.33 (+0.32)** | **11 (-7)** | **42 (-4)** | **9 (-4)** | **2,412 (-6)** |
| | `A9_S1a_VetoOnly_070` | 48.76 | 56.75 | 54.33 | 11 | 42 | 9 | 2,412 |
| **`MOT17-10-FRCNN`** *(Moving Night Crowd)* | `0_Orig_2_0` | 46.31 | 56.67 | **52.41** | 132 | 305 | **598** | **5,380** |
| | `A5_S1a_VetoOnly_060` | 48.12 (+1.81) | **57.96 (+1.29)** | 52.28 (-0.13) | **126 (-6)** | **301 (-4)** | 602 | 5,399 |
| | **`A6_S1a_VetoOnly_065`** | **48.20 (+1.89)** | 57.81 (+1.14) | 52.12 (-0.29) | 137 (+5) | **301 (-4)** | 604 (+6) | 5,406 (+26) |
| | `A9_S1a_VetoOnly_070` | 46.81 | 57.13 | 52.14 | 142 | 301 | 600 | 5,403 |

---

## 6. Improvements, Regressions & Candidate Selection

- **Why `A6_S1a_VetoOnly_065` (`TrackerConfig.v2_candidate()`) is the best-performing candidate:**
  Across the inverted-U curve (`0.50 -> 0.55 -> 0.60 -> 0.65 -> 0.70`), `0.65` delivers the strongest combined identity and overall accuracy gains: **HOTA `+1.91` (`44.72 -> 46.63`)**, **IDF1 `+2.43` (`53.14 -> 55.57`)**, **IDSW `-9` (`182 -> 173`)**, **Frag `-12` (`436 -> 424`)**, and **CLR_FP `-4` (`669 -> 665`)**, lifting **HOTA and IDF1 simultaneously on all three dev sequences** (`+2.93 / +5.66` on `MOT17-05`, `+0.86 / +1.66` on `MOT17-09`, `+1.89 / +1.14` on `MOT17-10`).
- **Honest regressions observed & why `0.60` (`A5`) is a notable alternative:**
  On nighttime `MOT17-10`, `0.65` traded `+1.89 HOTA / +1.14 IDF1` against a minor MOTA dip (`-0.29`), `+5` IDSW (`132 -> 137`), and `+26` FN (`5,380 -> 5,406`) due to Stage 1a rejecting a few low-light matches (`sim ~ 0.61–0.64`) without recovering them in Stage 1b. Meanwhile `0.60` (`A5`) cut `IDSW` across *both* `MOT17-09` (`-7`) and `MOT17-10` (`-6`, combined `182 -> 170`) while still yielding `+1.42 HOTA / +1.75 IDF1`. Pushing to `0.70` clearly over-vetoed (`HOTA` dropped back to `45.81`, `IDSW` climbed to `181`).
- **Should `v2_candidate()` replace `TrackerConfig.v2()` right now?**
  **Not yet — keep it isolated as `TrackerConfig.v2_candidate()`.** It meets every dev acceptance criterion decisively (`HOTA +1.91`, `IDF1 +2.43`, `IDSW -9`, `Frag -12`, `FP -4`, `MOTA -0.01`), and adds zero extra histogram extraction cost, but frozen held-out validation (`MOT17-04`, `MOT17-11`) has intentionally **not** been run during this dev phase. Replace `v2()` only after explicit review and a single clean held-out check confirming generalization without `MOT17-04`/`MOT17-11` leakage.

---

## 7. Remaining Limitations & Recommended Next Steps

### Remaining Limitations
1. **Similar-clothing crossings:** `72-D` HSV histograms cannot reject crossings between two pedestrians wearing dark jackets/jeans (`sim > 0.75`).
2. **One-frame `FN` bump on Stage-1a refusal:** When `stage1a_refuse_thresh` refuses a match, that track skips frame $t$ and only recovers on frame $t+1$ via Stage 1b.
3. **Hard-gate detection dependence:** MOT17 FRCNN misses (`11,291` FN) and `> 4.0 s` complete occlusions remain bounded by detector quality and retention lifetime.

### Recommended Next Steps
1. Review this development report (`0.65` in `TrackerConfig.v2_candidate()` vs `0.60` tradeoff on `MOT17-10`).
2. With explicit approval, run **one** frozen held-out comparison (`Orig 2.0` vs `TrackerConfig.v2_candidate()`) on `MOT17-04` and `MOT17-11`.
3. Only if held-out metrics confirm improvement, promote `stage1a_refuse_thresh` to `v2()` / `v2_video()` and refresh Docker/README docs.

---

## Simple-Language Technical Summary

Until now, TrackGuard AI 2.0 extracted each person's shirt-and-pants colour histogram on every frame, **but completely ignored it for active tracks (`Stage 1a`)**, using appearance only after a person went missing for two or more frames (`Stage 1b`). As a result, `63.8%` of identity switches happened when two active people crossed paths and a track quietly jumped onto the wrong person in one frame. By simply checking that an active track still loosely matches its stored clothing colours (`stage1a_refuse_thresh = 0.65` — a gentle sanity check blocking only severe mismatches while preserving `>99.5%` of normal updates), TrackGuard AI 2.0 jumped `+1.91` HOTA and `+2.43` IDF1 across the development sequences (`+2.93 HOTA / +5.66 IDF1` on moving `MOT17-05`) at essentially zero extra CPU cost. Because held-out test sequences (`MOT17-04`, `MOT17-11`) were kept untouched, this improvement is stored safely in `TrackerConfig.v2_candidate()` for review before promotion.

### 6.6 Final Candidate Held-Out Validation (`docs/final_candidate_heldout_validation.md` & `results/v2/final_candidate_heldout_validation.json`)

# TrackGuard AI 2.0 — Final Candidate Held-Out Validation Report

**Machine-readable results:** [`results/v2/final_candidate_heldout_validation.json`](../results/v2/final_candidate_heldout_validation.json)  
**Frozen split:** [`experiments/sequence_split.md`](../experiments/sequence_split.md) (`MOT17-04-FRCNN` and `MOT17-11-FRCNN`, committed prior to tuning and untouched)  
**Default presets preserved:** Both `TrackerConfig.v2()` (`stage1a_refuse_thresh = 0.0`) and `TrackerConfig.v2_video()` (`stage1a_refuse_thresh = 0.0`) remain unchanged; TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`) and historical reports are completely untouched.

---

## 1. Experimental Setup & Configurations

| Item | Setting |
|---|---|
| **Baseline (`Baseline_v2`)** | `TrackerConfig.v2()` (`enable_appearance=True`, `appearance_v_weight=0.10`, `freeze_size_on_miss=True`, `max_lost_seconds=4.0`, `cmc.enabled=True`, `cmc.fast_mode=True`, `stage1a_refuse_thresh=0.0`) |
| **Candidate (`Candidate_v2_S1a_065`)** | `TrackerConfig.v2_candidate()` — identical to `TrackerConfig.v2()` except `stage1a_refuse_thresh=0.65` |
| **Held-Out Sequences** | `MOT17-04-FRCNN` (Still, `1,050` frames, `30 FPS`, `1920x1080` detections / `960x540` preview, `coord_scale=[2.0, 2.0]`) and `MOT17-11-FRCNN` (Moving, `900` frames, `30 FPS`, `1920x1080` / `960x540`, `coord_scale=[2.0, 2.0]`) |
| **Evaluation Protocol** | Official `MOT17Labels` GT (`56,993` GT boxes, `158` GT IDs), ready-made `-FRCNN` detections (`min_det_confidence=0.50`), `TrackEval` (`HOTA`, `CLEAR @ IoU=0.5`, `Identity @ IoU=0.5`) |
| **Hardware & Software** | Windows 11, Intel64 Family 6 Model 154 Stepping 3 (`16` logical CPUs), Python `3.12.5`, CPU-only execution, `record_diagnostics=True` |
| **CMC Diagnostics Observed** | Identical across baseline and candidate: `1,050/1,050` static deadband frames on `MOT17-04`; `7/900` fallbacks (`0` backward optical-flow passes) on `MOT17-11` |

---

## 2. Per-Sequence Held-Out Results

### A. `MOT17-04-FRCNN` (Stationary Camera, Dense Scene, 1,050 Frames)

| Metric | `Baseline_v2` | `Candidate_v2_S1a_065` | Abs. Change | % Change |
|---|---:|---:|---:|---:|
| **HOTA** | 51.91 | **53.02** | **+1.11** | **+2.14%** |
| **DetA** | **48.74** | 48.59 | -0.15 | -0.31% |
| **AssA** | 55.41 | **57.97** | **+2.56** | **+4.62%** |
| **IDF1** | 58.49 | **60.65** | **+2.16** | **+3.69%** |
| **MOTA** | 53.86 | **53.87** | +0.01 | +0.02% |
| **IDSW** | 32 | **29** | **-3** | **-9.38%** |
| **Frag** | **104** | 105 | +1 | +0.96% |
| **CLR_FP** | **17** | 18 | +1 | +5.88% |
| **CLR_FN** | 21,892 | 21,892 | 0 | 0.00% |
| **Tracker FPS** | 14.54 | **22.71** | +8.17 | +56.19% |
| **End-to-End FPS** | 13.21 | **20.68** | +7.47 | +56.55% |

### B. `MOT17-11-FRCNN` (Moving Camera, Busy Corridor, 900 Frames)

| Metric | `Baseline_v2` | `Candidate_v2_S1a_065` | Abs. Change | % Change |
|---|---:|---:|---:|---:|
| **HOTA** | 45.59 | **52.93** | **+7.34** | **+16.10%** |
| **DetA** | 52.79 | **53.23** | **+0.44** | **+0.83%** |
| **AssA** | 39.38 | **52.66** | **+13.28** | **+33.72%** |
| **IDF1** | 48.95 | **57.52** | **+8.57** | **+17.51%** |
| **MOTA** | 56.55 | **56.91** | **+0.36** | **+0.64%** |
| **IDSW** | 48 | **31** | **-17** | **-35.42%** |
| **Frag** | 63 | 63 | 0 | 0.00% |
| **CLR_FP** | 112 | **103** | **-9** | **-8.04%** |
| **CLR_FN** | 3,940 | **3,932** | **-8** | **-0.20%** |
| **Tracker FPS** | 40.04 | **75.69** | +35.65 | +89.04% |
| **End-to-End FPS** | 35.08 | **66.16** | +31.08 | +88.60% |

---

## 3. Combined Held-Out Results (`MOT17-04` + `MOT17-11`, 1,950 Frames)

| Metric | TrackGuard 1.0 *(Historical Ref.)* | `Baseline_v2` (`2.0`) | `Candidate_v2_S1a_065` | Candidate vs. `Baseline_v2` (Abs. / %) |
|---|---:|---:|---:|---|
| **HOTA** | 46.54 | 50.92 | **53.02** | **+2.10** (**+4.12%**) |
| **DetA** | 49.03 | **49.41** | 49.36 | -0.05 (-0.10%) |
| **AssA** | 44.26 | 52.56 | **57.04** | **+4.48** (**+8.52%**) |
| **IDF1** | 51.56 | 56.87 | **60.11** | **+3.24** (**+5.70%**) |
| **MOTA** | 54.08 | 54.31 | **54.37** | **+0.06** (**+0.11%**) |
| **IDSW** | 142 | 80 | **60** | **-20** (**-25.00%**) |
| **Frag** | 181 | **167** | 168 | +1 (+0.60%) |
| **CLR_FP** | 159 | 129 | **121** | **-8** (**-6.20%**) |
| **CLR_FN** | 25,868 | 25,832 | **25,824** | **-8** (**-0.03%**) |
| **Tracker FPS** | — *(40.53 historical)* | 20.59 | **33.55** | +12.96 (+62.94%)* |
| **End-to-End FPS** | — *(36.10 historical)* | 18.54 | **30.29** | +11.75 (+63.38%)* |

*\*Runtime note: TrackGuard 1.0 historical FPS (`40.53` / `36.10`) is listed for context only from [`results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json`](../results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json) and is not directly timed against this session. Within this paired run, `Baseline_v2` experienced transient laptop CPU throttling on `MOT17-04` (`14.54 FPS`, vs `29.91 FPS` historically); algorithmically, `Candidate_v2_S1a_065` only adds one tiny `[N_active x M]` matrix dot product over already-computed `det_hists`, so its real CPU cost matches `Baseline_v2` within measurement variance (while preventing track explosion/swaps can slightly reduce downstream work).*

---

## 4. Generalisation Analysis

1. **Does the candidate improve both held-out sequences or only one?**  
   It improves **both** held-out sequences clearly: `MOT17-04` gains `+1.11` HOTA (`+2.56` AssA, `+2.16` IDF1, `-3` IDSW) and `MOT17-11` gains `+7.34` HOTA (`+13.28` AssA, `+8.57` IDF1, `-17` IDSW).
2. **Does it improve identity preservation without damaging detection performance?**  
   **Yes.** Association accuracy (`AssA`) surges from `52.56 -> 57.04` (`+8.52%`) and `IDF1` rises from `56.87 -> 60.11` (`+5.70%`), while detection accuracy (`DetA`) stays essentially identical (`49.41 -> 49.36`, `-0.05`) and total `CLR_FP` (`129 -> 121`) and `CLR_FN` (`25,832 -> 25,824`) both actually decrease slightly.
3. **Does it reduce ID switches and fragmentation?**  
   **ID switches dropped sharply by `-25.00%` (`80 -> 60`)**—cutting switches on both stationary `MOT17-04` (`32 -> 29`) and moving `MOT17-11` (`48 -> 31`). Fragmentation remained practically unchanged (`167 -> 168`: unchanged at `63` on `MOT17-11` and `+1` from `104 -> 105` on `MOT17-04`).
4. **Does it introduce any regressions?**  
   Regressions are negligible: on `MOT17-04`, `DetA` shifted `-0.15` (`48.74 -> 48.59`), `Frag` increased by `+1` (`104 -> 105`), and `CLR_FP` increased by `+1` (`17 -> 18`), all overwhelmingly outweighed by `+1.11` HOTA, `+2.16` IDF1, and `-3` IDSW. On `MOT17-11`, **zero** metrics regressed.
5. **Is the improvement consistent across moving-camera and stationary-camera conditions?**  
   **Yes**, and it is especially effective under moving-camera corridor congestion (`MOT17-11`: `HOTA +7.34`, `IDF1 +8.57`, `IDSW -35.42%`), where close foreground pedestrians cross past each other as camera parallax shifts overlapping boxes into adjacent gates.
6. **Is the candidate genuinely better than the existing TrackGuard AI 2.0 baseline?**  
   **Yes.** Paired against historical TrackGuard 1.0 (`46.54` HOTA / `51.56` IDF1 / `142` IDSW), `Baseline_v2` moved metrics to `50.92 / 56.87 / 80`, and `Candidate_v2_S1a_065` pushes them further to **`53.02 / 60.11 / 60`** (`+6.48` HOTA, `+8.55` IDF1, and `-57.7%` IDSW vs. TrackGuard 1.0) using a single, interpretable `stage1a_refuse_thresh = 0.65` guard over already-computed HSV embeddings.

---

## 5. Limitations & Remaining Failure Cases

- **`60` ID switches remain (`29` on `04`, `31` on `11`):** Crossings between similarly dressed pedestrians (`sim >= 0.65` on 72-D HSV colour) and multi-second occlusions beyond `max_lost_seconds = 4.0 s` still require discriminative CNN ReID embeddings or a long-term track gallery.
- **Slight fragmentation trade-off (`+1` on `MOT17-04`):** When `stage1a_refuse_thresh = 0.65` rejects an abrupt shadow/lighting drop on a single frame without a fallback match, that track skips one frame before re-associating via Stage 1b on the next frame.
- **Uploaded-video applicability:** `Candidate_v2_S1a_065` was evaluated here against frozen MOT17 benchmark `v2()`; user-uploaded `v2_video()` (`YOLOX-Nano` + `P1 + P4`) keeps `stage1a_refuse_thresh = 0.0` until explicitly tested/approved separately.

---

## 6. Final Recommendation

**A. Candidate is supported by held-out evidence and can be considered for a future default change.**

### 6.7 TrackGuard 2.0 & 1.0 Genuine ID-Switch Analyses

#### TrackGuard AI 2.0 ID-Switch Evidence (`evidence/id_switch_summary.md`)

# TrackGuard AI 2.0 — Three Genuine ID-Switch Investigations

All three primary cases below come directly from TrackGuard AI 2.0 tracking outputs evaluated against official MOT17 ground-truth (`gt/gt.txt`) annotations using Hungarian matching (`IoU >= 0.50`).

- **Visual legend in screenshots:** **Yellow outline** = ground-truth bounding box; **Green box** = assigned track ID *before* the switch; **Red box** = reassigned track ID *after* the switch; **Gray boxes** = neighboring active tracks.
- **Verification classification:** Cases 1–3 are **ground-truth-verified** on MOT17 (`TrackerConfig.v2()` held-out evaluation and `TrackerConfig.v2_video()`/`P1+P4` moving-camera evaluation). Section 4 records a clearly separated **visually assessed (non-GT)** observation on a user-uploaded street video for completeness.

---

## Case 1: Held-Out Still Camera — Stage-1a Crossing Hijack (`MOT17-04-FRCNN`)

- **Configuration:** Original TrackGuard AI 2.0 (`TrackerConfig.v2()`, CMC enabled, `P1–P4` disabled)
- **Sequence & Camera:** `MOT17-04-FRCNN` (Held-out test split, still elevated street camera, `1920x1080` at `30 FPS`)
- **Ground-Truth Identity:** `GT 85`
- **Frames:** Frame `36` (`ID 19`) -> Frame `53` (`ID 31`), **gap = 17 frames (`0.57 s`)**
- **Evidence:** ![Case 1 Before/After](evidence/id_switch_examples/case1_mot17_04_gt85_id19_to_31.png)

### Observed Evidence & Diagnostics
- **Frame 36 (Before):** `GT 85` (`[410.0, 66.0, 51.0, 165.0]`) was tracked by confirmed `ID 19` (`[402.5, 75.9, 44.4, 163.3]`, `IoU(ID 19, GT 85) = 0.58`), closely overlapping nearby pedestrian `GT 89` (`IoU(ID 19, GT 89) = 0.52`).
- **Frames 37–51 (During Crossing):** `GT 85` became partially occluded while walking behind/near `GT 89`, so `GT 85`'s high-confidence FRCNN IoU fell from `0.68` (Frame 43) down to `0.19` (Frame 50) and `0.13` (Frame 51). Meanwhile `GT 89` kept steady detections.
- **Frame 53 (After):** `GT 85` (`[393.0, 50.0, 49.0, 160.0]`) re-acquired a strong detection (`conf = 0.991`, `IoU_with_GT = 0.912`). Because `ID 19` had remained locked onto `GT 89` (`IoU(ID 19, GT 89) = 0.89`, `IoU(ID 19, GT 85) = 0.08`), `GT 85` initialized a brand-new track **`ID 31`** (tentative at Frame 52, confirmed at Frame 53, `IoU_with_GT = 0.907`).
- **CMC Status:** `static_camera_deadband` (`used_fallback=True` by design on a stationary camera).

### Root Cause
In `trackguard/tracker/tracker.py` (`TrackGuardTracker.step`), confirmed tracks with `time_since_update <= 1` go through **Stage 1a** (`associate_tracks_to_detections`), which uses purely geometric cost (`iou_weight=0.65`, `center_dist_weight=0.25`, `scale_weight=0.10`) without consulting the HSV clothing-colour similarity stored on `Track.appearance_hist`. Because `ID 19` matched `GT 89` continuously (`time_since_update == 0`), Stage 1b's appearance veto (`0.75`) never triggered to reject the identity swap during the crossing.

---

## Case 2: Held-Out Moving Camera — Foreground Occlusion & Stage-1a Swap (`MOT17-11-FRCNN`)

- **Configuration:** Original TrackGuard AI 2.0 (`TrackerConfig.v2()`, CMC enabled, `P1–P4` disabled)
- **Sequence & Camera:** `MOT17-11-FRCNN` (Held-out test split, forward-moving handheld corridor camera, `1920x1080` at `30 FPS`)
- **Ground-Truth Identity:** `GT 14` (foreground shopper, `203x656` px at Frame 314)
- **Frames:** Frame `314` (`ID 10`) -> Frame `338` (`ID 24`), **gap = 24 frames (`0.80 s`)**
- **Evidence:** ![Case 2 Before/After](evidence/id_switch_examples/case2_mot17_11_gt14_id10_to_24.png)

### Observed Evidence & Diagnostics
- **Frame 314 (Before):** `GT 14` (`[1262.0, 168.0, 203.0, 656.0]`) was accurately tracked by `ID 10` (`[1284.5, 166.7, 181.7, 653.6]`, `IoU = 0.88`).
- **Frames 315–336 (During Passing Occlusion):** At Frame 315, a dark-clothed foreground shopper (`GT 25` / adjacent path) crossed in front of `GT 14`. `GT 14` dropped below the `0.50` detector gate (`hi_det_iou = 0.28`; an accurate `0.92`-IoU detection existed below `0.50`), whereas an overlapping passerby detection fell within `ID 10`'s Stage-1a association gate. `ID 10` matched onto the passerby (`[1077.5, 198.0, 133.4, 507.7]`) at Frame 315 and continued tracking `GT 25` (`IoU = 0.70` at Frame 316, `0.94` at Frame 337, `0.92` at Frame 338).
- **Frame 338 (After):** `GT 14` (`[1236.0, 170.0, 249.0, 684.0]`) regained clean high-confidence detections (`conf = 0.996`, `IoU_with_GT = 0.953`), with high visual similarity (`app_sim = 0.902`) to `ID 10`'s stored white-shirt histogram. Because `ID 10` was still actively occupied by `GT 25`, `GT 14` spawned a new track **`ID 24`** (tentative Frame 337, confirmed Frame 338, `IoU_with_GT = 0.963`).
- **CMC Status:** Fast CMC ran cleanly at Frame 338 (`180` RANSAC inliers, `median_residual = 0.236 px`, `used_fallback = False`).

### Root Cause
Although optical-flow RANSAC CMC accurately compensated global camera motion, global 2D affine compensation cannot separate crossing foreground people. Two Stage-1a interactions caused the switch: (1) high-confidence threshold `min_det_confidence = 0.50` skipped `GT 14`'s `0.92`-IoU low-confidence box at Frame 315, and (2) Stage 1a (`associate_tracks_to_detections`) does not enforce an HSV appearance consistency check, allowing active track `ID 10` to transfer onto an differently dressed passerby (`GT 25`) without freezing or coasting `ID 10` for Stage-1b appearance recovery.

---

## Case 3: Uploaded-Video Preset (`v2_video` / `P1 + P4`) — Stage-1a High-Confidence Priority Steal (`MOT17-05-FRCNN`)

- **Configuration:** Uploaded-Video Preset (`TrackerConfig.v2_video()` — CMC enabled, `P1` guarded low-conf + `P4` duplicate suppression enabled; evaluated in `6_P1_plus_P4` on `MOT17-05-FRCNN`)
- **Sequence & Camera:** `MOT17-05-FRCNN` (Handheld lateral-panning street camera, `640x480` at `14 FPS`)
- **Ground-Truth Identity:** `GT 36` (child in white/pink, `52x126` px at Frame 305 -> `63x133` px at Frame 311)
- **Frames:** Frame `305` (`ID 22`) -> Frame `311` (`ID 24`), **gap = 6 frames (`0.43 s`, well within `max_lost_seconds = 4.0 s`)**
- **Evidence:** ![Case 3 Before/After](evidence/id_switch_examples/case3_mot17_05_gt36_id22_to_24.png)

### Observed Evidence & Diagnostics
- **Frame 305 (Before):** `GT 36` (`[338.0, 191.0, 52.0, 126.0]`) was tracked by newly confirmed `ID 22` (`[340.2, 187.7, 51.8, 128.2]`, `hi_iou = 0.88`), closely adjacent to background pedestrian `GT 33`.
- **Frame 306 (Switch Frame):** `GT 36`'s high-confidence detection dropped out (`hi_iou = 0.18`), leaving an accurate `0.79`-IoU detection in the `[0.20, 0.50)` low-confidence range. However, neighboring `GT 33` produced a high-confidence detection inside `ID 22`'s Stage-1a geometric gate, so `ID 22` matched `GT 33` (`[375.6, 163.5, 57.2, 147.3]`, `IoU(ID 22, GT 33) = 0.82`) **before** `P1` Stage-3b low-confidence recovery could run (`low_matches = []`).
- **Frames 307–311 (After):** `ID 22` remained actively attached to `GT 33` (`time_since_update == 0` continuously through Frame 311, `IoU(ID 22, GT 33) = 0.82`). When `GT 36` regained a high-confidence detection at Frame 307 (`hi_iou = 0.73`), Step 4 initialized tentative track **`ID 24`**, which survived brief F308–F310 misses (`tentative_max_age = 3`) and confirmed at Frame 311 (`[359.8, 186.2, 60.5, 137.8]`, `IoU_with_GT = 0.892`). Track `ID 22` was never terminated (`lost_seconds == 0.0`).
- **CMC Status:** Fast CMC ran cleanly across Frames 305–311 (`94–107` RANSAC inliers, `used_fallback = False`).

### Root Cause & Engineering Insight
Because `Stage 1a` matches high-confidence detections strictly before `Stage 3b` (`P1`), an active track whose target momentarily dips to `[0.20, 0.50)` can still be claimed in Stage 1a by an overlapping high-confidence neighbor without checking HSV clothing similarity. Note that this is a genuine **active-track identity switch** (`gap = 0.43 s`, both `ID 22` and `GT 36` continuously present), distinct from track expiration after `max_lost_seconds = 4.0 s`.

---

## 4. Visually Assessed Non-GT Check (User-Uploaded Street Clip)

For uploaded videos without MOT17 ground truth (`pexels_13s.mp4`, `401` frames, `30 FPS`, YOLOX-Nano `conf_threshold=0.20`), visual frame-by-frame inspection showed that enabling **P1 + P4** (`TrackerConfig.v2_video()`) reduced confirmed short-track clutter (`<10` hits: `7 -> 1`), cut trajectory gaps (`126 -> 73`), and eliminated `6` of `10` observed visual ID handoffs present in Original 2.0. The remaining `4` visual handoffs occurred when stationary/slow-walking pedestrians became fully occluded (`0` YOLOX-Nano detections) for `> 1.5–4.0 s` or experienced steep Kalman drift without velocity damping (`P3`, intentionally kept off after causing regressions on `MOT17-10`). *Because no external ground truth exists for that clip, these counts are explicitly reported as visually assessed rather than ground-truth verified.*

#### Historical TrackGuard AI 1.0 ID-Switch Evidence (`results/id_switches/analysis.md`)

# Three Genuine ID-Switch Investigations

All three cases were extracted directly from TrackGuard MOT17 outputs and compared against official `gt/gt.txt` annotations. Yellow inner outlines indicate the Ground-Truth bounding box; green indicates the track ID *before* the switch; red indicates the track ID *after* the switch.

---

## Case 1: Crossing Pedestrian Identity Swap (No Appearance Cue)
- **Sequence & Version:** `MOT17-02-FRCNN` (Still camera, 30 FPS) — Baseline
- **Ground-Truth Target:** `GT 62`
- **Frames:** Frame `144` (Track `ID 15`) -> Frame `145` (Track `ID 23`), **gap = 1 frame**
- **Evidence:** ![Case 1 Before/After](results/id_switches/switch_1_mot17_02_crossing.png)
- **Observed Data:**
  - Frame 144: `GT 62` box `[525.0, 456.0, 30.0, 69.0]` was tracked as `ID 15` (`[533.27, 455.53, 27.26, 70.91]`).
  - Before Frame 145: `ID 15` (`state=confirmed`) predicted center `[547.14, 490.77, 26.95, 70.67]`, while a nearby younger track `ID 23` (created at frame 143) overlapped the leftward-shifted `GT 62` detection (`[519.61, 459.63, 29.23, 72.31]`, IoU with GT = `0.634`).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/association.py` (`build_cost_matrix` + `linear_sum_assignment`), association relies strictly on geometric IoU (`iou_weight=0.65`), normalized center distance (`center_dist_weight=0.25`), and scale consistency (`scale_weight=0.10`). When a crossing neighbor (`ID 23`) briefly aligned closer to `GT 62`'s frame-145 detection than `ID 15`'s forward-predicted box, Hungarian minimization assigned `ID 23` to `GT 62` and diverted `ID 15` to an adjacent detection.
- **How to Improve:**
  Add a lightweight appearance similarity term (e.g., color histogram / MobileNet ReID cosine distance) inside `build_cost_matrix`, or weight confirmed-track velocity smoothness more strongly when two confirmed/tentative tracks have overlapping IoU gates.

---

## Case 2: Camera-Induced Prediction Drift During Brief Detection Gap
- **Sequence & Version:** `MOT17-05-FRCNN` (Moving camera, 14 FPS) — Baseline
- **Ground-Truth Target:** `GT 117`
- **Frames:** Frame `13` (Track `ID 3`) -> Frame `31` (Track `ID 5`), **gap = 18 frames**
- **Evidence:** ![Case 2 Before/After](results/id_switches/switch_2_mot17_05_camera_drift.png)
- **Observed Data:**
  - Frame 13: `GT 117` (`[392.0, 216.0, 12.0, 32.0]`) was tracked as `ID 3` (`[390.19, 218.0, 14.86, 33.21]`).
  - Frames 14–30: `GT 117` missed detections for 17 consecutive frames while the handheld camera panned left (shifting stationary background objects rightward in image coordinates).
  - Frame 31: `ID 3` was still alive (`time_since_update=17 <= max_age=30`), but its uncompensated Kalman prediction drifted to center `[534.99, 243.89, 16.54, 33.29]` while the reappearing target (`GT 117` at `[463.0, 206.0, 15.0, 38.0]`) was matched to `ID 5` (`[462.45, 206.48, 17.05, 39.41]`).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/tracker.py` (`step`) with `cmc.enabled=False`, `ID 3`'s Kalman state propagated using stale image-space velocity without camera ego-motion correction. By frame 31, the predicted center (`cx=535.0`) was `~64.5 px` away from the true detection (`cx=470.5`) on a `16.5x33.3` box (`diag=37.2 px`), yielding `IoU = 0.0` and `norm_center_dist = 1.73 > max_center_dist_gate (1.25)`. Hard gating in `build_cost_matrix` set the cost to `INVALID_COST`, blocking re-association and letting `ID 5` claim the detection.
- **How to Improve:**
  Enable Camera Motion Compensation (`cmc.enabled=True`, implemented in Version B) and damp stale velocity (`vx, vy`) during multi-frame occlusions so missed tracks do not overshoot under panning motion.

---

## Case 3: Long Occlusion Exceeding Track Retention (`max_age`)
- **Sequence & Version:** `MOT17-11-FRCNN` (Moving camera, 30 FPS) — Improved (+ CMC)
- **Ground-Truth Target:** `GT 13`
- **Frames:** Frame `32` (Track `ID 9`) -> Frame `86` (Track `ID 15`), **gap = 54 frames**
- **Evidence:** ![Case 3 Before/After](results/id_switches/switch_3_mot17_11_long_occlusion.png)
- **Observed Data:**
  - Frame 32: `GT 13` (`[1517.0, 364.0, 46.0, 136.0]`) was tracked as `ID 9` (`[1516.97, 362.72, 50.5, 137.16]`).
  - Frames 33–85: `GT 13` lost detections for 53 frames as foreground shoppers passed across the right railing. Even though CMC accurately tracked camera motion at frame 86 (`300/300` RANSAC inliers, `median_residual=0.307 px`, `tx_seq=-9.56 px`, `ty_seq=-6.29 px`), `ID 9` had already transitioned to `TrackState.DELETED` (`old_track_present_before_step=False`).
  - Frame 85–86: When `GT 13` re-emerged (`[1528.0, 417.0, 46.0, 136.0]`), a brand-new tentative track `ID 15` (created at frame 85) matched and confirmed on it (`IoU = 0.861` with det, `0.921` with GT).
- **Root Cause & Responsible Association Decision:**
  In `trackguard/tracker/track.py` (`Track.mark_missed`), `time_since_update > max_age (30 frames = 1.0 s at 30 FPS)` permanently moves `ID 9` to `DELETED` and removes it from `self.tracks` in `tracker.py`. Because no deleted-track gallery or appearance embedding exists, re-appearance after 1.8 seconds always spawns a fresh track ID.
- **How to Improve:**
  Maintain a short-term "lost track" gallery (e.g., up to 90–150 frames) paired with a lightweight ReID appearance embedding (OSNet-x0.25 ONNX) so geometric CMC + appearance matching can re-link targets occluded beyond `max_age`.

---

## 7. Architecture and Application

### 7.1 Full-Stack Deployment Architecture

- **Gateway (`gateway/nginx.conf`, `gateway/Dockerfile`):** Single-origin Nginx reverse proxy listening on host port `8081` (`8081:80` in `docker-compose.yml` so 2.0 coexists alongside 1.0 on port `8080`). Routes `/` to static `frontend:80` and proxies `/health`, `/track`, `/samples`, `/docs`, and `/openapi.json` to `tracker:8000` with `proxy_buffering off` and `180s` timeouts.
- **Backend (`backend/app/main.py`, `backend/app/job_manager.py`):** FastAPI service initializing one shared `YOLOXOnnxDetector(conf_threshold=0.20)` and `JobManager(max_workers=2)` backed by `ThreadPoolExecutor`. Validates video uploads (`<= 20.0 s`, `<= 100 MB`, `.mp4/.webm/.avi/.mov/.mkv/.m4v`), returns `202` with `job_id`, processes frames asynchronously using `TrackerConfig.v2_video()` (`P1 + P4`, `P2/P3` off), renders color-coded boxes + trailing 20-frame paths + HUD, and transcodes via `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) for browser playback.
- **Frontend (`frontend/src/App.tsx`, `frontend/src/components/TrajectoryViewer.tsx`, `frontend/src/types.ts`):** React 18 + TypeScript + Vite dashboard supporting drag-and-drop upload, one-click bundled sample launch (`samples/mot17_05_moving_8s.mp4`), `CMC` vs. `Baseline` selector (keeping internal `P1–P4` knobs unexposed), live polling progress bar (`500 ms`), side-by-side Original vs. Annotated MP4 players, Identity Registry (`first_seen`, `last_seen`, `hits`, timeline bars), and interactive SVG 2D trajectory visualization.
- **UI Screenshots Note:** No frontend UI screenshots are saved inside the `TrackGuard AI 2.0` repository directory itself (live Docker dashboard verification screenshots were captured outside the repo in the conversation's artifact cache). Therefore, the React UI source files are included verbatim below rather than linking missing relative UI image files.

### 7.2 Infrastructure & Container Configurations

**File:** `docker-compose.yml`

```yaml
services:
  tracker:
    build:
      context: .
      dockerfile: backend/Dockerfile
    container_name: trackguard2-tracker
    restart: unless-stopped
    environment:
      - TRACKGUARD_MODEL_PATH=/app/models/yolox_nano.onnx
      - TRACKGUARD_STORAGE_DIR=/app/backend/storage
    healthcheck:
      test: ["CMD", "curl", "-fsS", "http://localhost:8000/health"]
      interval: 15s
      timeout: 5s
      retries: 5
      start_period: 15s

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    container_name: trackguard2-frontend
    restart: unless-stopped

  gateway:
    build:
      context: ./gateway
      dockerfile: Dockerfile
    container_name: trackguard2-gateway
    ports:
      - "8081:80"
    depends_on:
      tracker:
        condition: service_healthy
      frontend:
        condition: service_started
    restart: unless-stopped
```

**File:** `gateway/nginx.conf`

```nginx
server {
    listen 80;
    client_max_body_size 110M;

    # Required tracking API endpoints exposed at the single gateway address
    location = /health {
        proxy_pass http://tracker:8000/health;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /track {
        proxy_pass http://tracker:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 180s;
        proxy_send_timeout 180s;
        proxy_buffering off;
    }

    location /samples {
        proxy_pass http://tracker:8000;
        proxy_set_header Host $host;
    }

    location ~ ^/(docs|openapi\.json) {
        proxy_pass http://tracker:8000;
        proxy_set_header Host $host;
    }

    # React web dashboard
    location / {
        proxy_pass http://frontend:80;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

**File:** `gateway/Dockerfile`

```dockerfile
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
```

**File:** `backend/Dockerfile`

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRACKGUARD_MODEL_PATH=/app/models/yolox_nano.onnx \
    TRACKGUARD_STORAGE_DIR=/app/backend/storage

WORKDIR /app

# Install ffmpeg for browser-compatible H.264 MP4 output and minimal OpenCV runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY trackguard/ ./trackguard/
COPY backend/ ./backend/
COPY samples/ ./samples/
COPY pyproject.toml .

# Pre-fetch lightweight YOLOX-Nano ONNX weights (3.66 MB) so runtime works out of the box
RUN python -c "from trackguard.detector.yolox_onnx import YOLOXOnnxDetector; YOLOXOnnxDetector('/app/models/yolox_nano.onnx')"

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**File:** `frontend/Dockerfile`

```dockerfile
FROM node:22-alpine AS build

WORKDIR /app
COPY package.json ./
RUN npm install --no-audit --no-fund
COPY tsconfig.json vite.config.ts index.html ./
COPY src/ ./src/
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
```

**File:** `requirements.txt`

```text
fastapi>=0.115.0,<1.0.0
uvicorn[standard]>=0.30.0,<1.0.0
python-multipart>=0.0.9
numpy>=1.26.0,<3.0.0
scipy>=1.12.0
opencv-python-headless>=4.9.0
onnxruntime>=1.18.0
```

### 7.3 React Frontend Implementation

**File:** `frontend/src/types.ts`

```typescript
export interface TrajectoryPoint {
  frame: number;
  bbox: [number, number, number, number];
  cx: number;
  cy: number;
}

export interface TrackSummary {
  track_id: number;
  class_name?: string;
  first_seen_frame: number;
  last_seen_frame: number;
  first_seen_sec: number;
  last_seen_sec: number;
  total_hits: number;
  confidence: number;
  trajectory: TrajectoryPoint[];
}

export interface JobMetadata {
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  duration_sec: number;
  processing_time_sec: number;
  processing_fps: number;
  tracker_mode: string;
  cmc_enabled: boolean;
  cmc_fallbacks: number;
  detector_backend: string;
  total_tracks: number;
}

export interface TrackJobResponse {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress: number;
  processed_frames: number;
  total_frames: number;
  message: string;
  error: string | null;
  original_video_url: string | null;
  annotated_video_url: string | null;
  metadata: JobMetadata | null;
  tracks: TrackSummary[] | null;
}

export interface HealthResponse {
  status: string;
  ready: boolean;
  version: string;
  tracker: string;
  tracker_mode: string;
  detector: string;
  detector_backend: string;
}

export interface SampleInfo {
  name: string;
  size_bytes: number;
}
```

**File:** `frontend/src/components/TrajectoryViewer.tsx`

```tsx
import React from "react";
import { TrackSummary } from "../types";

interface Props {
  tracks: TrackSummary[];
  width: number;
  height: number;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number) => void;
}

function trackColor(trackId: number): string {
  const hue = (trackId * 47 * 2) % 360;
  return `hsl(${hue}, 82%, 60%)`;
}

export const TrajectoryViewer: React.FC<Props> = ({
  tracks,
  width,
  height,
  selectedTrackId,
  onSelectTrack,
}) => {
  const safeW = Math.max(width, 1);
  const safeH = Math.max(height, 1);

  if (tracks.length === 0) {
    return (
      <div className="empty-box">
        No confirmed tracks recorded in this video clip.
      </div>
    );
  }

  return (
    <div className="trajectory-wrapper">
      <svg
        viewBox={`0 0 ${safeW} ${safeH}`}
        className="trajectory-svg"
        role="img"
        aria-label="2D image-plane track trajectories"
      >
        {/* Subtle coordinate grid */}
        <line x1={safeW / 2} y1={0} x2={safeW / 2} y2={safeH} stroke="#1f2d3d" strokeDasharray="6 6" />
        <line x1={0} y1={safeH / 2} x2={safeW} y2={safeH / 2} stroke="#1f2d3d" strokeDasharray="6 6" />

        {tracks.map((trk) => {
          const isSelected = selectedTrackId === trk.track_id;
          const dimOther = selectedTrackId !== null && !isSelected;
          const color = trackColor(trk.track_id);
          const pts = trk.trajectory.map((p) => `${p.cx},${p.cy}`).join(" ");
          const first = trk.trajectory[0];
          const last = trk.trajectory[trk.trajectory.length - 1];

          return (
            <g
              key={trk.track_id}
              style={{ cursor: "pointer", opacity: dimOther ? 0.22 : 1 }}
              onClick={() => onSelectTrack(trk.track_id)}
            >
              {pts && (
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth={isSelected ? 4 : 2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={pts}
                />
              )}
              {first && (
                <circle
                  cx={first.cx}
                  cy={first.cy}
                  r={isSelected ? 5 : 3}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                />
              )}
              {last && (
                <>
                  <circle cx={last.cx} cy={last.cy} r={isSelected ? 6 : 4} fill={color} />
                  <text
                    x={Math.min(safeW - 32, last.cx + 7)}
                    y={Math.max(16, last.cy - 6)}
                    fill={color}
                    fontSize={Math.max(12, Math.round(safeW / 46))}
                    fontWeight={isSelected ? 700 : 500}
                  >
                    #{trk.track_id}
                  </text>
                </>
              )}
            </g>
          );
        })}
      </svg>
      <div className="trajectory-legend">
        <span>Hollow circle: First seen</span>
        <span>Filled dot: Last seen</span>
        <span>Click any trajectory or row to isolate ID</span>
      </div>
    </div>
  );
};
```

**File:** `frontend/src/App.tsx`

```tsx
import React, { useEffect, useRef, useState } from "react";
import { TrajectoryViewer } from "./components/TrajectoryViewer";
import { HealthResponse, SampleInfo, TrackJobResponse } from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mode, setMode] = useState<"cmc" | "baseline">("cmc");
  const [dragActive, setDragActive] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [job, setJob] = useState<TrackJobResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);

  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data: HealthResponse) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => setHealthError(String(err)));

    fetch(`${API_BASE}/samples`)
      .then((r) => (r.ok ? r.json() : { samples: [] }))
      .then((data) => setSamples(data.samples || []))
      .catch(() => setSamples([]));

    return () => {
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
      }
    };
  }, []);

  const stopPolling = () => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const startPolling = (jobId: string) => {
    stopPolling();
    pollRef.current = window.setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/track/${jobId}`);
        if (!res.ok) {
          throw new Error(`Status check failed (HTTP ${res.status})`);
        }
        const data: TrackJobResponse = await res.json();
        setJob(data);
        if (data.status === "completed") {
          stopPolling();
          if (data.tracks && data.tracks.length > 0) {
            setSelectedTrackId(data.tracks[0].track_id);
          }
        } else if (data.status === "failed") {
          stopPolling();
          setErrorMsg(data.error || "Tracking job failed.");
        }
      } catch (err) {
        stopPolling();
        setErrorMsg(err instanceof Error ? err.message : "Failed to poll job status.");
      }
    }, 500);
  };

  const handleUploadSubmit = async () => {
    if (!selectedFile) {
      setErrorMsg("Please choose a video file (up to 20 seconds) before starting.");
      return;
    }
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSubmitting(true);
    stopPolling();

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("mode", mode);

      const res = await fetch(`${API_BASE}/track`, {
        method: "POST",
        body: formData,
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || `Upload rejected (HTTP ${res.status})`);
      }
      const created: TrackJobResponse = body;
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setJob(null);
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSampleRun = async (sampleName: string) => {
    setErrorMsg(null);
    setSelectedTrackId(null);
    setSubmitting(true);
    stopPolling();
    try {
      const res = await fetch(
        `${API_BASE}/track/sample/${encodeURIComponent(sampleName)}?mode=${mode}`,
        { method: "POST" }
      );
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || `Sample launch failed (HTTP ${res.status})`);
      }
      const created: TrackJobResponse = body;
      setJob(created);
      startPolling(created.job_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start sample tracking.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setSelectedFile(e.dataTransfer.files[0]);
      setErrorMsg(null);
    }
  };

  const tracks = job?.tracks || [];
  const meta = job?.metadata || null;
  const isRunning = job?.status === "queued" || job?.status === "processing";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>TrackGuard AI</h1>
          <p>Motion-Aware Multi-Object Tracking &amp; Identity Preservation Dashboard</p>
        </div>
        <div className="health-pill">
          <span className={`dot ${health?.ready ? "ok" : healthError ? "err" : ""}`} />
          {health ? (
            <span>
              v{health.version} &middot; {health.tracker} &middot; {health.detector} ({health.detector_backend})
            </span>
          ) : healthError ? (
            <span>Service offline: {healthError}</span>
          ) : (
            <span>Checking service readiness...</span>
          )}
        </div>
      </header>

      <section className="card">
        <h2>1. Upload Video Clip (Max 20 Seconds)</h2>
        <div className="controls-grid">
          <div
            className={`dropzone ${dragActive ? "active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
          >
            <div>
              <strong>Select or drop a video clip</strong>{" "}
              <span style={{ color: "#8fa3b8", fontSize: "0.84rem" }}>
                (.mp4, .webm, .avi, .mov &mdash; up to 20s)
              </span>
            </div>
            <div className="file-row">
              <input
                type="file"
                accept="video/*,.mp4,.webm,.avi,.mov,.mkv"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setSelectedFile(f);
                  setErrorMsg(null);
                }}
              />
              {selectedFile && (
                <span style={{ fontSize: "0.82rem", color: "#38bdf8" }}>
                  {selectedFile.name} ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
                </span>
              )}
            </div>
            <div className="file-row">
              <button
                className="btn"
                onClick={handleUploadSubmit}
                disabled={submitting || isRunning || !selectedFile}
              >
                {submitting ? "Uploading..." : isRunning ? "Processing..." : "Run TrackGuard"}
              </button>
              {samples.map((s) => (
                <button
                  key={s.name}
                  className="btn btn-secondary"
                  onClick={() => handleSampleRun(s.name)}
                  disabled={submitting || isRunning}
                >
                  Run Sample: {s.name}
                </button>
              ))}
            </div>
          </div>

          <div className="mode-panel">
            <div>
              <label htmlFor="tracker-mode">Tracker Configuration</label>
              <select
                id="tracker-mode"
                className="select-input"
                value={mode}
                onChange={(e) => setMode(e.target.value as "cmc" | "baseline")}
                disabled={isRunning}
              >
                <option value="cmc">Version B: Improved (Kalman + Custom Assoc + CMC)</option>
                <option value="baseline">Version A: Baseline (Kalman + Custom Assoc)</option>
              </select>
            </div>
            <div style={{ fontSize: "0.8rem", color: "#8fa3b8" }}>
              Runs YOLOX-Nano CPU detection followed by global background optical-flow RANSAC camera motion compensation and Hungarian assignment.
            </div>
          </div>
        </div>
      </section>

      {errorMsg && (
        <div className="alert error" role="alert">
          <strong>Input / Processing Error:</strong> {errorMsg}
        </div>
      )}

      {job && (
        <section className="card">
          <div className="progress-header">
            <span>
              <strong>Job {job.job_id}</strong> &mdash; {job.message}
            </span>
            <span>
              {job.progress}% ({job.processed_frames}/{job.total_frames || "?"} frames)
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${job.progress}%` }} />
          </div>
        </section>
      )}

      {job?.status === "completed" && meta && (
        <>
          <div className="alert success">
            Tracking completed in {meta.processing_time_sec}s ({meta.processing_fps} FPS) &mdash;{" "}
            {meta.total_tracks} confirmed target identities tracked.
          </div>

          <section className="stats-grid">
            <div className="stat-card">
              <div className="stat-label">Confirmed IDs</div>
              <div className="stat-value">{meta.total_tracks}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Clip Duration</div>
              <div className="stat-value">{meta.duration_sec}s</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Frames Processed</div>
              <div className="stat-value">{meta.total_frames}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">CPU Throughput</div>
              <div className="stat-value">{meta.processing_fps} FPS</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Tracker Mode</div>
              <div className="stat-value" style={{ fontSize: "1rem" }}>
                {meta.cmc_enabled ? "Improved (CMC)" : "Baseline"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">CMC Fallbacks</div>
              <div className="stat-value">{meta.cmc_fallbacks}</div>
            </div>
          </section>

          <section className="card">
            <h2>2. Original vs. Annotated Video Playback</h2>
            <div className="videos-grid">
              <div className="video-box">
                <div className="video-title">
                  <span>Original Input Clip</span>
                  <span>
                    {meta.width}&times;{meta.height} @ {meta.fps} FPS
                  </span>
                </div>
                {job.original_video_url && (
                  <video controls preload="metadata" src={`${API_BASE}${job.original_video_url}`} />
                )}
              </div>
              <div className="video-box">
                <div className="video-title">
                  <span>TrackGuard Annotated Output</span>
                  {job.annotated_video_url && (
                    <a
                      href={`${API_BASE}${job.annotated_video_url}`}
                      download={`trackguard_${job.job_id}.mp4`}
                      style={{ color: "#38bdf8", textDecoration: "none" }}
                    >
                      Download MP4
                    </a>
                  )}
                </div>
                {job.annotated_video_url && (
                  <video controls autoPlay muted playsInline src={`${API_BASE}${job.annotated_video_url}`} />
                )}
              </div>
            </div>
          </section>

          <section className="card">
            <h2>3. Identity Registry &amp; Track History Visualization</h2>
            <div className="analysis-grid">
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Track ID</th>
                      <th>Class</th>
                      <th>First Seen</th>
                      <th>Last Seen</th>
                      <th>Hits</th>
                      <th>Timeline</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tracks.map((t) => {
                      const leftPct = ((t.first_seen_frame - 1) / Math.max(meta.total_frames, 1)) * 100;
                      const widthPct = Math.max(
                        4,
                        ((t.last_seen_frame - t.first_seen_frame + 1) / Math.max(meta.total_frames, 1)) * 100
                      );
                      const isSel = selectedTrackId === t.track_id;
                      return (
                        <tr
                          key={t.track_id}
                          className={isSel ? "selected" : ""}
                          onClick={() =>
                            setSelectedTrackId(isSel ? null : t.track_id)
                          }
                        >
                          <td>
                            <strong>#{t.track_id}</strong>
                          </td>
                          <td>{t.class_name || "target"}</td>
                          <td>
                            F{t.first_seen_frame} ({t.first_seen_sec}s)
                          </td>
                          <td>
                            F{t.last_seen_frame} ({t.last_seen_sec}s)
                          </td>
                          <td>{t.total_hits}</td>
                          <td>
                            <div className="span-bar-bg">
                              <div
                                className="span-bar-fill"
                                style={{
                                  left: `${Math.min(96, leftPct)}%`,
                                  width: `${Math.min(100 - leftPct, widthPct)}%`,
                                }}
                              />
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div>
                <TrajectoryViewer
                  tracks={tracks}
                  width={meta.width}
                  height={meta.height}
                  selectedTrackId={selectedTrackId}
                  onSelectTrack={(id) =>
                    setSelectedTrackId(selectedTrackId === id ? null : id)
                  }
                />
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
```

### 7.4 Verified Live Docker API Output (`http://localhost:8081`)

- `GET /health` -> `200 OK`:
```json
{
  "status": "ready",
  "ready": true,
  "version": "2.0.0",
  "tracker": "TrackGuardTracker",
  "tracker_mode": "v2_video_cmc_appearance_p1_p4",
  "detector": "yolox_nano_onnx",
  "detector_backend": "onnxruntime"
}
```
- Sample smoke test (`POST /track` with `samples/mot17_05_moving_8s.mp4`, `mode="cmc"`, `job_id="e15177afeacf"`): completed `112` frames in `3.48 s` (`32.14 FPS`), `cmc_fallbacks = 30`, `total_tracks = 11`, annotated MP4 served at `/track/e15177afeacf/video` (`200 OK`, `1,149,152` bytes).

---

## 8. Known Issues and Future Opportunities
### 8.1 Scaling Design Answers (`docs/scaling_answers.md`)

# TrackGuard AI 2.0 — Five Official Scaling Answers

*Measured references below come from CPU-only TrackGuard AI 2.0 benchmarks (16-thread Intel CPU, Python 3.12) and live Docker pipeline checks.*

---

## Question 1 — Scaling from 20 to 500 Targets

From 20 to 500 targets ($25\times$), data association (`associate_tracks_to_detections` and `associate_lost_tracks` in `trackguard/tracker/association.py`) grows fastest. `build_cost_matrix` evaluates dense $N \times M$ pairwise IoU, normalized center-distance, and scale matrices ($\mathcal{O}(NM)$: $400 \to 250{,}000$ entries, $625\times$), while `extract_clothing_histograms` crops and builds 72-D HSV histograms per detection and `scipy.optimize.linear_sum_assignment` scales up to $\mathcal{O}(N^3)$ worst-case ($15{,}625\times$ operations). In TrackGuard 2.0 benchmarks, dense `MOT17-04` ($\sim 27$ detections/frame) runs at `29.91 FPS` versus `60.03 FPS` on sparser `MOT17-11` ($\sim 6.7$ detections/frame); at 500 targets, dense matching and per-box histogramming would exceed real-time budgets.

**Proposed changes (future work):** Replace the all-pairs matrix build with a spatial grid/bucket index scoped to `max_center_dist_gate` so candidate pairs scale near $\mathcal{O}(N)$, extract HSV histograms lazily only for tracks entering Stage 1b or Step 4 overlap checks rather than every frame, split the gated bipartite graph into connected components before calling Hungarian assignment per small cluster, and vectorize `BoxKalmanFilter.predict` across tracks. *Trade-off:* modest code complexity and slight boundary approximation if spatial grid cells are too coarse.

---

## Question 2 — Forty Simultaneous Camera Streams

Supporting 40 cameras at 15 FPS requires $600\text{ FPS}$ aggregate throughput ($1.67\text{ ms/frame}$ budget). On our 16-thread CPU, one uploaded-video stream (`YOLOX-Nano + Fast CMC + TrackGuard 2.0`) runs at `32.14 FPS` on 8 s `MOT17-05` (`18.0–18.6 FPS` on 1080p street video), so naive per-stream execution saturates CPU cores well before 40 streams.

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

### 8.2 Remaining Limitations, Failed Hypotheses & Ranked Future Directions

1. **Similar-clothing ID switches remain (`60` held-out IDSW on `v2_candidate`: `29` on `MOT17-04`, `31` on `MOT17-11`):**
   - `72-D` HSV colour histograms saturate across dark-clothed shoppers (`MOT17-11` has `24/31` switches within `<= 1.0 s`; `19` occur while the old track stays active).
2. **Detector recall bottleneck (`DetA = 49.36` vs. `AssA = 57.04`):**
   - `25,824 / 56,993` (`45.3%`) of MOT17 ground-truth boxes are missed at `-FRCNN >= 0.50`, bounding `MOTA` (`54.37`), `HOTA` (`53.02`), and driving `168` fragmentations.
3. **Global 2D affine CMC under 3D parallax & `> 4.0 s` full occlusion:**
   - Foreground shoppers moving orthogonally or radially in corridors (`MOT17-11`) cannot be separated by a single affine background warp; occlusions beyond `max_lost_seconds = 4.0 s` (`10/30` switches on `MOT17-04`) expire cleanly without an archival ReID gallery.
4. **Already falsified ideas (do NOT re-introduce without new evidence):**
   - Disabling or tightening `Pass B` (`B1/B2`), Stage-1a soft cost weighting (`A1`), two-tier `Stage 1b` splitting (`C1`), IoU-gated EMA updates (`E1`), Stage-1b `0.45` grace (`P2`), and fixed-delay velocity damping (`P3`, `D1–D3`) all reduced combined dev scores or hurt `MOT17-05`.
5. **Ranked Future Opportunities (Post-Submission):**
   - **Rank 1 (Single best architectural upgrade):** Selective, CPU-gated lightweight CNN Re-ID (`OSNet-x0.25` ONNX) triggered **only** for crossing overlap regions and `Stage 1b` coasting recovery to separate similar-clothing pedestrians while staying `>= 20 FPS` on CPU.
   - **Rank 2:** Covariance-scaled Mahalanobis gating + track-maturity priority tie-breaking in active crossings (low cost, modest expected ceiling).
   - **Rank 3 (Live app only):** Quantized higher-recall person detector (`YOLO11n` / `YOLOX-S` INT8) to lift real-world `DetA` on user uploads (does not apply to fixed-FRCNN MOT17 scoring).

---

## 9. Final Project Status

### 9.1 Input Validation & Fresh-Clone Readiness (`docs/final_readiness_report.md`)

# TrackGuard AI 2.0 — Final Repository Readiness & Input Validation Report

*Internal submission-preparation audit for `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`). TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`) remains untouched.*

---

## 1. Input Validation & Error-Handling Verification

Implemented in [processor.py](file:///D:/Documents/TrackGuard%20AI%202.0/trackguard/video/processor.py), [main.py](file:///D:/Documents/TrackGuard%20AI%202.0/backend/app/main.py), and [job_manager.py](file:///D:/Documents/TrackGuard%20AI%202.0/backend/app/job_manager.py).

| Input / Scenario | Expected API & Worker Behaviour | Verification Status | Observed Evidence |
|---|---|---|---|
| **Normal valid video (<= 20 s)** | `POST /track` returns `202` + `job_id`; background `ThreadPoolExecutor` runs `v2_video()` + YOLOX (`0.20`); `GET /track/{job_id}` reports `0->100%`, metadata, confirmed tracks; `/video` streams H.264 MP4 | **PASS** | Tested in `pytest` (`test_end_to_end_real_sample_tracking_and_history`) and live Docker smoke test on `:8081` (`job_id=e15177afeacf`, `112` frames, `32.14 FPS`, `11` tracks, `1,149,152` byte MP4) |
| **Empty upload (`0` bytes)** | Reject `400` before queueing | **PASS** | Tested in `test_invalid_video_inputs_return_clear_errors` (`400`, `"empty"`) |
| **Unsupported extension (`.txt`)** | Reject `400` citing allowed extensions (`.mp4,.webm,.avi,.mov,.mkv,.m4v`) | **PASS** | Tested in `test_invalid_video_inputs_return_clear_errors` (`400`, `"unsupported"`) |
| **Corrupted MP4 bytes** | Reject `400` via OpenCV stream decode check | **PASS** | Tested in `test_invalid_video_inputs_return_clear_errors` (`400`) |
| **Duration > 20 s limit** | Reject `400` (`duration_sec > 20.25`) | **PASS** | Tested in `test_invalid_video_inputs_return_clear_errors` (`25.0s` -> `400`, `"20s"`) |
| **Missing `file` / bad `mode`** | Missing `file` returns `422`; invalid `mode` returns `400` | **PASS** | Tested via `TestClient(app)` (`422 Field required`; `mode="bogus"` -> `400 "Invalid tracking mode..."`) |
| **Unknown `job_id` or sample** | `GET /track/{id}`, `GET /track/{id}/video`, `POST /track/sample/{name}` return `404` | **PASS** | `GET /track/doesnotexist` in `pytest`; `/video` and `/sample/missing_clip.mp4` (`404`) verified via `TestClient(app)` |
| **Processing exception in worker** | Caught by `JobManager._run_job`; `status="failed"`, `error` populated, `/video` returns `409 Conflict` | **PASS** | Verified via `TestClient(app)` with simulated `RuntimeError`: `status="failed"`, `/video` returned `409` |
| **Upload > 100 MB cap (`MAX_UPLOAD_BYTES`)** | Chunk reader raises `413 Payload Too Large` and unlinks temp file | **INSPECTED ONLY** | Code verified in `backend/app/main.py:35,126-130`; no >100 MB test payload uploaded |

---

## 2. Fresh-Clone Reproducibility Check

| Step | Mechanism in Repo | Status / Note |
|---|---|---|
| 1. Clone repo | Private Git repo on branch `trackguard-2.0` | Code, `frontend/`, `backend/`, `gateway/`, `samples/` (`4.2 MB` MP4), and docs present |
| 2. Python / Node deps | `requirements.txt` (`fastapi`, `uvicorn`, `numpy`, `scipy`, `opencv-python-headless`, `onnxruntime`), `frontend/package.json`, `backend/Dockerfile` (`ffmpeg`) | CPU-only, no PyTorch/CUDA needed |
| 3. Model weights | `YOLOXOnnxDetector._ensure_model()` auto-fetches `yolox_nano.onnx` during `backend/Dockerfile` build | Verified in `docker compose build` (`step 10/10`) |
| 4. One-command start | `docker compose up --build` (exposes host port **`8081`** in `TrackGuard AI 2.0/docker-compose.yml`) | Verified cleanly (`trackguard2-tracker`, `trackguard2-frontend`, `trackguard2-gateway`) |
| 5. Frontend & workflow | `http://localhost:8081` loads React UI, uploads video, polls `/track/{id}`, streams H.264 MP4 & trajectory viewer | Verified via HTTP `200` + end-to-end sample tracking |

*Note on host port:* `docker-compose.yml` in `TrackGuard AI 2.0` maps host port `8081:80` (instead of `8080:80`) so 2.0 can run alongside TrackGuard 1.0 (`8080`) on the same Docker Desktop host without port conflicts. `README.md` documents `8081` accurately.

---

## 3. Repository Hygiene, Submission Safety & Uncommitted Changes

- **Secret scan:** `0` credential/API-key/token matches found across `91` tracked files (`SECRET_HITS: []`).
- **Gitignored large artifacts:** `data/mot17/` (`~107.6 MB`), `data/trackeval_outputs/`, `third_party/TrackEval/`, `models/*.onnx`, `backend/storage/uploads/`, `backend/storage/outputs/`, `frontend/node_modules/`, `frontend/dist/`, and `*.pdf` are properly excluded via `.gitignore`.
- **Large tracked files (> 1 MB):** `samples/mot17_05_moving_8s.mp4` (`4.20 MB`), `results/id_switches/switch_1_mot17_02_crossing.png` (`1.43 MB`), `results/id_switches/switch_3_mot17_11_long_occlusion.png` (`1.53 MB`), plus newly generated `evidence/id_switch_examples/*.png` (`0.92–1.42 MB` decimal).
- **Untracked local artifacts to keep local (do NOT commit raw `trackeval/` dumps):** `results/*/trackeval/` directories and `results/low_conf_iou_ablation/diagnostics/` total ~`56 MB` locally on disk; leave `trackeval/` folders out of Git commits (only stage intentional code, `docs/`, `evidence/`, `README.md`, and tests).
- **Docker build context:** No `.dockerignore` file exists (`Test-Path .dockerignore == False`), though `docker compose build` succeeded cleanly on Windows Docker Desktop (`3.27 MB` build transfer context reported for `tracker`).
- **Remaining uncommitted edits in `D:\Documents\TrackGuard AI 2.0`:**
  - Modified: `backend/app/main.py`, `docker-compose.yml`, `docs/scaling_answers.md`, `tests/test_api_and_video.py`, `tests/test_v2_improvements.py`, `trackguard/config.py`, `trackguard/tracker/{association,track,tracker}.py`, `trackguard/video/processor.py`, `README.md`
  - Created: `evidence/id_switch_examples/*.png`, `evidence/id_switch_summary.md`, `docs/final_readiness_report.md`
- **TrackGuard AI 1.0 status:** Verified `D:\Documents\Trackguard AI` `git status --short` has no tracked file modifications; historical `results/mot17_13_comparison/` untracked only.

### 9.2 Verification Summary & Pending User Actions

- **Implemented & Verified:**
  - TrackGuard AI 1.0 preserved untouched (`D:\Documents\Trackguard AI`).
  - TrackGuard AI 2.0 presets cleanly separated: `TrackerConfig.v2()` (frozen Original 2.0 MOT17 baseline), `TrackerConfig.v2_video()` (`P1 + P4` for user uploads), and `TrackerConfig.v2_candidate()` (`stage1a_refuse_thresh = 0.65`, kept opt-in).
  - Automated `pytest` suite: **`34 passed, 1 warning in 14.38s`** (all geometry, Kalman, CMC, lifecycle, P1 guard, P1–P4, Stage-1a veto, and FastAPI/video integration tests passing).
  - Containerized Docker Compose stack (`http://localhost:8081`): built, started, healthchecked (`tracker_mode: v2_video_cmc_appearance_p1_p4`), frontend served (`200 OK`), and sample MP4 tracked end-to-end (`e15177afeacf`, `32.14 FPS`).
  - Held-out `TrackerConfig.v2_candidate()` validation complete (`HOTA 50.92 -> 53.02`, `AssA 52.56 -> 57.04`, `IDF1 56.87 -> 60.11`, `IDSW 80 -> 60` — **Recommendation A**).
- **Incomplete / Pending User Actions (Not Yet Submitted):**
  1. Decide whether to leave `TrackerConfig.v2()` as default or promote `TrackerConfig.v2_candidate()` (`stage1a_refuse_thresh = 0.65`) and refresh `README.md` / Docker container accordingly.
  2. Stage and commit the verified changes in `D:\Documents\TrackGuard AI 2.0` (while excluding `results/*/trackeval/`, `results/low_conf_iou_ablation/diagnostics/`, and raw datasets).
  3. Record the personal **5–8 minute walkthrough video** (`docs/walkthrough_script.md` outlines the baseline flow).
  4. Complete the **45-minute RSKD review call** (including the live code modification) and push/submit the repository when ready.
