# TrackGuard AI 2.0 — Phase 7: Complete UI/UX Audit & Redesign Plan

**Project Path:** `D:\Documents\TrackGuard AI 2.0`  
**Frontend Root:** `D:\Documents\TrackGuard AI 2.0\frontend\`  
**Phase Constraint:** Read-only UI/UX audit and redesign blueprint **only**. Zero source files were modified, zero npm packages were installed, and TrackGuard AI `1.0`, Candidate `E`, backend APIs, splits, and historical results remain untouched.

---

## 1. Existing Frontend Architecture & Verified Backend Data Contracts

### 1.1 Current Frontend Inventory (Inspected 100%)
- [`frontend/package.json`](../../frontend/package.json): React `18.3.1`, ReactDOM `18.3.1`, TypeScript `5.6.3`, Vite `5.4.11` (zero external UI/icon/chart packages; built via `npm ci` + `tsc && vite build` into `nginx:1.27-alpine` in [`frontend/Dockerfile`](../../frontend/Dockerfile)).
- [`frontend/src/App.tsx`](../../frontend/src/App.tsx) (`413` lines): Monolithic single-file page managing `/health` polling, `/samples` fetch, drag-and-drop/file upload, `mode` selector, `500 ms` job polling, KPI strip, equal-width 2-video grid, and track table.
- [`frontend/src/components/TrajectoryViewer.tsx`](../../frontend/src/components/TrajectoryViewer.tsx) (`106` lines): Basic `<svg viewBox>` rendering 2 center crosshairs, `polyline` trajectories, hollow start / solid end markers, and `#id` text.
- [`frontend/src/types.ts`](../../frontend/src/types.ts) (`62` lines) & [`frontend/src/index.css`](../../frontend/src/index.css) (`387` lines): Flat `#0b111a` dark CSS styling without modular components, navigation, animations, filtering, or timeline charts.

### 1.2 Verified Backend API Fields Available Without Changing Backend Contracts
Confirmed directly against [`backend/app/main.py`](../../backend/app/main.py), [`backend/app/job_manager.py`](../../backend/app/job_manager.py), and [`trackguard/video/processor.py`](../../trackguard/video/processor.py):
- **`GET /health`:** `status`, `ready`, `version` (`"2.0.0"`), `tracker` (`"TrackGuardTracker"`), `tracker_mode` (`"v2_video_cmc_appearance_p1_p4_a6_low_nsa"`), `detector` (`"yolox_nano_onnx"`), `detector_backend` (`"onnxruntime"`).
- **`GET /samples`:** `samples[{ name, size_bytes }]`.
- **`GET /track/{job_id}`:** `job_id`, `status`, `progress` (`0–100`), `processed_frames`, `total_frames`, `message`, `error`, `created_at`, `completed_at`, `original_video_url`, `annotated_video_url`.
  - **`metadata` (100% genuine fields returned today):** `width`, `height`, `fps`, `total_frames`, `duration_sec`, `processing_time_sec`, `processing_fps`, `tracker_mode` (`"improved_cmc" | "baseline"`), `cmc_enabled`, `cmc_fallbacks`, `detector_backend`, `total_tracks`, **`stage1a_refuse_thresh`** (`0.65`), **`use_nsa_conf`** (`true`), **`nsa_conf_threshold`** (`0.50`), **`low_conf_matched`**, **`low_conf_rejected`**.
  - **`tracks[]`:** `track_id`, `class_id`, `class_name`, `first_seen_frame`, `last_seen_frame`, `first_seen_sec`, `last_seen_sec`, `total_hits`, `confidence`, `trajectory[{ frame, bbox, cx, cy }]`.
- *Note:* Expanding [`frontend/src/types.ts`](../../frontend/src/types.ts) cleanly to type these already-emitted backend fields (`created_at`, `completed_at`, `class_id`, `stage1a_refuse_thresh`, `use_nsa_conf`, `nsa_conf_threshold`, `low_conf_matched`, `low_conf_rejected`) unlocks rich, factual Candidate E analytics **with zero backend changes and zero mock data**.

---

## 2. Current UI/UX Problems Across All 7 Areas

| Area | Specific Problems Found in Current Code (`App.tsx`, `TrajectoryViewer.tsx`, `index.css`) | Impact on Evaluator Impression |
|---|---|---|
| **1. Main Dashboard & Hierarchy** | Flat single-column stack with zero brand emblem, no workspace navigation or mode badge, plain inline text in `.health-pill` omitting `tracker_mode`, and completely empty whitespace below the upload card before running a clip. | Looks like a bare developer test harness rather than a production CV analytics platform. |
| **2. Video Upload UX** | Exposes raw browser `<input type="file">` button inside `.dropzone`; lacks custom drag-over animation, selected-file card with remove/reset action, supported-formats chips (`MP4/WebM/AVI/MOV/MKV/M4V`, `<=20s`, `<=100MB`), client-side duration pre-check feedback, and polished demo clip cards with sizes. | Unrefined file-picker feel; no helpful onboarding empty state explaining the pipeline. |
| **3. Tracking Configuration** | Dropdown labels `"Version B: Improved"` vs `"Version A: Baseline"` (`App.tsx:233-234`) are **technically misleading**: `mode="baseline"` actually runs TrackGuard 2.0 Candidate E (`A6 + low-conf NSA + HSV + 4s + P1/P4`) with CMC disabled, *not* TrackGuard 1.0! Zero visibility into active Candidate E settings (`A6 0.65`, `NSA < 0.50`, `YOLOX conf 0.20`). | Evaluators can misinterpret `mode=baseline` or overlook TrackGuard 2.0's Candidate E architecture. |
| **4. Processing Experience** | Minimal 10px bar (`App.tsx:250-264`) without multi-stage status pills mapped to real backend progress (`Queued` -> `YOLOX + CMC + Tracking` -> `H.264 Encoding` -> `Complete`), animated shimmer, elapsed/FPS estimate, or clear error recovery actions. | Feels static during long 15–20s 1080p clip runs; validation errors look harsh without recovery cues. |
| **5. Video Tracking Results** | Equal 50/50 split between Original & Annotated videos capped at `380px` height (`index.css:276`), buried below KPIs. Lacks a hero spotlight player, view toggle (**Annotated Hero** vs **Side-by-Side Synced**), playback speed (`0.5x–2x`), or synced scrubbing across both clips. | Fails to showcase the annotated tracking video as the visual centerpiece. |
| **6. Analytics & Visualizations** | Only 6 monochrome stat boxes; omits object-category breakdown (`person` vs `car` vs `bicycle`), Candidate E recovery telemetry (`low_conf_matched / low_conf_rejected`, CMC active rate), track lifespan/duration column, search/class filter/sort controls on the table, full multi-track presence timeline, selected-track detail panel, and client-side CSV/JSON export. `TrajectoryViewer` has cluttered overlapping `#id` labels and lacks hover/axis scale context. | Leaves rich backend data (`bbox`, `trajectory`, `class_name`, `low_conf_*`) underutilized. |
| **7. End-to-End Responsiveness & Polish** | Missing `tabular-nums` on dynamic metrics, coarse breakpoints (`900px`/`1000px`), cramped table cells on `<640px` phones, no keyboard focus outlines on interactive table rows/SVG paths, and unstyled native `<select>` dropdown. | Subtle layout jank and weak visual craft on laptop/tablet/mobile viewports. |

---

## 3. Proposed New Design System & Visual Direction

A focused **"Deep Space Precision Observatory"** aesthetic built specifically for computer vision telemetry:
- **Palette:**
  - Deep Charcoal / Navy Canvas: `#060a13` (app backdrop with subtle radial top glow `rgba(14, 165, 233, 0.08)`), `#0c1322` (primary panels), `#121c30` (elevated surface / controls), `#1a2740` (hairline borders with subtle cyan highlight `rgba(56, 189, 248, 0.28)` on active focus/selection).
  - Electric Blue & Cyan Accents: Primary `#0ea5e9` -> `#38bdf8` -> `#22d3ee` cyan highlights, semantic Emerald (`#10b981` healthy / CMC active), Amber (`#f59e0b` fallback / processing), Rose (`#f43f5e` error / validation reject).
- **Typography & Micro-Craft:**
  - Clean sans UI stack (`Plus Jakarta Sans` / `Inter` / system sans fallback with zero runtime dependency requirement) paired with monospace + **`font-variant-numeric: tabular-nums`** for all frame indices, FPS, timestamps, and percentages.
  - Crisp custom **inline SVG icon library** (`src/components/Icons.tsx`, 16–20px Lucide-style stroke icons — **zero new npm network dependencies**, guaranteeing offline/air-gapped Docker `npm ci` stays instantaneous and deterministic!).
  - Smooth CSS transitions (`180ms cubic-bezier(0.22, 1, 0.36, 1)`), subtle border glow on hover/active dragzone, progress shimmer animation during active tracking, and accessible `focus-visible` rings.

---

## 4. Screens & Components to Redesign

Organize `frontend/src/` cleanly into focused modular TypeScript components (keeping `types.ts` aligned cleanly to real backend API payloads):

### 4.1 Header & Top Navigation Shell (`src/components/TopNav.tsx`)
- Left: Custom geometric TrackGuard reticle SVG mark + **`TrackGuard AI`** badge **`v2.0.0`** + subtitle *"Motion-Aware Multi-Object Tracking & Identity Preservation"*.
- Center/Right Navigation Tabs (lightweight view switcher, no page reload):
  - **Tracking Workspace** *(main interactive studio)*
  - **Pipeline & Engine Architecture** *(clean read-only reference drawer/tab showing verified Candidate E parameters reported by `/health` + current job metadata)*
- Right Status Cluster: Live API status pill (`Ready` pulse dot), active `tracker_mode` badge (`Candidate E · A6+NSA`), and detector badge (`YOLOX-Nano · ONNX`).

### 4.2 Left/Top Ingestion Studio — Upload, Config & Active Engine Card (`src/components/UploadStudio.tsx`)
- **Drag-and-Drop Media Zone:** Animated dashed cyan perimeter on dragover; hides raw `<input>` behind a rich drop surface; clicking anywhere selects file. Once chosen, replaces prompt with a **File Preview Card** (filename, formatted MB, container badge, client-side `<video>` pre-read duration/resolution check warning immediately if `> 20s` before upload, and Clear `×` button). Includes clear format/limit pills (`.mp4 .webm .avi .mov .mkv .m4v`, `Max 20s`, `Max 100 MB`).
- **Quick Demo Sample Strip:** Displays `/samples` as clickable cards with clip icon, filename, human-readable size (`4.01 MB`), and one-click **Run Sample** action.
- **Tracking Mode Selector (Fixes Confusing Baseline Label):** Interactive 2-option segmented card group (strictly preserving `mode: "cmc" | "baseline"` API contract and **never** adding raw `P1–P4`/`A6`/`NSA` toggles):
  1. **`TrackGuard 2.0 + CMC (Recommended)`** (`mode="cmc"`) — Enables background optical-flow RANSAC camera motion compensation + Candidate E identity pipeline.
  2. **`TrackGuard 2.0 No-CMC (Ablation)`** (`mode="baseline"`) — Disables optical-flow CMC (`cmc.enabled = false`) for direct moving-camera comparison under identical Candidate E association & Kalman settings.
- **Read-Only Active Engine Spec Strip:** Concise tags populated from live `/health` & Candidate E defaults (`Detector: YOLOX-Nano 0.20`, `A6 Veto: 0.65`, `NSA Kalman < 0.50`, `Retention: 4.0s`, `Class-Aware Matching`).

### 4.3 Live Processing Experience & Empty States (`src/components/ProcessingTracker.tsx`)
- **Polished Initial Empty State:** Before the first run, displays a crisp 4-step visual workflow preview (*1. Upload Clip -> 2. Detect (`YOLOX-Nano`) & Estimate Camera Motion (`CMC`) -> 3. Track & Preserve IDs (`Candidate E`) -> 4. Inspect Annotated Video & Trajectories*) so the dashboard immediately feels purposeful on first open.
- **Active Job Progress Stage Stepper:** Maps real `/track/{job_id}` state cleanly to 4 visual nodes:
  1. `Validated & Queued` (`status === "queued"`)
  2. `Frame Detection & Tracking` (`status === "processing" && progress <= 95`) — shows animated shimmer progress bar, exact `processed_frames / total_frames`, real `job.message`, and job ID badge.
  3. `H.264 Encoding` (`progress >= 96`)
  4. `Completed` (`progress === 100`)
- **Clean Error Banner & Retry:** Clear callout with specific failure detail (`errorMsg`), dismiss button, and immediate ability to select a new file or retry with another mode.

### 4.4 Video Tracking Results — Hero Player Stage (`src/components/VideoResultsStage.tsx`)
- **Annotated Video As Primary Centerpiece:** Full-width (`100%` stage width in `Annotated Spotlight` mode, up to `~540px` tall crisp letterboxed frame) with dedicated studio chrome above & below:
  - Header showing clip resolution (`640×480 @ 14 FPS`), duration (`8.0s`), **Download Annotated MP4** button, and **View Mode Toggle**:
    - **`Annotated Hero` (Default):** Large primary spotlight on the annotated tracking video (`boxes + IDs + trails + HUD`).
    - **`Side-by-Side Synced Comparison`:** Responsive 50/50 split comparing Original Input vs. Annotated Output with **shared synchronized transport controls** (*Play/Pause Both*, *Restart Both*, *Speed `0.5x / 1x / 1.5x / 2x`*, synced scrub bar!).

### 4.5 Analytics Workbench — KPIs, Category Breakdown, Lifespan Timeline, Trajectory Map & Identity Table (`src/components/AnalyticsWorkbench.tsx` + enhanced `TrajectoryViewer.tsx`)
All numbers 100% computed from `/track/{job_id}` `metadata` and `tracks[]`:
1. **KPI Executive Strip (Responsive Grid):**
   - `Confirmed Identities` (`meta.total_tracks`, subtext showing class count e.g. `3 categories`)
   - `CPU Throughput` (`meta.processing_fps FPS`, subtext `${meta.processing_time_sec}s total`)
   - `CMC Stabilization` (`Active` / `Off`, subtext `${cmcActiveFrames}/${meta.total_frames} compensated · ${meta.cmc_fallbacks} fallbacks`)
   - `Low-Conf Recoveries` (`meta.low_conf_matched`, subtext `${meta.low_conf_rejected} clutter boxes filtered`, shown when reported by backend)
   - `Average Track Span` (computed real mean duration `s` & hits/track across confirmed IDs)
   - `Active Engine Config` (`A6 ${meta.stage1a_refuse_thresh}` · `NSA < ${meta.nsa_conf_threshold}`)
2. **Object Category Distribution & Lifespan Gantt Timeline (`AnalyticsCharts.tsx`):**
   - Horizontal category breakdown bars (`person`, `car`, `bicycle`, etc.) showing count & percentage share of confirmed IDs; clicking a class filters both the table and timeline!
   - **Interactive Multi-Track Presence Timeline (`1 .. total_frames`):** Clean scrollable swimlane chart rendering each `#track_id`'s actual frame-by-frame presence (highlighting continuous segments vs detection-gap segments straight from `trajectory[].frame`!), synchronized with `selectedTrackId`.
3. **Interactive Identity Registry Table + Selected-Track Inspector:**
   - Filter by class (`All` / `person` / `car` / etc.), search `#track_id`, sort by `Track ID`, `Hits`, `Duration`, `First Seen`, `Confidence`, plus client-side **Export Tracks JSON / CSV** button.
   - Tabular columns: `Track ID` (color dot matching annotated overlay/SVG), `Category` pill, `First Seen`, `Last Seen`, `Duration` (`last_seen_sec - first_seen_sec`), `Hits & Coverage %`, `Conf`, `Quick Focus`.
   - Clicking any row highlights the track across **both** the upgraded **`TrajectoryViewer.tsx`** (now with normalized grid axes, frame/pixel readout, subtle trajectory direction arrows, zoom/hover highlight, and an on-canvas **`Selected Track #ID` telemetry card** showing displacement px, start/end coordinates, and avg confidence) **and** the **Presence Timeline**!

---

## 5. Prioritized Implementation Plan

1. **Priority 1 — Design Tokens, Types & Inline Icon Kit (`index.html`, `index.css`, `types.ts`, `components/Icons.tsx`):**
   - Update `<title>` cleanly to `TrackGuard AI 2.0 — Motion-Aware Multi-Object Tracking Platform`.
   - Expand `types.ts` cleanly with backend's optional telemetry fields (`created_at`, `completed_at`, `class_id`, `stage1a_refuse_thresh`, `use_nsa_conf`, `nsa_conf_threshold`, `low_conf_matched`, `low_conf_rejected`).
   - Build dark charcoal/navy + electric-blue/cyan CSS variables, `tabular-nums` utilities, shimmer animations, and custom SVG icons (`zero` npm dependency changes -> Docker build stays rock-solid).
2. **Priority 2 — Modular Dashboard Shell, Upload Studio & Staged Processing (`TopNav.tsx`, `UploadStudio.tsx`, `ProcessingTracker.tsx`):**
   - Replace plain header, raw `<input type="file">`, misleading `"Version A: Baseline"` label, and bare progress bar with the upgraded onboarding studio, honest CMC / No-CMC mode cards, Candidate E badge bar, and 4-stage live stepper.
3. **Priority 3 — Hero Video Results Stage (`VideoResultsStage.tsx`):**
   - Elevate annotated MP4 output to primary focal element (`Annotated Hero` default + `Side-by-Side Synced Comparison` toggle with synced play/pause/speed/restart + download action).
4. **Priority 4 — Real-Data Analytics Workbench & Enhanced `TrajectoryViewer.tsx` (`AnalyticsWorkbench.tsx`, `TrajectoryViewer.tsx`):**
   - Build KPI strip, class distribution filter chart, frame-accurate multi-track presence timeline, sortable/searchable Identity Registry with CSV/JSON export, Selected-Track Inspector card, and upgraded spatial `TrajectoryViewer`.
5. **Priority 5 — Responsive Verification, Docker Rebuild & Browser Visual Audit:**
   - Verify `npm run build` (`tsc && vite build`), rebuild `docker compose build`, verify desktop/tablet/mobile responsiveness + live `:8081` end-to-end sample upload via browser subagent, and confirm `49/49` `pytest` tests stay green.

---

## 6. Technical Risks & Mitigations

| Risk | Likelihood & Impact | Concrete Mitigation |
|---|---|---|
| **Adding new npm UI libraries (`lucide-react`, `recharts`) breaks offline Docker cache or `package-lock.json` sync** | Medium | Implement lightweight **custom SVG icons, CSS charts, and interactive SVG timeline/trajectory components natively in React + TypeScript** — `0` external package additions needed, keeping `frontend/Dockerfile` `npm ci` deterministic and ~`150 kB` gzipped bundle! |
| **Dual `<video>` sync jitter in Side-by-Side mode across browsers** | Low–Med | Synchronize `play()`, `pause()`, `playbackRate`, and manual seek events cleanly via `useRef`, gating `onTimeUpdate` sync by `Math.abs(a.currentTime - b.currentTime) > 0.15` to avoid feedback loops, while defaulting cleanly to single-player **Annotated Hero**. |
| **Client-side `<video>` pre-validation failing on `.avi`/`.mkv` containers not natively playable by Chrome before upload** | Medium | Only treat browser-side `video.duration` read (`loadedmetadata`) as an opportunistic `> 20.25s` early warning when supported; **never** hard-block formats like `.avi`/`.mkv` in JS—let backend OpenCV `validate_video_file()` remain the authoritative validator! |
| **Dense `TrajectoryViewer` & Swimlane Timeline clutter when clips have `30+` tracks (`MOT17-09`)** | Medium | Default unselected labels cleanly (compact pill badges, dimming unselected tracks cleanly when one is focused, scrollable fixed-row swimlane, and search/category filters in table). |
| **Accidentally violating strict constraints (exposing P1–P4 switches, changing `mode`, modifying Candidate E / backend)** | Zero if guarded | Preserve exact HTTP calls (`GET /health`, `GET /samples`, `POST /track`, `POST /track/sample/...`, `GET /track/{id}`, `GET /track/{id}/video`, `GET /track/{id}/input`), keep only `"cmc" | "baseline"` `mode` selector, display Candidate E parameters **read-only**, and touch **zero** Python/Docker/backend files. |

---

*Stopping here for your review and approval before modifying any frontend files.*
