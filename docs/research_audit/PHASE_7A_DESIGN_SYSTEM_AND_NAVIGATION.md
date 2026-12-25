# TrackGuard AI 2.0 — Phase 7A: Stage 1 Design System & Application Navigation

**Project Path:** `D:\Documents\TrackGuard AI 2.0`  
**Frontend Root:** `D:\Documents\TrackGuard AI 2.0\frontend\`  
**Phase Scope:** Stage 1 implementation only (CSS design system, inline SVG icon kit, browser metadata, functional `TopNav.tsx`, `ArchitectureView.tsx`, and `App.tsx` integration). Stage 2 upload studio, Stage 3 video results player, Stage 4 analytics workbench, backend files, Candidate E settings, and TrackGuard AI `1.0` remain untouched.

---

## 1. Files Created and Modified in Stage 1

### Created (`frontend/src/components/` & `docs/research_audit/`)
- `frontend/src/components/Icons.tsx`: Lightweight custom inline SVG emblem (`TrackGuardLogo`) and consistent `15–18px` UI stroke icons (`WorkspaceIcon`, `ArchitectureIcon`, `RadarIcon`, `ShieldCheckIcon`, `SlidersIcon`, `ServerIcon`, `RefreshIcon`, `UploadCloudIcon`, `VideoIcon`, `PlayIcon`, `DownloadIcon`, `CheckCircleIcon`, `AlertTriangleIcon`, `AlertCircleIcon`, `MenuIcon`, `CloseIcon`, `ChevronRightIcon`). Zero external icon dependencies added.
- `frontend/src/components/TopNav.tsx`: Sticky observatory header with custom SVG logo, `TrackGuard AI` title, live `v{health.version}` badge (`v2.0.0`), working **Tracking Workspace** / **Pipeline & Engine Architecture** tab switcher, real `/health`-driven active engine chip (`Candidate E · A6+NSA | YOLOX-Nano · onnxruntime`), honest `Connected` / `Connecting...` / `Disconnected` status pill with retry button, and responsive mobile drawer toggle.
- `frontend/src/components/ArchitectureView.tsx`: Functional **Pipeline & Engine Architecture** view presenting the 5 verified Candidate E pipeline stages, direct `GET /health` telemetry readout, Candidate E active parameters, last session run telemetry (if any), and `POST /track` `mode="cmc" | "baseline"` documentation.
- `docs/research_audit/PHASE_7A_DESIGN_SYSTEM_AND_NAVIGATION.md`: This Stage 1 report.

### Modified (`frontend/`)
- `frontend/index.html`: Updated `<title>` to `TrackGuard AI | Intelligent Multi-Object Tracking`, added meta `<description>`, `#060a13` theme-color, and custom inline SVG favicon.
- `frontend/src/types.ts`: Added `WorkspaceView` and `HealthConnectionState` union types and optional backend telemetry fields (`class_id`, `created_at`, `completed_at`, `stage1a_refuse_thresh`, `use_nsa_conf`, `nsa_conf_threshold`, `low_conf_matched`, `low_conf_rejected`).
- `frontend/src/index.css`: Implemented the complete **Deep Space Precision Observatory** CSS custom property system, layout utilities, buttons, inputs, cards, badges, animations, TopNav/mobile drawer styling, Architecture view styling, cohesive token styling for existing workspace sections, and responsive breakpoints (`1120px`, `960px`, `640px`).
- `frontend/src/App.tsx`: Integrated `<TopNav />` and `<ArchitectureView />`, added `healthLoading` / `fetchHealth` retry tracking for accurate `connecting | connected | disconnected` states, and preserved all existing upload, sample launch, `mode="cmc" | "baseline"`, polling, playback, table, and `TrajectoryViewer` behaviors.

### Files Outside Stage 1 Scope
- `backend/`, `trackguard/`, `tests/`, `frontend/Dockerfile`, `TrajectoryViewer.tsx`, dataset splits, historical experiment JSONs, `package.json`, and `D:\Documents\Trackguard AI` (1.0) were **not** modified by Stage 1. Pre-existing working-tree modifications in `backend/app/main.py`, `frontend/Dockerfile`, `trackguard/*`, and `tests/*` originate from Phases 3–5 and remain intact.

---

## 2. Design System Implementation (`frontend/src/index.css`)

- **Color Tokens:**
  - `--bg-canvas: #060a13`
  - `--bg-surface: #0c1322`
  - `--bg-elevated: #121c30` (`--bg-elevated-hover: #17233b`)
  - `--border-subtle: #1a2740` (`--border-strong: #26395c`, `--border-focus: #38bdf8`)
  - `--blue-primary: #0ea5e9`, `--blue-secondary: #38bdf8`, `--cyan-accent: #22d3ee`
  - Semantic tokens: `--success: #10b981`, `--warning: #f59e0b`, `--error: #f43f5e` + tinted pill/alert surfaces.
- **Typography, Spacing & Elevation:**
  - Clean sans stack + `--font-mono`, type scale (`--text-xs` `0.75rem` to `--text-2xl` `1.5rem`), `.tabular-nums` helper, spacing scale (`4px–32px`), radii (`6px`, `10px`, `14px`, `9999px`), layered dark card/focus shadows (`--shadow-card`, `--shadow-elevated`, `--shadow-focus`), and subtle backdrop radial glow.
- **Components & Accessibility:**
  - Cards (`.card`, `.card-header-row`, `.surface-elevated`), buttons (`.btn`, `.btn-secondary`, `.btn-ghost`, `.btn-sm`), selects/inputs (`.select-input`, `.text-input`), semantic badges (`.badge-*`), restrained `pulse-live` and `fade-slide-in` animations respecting `@media (prefers-reduced-motion: reduce)`, and visible keyboard `:focus-visible` outlines.

---

## 3. Navigation & Live Backend Integration

- **Brand & Version:** Custom `<TrackGuardLogo />` SVG reticle mark, `TrackGuard AI`, live version pill `v2.0.0` (derived from `health.version`), and concise subtitle (`Motion-Aware Multi-Object Tracking`).
- **Workspace Routing (State-Based Tabs):** Switches seamlessly without page reload between **Tracking Workspace** and **Pipeline & Engine Architecture** (`aria-current="page"`).
- **Live `/health` Indicator (Zero Mock Data):**
  - `connecting`: Amber pill (`Checking engine...` / `Connecting...`) during active `/health` fetch.
  - `connected`: Emerald pill with live pulse when `/health` returns `ready: true`, paired with real `tracker_mode` (`v2_video_cmc_appearance_p1_p4_a6_low_nsa` mapped to `Candidate E · A6+NSA`) and `detector · detector_backend` (`YOLOX-Nano · onnxruntime`).
  - `disconnected`: Rose pill (`Disconnected` / `Engine offline`) with clickable refresh button invoking `fetchHealth()` when the endpoint is unreachable or `ready: false`.
- **Responsive Drawer (`<= 960px`):** Collapses desktop center tabs and status chips into a touch-friendly drawer opened via `.mobile-menu-btn`.

---

## 4. Build, Automated Test & Live Browser Verification

### Frontend Validation & Build (`D:\Documents\TrackGuard AI 2.0\frontend`)
- `npx tsc --noEmit`: **PASS** (`0` errors).
- `npm run build` (`tsc && vite build`): **PASS** after final UI polish (`dist/index.html 1.27 kB`, `dist/assets/index-DeDd45FY.css 17.13 kB`, `dist/assets/index-DApqdR8n.js 170.38 kB`, built in `967 ms`).
- `git diff -- frontend/ backend/ trackguard/`: Confirmed zero backend, tracker, Candidate E, or `package.json` changes in Stage 1.

### Backend Test Suite (`D:\Documents\TrackGuard AI 2.0`)
- Full `pytest` run (isolated, after stopping dev processes): **PASS — `49 passed, 1 warning in 24.44s`** across `test_api_and_video.py`, `test_class_aware.py`, `test_cmc.py`, `test_eval_yolox_dev.py`, `test_low_conf_association.py`, `test_low_conf_guard.py`, `test_tracker.py`, and `test_v2_improvements.py`.
- *Honest run note:* An earlier `pytest` run executed concurrently alongside `vite build` under CPU contention hit the 15-second (60 × 0.25s) polling budget inside `test_end_to_end_real_sample_tracking_and_history` (Windows CPU OpenCV/ONNX contention). Re-running `tests/test_api_and_video.py` alone passed (`6 passed in 8.06s`), and the clean full `pytest` suite passed all `49/49` tests.

### Live Browser Verification (`http://127.0.0.1:5173/` -> FastAPI `127.0.0.1:8000`)
Verified with the browser subagent (and real `uvicorn` + `vite` dev servers, cleanly stopped afterward):
- **Page Title & Console:** Verified `document.title === "TrackGuard AI | Intelligent Multi-Object Tracking"` and **0 console / uncaught page errors**.
- **Desktop (`1440×900`) Tracking Workspace:** Confirmed SVG brand emblem, `v2.0.0`, active `Candidate E · A6+NSA | YOLOX-Nano · onnxruntime` chip, live `Connected` badge, sample button from `/samples` (`Run Sample: mot17_05_moving_8s.mp4`), and upload/mode controls rendered cleanly.
- **Desktop (`1440×900`) Pipeline & Engine Architecture:** Switched tabs via TopNav and verified the 5 pipeline stage cards, live `GET /health` telemetry (`ready (ready=true)`, `TrackGuardTracker`, `v2_video_cmc_appearance_p1_p4_a6_low_nsa`, `yolox_nano_onnx`, `onnxruntime`), Candidate E parameter table, and `POST /track` execution modes (`cmc` vs `baseline`). Fixed subtitle ellipsis truncation (`Motion-Aware Multi-Object Tracking`) and inline `<code>` formatting during visual review, then rebuilt and re-verified.
- **Mobile (`390×844`) Responsive Drawer:** Confirmed `0` horizontal overflow (`scrollWidth <= innerWidth`), verified desktop tabs collapse behind `.mobile-menu-btn`, opened the mobile drawer, and confirmed both navigation tabs and live telemetry badges render cleanly inside the drawer.

---

## 5. Remaining Items / Next Stages

1. **Stage 2–4 UI Sections Preserved Intentionally:** As required by the Stage 1 scope boundary, the upload card (`UploadStudio`, including the legacy `"Version A: Baseline"` / `"Version B: Improved"` wording in `App.tsx`), processing stepper (`ProcessingTracker`), hero/synced video player (`VideoResultsStage`), and full analytics workbench (`AnalyticsWorkbench` / `TrajectoryViewer`) were kept functionally intact for upcoming stages.
2. **Offline Docker Rebuild:** Not re-built in Docker during this step because the local Docker Desktop Linux engine pipe was not running; `npm ci` + `tsc && vite build` parity remains protected since zero npm dependencies were added (`package.json` / `package-lock.json` untouched).
3. **`Disconnected` UI Visual Capture:** The `disconnected` state and `/health` retry handler were verified by TypeScript compilation and code review, while live browser captures exercised the real `connected` backend state.
