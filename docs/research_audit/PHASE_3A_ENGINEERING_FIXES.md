# TrackGuard AI 2.0 — Phase 3A Critical Engineering Fixes Report

**Repository:** `D:\Documents\TrackGuard AI 2.0` (branch `trackguard-2.0`, base commit `ae06ce2`)  
**Phase Reference:** [`docs/research_audit/PHASE_2_IMPLEMENTATION_PLAN.md`](PHASE_2_IMPLEMENTATION_PLAN.md) (`P1-A` Engineering & Build Reliability only)  
**Scope Guardrail:** No tracking algorithm logic, matching thresholds, presets (`v2()`, `v2_video()`, `v2_candidate()`), dataset splits, historical results, or TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`) were modified.

---

## 1. Files Changed

| Status | File | Purpose |
|---|---|---|
| **Modified** | [`trackguard/tracker/cmc.py`](../../trackguard/tracker/cmc.py) | Removed shadowed duplicate `reset()` definition so all 4 temporal buffers reset cleanly. |
| **Created** | [`.dockerignore`](../../.dockerignore) | Excluded `.git/`, `data/`, `models/`, `results/`, `third_party/`, `docs/`, `tests/`, caches, and `frontend/node_modules/` from Docker build contexts while preserving `samples/`. |
| **Modified** | [`frontend/Dockerfile`](../../frontend/Dockerfile) | Switched from unpinned `npm install` to lockfile-reproducible `COPY package.json package-lock.json ./` + `RUN npm ci --no-audit --no-fund`. |
| **Modified** | [`tests/test_cmc.py`](../../tests/test_cmc.py) | Added `test_cmc_reset_clears_cached_points_and_restarts_cleanly()`. |
| **Modified** | [`tests/test_api_and_video.py`](../../tests/test_api_and_video.py) | Added `test_docker_build_hygiene_and_gateway_routing()`. |

---

## 2. Exact Changes Applied

1. **CMC `reset()` Deduplication (`trackguard/tracker/cmc.py:23-28`):**
   - *Prior bug:* Two consecutive `def reset(self) -> None:` definitions existed (`lines 23-27` resetting all 4 attributes; `lines 29-31` resetting only `_prev_gray` and `_prev_mask`, shadowing the first method and leaving `_prev_pts` and `_frames_since_reseed` populated after `reset()`).
   - *Fix:* Removed the shadowed second `def reset(self)` (`-4` lines). `CameraMotionEstimator.reset()` now resets `_prev_gray = None`, `_prev_mask = None`, `_prev_pts = None`, and `_frames_since_reseed = 0`.

2. **Docker Build Context Exclusion (`.dockerignore`):**
   - Created root `.dockerignore` excluding `.git/`, `.gitignore`, `.venv/`, `venv/`, caches, `tests/`, `data/`, `third_party/`, `models/`, `results/`, `experiments/`, `scripts/`, `docs/`, `evidence/`, `scratch/`, top-level `/*.md`, `backend/storage/*`, and `frontend/node_modules/`/`dist/`/`.vite/`.
   - Preserved `trackguard/`, `backend/`, `samples/` (including `samples/mot17_05_moving_8s.mp4`), `pyproject.toml`, and `requirements.txt`.
   - Result verified during Docker build: `tracker` build context transfer shrank to **`55.70 kB`** (down from ~`3.27 MB` previously).

3. **Reproducible Frontend Build (`frontend/Dockerfile:4-5`):**
   - Replaced `COPY package.json ./` + `RUN npm install --no-audit --no-fund` with `COPY package.json package-lock.json ./` + `RUN npm ci --no-audit --no-fund` (validated against `frontend/package-lock.json` lockfileVersion `3`).
   - Retained CPU-only multi-stage `node:22-alpine` -> `nginx:1.27-alpine` build.

4. **Port & Nginx Routing Verification (`docker-compose.yml`, `gateway/nginx.conf`, `frontend/nginx.conf`):**
   - Verified `docker-compose.yml` binds host port `8081:80` on `trackguard2-gateway` (intentionally chosen on `trackguard-2.0` to avoid colliding with TrackGuard 1.0 on `:8080`, matching `README.md`), `tracker` runs CPU-only `uvicorn` with `/health` healthcheck, `gateway/nginx.conf` proxies `/health`, `/track`, `/samples`, `/docs` -> `tracker:8000` and `/` -> `frontend:80`, and `frontend/nginx.conf` serves the Vite static bundle with SPA fallback `try_files $uri $uri/ /index.html;`.

---

## 3. Tests Performed & Exact Results

| Check | Command | Result |
|---|---|---|
| **Complete Python Test Suite** | `pytest -v` (in `D:\Documents\TrackGuard AI 2.0`) | **PASS — `36 passed, 1 warning in 4.93s`** (`StarletteDeprecationWarning` for `httpx`; includes all `34` prior tests plus both new Phase 3A regression tests). |
| **Host Frontend Clean Install & Build** | `cd frontend && npm ci --no-audit --no-fund && npm run build` | **PASS** — `added 68 packages in 8s`; `vite build` transformed `32` modules in `570ms` (`dist/` generated cleanly). |
| **Host TypeScript Typecheck** | `cd frontend && npx tsc --noEmit` | **PASS** (`exit 0`, zero errors). |

---

## 4. Docker Verification Results

| Check | Result | Observed Evidence |
|---|---|---|
| **`docker compose config`** | **PASS (`exit 0`)** | Parsed `trackguardai20` cleanly (`frontend`, `gateway` -> `8081:80`, `tracker` -> `:8000` with healthcheck). |
| **`docker compose build`** | **PASS (`DOCKER_BUILD_EXIT=0`, Engine `29.10.2`)** | Built all 3 CPU-only images (`trackguardai20-gateway`, `trackguardai20-frontend` running `npm ci` + `tsc && vite build` in container, `trackguardai20-tracker` transferring only `55.70 kB` context and baking `/app/models/yolox_nano.onnx`). |
| **Live Container Runtime (`docker compose up -d` / HTTP `:8081`)** | **NOT VERIFIED POST-EDIT (Daemon Not Persisted)** | Starting Docker Desktop inside the temporary build command exited cleanly when that command finished, so a subsequent `docker compose up -d` call returned daemon pipe unreachable (`dockerDesktopLinuxEngine`). Live HTTP endpoints remain verified in-process by `TestClient(app)` inside `pytest`. |

---

## 5. Remaining Issues (Out of Scope for Phase 3A / Deferred to Later Phases)

1. **Class-agnostic NMS & association (`P1-B`):** `yolox_onnx.py` and `association.py` still run without `class_id` separation (explicitly excluded from Phase 3A).
2. **In-memory `JobManager` persistence & storage pruning (`P1-C`):** Deferred cleanly per Phase 2 roadmap.
3. **Host port / doc alignment (`8081` vs `8080` in `docs/walkthrough_script.md` & `docker-compose.yml`):** Kept `8081:80` untouched for coexistence parity; update `docs/walkthrough_script.md` before final recording/submission.
4. **Live container runtime smoke test on `:8081`:** Run `docker compose up -d` once Docker Desktop is kept running if live browser verification after rebuilding the updated images is desired.

---

## 6. Git Diff Summary

- **Tracked files modified (`git diff --stat`):** `4 files changed, 66 insertions(+), 6 deletions(-)`
  - `trackguard/tracker/cmc.py`: `-4` lines
  - `frontend/Dockerfile`: `+2 / -2` lines
  - `tests/test_cmc.py`: `+43` lines
  - `tests/test_api_and_video.py`: `+21` lines
- **Untracked new files added in Phase 3A:** `.dockerignore`, `docs/research_audit/PHASE_3A_ENGINEERING_FIXES.md` (alongside existing untracked `docs/research_audit/` audit/planning docs).

---

## 7. Benchmark Integrity Confirmation

Verified via `git diff -- trackguard/config.py trackguard/tracker/association.py trackguard/tracker/kalman.py trackguard/tracker/track.py trackguard/tracker/tracker.py trackguard/tracker/appearance.py experiments/ results/` (**empty diff**) and `git -C "D:\Documents\Trackguard AI" diff --name-only` (**empty diff**):
- `TrackerConfig()`, `TrackerConfig.v2()`, `TrackerConfig.v2_video()`, and `TrackerConfig.v2_candidate()` are unchanged.
- `A6` remains disabled by default (`stage1a_refuse_thresh = 0.0`).
- Frozen MOT17 splits (`experiments/sequence_split.md`) and all historical result JSONs/reports are untouched.
- TrackGuard AI 1.0 (`D:\Documents\Trackguard AI`) is untouched.
