# TrackGuard AI 2.0 — Final Rehearsal Checklist & 1-Page Cheat Sheet

---

## Part A — Pre-Recording Verification Checklist

- [ ] **Docker Desktop running & stack healthy:** Confirm `docker compose ps` shows `trackguard2-gateway` (`:8081`), `trackguard2-tracker` (`healthy`), and `trackguard2-frontend` (`Up`). *(Run `docker compose up -d` BEFORE recording!)*
- [ ] **Git state verified (`trackguard-2.0`):** Remote points to `https://github.com/SaicharanMaturu/TrackGuard-AI-2.0`.
- [ ] **Tests warm & green:** Run `pytest -q` once beforehand (`51 passed`).
- [ ] **Browser (`110%` zoom):** Single Chrome tab at `http://localhost:8081`, bookmarks bar hidden (`Ctrl + Shift + B`), Windows **Do Not Disturb** on.
- [ ] **VS Code (`15 pt`, sidebar collapsed `Ctrl + B`):** Tabs open in order: `main.py`, `job_manager.py`, `processor.py`, `kalman.py`, `cmc.py`, `association.py`, `tracker.py`, `sequence_split.md`, `README.md` (Preview), `WORKFLOW_COMPARISON_KEEP_THE_ID_VS_TRACKGUARD.md`, `evidence/id_switch_summary.md` + `case1..3` PNGs.
- [ ] **OBS Audio checked:** Desktop audio muted, Mic `-12` to `-6 dB`, 15s test clip verified (`1920x1080`, `30 FPS`, `.mkv` -> `.mp4`).

---

## Part B — ONE-PAGE RECORDING CHEAT SHEET

### Exact Terminal Commands
```powershell
cd "D:\Documents\TrackGuard AI 2.0"
# Public repo: https://github.com/SaicharanMaturu/TrackGuard-AI-2.0 (branch: trackguard-2.0)
docker compose up -d
docker compose ps
curl.exe http://localhost:8081/health
# (At 6:05 in Segment 7)
pytest -q
```

### Timed Spoken Anchors (`Total ~7:10`)

| Time | Screen | Spoken Key Anchors (Do Not Overclaim) |
|---|---|---|
| **0:00** | Terminal/UI | **"Hi, I'm Saicharan Maturu — TrackGuard AI 2.0 for RSKD CV-2."** Why moving cameras break pixel overlap + flickering confidences; custom CPU tracker + Docker web app. |
| **0:35** | PowerShell -> `:8081` | Clone `TrackGuard-AI-2.0` (`-b trackguard-2.0`), run `docker compose up -d`, `ps`, `curl /health` -> `2.0.0`, `Candidate E`, `YOLOX-Nano onnxruntime`, `:8081` (free of `1.0` `:8080`). Browser shows `Connected`. |
| **1:20** | Upload Studio | Pick `samples/mot17_05_moving_8s.mp4` (`8s, 112f, 14 FPS`), `CMC Enabled`, **`Start Tracking`** -> HTTP `202`, async worker + `500 ms` polling (~3–4s CPU). |
| **2:40** | Results Stage | Play **Annotated Hero** + **Side-by-Side Sync**; KPIs (FPS, CMC vs fallbacks, P1); Identity Registry **`#1`** & **`#3`** (`F1–F112`), `first_seen`/`last_seen`, Trajectory zoom, MP4/CSV/JSON. |
| **3:35** | Architecture -> VS Code | `main.py` (`100 MB`/`20s`), `job_manager.py` (2 workers, `job.json`, `50`-job prune), `processor.py` (`YOLOX 0.20`), `kalman.py` (8-D, Joseph, NSA `< 0.50`), `cmc.py` (640px, LK/RANSAC, 7 fallbacks, `0.4px` deadband), `association.py` (`0.65/0.25/0.10`, same-class, Hungarian), `tracker.py` (`A6 0.65`, `72`-D HSV, `4.0s`, `freeze_size`, `P1`, `P4`). |
| **4:50** | Split, README, IDSW | `dc9bdb3` (`02,05` tune; `04,11` test). **4-row `1.0` FRCNN:** `04` `47.63`; `11` `39.38->40.60`, IDF1 `41.91->41.36` (3D parallax). Compare **`Claude + Keep the ID`** (`keepid`: `5.0s`, `det>=0.95`, regressed static `02`) vs **`Antigravity + TrackGuard AI`** -> integrated into `2.0`. Separate `v2` (`50.92`) / `v2_candidate` (`53.02`) multi-round FRCNN vs `YOLOX` dev `Candidate E` (`30.34->32.99`, `175->144 IDSW`; not run on FRCNN `04/11`). Show `04 GT85`, `11 GT14`, `05 GT36` — total IDSW dropped, all 3 still switch under `v2_video()`. |
| **5:50** | Chrome -> Terminal | Drop `samples/invalid_not_a_video.txt` -> `Unsupported file type (.txt)` -> `Remove` (note `400`/`413`). Run `pytest -q` (`51 passed`) + `tsc`/Vite/public clone checks. |
| **6:35** | Bottom `README.md` | Integrated AI workflows (`Claude + Keep the ID` & `Antigravity + TrackGuard AI`), verified via tests/TrackEval. Limits: dark coats, 3D parallax, `>4s` gap, `YOLOX 416` small recall, `dt=1.0` -> future tiny ONNX ReID + timestamp `dt`. |
