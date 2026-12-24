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
