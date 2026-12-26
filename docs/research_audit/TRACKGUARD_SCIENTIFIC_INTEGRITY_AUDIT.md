# TrackGuard AI 2.0 — Scientific Integrity and Evaluation Quality Audit

**Audit Standard:** Zero overclaiming. Distinguish cleanly between initial leakage-free testing and cumulative multi-round exposure of the held-out `MOT17-04-FRCNN` and `MOT17-11-FRCNN` test sequences.

---

## 1. Frozen Sequence Split Verification (`experiments/sequence_split.md`)

- **Committed before tuning:** Verified in Git history (`dc9bdb3`, prior to `fe492b4` CMC tuning, `0bb4dfb` held-out evaluation, `56190da` TrackGuard 2.0, and `ae06ce2` `v2_candidate`).
- **Original 1.0 Split:**
  - *Tuning (`1,437` frames):* `MOT17-02-FRCNN` (Still, 30 FPS) and `MOT17-05-FRCNN` (Moving pan, 14 FPS).
  - *Held-Out Test (`1,950` frames):* `MOT17-04-FRCNN` (Still crowd, 30 FPS) and `MOT17-11-FRCNN` (Moving corridor, 30 FPS).
- **Extended Development Protocol (`2,016` frames):** After `MOT17-02` had already been inspected for `1.0` ID-switch diagnostics (`results/id_switches/`), later experiments replaced `02` with three MOT17 training sequences not used in the `04/11` test split: `MOT17-05-FRCNN` (`837` frames), `MOT17-09-FRCNN` (`525` frames, static), and `MOT17-10-FRCNN` (`654` frames, moving night). Meanwhile `MOT17-13-FRCNN` (`750` frames, moving bus) was run once as a `1.0` Baseline vs. CMC comparison (`mot17_13_comparison.json`) and excluded from tuning.
- **Note on MOT17 training vs. official MOT17 `test` server:** All `6` MOT17 sequences used across tuning, dev, comparison, and held-out splits originate from the official `MOT17/train` release (where `gt.txt` annotations are publicly provided for local `TrackEval` runs without needing MOTChallenge server submission).

---

## 2. Experiment Chronology & Held-Out Exposure Audit

Tracking how many times held-out `MOT17-04` and `MOT17-11` were executed:

| Evaluation Round | Artifact | Sequences Evaluated | Were Parameters Tuned on Held-Out? | Exposure / Leakage Assessment |
|---|---|---|---|---|
| **Round 1 (`1.0` Milestone)** | `results/test_comparison.json` (`0bb4dfb`) | `04`, `11` | **No** (parameters tuned only on `02, 05`) | **Strictly clean, single-shot test** of TrackGuard 1.0 (`46.36 -> 46.54` HOTA). *Note:* `results/id_switches/switch_3_mot17_11_long_occlusion.png` subsequently inspected `MOT17-11 GT 13` diagnostically. |
| **Round 2 (Guarded Low-Conf Reject)** | `results/heldout_guard_c3_unlim/heldout_results.json` | `04`, `11` | **No** (`0.20 / 0.40 / c3` locked on `05, 09, 10`) | **Clean rejection.** Seeing `MOT17-11` regress (`40.60 -> 40.06` HOTA) blocked enabling Stage `3b` in MOT17 benchmarks. |
| **Round 3 (`2.0` Core Upgrade)** | `results/v2/heldout_1_0_vs_2_0/heldout_1_0_vs_2_0.json` (`56190da`) | `04`, `11` | Partially indirect (`max_age=30` insight from Round 1 `MOT17-11 GT 13` motivated extending to `4.0s`) | **Controlled 2.0 validation**, using parameters (`4.0s`, `0.75/0.85`, `fast_mode`, `freeze_size`) settled on `05, 09, 10` (`46.54 -> 50.92` HOTA). Subsequent `evidence/id_switch_examples/case1` & `case2` visually inspected `04 GT 85` and `11 GT 14`. |
| **Round 4 (`A6` Candidate Check)** | `results/v2/final_candidate_heldout_validation.json` (`ae06ce2`) | `04`, `11` | Threshold `0.65` chosen strictly on `05, 09, 10` (`A3..A9` sweep); **however**, Stage-1a failure insight drew on both `188` dev switches and held-out `Case 1 & Case 2` observations | **Semi-held-out confirmatory test (fourth reuse).** `A6` generalized strongly (`50.92 -> 53.02` HOTA), **but** `MOT17-04/11` can no longer be called "completely untouched blind test data" because four separate milestones plus two diagnostic case studies have evaluated/inspected them. |

### Honest Assessment of Test-Set Contamination
- **What is completely clean:** At **every single milestone (`1.0`, `guard_c3_unlim`, `2.0`, `A6`)**, numeric hyperparameters were NEVER fitted or swept on `MOT17-04` or `MOT17-11`, and the negative `guard_c3_unlim` result was reported transparently rather than hidden or re-tuned on `11`.
- **Where indirect architectural feedback occurred:** Diagnostic inspection of failure examples *after* Round 1 (`MOT17-11 GT 13`, 54-frame gap) and Round 3 (`MOT17-04 GT 85` and `MOT17-11 GT 14`, Stage-1a crossings) directly informed *which architectural mechanisms* to prioritize next (longer `max_lost_seconds`, Stage-1a appearance veto). Therefore, while **hyperparameter overfitting** to `04/11` did not occur, **structural confirmation bias** after four rounds means `MOT17-04/11` are now **partially exposed validation-test benchmarks** rather than pristine unseen evaluation sets.

---

## 3. Reproducibility Audit

| Aspect | Status | Evidence & Caveat |
|---|---|---|
| **Determinism of Accuracy Metrics (`HOTA`, `IDF1`, `MOTA`, `IDSW`)** | **High / Verified** | `TrackGuard_1_0` (`46.54 / 51.56 / 54.08 / 142`) and `Baseline_v2` (`50.92 / 56.87 / 54.31 / 80`) reproduced identically across independent scripts (`test_comparison.json`, `heldout_guard_c3_unlim`, `heldout_1_0_vs_2_0`, `final_candidate_heldout_validation.json`). |
| **Determinism of Wall-Clock FPS** | **Variable under laptop thermal/load noise** | Documented transparently in `iou_ablation.json`, `adv_identity_ablation.json` (`MOT17-09` laptop sleep pause `0.29 FPS` in `batch1`), and `final_candidate_heldout_validation.json` (`Baseline_v2` throttled to `14.54 FPS` vs `29.91 FPS` previously). |
| **MOT17 Artifact Presence in Git** | **Code + JSON summaries tracked; raw MOT17 excluded** | `data/mot17/`, `third_party/TrackEval/`, and raw `results/**/trackeval/` are properly excluded from Git (users run `scripts/download_mot17.py` to reproduce locally). |
| **Live `YOLOX-Nano` Evaluation** | **Baseline report pre-Phase-5** | The `112->95` figure comes from the separate `Claude + Keep the ID` workflow (`YOLOX>=0.40`); `Antigravity + TrackGuard AI 2.0` subsequently evaluated its own `YOLOX-Nano` harness cleanly (`eval_yolox_dev.py`: `175->144`). |

---

## 4. Recommended Future Evaluation Protocol (Scientifically Defensible)

To prevent further saturation of `MOT17-04` and `MOT17-11`, future TrackGuard AI 3.0 work should adopt a **3-tier protocol**:

1. **Development Split (All Hyperparameter Tuning & Architectural Ablation):** Continue using `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, `MOT17-10-FRCNN` (plus synthetic cross-validation/rain perturbations), evaluated under both `-FRCNN` detections AND an in-house `YOLOX-Nano` MOT17-train evaluation script (so `v2_video()` changes like `P1`/`P3`/`P4` have real ground-truth `HOTA`/`IDF1` numbers instead of non-GT trajectory proxies).
2. **Legacy Regression Check (`MOT17-02, 04, 11, 13`):** Treat `MOT17-04` and `MOT17-11` explicitly as a *regression / legacy benchmark suite* alongside `02` and `13` (pre-register exact frozen thresholds in Git before running).
3. **Genuinely Unseen External Held-Out Test Set (Required for Unbiased Claims):** Evaluate frozen TrackGuard candidates **once** on unseen public sequences never inspected during development — specifically **MOT17 official `test` split** (submitted to the MOTChallenge server) or **MOT20** (`MOT20-01/02/03/05` dense crowds) and **DanceTrack** (`dancetrack-val`, uniform outfits + non-linear motion + heavy crossings) where MOT17 heuristics cannot mask weak association or HSV color degeneracy.
