# Visual & Diagnostic Investigation: CMC Baseline vs. Low-Conf `0.20` + IoU `0.40`

**Compared configurations (CMC enabled on both):**
- **Baseline (`cmc_baseline`):** `enable_low_conf_pass = False`
- **Experimental (`cmc_low_0.20_iou_0.40`):** `enable_low_conf_pass = True`, `low_det_confidence = 0.20`, `low_pass_min_iou = 0.40`
- **Sequences inspected:** `MOT17-05-FRCNN`, `MOT17-09-FRCNN`, `MOT17-10-FRCNN` (held-out `04`/`11` and comparison `02`/`13` untouched).

---

## 1. Representative Identity Preservation & Failure Cases

Matching predictions per-frame against active GT pedestrians (`consider=1, class=1`, Hungarian `IoU >= 0.50`):

| Case | Sequence & Frame Range | GT ID | Baseline Pred ID(s) | Experimental (`0.20 / 0.40`) Pred ID(s) | Outcome | Trigger / Mechanism | Visual Evidence |
|---|---|---:|---|---|---|---|---|
| **1 (Improved)** | `MOT17-05` `305–345` | `34` | `20` (`305–329`) -> **gap `330`** -> `19` (`331–345`) | **`24` (`305–345`)** | **Preserved** (`sw: 1 -> 0`, `fg: 1 -> 0`) | Neighboring occlusion on `f=306` recovered `GT 36` cleanly (`Track 25`), avoiding downstream cascade swap between `ID:20` & `ID:19` when foreground pedestrian passed at `f=329–331`. | `panel_1_mot17_05_gt34_36.png`, `clip_mot17_05_gt34_36_f303_336.mp4` |
| **2 (Improved)** | `MOT17-05` `304–331` | `36` | `19` (`304–329`) -> `11` (`330–331`) | **`25` (`305–331`)** | **Preserved** (`sw: 1 -> 0`, `fg: 2 -> 1`) | At `f=306` under occlusion, Stage `3b` matched `(Track 25, c=0.429, iou=0.797, gt_iou=0.792)`, stabilizing `ID:25` through exit. | `panel_1_mot17_05_gt34_36.png`, `clip_mot17_05_gt34_36_f303_336.mp4` |
| **3 (Improved)** | `MOT17-05` `784–796` | `95` | `49` (`784–793`) -> `53` (`794–796`) | **`53` (`784–796`)** | **Preserved** (`sw: 1 -> 0`) | Better upstream track consistency avoided the `f=793->794` mid-walk handoff. | `diagnose_diff` trace |
| **4 (Improved)** | `MOT17-09` `441–525` | `14` | `2` (`441–455`) -> `16` (`456–525`) | **`2` (`441–525`)** | **Preserved** (`sw: 1 -> 0`) | At `f=450`, Stage `3b` recovered `GT 11` (`ID:15`, `c=0.340, gt_iou=0.803`) in the corridor pair, preventing `GT 11`'s track from collapsing/hijacking `GT 14` (`ID:2`) at `f=456`. | `panel_2_mot17_09_gt11_14.png`, `clip_mot17_09_gt11_14_f445_475.mp4` |
| **5 (Improved)** | `MOT17-09` `220–520` | `11` | `16` -> `6` -> `16` (`448–449`) -> `2` (`485–520`) (`m=74`) | `15` -> `6` -> **`15` (`448–520`)** (`m=82`) | **Improved** (`sw: 3 -> 2`, `fg: 6 -> 5`, `+8f`) | Low-conf detections (`f=234–239`, `450`, `516`) held `ID:15` across corridor partial occlusions (`m=74 -> 82`). | `panel_2_mot17_09_gt11_14.png`, `clip_mot17_09_gt11_14_f445_475.mp4` |
| **6 (Improved)** | `MOT17-09` `215–440` | `12` | `2` (`m=223`, `fg=1`) | **`2` (`m=226`, `fg=0`)** | **De-fragmented** (`fg: 1 -> 0`) | `Track 2` matched low-conf detections on `f=216, 217, 218` (`c=0.402, 0.478, 0.377`), eliminating the early gap. | Track trace (`MOT17-09` low events) |
| **7 (Mixed / Frag+FP)** | `MOT17-10` `558–651` | `72` | `99` (`558`) -> `112` (`614`) -> `66` (`651`) (`m=3, fg=2`) | `100` (`558–614`) -> `68` (`625`) -> `100` (`651`) (`m=8, fg=6`) | **More recall (`+5f`), higher `Frag` (`2 -> 6`)** | `Track 100` recovered distant kiosk pedestrian `GT 72` at `f=587, 589, 591` (`gt_iou 0.60–0.76`), but `f=592` (`gt_iou=0.435`) and `f=616` (`gt_iou=0.274`) jittered just below MOTA `0.50`, generating `CLR_FP` + extra `Frag`. | `panel_5_mot17_10_gt72_lowconf.png` |
| **8 (Worsened - Ghost FP)** | `MOT17-10` `229–310` | `7` | `24` (`144–285`) -> **`8` (`287–408`)** | `36` (`144–285`) -> `28` (`286–288`) -> `36` (`289–305`) -> `28` (`306–408`) | **Switched (`sw: 2 -> 4`)** | **`Track 28` stayed alive for 30+ frames solely via 8 background clutter low-conf detections (`f=229–258`, `gt_iou 0.000–0.037`)**, then collided/ping-ponged with `GT 7` at `f=286–306`. | `panel_3_mot17_10_track28_gt7.png`, `clip_mot17_10_track28_gt7_f228_310.mp4` |
| **9 (Worsened - Crossing)** | `MOT17-10` `21–45` | `41` | `18` -> `16` -> `18` (`sw=5` total) | `18` -> `16` -> `17` -> `16` (`sw=10` total) | **Switched (`sw: 5 -> 10`)** | Low-conf matches (`f=23` on `16` `gt=39`, `f=25` on `16` `gt=41`, plus `f=38, 63–68`) kept overlapping crossing tracks `16` and `17` alive next to `18`, driving ID ping-pong. | `panel_4_mot17_10_gt41_crossing.png` |

---

## 2. Ground-Truth Audit of Low-Confidence Matches (Focus on `MOT17-10` False Positives)

Every Stage `3b` match (`0.20 <= conf < 0.50`, `IoU >= 0.40`) was evaluated directly against MOT17 ground truth:

| Sequence | Total Stage `3b` Matches | True Pedestrian (`GT IoU >= 0.50`) | Partial / Misaligned GT (`0.20 <= GT IoU < 0.50`) | MOT17 Ignore Region (`IoU >= 0.50`) | Pure Background FP (`GT IoU < 0.20`) |
|---|---:|---:|---:|---:|---:|
| `MOT17-05-FRCNN` | 55 | **45 (81.8%)** | 10 (18.2%) | 0 (0.0%) | **0 (0.0%)** |
| `MOT17-09-FRCNN` | 31 | **30 (96.8%)** | 1 (3.2%) | 0 (0.0%) | **0 (0.0%)** |
| `MOT17-10-FRCNN` | 152 | **68 (44.7%)** | **49 (32.2%)** | 7 (4.6%) | **28 (18.4%)** |

**Key takeaway for `MOT17-10` (`CLR_FP`: `617 -> 707`, `+90`):**
- Direct Stage `3b` matches account for **`77` of the `+90` extra `CLR_FP`** (`49` poorly aligned `0.20–0.49` IoU boxes + `28` pure background clutter `< 0.20` IoU boxes). The remaining `+13` `CLR_FP` come from downstream frames of those revived tracks (`Track 28`, `Track 100`, `Track 19`, `Track 71`, etc.).
- Crucially, `MOT17-10` has a **qualitative difference** in detector noise compared to `05` and `09`: repeated low-conf clutter around night-scene crowds lets failing tracks (`Track 28`: `8` FP updates, `Track 100`: `5` FP updates, `Track 19/63/71/79/94/96`: `4` FP updates each) keep resetting `time_since_update = 0` without ever seeing a high-confidence (`>= 0.50`) confirmation.

---

## 3. Does Higher HOTA / IDF1 Reflect Visibly Better Identity Preservation?

- **Yes on `MOT17-05` and `MOT17-09`:** Visual inspection of `panel_1` (`MOT17-05`) and `panel_2` (`MOT17-09`) confirms genuine visual wins — occluded pedestrians (`GT 36`, `GT 11`) stay locked on their real IDs across partial occlusion dips instead of dropping or colliding with adjacent walkers (`GT 34`, `GT 14`).
- **Partially / Mixed on `MOT17-10`:** Higher HOTA (`38.32 -> 39.25`) and IDF1 (`43.38 -> 44.97`) come from recovering distant pedestrians during low-score dips (e.g., `GT 72` in `panel_5`, overall `CLR_FN` improved `5386 -> 5327`), **but** visible clutter-sustained ghost tracks (`Track 28` in `panel_3`) and dense crossing swaps (`GT 41` in `panel_4`) simultaneously worsen `IDSW` (`166 -> 179`), `Frag` (`307 -> 318`), and `CLR_FP` (`617 -> 707`).

---

## 4. Remaining Failure Patterns

1. **Unbounded Coast-Reset via Low-Confidence Detections:** Because `track.update()` resets `time_since_update = 0` equally for a `0.21` second-pass box as for a `0.95` detection, an unmatched track can survive indefinitely (`Track 28` across 30 frames) on pure clutter (`>= 0.20`) and later hijack a real pedestrian.
2. **Distant / Jittery Boxes Failing the `0.50` Eval Gate:** Small night-scene boxes (`GT 72`) visually track the person at `IoU 0.27–0.44` against GT, counting simultaneously as `CLR_FP` and a fragmentation break.
3. **Dense Crowd Competition:** Retaining weaker overlapping tracks during crossings increases ID ping-pong without an appearance cue or recent-high-confidence gate.

---

## 5. Recommendation

**Recommendation: `Investigate further` (before approving for held-out test / default enablement).**

`low_det_confidence = 0.20 + low_pass_min_iou = 0.40` produces genuine visual identity preservation gains on `MOT17-05` and `MOT17-09` and strong combined HOTA (`+0.95`) and IDF1 (`+1.42`), so abandoning it back to baseline is unnecessary — **but** approving it immediately leaves an obvious, easily isolated bug on `MOT17-10`: low-confidence clutter detections infinitely extend dying tracks (`Track 28`). Before enabling it or evaluating on held-out `MOT17-04` / `MOT17-11`, a small follow-up safeguard (such as gating Stage `3b` to recently high-confidence tracks `time_since_update <= 3`–`5`, or capping consecutive low-confidence-only updates without resetting the coast-out age) should be tested on the development split to cut ghost-track FPs and `MOT17-10` ID switches while keeping the occlusion-recovery gains.
