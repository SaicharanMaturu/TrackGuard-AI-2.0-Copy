"""Controlled parameter tuning strictly on the MOT17 tuning split (02 & 05)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trackguard.config import AssociationConfig, CMCConfig, LifecycleConfig, TrackerConfig
from trackguard.eval.mot17 import run_trackeval, run_tracker_on_sequence
from trackguard.tracker.cmc import CameraMotionEstimator

TUNING_SEQS = ["MOT17-02-FRCNN", "MOT17-05-FRCNN"]


def eval_cfg(name: str, cfg: TrackerConfig) -> None:
    for seq in TUNING_SEQS:
        run_tracker_on_sequence(
            seq_name=seq,
            config=cfg,
            tracker_name=name,
            cmc_estimator_factory=(lambda c: CameraMotionEstimator(c)) if cfg.cmc.enabled else None,
            read_video=cfg.cmc.enabled,
        )
    res = run_trackeval(sequences=TUNING_SEQS, tracker_names=[name])[name]
    s02 = res["MOT17-02-FRCNN"]
    s05 = res["MOT17-05-FRCNN"]
    comb = res["COMBINED_SEQ"]
    print(
        f"{name:22s} | 02: HOTA={s02['HOTA']:5.2f} IDF1={s02['IDF1']:5.2f} MOTA={s02['MOTA']:5.2f} IDSW={s02['IDSW']:3d} "
        f"| 05: HOTA={s05['HOTA']:5.2f} IDF1={s05['IDF1']:5.2f} MOTA={s05['MOTA']:5.2f} IDSW={s05['IDSW']:3d} "
        f"| ALL: HOTA={comb['HOTA']:5.2f} IDF1={comb['IDF1']:5.2f} IDSW={comb['IDSW']:3d}"
    )


def main() -> None:
    configs = [
        ("base_d35_h3_a30", TrackerConfig()),
        (
            "base_d50_h2_a30",
            TrackerConfig(
                association=AssociationConfig(min_det_confidence=0.50),
                lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=30),
            ),
        ),
        (
            "base_d40_h2_a45",
            TrackerConfig(
                association=AssociationConfig(min_det_confidence=0.40, min_iou_gate=0.15),
                lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=45),
            ),
        ),
        (
            "base_d50_h2_a45_i20",
            TrackerConfig(
                association=AssociationConfig(min_det_confidence=0.50, min_iou_gate=0.20),
                lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=45),
            ),
        ),
        (
            "cmc_d50_h2_a45_i20",
            TrackerConfig(
                association=AssociationConfig(min_det_confidence=0.50, min_iou_gate=0.20),
                lifecycle=LifecycleConfig(min_hits_to_confirm=2, max_age=45),
                cmc=CMCConfig(enabled=True),
            ),
        ),
    ]
    for name, cfg in configs:
        eval_cfg(name, cfg)


if __name__ == "__main__":
    main()
