"""Generate summary comparison charts from MOT17 tuning and test JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    test_data = json.loads((ROOT / "results" / "test_comparison.json").read_text(encoding="utf-8"))
    tune_data = json.loads((ROOT / "results" / "tuning_comparison.json").read_text(encoding="utf-8"))

    m_test = test_data["metrics"]
    m_tune = tune_data["metrics"]

    labels = [
        "MOT17-02\n(Tune, Still)",
        "MOT17-05\n(Tune, Moving)",
        "MOT17-04\n(Test, Still)",
        "MOT17-11\n(Test, Moving)",
    ]
    base_hota = [
        m_tune["TrackGuard_baseline_tuning"]["MOT17-02-FRCNN"]["HOTA"],
        m_tune["TrackGuard_baseline_tuning"]["MOT17-05-FRCNN"]["HOTA"],
        m_test["TrackGuard_baseline_test"]["MOT17-04-FRCNN"]["HOTA"],
        m_test["TrackGuard_baseline_test"]["MOT17-11-FRCNN"]["HOTA"],
    ]
    cmc_hota = [
        m_tune["TrackGuard_cmc_tuning"]["MOT17-02-FRCNN"]["HOTA"],
        m_tune["TrackGuard_cmc_tuning"]["MOT17-05-FRCNN"]["HOTA"],
        m_test["TrackGuard_cmc_test"]["MOT17-04-FRCNN"]["HOTA"],
        m_test["TrackGuard_cmc_test"]["MOT17-11-FRCNN"]["HOTA"],
    ]
    base_idf1 = [
        m_tune["TrackGuard_baseline_tuning"]["MOT17-02-FRCNN"]["IDF1"],
        m_tune["TrackGuard_baseline_tuning"]["MOT17-05-FRCNN"]["IDF1"],
        m_test["TrackGuard_baseline_test"]["MOT17-04-FRCNN"]["IDF1"],
        m_test["TrackGuard_baseline_test"]["MOT17-11-FRCNN"]["IDF1"],
    ]
    cmc_idf1 = [
        m_tune["TrackGuard_cmc_tuning"]["MOT17-02-FRCNN"]["IDF1"],
        m_tune["TrackGuard_cmc_tuning"]["MOT17-05-FRCNN"]["IDF1"],
        m_test["TrackGuard_cmc_test"]["MOT17-04-FRCNN"]["IDF1"],
        m_test["TrackGuard_cmc_test"]["MOT17-11-FRCNN"]["IDF1"],
    ]
    base_idsw = [
        m_tune["TrackGuard_baseline_tuning"]["MOT17-02-FRCNN"]["IDSW"],
        m_tune["TrackGuard_baseline_tuning"]["MOT17-05-FRCNN"]["IDSW"],
        m_test["TrackGuard_baseline_test"]["MOT17-04-FRCNN"]["IDSW"],
        m_test["TrackGuard_baseline_test"]["MOT17-11-FRCNN"]["IDSW"],
    ]
    cmc_idsw = [
        m_tune["TrackGuard_cmc_tuning"]["MOT17-02-FRCNN"]["IDSW"],
        m_tune["TrackGuard_cmc_tuning"]["MOT17-05-FRCNN"]["IDSW"],
        m_test["TrackGuard_cmc_test"]["MOT17-04-FRCNN"]["IDSW"],
        m_test["TrackGuard_cmc_test"]["MOT17-11-FRCNN"]["IDSW"],
    ]

    x = np.arange(len(labels))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)

    for ax, b_vals, c_vals, title, ylabel in [
        (axes[0], base_hota, cmc_hota, "HOTA (Higher is Better)", "HOTA (%)"),
        (axes[1], base_idf1, cmc_idf1, "IDF1 (Higher is Better)", "IDF1 (%)"),
        (axes[2], base_idsw, cmc_idsw, "ID Switches (Lower is Better)", "Count"),
    ]:
        r1 = ax.bar(x - w / 2, b_vals, w, label="Version A: Baseline", color="#64748b")
        r2 = ax.bar(x + w / 2, c_vals, w, label="Version B: + CMC", color="#38bdf8")
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        for bar in list(r1) + list(r2):
            val = bar.get_height()
            txt = f"{val:.1f}" if isinstance(val, float) and val % 1 != 0 else f"{int(val)}"
            ax.annotate(
                txt,
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#f1f5f9",
                fontsize=8,
            )

    axes[0].legend(frameon=False, labelcolor="#f1f5f9", fontsize=9)
    fig.suptitle(
        "TrackGuard AI — Baseline vs. Camera Motion Compensation (MOT17-FRCNN)",
        color="#ffffff",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out = ROOT / "results" / "mot17_comparison_chart.png"
    plt.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved chart to {out}")


if __name__ == "__main__":
    main()
