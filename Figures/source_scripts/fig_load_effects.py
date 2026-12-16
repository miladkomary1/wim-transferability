"""Figures 7 (convergence) and 8 (load-effect consequences).
Reads Analysis_Code/outputs/load_effects.json."""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figstyle import setup, save, panel, BLUE, ORANGE, AQUA, INK, INK2, GRID, NEUTRAL, DOUBLE, MM  # noqa: E402

AC = os.path.normpath(os.path.join(HERE, "..", "..", "Analysis_Code"))
with open(os.path.join(AC, "outputs", "load_effects.json"), encoding="utf-8") as fh:
    L = json.load(fh)

SHORT = {"Midspan sagging moment, simply supported": "M+ (SS)",
         "Support shear, simply supported": "V (SS)",
         "Interior-support hogging moment, two-span continuous": "M− (2-span)",
         "End-support shear, two-span continuous": "V end (2-span)"}


def fig7():
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 70 * MM), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    cells = L["cells_table"]
    x = np.arange(len(cells))
    for xi, c in zip(x, cells):
        ax.plot([xi - 0.12] * 2, [c["discrepancy_median"], c["discrepancy_p90"]], color=BLUE, lw=1)
        ax.plot(xi - 0.12, c["discrepancy_median"], "o", color=BLUE, ms=4)
        ax.plot(xi - 0.12, c["discrepancy_p90"], "_", color=BLUE, ms=7, mew=1.5)
        ax.plot([xi + 0.12] * 2, [c["noise_median"], c["noise_p90"]], color=NEUTRAL, lw=1)
        ax.plot(xi + 0.12, c["noise_median"], "s", color=NEUTRAL, ms=3.5)
        ax.plot(xi + 0.12, c["noise_p90"], "_", color=NEUTRAL, ms=7, mew=1.5)
    for k in (3.5, 7.5):
        ax.axvline(k, color=GRID, lw=0.8)
    ax.set_ylim(0, 95)
    for k, s in enumerate((15, 25, 35)):
        ax.text(4 * k + 1.5, 0.97, f"{s} m span", ha="center",
                transform=ax.get_xaxis_transform(), va="top", fontsize=6.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c["effect"]] for c in cells], rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("Difference in 75-year load effect (%)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, label="Between installations"),
                       Line2D([], [], color=NEUTRAL, marker="s", ms=3.5, label="Same installation, two replicates")],
              loc="lower center", fontsize=6.2, bbox_to_anchor=(0.5, 1.01), ncol=2)
    panel(ax, "a")

    ax = axs[1]
    # Panel (b) uses the same canonical computation as Table 9 and Table S4 (review_supplement.json, section H3:
    # random selection = mean over 2,000 draws, seed 30002; intervals from 300 resampled-network samples).
    with open(os.path.join(AC, "outputs", "review_supplement.json"), encoding="utf-8") as fh:
        R = json.load(fh)["H3"]["rules"]
    order = ["random", "closest_volume", "class_then_volume", "nearest_same_class", "nearest_same_state",
             "nearest_any", "nearest_state_class", "oracle_fleet_q95"]
    labs = {"random": "Random installation", "closest_volume": "Closest truck volume",
            "class_then_volume": "Same class, closest volume", "nearest_same_class": "Nearest, same class",
            "nearest_same_state": "Nearest, same state", "nearest_any": "Nearest, any class",
            "nearest_state_class": "Nearest, same state and class", "oracle_fleet_q95": "Oracle: closest fleet q95*"}
    y = np.arange(len(order))[::-1]
    for yi, r in zip(y, order):
        v = R[r]; col = ORANGE if r.startswith("oracle") else (NEUTRAL if r == "random" else BLUE)
        ax.plot(v["median_abs_ci95"], [yi + 0.12] * 2, color=col, lw=1.3)
        ax.plot(v["median_abs"], yi + 0.12, "o", color=col, ms=4.5)
        ax.plot(v["p90_abs_ci95"], [yi - 0.15] * 2, color=col, lw=0.8, alpha=0.8)
        ax.plot(v["p90_abs"], yi - 0.15, "D", color=col, ms=3.2, mfc="white", mew=1)
    ax.set_yticks(y); ax.set_yticklabels([labs[r] for r in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Absolute error in 75-year load effect (%)")
    ax.set_xlim(left=0); ax.xaxis.grid(True); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK2, marker="o", ms=4, lw=1.3, label="Median (95% CI)"),
                       Line2D([], [], color=INK2, marker="D", ms=3.2, mfc="white", lw=0.8, label="90th percentile (95% CI)")],
              loc="lower center", fontsize=6.2, bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.text(0.0, -0.3, "*requires WIM data at the target", transform=ax.transAxes, fontsize=5.8, color=INK2)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig8_load_effects")


def fig8():
    C = L["convergence"]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 62 * MM))
    ax = axs[0]
    rows = C.get("truncation_vs_300d", [])
    rows = [r for r in rows if r["days"] < 300]
    d = [r["days"] for r in rows]
    ax.plot(d, [r["p90_abs_departure"] for r in rows], color=BLUE, marker="o", ms=4, label="90th pct. of |departure|")
    ax.plot(d, [abs(r["median_departure"]) for r in rows], color=AQUA, marker="^", ms=3.5, label="|median departure|")
    ax.axhline(C["criterion_threshold_pct"], color=INK2, ls="--", lw=0.8)
    ax.text(d[-1], C["criterion_threshold_pct"] + 0.3, "criterion: ½ between-installation SD", ha="right",
            fontsize=6, color=INK2)
    ax.set_xlabel("Simulated days used"); ax.set_ylabel("Departure from 300-day value (%)")
    ax.set_ylim(bottom=0); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=6.2)
    panel(ax, "a")
    ax = axs[1]
    w = C["replicate_noise_vs_days"]
    dd = np.array([r["days"] for r in w]); sd = np.array([r["within_sd_median"] for r in w])
    ax.plot(dd, sd, "o", color=BLUE, ms=4.5, label="Within-installation SD (replicates)")
    k = C["within_sd_exponent"]
    xx = np.linspace(dd.min(), dd.max(), 50)
    ax.plot(xx, sd[0] * (xx / dd[0]) ** k, color=BLUE, lw=1, label=f"Power-law fit, exponent {k:.2f}".replace("-", "−"))
    ax.plot(xx, sd[0] * (xx / dd[0]) ** -0.5, color=NEUTRAL, lw=0.8, ls=":", label="Exponent −0.5 (sample mean)")
    ax.axhline(L["median_between_sd"], color=ORANGE, lw=1, label="Between-installation SD (100 days)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(dd); ax.set_xticklabels([str(int(v)) for v in dd]); ax.minorticks_off()
    yt = [2, 3, 5, 8, 12, 20]
    ax.set_yticks(yt); ax.set_yticklabels([str(v) for v in yt])
    ax.set_xlabel("Simulated days"); ax.set_ylabel("SD of ln(75-year load effect) × 100 (%)")
    ax.legend(loc="lower left", fontsize=6)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig7_convergence")


if __name__ == "__main__":
    setup()
    fig7(); fig8()
