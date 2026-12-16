"""Figures 1-6 (distribution-space results).

Reads only the JSON/pickle outputs of Analysis_Code/01-04, so every plotted
number is the number in the corresponding table.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figstyle import (setup, save, panel, BLUE, ORANGE, AQUA, INK, INK2, GRID, NEUTRAL,  # noqa: E402
                      SINGLE, ONEHALF, DOUBLE, MM)

AC = os.path.normpath(os.path.join(HERE, "..", "..", "Analysis_Code"))
sys.path.insert(0, AC)
OUT, CACHE = os.path.join(AC, "outputs"), os.path.join(AC, "cache")
KN = 4.4482216152605


def J(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as fh:
        return json.load(fh)


def fig1():
    q = J("qc_cascade.json")
    st = q["stages"]
    labels = ["S1  All Class 9 site-years", "S2  Record status E on all records",
              "S3  Accepted by LTPP analyst review", "S4  U.S., located, own traffic stream",
              "S5  At least 210 days of weight data", "S6  Class 9 axle-load checks",
              "S7  ≥5,000 trucks; plausible mean GVW"]
    y = np.arange(len(st))[::-1]
    fig, ax = plt.subplots(figsize=(ONEHALF, 58 * MM))
    vals = [s["site_years"] for s in st]
    ax.barh(y, vals, height=0.62, color=BLUE, edgecolor="white", linewidth=0.8)
    for yi, s in zip(y, st):
        ax.text(s["site_years"] + 60, yi, f"{s['site_years']:,}  ({s['installations']} inst.)",
                va="center", fontsize=7, color=INK)
        if s["removed"]:
            ax.text(-80, yi - 0.38, f"−{s['removed']:,}", ha="right", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 7600); ax.set_xlabel("Site-years remaining (test section × calendar year)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, "Fig1_quality_cascade")


def fig2():
    t = J("temporal_reference.json")
    yr = pd.read_pickle(os.path.join(CACHE, "year_pairs.pkl"))
    dw = pd.read_pickle(os.path.join(CACHE, "dow_pairs.pkl"))
    wk = pd.read_pickle(os.path.join(CACHE, "weekend_pairs.pkl"))
    ref = pd.read_pickle(os.path.join(CACHE, "reference_by_installation.pkl"))
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 62 * MM), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    groups = [("Day vs day\n(same year)", dw.d_q95), ("Weekend vs\nweekday", wk.d_q95),
              ("Consecutive\nyears", yr.d_q95[yr.consecutive]), ("Years further\napart", yr.d_q95[~yr.consecutive]),
              ("Installation\nreference $R_i$", ref.R95)]
    for k, (lab, v) in enumerate(groups):
        p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        col = ORANGE if k == 4 else BLUE
        ax.plot([k, k], [p10, p90], color=col, lw=1.0)
        ax.add_patch(plt.Rectangle((k - 0.18, p25), 0.36, p75 - p25, facecolor=col, alpha=0.25,
                                   edgecolor=col, lw=0.8))
        ax.plot([k - 0.18, k + 0.18], [p50, p50], color=col, lw=2)
        ax.text(k + 0.24, p50, f"{p50:.1f}", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax.set_ylabel("Difference in Class 9 GVW q95, $d_{95}$ (%)")
    ax.set_ylim(0, 18); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.text(0.01, 0.98, "box: 25th–75th pct.; whisker: 10th–90th; bar: median",
            transform=ax.transAxes, fontsize=6, color=INK2, va="top")
    panel(ax, "a")
    ax = axs[1]
    g = t["d95_by_gap_years"]
    ks = sorted(int(k) for k in g)
    med = [g[str(k)]["median"] for k in ks]; lo = [g[str(k)]["p25"] for k in ks]; hi = [g[str(k)]["p75"] for k in ks]
    ax.fill_between(ks, lo, hi, color=BLUE, alpha=0.18, lw=0)
    ax.plot(ks, med, color=BLUE, marker="o", ms=3.5)
    ax.set_xticks(ks); ax.set_xticklabels([str(k) if k < 15 else "≥15" for k in ks])
    ax.set_xlabel("Separation between the two years (years)")
    ax.set_ylabel("$d_{95}$, same installation (%)")
    ax.set_ylim(0, 22); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_ylim(0, 24)
    for k in ks:
        ax.text(k, 19.0, f"{int(g[str(k)]['n'])}", ha="center", fontsize=5.2, color=INK2, rotation=90, va="bottom")
    ax.text(0.02, 0.97, "median and interquartile range of year pairs", transform=ax.transAxes,
            fontsize=6, color=INK2, va="top")
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig2_temporal_reference")


def fig3():
    tr = J("transferability.json")
    A = tr["A_contrasts"]; F = tr["F_representation"]
    keys = ["same_state", "same_class", "same_urban", "near100", "similar_volume"]
    labs = ["Same state", "Same functional class", "Same urban/rural setting",
            "Separation < 100 km", "Truck volume within ×2"]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 66 * MM), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axs[0]
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        v = A[k]
        ax.plot(v["ci95"], [yi, yi], color=BLUE, lw=1.2)
        ax.plot(v["rel_change_tail"], yi, "o", color=BLUE, ms=5, zorder=3)
        for off, how, mk, col in ((0.22, "most_trucks", "s", NEUTRAL), (-0.22, "pooled", "D", ORANGE),
                                  (-0.40, "contemporaneous", "^", AQUA)):
            c = F[how]["contrasts"][k]
            ax.plot(c["ci95"], [yi + off] * 2, color=col, lw=0.7, alpha=0.9)
            ax.plot(c["rel"], yi + off, mk, color=col, ms=3.2, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.set_xlabel("Relative change in median $d_{95}$, sharing vs not sharing (%)")
    ax.tick_params(axis="y", length=0); ax.set_xlim(-55, 35)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, marker="o", ms=5, lw=1.2, label="Primary: year with most days"),
         Line2D([], [], color=NEUTRAL, marker="s", ms=3.2, lw=0.7, label="Year with most trucks"),
         Line2D([], [], color=ORANGE, marker="D", ms=3.2, lw=0.7, label="All accepted years pooled"),
         Line2D([], [], color=AQUA, marker="^", ms=3.2, lw=0.7, label="Same calendar year only")]
    ax.legend(handles=h, loc="lower left", fontsize=6, handlelength=1.6, bbox_to_anchor=(0, -0.48), ncol=2)
    panel(ax, "a")
    ax = axs[1]
    B = tr["B_distance"]["bands"]
    x = np.arange(len(B))
    allm = [b["median_all"] for b in B]
    same = [b["median_same"] if b["median_same"] is not None else np.nan for b in B]
    cross = [b["median_cross"] if b["median_cross"] is not None else np.nan for b in B]
    ax.plot(x, allm, color=NEUTRAL, marker="o", ms=3.5, label="All pairs")
    ax.plot(x, same, color=BLUE, marker="o", ms=4, label="Same state")
    ax.plot(x, cross, color=ORANGE, marker="s", ms=3.5, label="Different states")
    for xi, b in zip(x, B):
        ax.text(xi, 0.7, f"{b['pairs_same']}\n{b['pairs_cross']:,}", ha="center", fontsize=5.6,
                color=INK2, linespacing=1.1)
    ax.set_xticks(x); ax.set_xticklabels([b["band"].replace("1-25", "1–25").replace("-", "–") for b in B])
    ax.set_xlabel("Separation between installations (km)")
    ax.set_ylabel("Median $d_{95}$ (%)")
    ax.set_ylim(0, 12); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=6.5)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig3_pair_level")


def fig4():
    tr = J("transferability.json"); C = tr["C_joint_model"]; F = tr["F_representation"]
    terms = ["same_state", "log_sep", "same_class", "same_urban", "abs_log_vol_ratio"]
    labs = ["Same state", "Separation (per ×e, i.e. ×2.72)", "Same functional class",
            "Same urban/rural setting", "|ln truck-volume ratio| (per unit)"]
    pct = lambda b: 100 * (np.exp(b) - 1)
    fig, ax = plt.subplots(figsize=(ONEHALF, 66 * MM))
    y = np.arange(len(terms))[::-1]
    for yi, t in zip(y, terms):
        b = C["main"]["beta"][t]; ci = C["main"]["boot_ci95"][t]
        ax.plot([pct(ci[0]), pct(ci[1])], [yi, yi], color=BLUE, lw=1.3)
        ax.plot(pct(b), yi, "o", color=BLUE, ms=5, zorder=3)
        mr = C["median_regression"]
        ax.plot([pct(mr["boot_ci95"][t][0]), pct(mr["boot_ci95"][t][1])], [yi + 0.22] * 2, color=NEUTRAL, lw=0.8)
        ax.plot(pct(mr["beta"][t]), yi + 0.22, "s", color=NEUTRAL, ms=3.2)
        D3 = J("review_supplement.json")["D3"]
        for off, how, key, mk, col in ((-0.22, "pooled", "pooled_ci95", "D", ORANGE),
                                       (-0.40, "contemporaneous", "same_year_ci95", "^", AQUA)):
            bb = F[how]["model_main"]["beta"][t]; lo, hi = D3[key][t]
            ax.plot([pct(lo), pct(hi)], [yi + off] * 2, color=col, lw=0.7)
            ax.plot(pct(bb), yi + off, mk, color=col, ms=3.2)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in typical $d_{95}$, $100(e^{\\beta}-1)$ (%)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BLUE, marker="o", ms=5, lw=1.3, label="Mixed model, primary (cluster bootstrap 95% CI)"),
         Line2D([], [], color=NEUTRAL, marker="s", ms=3.2, lw=0.8, label="Median regression, primary (cluster bootstrap)"),
         Line2D([], [], color=ORANGE, marker="D", ms=3.2, lw=0.7, label="Mixed model, years pooled (cluster bootstrap)"),
         Line2D([], [], color=AQUA, marker="^", ms=3.2, lw=0.7, label="Mixed model, same calendar year (cluster bootstrap)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=6, ncol=1)
    save(fig, "Fig4_joint_model")


def fig5():
    tr = J("transferability.json"); D = tr["D_rules"]; R = D["rules"]
    t = J("temporal_reference.json")["benchmark_installation_level"]
    order = ["random", "closest_volume", "class_then_volume", "nearest_same_class", "nearest_same_state",
             "nearest_any", "nearest_state_class", "oracle_fleet_q95"]
    labs = {"random": "Random installation", "closest_volume": "Closest truck volume",
            "class_then_volume": "Same class, closest volume", "nearest_same_class": "Nearest, same class",
            "nearest_same_state": "Nearest, same state", "nearest_any": "Nearest, any class",
            "nearest_state_class": "Nearest, same state and class",
            "oracle_fleet_q95": "Oracle: closest fleet q95*"}
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 64 * MM), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    y = np.arange(len(order))[::-1]
    ax.axvspan(t["R95_median_ci95"][0], t["R95_median_ci95"][1], color=GRID, lw=0)
    ax.axvline(t["R95_median"], color=INK2, lw=0.8, ls="--")
    ax.text(t["R95_median"] + 0.1, y[0] + 0.55, "temporal benchmark†", fontsize=6, color=INK2)
    A3r = J("review_supplement.json")["A3"]["random"]
    for yi, r in zip(y, order):
        v = dict(R[r])
        if r == "random":            # same single source as Table 5 (script 08, section A3)
            v.update(median_abs=A3r["median_abs"], p90_abs=A3r["p90_abs"])
        col = ORANGE if r == "oracle_fleet_q95" else (NEUTRAL if r == "random" else BLUE)
        if "median_abs_ci95" in v:
            ax.plot(v["median_abs_ci95"], [yi, yi], color=col, lw=1.3)
        ax.plot(v["median_abs"], yi, "o", color=col, ms=5, zorder=3)
        ax.plot(v["p90_abs"], yi, "|", color=col, ms=7, mew=1.4)
        cv = v["coverage"]
        ax.text(21.3, yi, f"{100 * cv:.1f}%" if 0.995 <= cv < 1 else f"{100 * cv:.0f}%", va="center", ha="right",
                fontsize=6.5, color=INK)
    ax.text(21.3, y[0] + 0.7, "coverage", ha="right", fontsize=6, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([labs[r] for r in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 21.5); ax.set_xticks(range(0, 19, 2)); ax.set_xlabel("Absolute transfer error |$e_{95}$| (%)")
    ax.text(0.0, -0.33, "†symmetric $d_{95}$ (Eq. 2): a different error definition, shown as a descriptive reference only",
            transform=ax.transAxes, fontsize=5.8, color=INK2)
    ax.text(0.0, -0.27, "● median (installation bootstrap 95% CI)   | 90th percentile   *requires WIM data at the target",
            transform=ax.transAxes, fontsize=5.8, color=INK2)
    panel(ax, "a")
    ax = axs[1]
    T = pd.read_pickle(os.path.join(CACHE, "transfer_tables.pkl"))["tables"]
    dist, err = T["state_rule_dist"], T["state_rule_err"]
    ok = np.isfinite(dist)
    ax.scatter(dist[ok], err[ok], s=7, color=BLUE, alpha=0.55, lw=0)
    edges = [1, 25, 50, 100, 200, 600]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (dist >= lo) & (dist < hi)
        if m.sum() >= 5:
            ax.plot([lo, hi], [np.median(err[m])] * 2, color=ORANGE, lw=2)
            ax.text(np.sqrt(lo * hi), 31, f"n={m.sum()}", ha="center", fontsize=5.8, color=INK2)
    ax.set_xscale("log"); ax.set_xlim(1, 600); ax.set_ylim(0, 33)
    ax.set_xticks([1, 10, 25, 50, 100, 200, 500]); ax.set_xticklabels(["1", "10", "25", "50", "100", "200", "500"])
    ax.set_xlabel("Distance to same-state donor (km)")
    ax.set_ylabel("|$e_{95}$| for the target (%)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig5_rule_level")


def fig6():
    from common import load_dataset, representative, AX_WIDTH_KIPS
    import importlib.util
    spec = importlib.util.spec_from_file_location("s02", os.path.join(AC, "02_simulate_load_effects.py"))
    s02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s02)
    recs = representative(load_dataset()["records"], "most_days")
    data = {}
    for c, name in ((6, "Class 6\nsingle (steer)"), (9, "Class 9\nsingle (steer)"), (9.2, "Class 9\none tandem"),
                    (10, "Class 10\nsingle (steer)"), (10.3, "Class 10\ntridem"), (13, "Class 13\nsteer (single)")):
        cls = int(c); vals = []
        for r in recs:
            if r["classes"][cls].sum() < 500:
                continue
            sh, ok = s02.axle_shares(r, cls)
            if not ok:
                continue
            g = s02.TEMPLATES[cls]["groups"]
            if c == 9.2:
                vals.append(sum(s for s, gg in zip(sh, g) if gg == 2) / 2)
            elif c == 10.3:
                vals.append(sum(s for s, gg in zip(sh, g) if gg == 3))
            else:
                vals.append(sh[0])
        data[name] = np.array(vals)
    fig, ax = plt.subplots(figsize=(ONEHALF, 58 * MM))
    for k, (lab, v) in enumerate(data.items()):
        p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        jitter = (np.random.default_rng(k).random(len(v)) - 0.5) * 0.3
        ax.scatter(k + jitter, v, s=3, color=BLUE, alpha=0.35, lw=0)
        ax.plot([k - 0.25, k + 0.25], [p50, p50], color=ORANGE, lw=2)
        ax.plot([k, k], [p10, p90], color=INK, lw=0.9)
        ax.text(k + 0.28, p50, f"{p50:.3f}", fontsize=6.2, va="center", color=INK)
    ax.set_xticks(range(len(data))); ax.set_xticklabels(list(data.keys()), fontsize=6.5)
    ax.set_ylabel("Share of gross vehicle weight")
    ax.set_ylim(0, 0.6); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.text(0.01, 0.97, "dots: installations; orange: median; line: 10th–90th percentile",
            transform=ax.transAxes, fontsize=6, color=INK2, va="top")
    save(fig, "Fig6_axle_sharing")
    return {k.replace("\n", " "): [float(np.percentile(v, q)) for q in (10, 50, 90)] + [len(v)] for k, v in data.items()}


if __name__ == "__main__":
    setup()
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for w in which:
        r = globals()[f"fig{w}"]()
        if r:
            print(w, r)

