"""Characteristic load effects: between-site discrepancy, noise floor, variance
decomposition, convergence and donor rules in load-effect space.

Characteristic value: Gumbel (method of moments) fitted to daily maxima, 75-year
return level with N = 75 x 365 = 27,375 daily maxima. Blocks (calendar days of
simulated time) carrying fewer than half the median number of events are
discarded (the final, partial day of a run).

Conventions: pair-level discrepancy d = 100 (max/min - 1) [%]; donor error
e = 100 (LE_donor / LE_target - 1) [%]; SDs of log characteristic values are
reported as 100 x SD [%]; differences between error statistics in pp.

Output: outputs/load_effects.json, cache/load_effect_tables.pkl
"""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CACHE, OUT, load_dataset, representative, KIP_TO_KN, quantile, wasserstein  # noqa: E402

SPANS = (15, 25, 35)
EFFECTS = {1: "Midspan sagging moment, simply supported",
           3: "Support shear, simply supported",
           2: "Interior-support hogging moment, two-span continuous",
           5: "End-support shear, two-span continuous"}
EFF_ORDER = (1, 3, 2, 5)           # column order in the simulation output
N_RETURN = 75 * 365
RNG = np.random.default_rng(20261130)
NBOOT = 300
YN = -math.log(-math.log(1 - 1 / N_RETURN))


def gumbel_rl(x):
    beta = x.std(ddof=1) * math.sqrt(6) / math.pi
    mu = x.mean() - 0.5772156649 * beta
    return mu + beta * YN


def blocks(d, span, days=None):
    mx = d[f"max_L{span}"]; cnt = d[f"count_L{span}"]; day = d[f"day_L{span}"]
    keep = cnt >= 0.5 * np.median(cnt)
    if days is not None:
        keep &= day < days
    return mx[keep]


def char_values(d, days=None):
    """12-vector (span-major, effects in EFF_ORDER) of characteristic values."""
    out = []
    for s in SPANS:
        mx = blocks(d, s, days)
        out.extend(gumbel_rl(mx[:, k]) for k in range(4))
    return np.array(out)


CELLS = [(s, e) for s in SPANS for e in EFF_ORDER]


def load_runs():
    recs = representative(load_dataset()["records"], "most_days")
    tags = [f"{r['inst'][0]}_{r['inst'][1]}" for r in recs]
    runs = {"A": {}, "B": {}, "LONG": {}}
    for f in glob.glob(os.path.join(CACHE, "sim", "*.npz")):
        name = os.path.basename(f)[:-4]
        rep, tag = name.split("_", 1)
        d = dict(np.load(f))
        r = recs[tags.index(tag)]
        assert int(d["year"]) == r["year"], f"stale run {name}"
        runs[rep][tag] = d
    return recs, tags, runs


def sym(a, b):
    return 100 * (np.exp(np.abs(np.log(a / b))) - 1)


def main():
    recs, tags, runs = load_runs()
    have = [t for t in tags if t in runs["A"]]
    partial = os.environ.get("PARTIAL") == "1"
    if not partial:
        assert len(have) == len(tags), f"only {len(have)} of {len(tags)} A runs present"
    idx = np.array([tags.index(t) for t in have])
    all_tags = tags
    recs = [recs[i] for i in idx]; tags = have
    n = len(tags)
    LE = np.array([char_values(runs["A"][t]) for t in tags])          # n x 12
    out = {"n_sites": n, "n_B": len(runs["B"]), "n_long": len(runs["LONG"]),
           "return_period_days": N_RETURN, "simulated_days": 100,
           "return_to_record_ratio": N_RETURN / 100.0,
           "cells": [{"span_m": s, "effect": EFFECTS[e]} for s, e in CELLS]}

    # absolute magnitudes (median over sites), SI
    out["median_characteristic"] = [{"span_m": s, "effect": EFFECTS[e],
                                     "median": float(np.median(LE[:, k])),
                                     "unit": "kN m" if e in (1, 2) else "kN"}
                                    for k, (s, e) in enumerate(CELLS)]

    # ---- between-site discrepancy and noise floor
    iu = np.triu_indices(n, 1)
    btags = sorted(t for t in runs["B"] if t in tags)
    bi = np.array([tags.index(t) for t in btags])
    LEB = np.array([char_values(runs["B"][t]) for t in btags])
    cells = []
    for k, (s, e) in enumerate(CELLS):
        d = sym(LE[iu[0], k], LE[iu[1], k])
        fl = sym(LE[bi, k], LEB[:, k])
        la, lb = np.log(LE[bi, k]), np.log(LEB[:, k])
        within = np.mean((la - lb) ** 2) / 2
        total = np.var(np.log(LE[:, k]), ddof=1)
        between = max(total - within, 0)
        cells.append({"span_m": s, "effect": EFFECTS[e],
                      "discrepancy_median": float(np.median(d)), "discrepancy_p90": float(np.percentile(d, 90)),
                      "noise_median": float(np.median(fl)), "noise_p90": float(np.percentile(fl, 90)),
                      "within_sd": 100 * math.sqrt(within), "between_sd": 100 * math.sqrt(between),
                      "total_sd": 100 * math.sqrt(total), "icc": between / (between + within)})
    out["cells_table"] = cells
    for key in ("discrepancy_median", "discrepancy_p90", "noise_median", "noise_p90",
                "within_sd", "between_sd", "icc"):
        v = [c[key] for c in cells]
        out[f"range_{key}"] = [float(min(v)), float(max(v))]
        out[f"median_{key}"] = float(np.median(v))

    # bootstrap CI for the median-over-cells between-site SD and ICC
    bsd, bicc = [], []
    for _ in range(1000):
        sA = RNG.integers(0, n, n); sB = RNG.integers(0, len(bi), len(bi))
        sd, ic = [], []
        for k in range(12):
            w = np.mean((np.log(LE[bi[sB], k]) - np.log(LEB[sB, k])) ** 2) / 2
            t = np.var(np.log(LE[sA, k]), ddof=1); b = max(t - w, 0)
            sd.append(100 * math.sqrt(b)); ic.append(b / (b + w))
        bsd.append(np.median(sd)); bicc.append(np.median(ic))
    out["between_sd_ci95"] = [float(np.percentile(bsd, 2.5)), float(np.percentile(bsd, 97.5))]
    out["icc_ci95"] = [float(np.percentile(bicc, 2.5)), float(np.percentile(bicc, 97.5))]

    # 16-site subsets: how variable is a between-site SD estimated from 16 sites?
    sub = []
    for _ in range(2000):
        s16 = RNG.choice(len(bi), 16, replace=False)
        sd = []
        for k in range(12):
            w = np.mean((np.log(LE[bi[s16], k]) - np.log(LEB[s16, k])) ** 2) / 2
            t = np.var(np.log(LE[bi[s16], k]), ddof=1)
            sd.append(100 * math.sqrt(max(t - w, 0)))
        sub.append(np.median(sd))
    out["between_sd_16site_subsets"] = {"median": float(np.median(sub)),
                                        "p05": float(np.percentile(sub, 5)),
                                        "p95": float(np.percentile(sub, 95)),
                                        "rel_sd": float(np.std(sub) / np.mean(sub))}

    # ---- extreme-value diagnostics (A runs)
    widths, gev_shift, xi, ppcc, gev_fail = [], [], [], [], 0
    for t in tags:
        d = runs["A"][t]
        for s in SPANS:
            mx = blocks(d, s)
            for k in range(4):
                x = mx[:, k]
                rl = gumbel_rl(x)
                bs = np.array([gumbel_rl(x[RNG.integers(0, len(x), len(x))]) for _ in range(200)])
                widths.append(100 * (np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / rl)
                xs = np.sort(x); pp = (np.arange(1, len(x) + 1) - 0.44) / (len(x) + 0.12)
                ppcc.append(np.corrcoef(xs, -np.log(-np.log(pp)))[0, 1])
                try:
                    c, loc, sc = stats.genextreme.fit(x)
                    g = stats.genextreme.ppf(1 - 1 / N_RETURN, c, loc, sc)
                    if not np.isfinite(g) or g > 10 * rl or g <= 0:
                        gev_fail += 1
                    else:
                        gev_shift.append(100 * (g / rl - 1)); xi.append(-c)
                except Exception:
                    gev_fail += 1
    out["ev_diagnostics"] = {
        "fits": len(widths), "ci95_width_median_pct": float(np.median(widths)),
        "ci95_width_p10_p90": [float(np.percentile(widths, 10)), float(np.percentile(widths, 90))],
        "ppcc_median": float(np.median(ppcc)), "ppcc_below_095": int(np.sum(np.array(ppcc) < 0.95)),
        "gev_shift_median_pct": float(np.median(gev_shift)),
        "gev_shift_p10_p90": [float(np.percentile(gev_shift, 10)), float(np.percentile(gev_shift, 90))],
        "gev_shape_xi_median": float(np.median(xi)), "gev_unstable": int(gev_fail)}

    # ---- convergence
    conv = {}
    if runs["LONG"]:
        ltags = sorted(runs["LONG"])
        full = np.array([char_values(runs["LONG"][t]) for t in ltags])
        rows = []
        for dd in (20, 40, 60, 80, 100, 150, 200, 300):
            tr = np.array([char_values(runs["LONG"][t], days=dd) for t in ltags])
            dep = 100 * (tr / full - 1)
            rows.append({"days": dd, "median_departure": float(np.median(dep)),
                         "p90_abs_departure": float(np.percentile(np.abs(dep), 90)),
                         "within5": float(np.mean(np.abs(dep) <= 5)),
                         "within10": float(np.mean(np.abs(dep) <= 10))})
        conv["truncation_vs_300d"] = rows
    wrows = []
    for dd in (20, 40, 60, 80, 100):
        a = np.array([char_values(runs["A"][t], days=dd) for t in btags])
        b = np.array([char_values(runs["B"][t], days=dd) for t in btags])
        w = np.sqrt(np.mean((np.log(a) - np.log(b)) ** 2, axis=0) / 2) * 100
        f = np.median(sym(a, b), axis=0)
        wrows.append({"days": dd, "within_sd_median": float(np.median(w)),
                      "noise_floor_median": float(np.median(f)),
                      "single_value_ci95_halfwidth": float(1.96 * np.median(w))})
    conv["replicate_noise_vs_days"] = wrows
    dd = np.log([r["days"] for r in wrows]); ww = np.log([r["within_sd_median"] for r in wrows])
    conv["within_sd_exponent"] = float(np.polyfit(dd, ww, 1)[0])
    thr = 0.5 * out["median_between_sd"]
    conv["criterion_threshold_pct"] = thr
    conv["criterion_threshold_16site_p05_p95"] = [0.5 * out["between_sd_16site_subsets"]["p05"],
                                                  0.5 * out["between_sd_16site_subsets"]["p95"]]
    if "truncation_vs_300d" in conv:
        r100 = [r for r in conv["truncation_vs_300d"] if r["days"] == 100][0]
        conv["criterion_met_at_100d"] = bool(r100["p90_abs_departure"] <= thr)
        ok = [r["days"] for r in conv["truncation_vs_300d"] if r["p90_abs_departure"] <= thr]
        conv["shortest_meeting_criterion"] = int(min(ok)) if ok else None
    out["convergence"] = conv

    # ---- donor rules in load-effect space
    spec = importlib.util.spec_from_file_location("t04", os.path.join(HERE, "04_transferability.py"))
    t04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t04)
    T = pd.read_pickle(os.path.join(CACHE, "transfer_tables.pkl"))
    M, df = T["M"], T["df"]
    assert [f"{i[0]}_{i[1]}" for i in df.inst] == all_tags
    M = {k: (v[np.ix_(idx, idx)] if isinstance(v, np.ndarray) and v.ndim == 2 else v)
         for k, v in M.items()}
    df = df.iloc[idx].reset_index(drop=True)
    E = 100 * (LE[None, :, :] / LE[:, None, :] - 1)          # target x donor x cell
    noise_p90 = np.array([c["noise_p90"] for c in cells])
    pool = np.arange(n)
    rules = ["nearest_any", "nearest_same_class", "nearest_same_state", "nearest_state_class",
             "closest_volume", "class_then_volume", "oracle_fleet_q95"]

    def rule_err(rule, s):
        dnr = t04.select(rule, M, s)
        ok = dnr >= 0
        return E[s[ok], dnr[ok], :], ok

    def rand_err(s):
        dnr = t04.random_donors(M, s, RNG)
        return E[s, dnr, :]

    res = {}
    for rule in rules:
        e, ok = rule_err(rule, pool)
        a = np.abs(e)
        res[rule] = {"served": int(ok.sum()), "coverage": float(ok.mean()),
                     "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)),
                     "p95_abs": float(np.percentile(a, 95)),
                     "mean_signed": float(np.mean(e)), "median_signed": float(np.median(e)),
                     "share_under_by_10pct": float(np.mean(e < -10)),
                     "share_above_noise_p90": float(np.mean(a > noise_p90[None, :])),
                     "per_span_median": {str(s): float(np.median(a[:, [i for i, c in enumerate(CELLS) if c[0] == s]]))
                                         for s in SPANS}}
    meds, p90s, sig, und = [], [], [], []
    for _ in range(500):
        e = rand_err(pool); a = np.abs(e)
        meds.append(np.median(a)); p90s.append(np.percentile(a, 90)); sig.append(np.mean(e)); und.append(np.mean(e < -10))
    res["random"] = {"served": n, "coverage": 1.0, "median_abs": float(np.mean(meds)),
                     "p90_abs": float(np.mean(p90s)), "mean_signed": float(np.mean(sig)),
                     "share_under_by_10pct": float(np.mean(und))}
    # bootstrap
    comps = [("nearest_state_class", "random"), ("nearest_any", "random"), ("nearest_same_state", "random"),
             ("nearest_same_class", "random"), ("closest_volume", "random"), ("class_then_volume", "random"),
             ("nearest_state_class", "nearest_any"), ("nearest_same_state", "nearest_any"),
             ("oracle_fleet_q95", "nearest_any"), ("oracle_fleet_q95", "nearest_state_class"),
             ("oracle_fleet_q95", "random")]
    bstat = {r: [] for r in rules + ["random"]}; bp90 = {r: [] for r in rules + ["random"]}
    for _ in range(NBOOT):
        s = RNG.integers(0, n, n)
        for rule in rules:
            e, ok = rule_err(rule, s); a = np.abs(e)
            bstat[rule].append(np.median(a)); bp90[rule].append(np.percentile(a, 90))
        v, p = [], []
        for _k in range(10):
            a = np.abs(rand_err(s)); v.append(np.median(a)); p.append(np.percentile(a, 90))
        bstat["random"].append(np.mean(v)); bp90["random"].append(np.mean(p))
    for r in rules + ["random"]:
        res[r]["median_abs_ci95"] = [float(np.percentile(bstat[r], 2.5)), float(np.percentile(bstat[r], 97.5))]
        res[r]["p90_abs_ci95"] = [float(np.percentile(bp90[r], 2.5)), float(np.percentile(bp90[r], 97.5))]
    diffs = []
    for a_, b_ in comps:
        v = np.array(bstat[a_]) - np.array(bstat[b_]); p = np.array(bp90[a_]) - np.array(bp90[b_])
        diffs.append({"a": a_, "b": b_, "diff_pp": res[a_]["median_abs"] - res[b_]["median_abs"],
                      "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                      "share_better": float(np.mean(v < 0)),
                      "p90_diff_pp": res[a_]["p90_abs"] - res[b_]["p90_abs"],
                      "p90_ci95": [float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))]})
    out["rules"] = res; out["rule_differences"] = diffs

    # ---- which donor statistic predicts the load-effect discrepancy?
    fleet = []
    for r in recs:
        f = sum(r["classes"][c] for c in range(5, 14))
        fleet.append(f / f.sum())
    fq95 = df.fq95.to_numpy(); fmean = np.array([np.sum(p * np.r_[np.arange(2, 198, 4.0), 210]) for p in fleet])
    c9q95 = df.q95.to_numpy()
    W = np.array([[0.0] * n for _ in range(n)])
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = W[j, i] = wasserstein(fleet[i], fleet[j])
    preds = {"fleet_q95": np.abs(np.log(fq95[iu[0]] / fq95[iu[1]])),
             "class9_q95": np.abs(np.log(c9q95[iu[0]] / c9q95[iu[1]])),
             "fleet_mean": np.abs(np.log(fmean[iu[0]] / fmean[iu[1]])),
             "fleet_w1": W[iu]}
    rho = {p: [] for p in preds}; best = {p: 0 for p in preds}
    for k in range(12):
        d = sym(LE[iu[0], k], LE[iu[1], k])
        rr = {p: stats.spearmanr(v, d).statistic for p, v in preds.items()}
        for p in preds:
            rho[p].append(rr[p])
        best[max(rr, key=rr.get)] += 1
    out["predictors"] = {p: {"median_rho": float(np.median(v)), "range": [float(min(v)), float(max(v))],
                             "cells_best": best[p]} for p, v in rho.items()}

    with open(os.path.join(OUT, "load_effects.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    pd.to_pickle({"LE": LE, "LEB": LEB, "bi": bi, "tags": tags, "cells": CELLS, "E": None},
                 os.path.join(CACHE, "load_effect_tables.pkl"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("cells_table", "cells", "median_characteristic")},
                     indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
