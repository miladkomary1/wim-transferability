"""Sensitivity of the main results to the screening thresholds, and the effect of
the Class 9-based screen on multi-trailer classes.

1. Duration threshold: rebuild the accepted set with 180 and 240 days (and no
   duration criterion) and recompute the temporal benchmark, the pair-level
   contrasts and the main rule-level medians.
2. Class 9 screen: among site-years that pass Stages S1-S5, compare those that
   pass and fail the Class 9 axle checks (S6) in their share of Classes 11 and
   13 and in the upper tail of those classes.

Output: outputs/screening_sensitivity.json
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, CACHE, quantile, mean, representative  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


qc = load("qc", "01_quality_cascade.py")
t04 = load("t04", "04_transferability.py")


def frame(recs):
    by = {}
    for r in recs:
        by.setdefault(r["inst"], []).append(r)
    R95 = {}
    for k, rs in by.items():
        if len(rs) >= 2:
            q = [quantile(r["classes"][9], .95) for r in rs]
            R95[k] = np.median([100 * (max(a, b) / min(a, b) - 1) for a, b in itertools.combinations(q, 2)])
    rows = []
    for r in representative(recs, "most_days"):
        c9 = r["classes"][9]; fleet = sum(r["classes"][c] for c in range(5, 14))
        rows.append({"inst": r["inst"], "state": r["state"], "year": r["year"], "lat": r["lat"],
                     "lon": r["lon"], "fclass": r["fclass"], "urban": r["urban"],
                     "tpd": r["trucks_per_day"], "q90": quantile(c9, .9), "q95": quantile(c9, .95),
                     "q99": quantile(c9, .99), "mean": mean(c9), "fq95": quantile(fleet, .95),
                     "p9": c9 / c9.sum(), "R95": R95.get(r["inst"], np.nan)})
    return pd.DataFrame(rows), R95


def evaluate(recs):
    df, R95 = frame(recs)
    M = t04.matrices(df)
    A, npairs = t04.analysis_A(df, M, nboot=200)
    pool = np.arange(len(df)); rules = {}
    for rule in ("nearest_any", "nearest_same_state", "nearest_state_class"):
        d = t04.select(rule, M, pool); e, ok = t04.rule_errors(M, pool, d)
        rules[rule] = {"median_abs": float(np.median(np.abs(e))), "coverage": float(ok.mean())}
    meds = []
    for _ in range(300):
        d = t04.random_donors(M, pool, t04.RNG); e, ok = t04.rule_errors(M, pool, d)
        meds.append(np.median(np.abs(e)))
    rules["random"] = {"median_abs": float(np.mean(meds)), "coverage": 1.0}
    return {"installations": int(len(df)), "installation_years": len(recs),
            "repeat_installations": len(R95),
            "benchmark_R95_median": float(np.median(list(R95.values()))),
            "contrasts": {a: {"rel": r["rel_change_tail"], "ci95": r["ci95"]} for a, r in A.items()},
            "rules": rules}


def class9_screen(sy):
    g = pd.read_pickle(os.path.join(CACHE, "gvw.pkl"))
    K = ["STATE_CODE", "SHRP_ID", "YEAR"]
    B = [f"B{i:02d}" for i in range(1, 51)]
    gk = g[g.VEHICLE_CLASS.between(5, 13)].groupby(K + ["VEHICLE_CLASS"])[B].sum()
    s5 = sy[(~sy.nonE) & (sy.UPLOAD_IMS_WT == "Y") & (sy.STATE_CODE <= 56) & sy.located
            & sy.covered & (sy.sro != "O") & (sy.days >= 210)]
    rows = []
    for r in s5.itertuples():
        key = (r.STATE_CODE, r.SHRP_ID, r.YEAR)
        tot = 0.0; c11 = c13 = None; n11 = n13 = 0.0
        for c in range(5, 14):
            if key + (c,) in gk.index:
                v = gk.loc[key + (c,)].values.astype(float); tot += v.sum()
                if c == 11: c11 = v; n11 = v.sum()
                if c == 13: c13 = v; n13 = v.sum()
        if tot <= 0:
            continue
        rows.append({"pass": bool(r.tail_ok) if pd.notna(r.tail_ok) else False,
                     "share_11_13": (n11 + n13) / tot,
                     "q95_11": quantile(c11, .95) if c11 is not None and n11 >= 200 else np.nan,
                     "q95_13": quantile(c13, .95) if c13 is not None and n13 >= 200 else np.nan})
    d = pd.DataFrame(rows)
    out = {}
    for lab, m in (("pass_S6", d["pass"]), ("fail_S6", ~d["pass"])):
        x = d[m]
        out[lab] = {"site_years": int(m.sum()),
                    "share_11_13_median_pct": float(100 * x.share_11_13.median()),
                    "share_11_13_p90_pct": float(100 * x.share_11_13.quantile(.9)),
                    "q95_class11_median_kN": float(x.q95_11.median() * 4.4482216),
                    "q95_class13_median_kN": float(x.q95_13.median() * 4.4482216),
                    "n_class13_valid": int(x.q95_13.notna().sum())}
    from scipy.stats import mannwhitneyu
    out["mannwhitney_p_share_11_13"] = float(mannwhitneyu(d.share_11_13[d["pass"]], d.share_11_13[~d["pass"]]).pvalue)
    v13a, v13b = d.q95_13[d["pass"]].dropna(), d.q95_13[~d["pass"]].dropna()
    out["mannwhitney_p_q95_class13"] = float(mannwhitneyu(v13a, v13b).pvalue) if len(v13b) > 5 else None
    return out


def main():
    res = {}
    base = None
    for md in (210, 180, 240, 0):
        sy, rows, s4, _, g, ax, coords = qc.build(min_days=md)
        recs = qc.installation_dataset(sy, g, ax, coords)
        r = evaluate(recs)
        r["site_years"] = rows[-1]["site_years"]
        res[f"min_days_{md}"] = r
        if md == 210:
            base = sy
        print(md, r["installations"], r["benchmark_R95_median"],
              {a: round(v["rel"], 1) for a, v in r["contrasts"].items()},
              {a: round(v["median_abs"], 2) for a, v in r["rules"].items()}, flush=True)
    res["class9_screen"] = class9_screen(base)
    print(res["class9_screen"])
    with open(os.path.join(OUT, "screening_sensitivity.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
