"""Same-installation temporal reference (Section 3).

For every installation with two or more accepted installation-years, compare
the Class 9 GVW distributions of every pair of years. The disagreement in a
statistic s (mean, q90, q95, q99) is the symmetric relative difference
    d_s = 100 * (max(s_a, s_b) / min(s_a, s_b) - 1)   [%]
and the first Wasserstein distance W1 is reported in kN.

The installation-level reference is R_i = median of d_95 over the year pairs
of installation i; the network benchmark is the median of R_i over
installations. The pooled median over all year pairs is reported alongside,
because installations with many years contribute many pairs.

Within-year scales: day of week (21 pairs of weekdays in an installation-year;
DAY_OF_WEEK 1 = Sunday, 7 = Saturday, inferred from truck volumes) and
weekend (Sat+Sun) against weekdays (Mon-Fri).

Output: outputs/temporal_reference.json, cache/reference_by_installation.pkl
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import (OUT, CACHE, KIP_TO_KN, quantile, mean, wasserstein,  # noqa: E402
                    load_dataset)

QS = {"mean": None, "q90": 0.90, "q95": 0.95, "q99": 0.99}


def stats(counts):
    out = {k: (mean(counts) if q is None else quantile(counts, q)) for k, q in QS.items()}
    return out


def d(a, b):
    return 100.0 * (max(a, b) / min(a, b) - 1.0)


def compare(ca, cb):
    sa, sb = stats(ca), stats(cb)
    row = {f"d_{k}": d(sa[k], sb[k]) for k in QS}
    row["w1_kN"] = wasserstein(ca, cb) * KIP_TO_KN
    return row


def summarise(df):
    out = {"pairs": int(len(df))}
    for c in ["w1_kN", "d_mean", "d_q90", "d_q95", "d_q99"]:
        out[c] = {"median": float(df[c].median()), "p75": float(df[c].quantile(.75)),
                  "p90": float(df[c].quantile(.90))}
    return out


def main():
    recs = load_dataset()["records"]
    by_inst = {}
    for r in recs:
        by_inst.setdefault(r["inst"], []).append(r)

    year_rows = []
    for inst, rs in by_inst.items():
        rs = sorted(rs, key=lambda r: r["year"])
        for a, b in itertools.combinations(rs, 2):
            row = compare(a["classes"][9], b["classes"][9])
            row.update({"inst": inst, "gap": b["year"] - a["year"],
                        "consecutive": b["year"] - a["year"] == 1})
            year_rows.append(row)
    yr = pd.DataFrame(year_rows)

    dow_rows, wk_rows = [], []
    for r in recs:
        dw = r["class9_dow"]
        for a, b in itertools.combinations(range(1, 8), 2):
            if dw[a].sum() >= 500 and dw[b].sum() >= 500:
                row = compare(dw[a], dw[b]); row["inst"] = r["inst"]; dow_rows.append(row)
        wkend = dw[1] + dw[7]
        wkday = sum(dw[k] for k in range(2, 7))
        if wkend.sum() >= 500 and wkday.sum() >= 500:
            row = compare(wkend, wkday); row["inst"] = r["inst"]; wk_rows.append(row)
    dw, wk = pd.DataFrame(dow_rows), pd.DataFrame(wk_rows)

    ref = yr.groupby("inst").agg(R95=("d_q95", "median"), R90=("d_q90", "median"),
                                 R99=("d_q99", "median"), Rw1=("w1_kN", "median"),
                                 Rmean=("d_mean", "median"), npairs=("d_q95", "size"),
                                 nyears=("gap", lambda s: None))
    ref["nyears"] = [len(by_inst[i]) for i in ref.index]
    ref.to_pickle(os.path.join(CACHE, "reference_by_installation.pkl"))
    yr.to_pickle(os.path.join(CACHE, "year_pairs.pkl"))
    dw.to_pickle(os.path.join(CACHE, "dow_pairs.pkl"))
    wk.to_pickle(os.path.join(CACHE, "weekend_pairs.pkl"))
    gap = yr.groupby(yr.gap.clip(upper=15)).d_q95.agg(["median", lambda s: s.quantile(.25),
                                                        lambda s: s.quantile(.75), "size"])
    gap.columns = ["median", "p25", "p75", "n"]

    rng = np.random.default_rng(7)
    insts = ref.index.to_numpy()
    boot = []
    for _ in range(2000):
        s = rng.choice(len(insts), len(insts), replace=True)
        boot.append(np.median(ref.R95.values[s]))
    out = {
        "installations_with_repeat_years": int(len(ref)),
        "year_pairs": int(len(yr)),
        "scales": {
            "day_of_week": summarise(dw),
            "weekend_vs_weekday": summarise(wk),
            "consecutive_years": summarise(yr[yr.consecutive]),
            "years_further_apart": summarise(yr[~yr.consecutive]),
            "any_two_years_pooled": summarise(yr),
        },
        "benchmark_installation_level": {
            "R95_median": float(ref.R95.median()),
            "R95_median_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "R95_p25": float(ref.R95.quantile(.25)), "R95_p75": float(ref.R95.quantile(.75)),
            "R95_p90": float(ref.R95.quantile(.90)),
            "R90_median": float(ref.R90.median()), "R99_median": float(ref.R99.median()),
            "Rw1_median_kN": float(ref.Rw1.median()),
            "Rmean_median": float(ref.Rmean.median()),
        },
        "median_gap_years": float(yr.gap.median()),
        "spearman_gap_vs_d95": float(pd.Series(yr.gap).corr(yr.d_q95, method="spearman")),
        "share_year_pairs_d95_below_10pct": float((yr.d_q95 < 10).mean()),
        "d95_by_gap_years": {str(int(k)): {c: float(v[c]) for c in gap.columns}
                             for k, v in gap.iterrows()},
    }
    with open(os.path.join(OUT, "temporal_reference.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
