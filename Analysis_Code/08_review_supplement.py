"""Supplementary analyses and manifests (no new simulation).

Every check reuses the accepted dataset (cache/dataset.pkl), the pair/donor
matrices of script 04 (cache/transfer_tables.pkl) and the stored daily maxima of
script 02 (cache/sim/*.npz). Outputs: outputs/review_supplement.json and
outputs/manifest/*.csv.

Sections
 A  Table 6: original-sample own-target and common-target contrasts; random
    estimator; Holm adjustment; network-conditional and 2,000-sample bootstraps
 B  donor records in calendar time: closest-year and past-only donor records
 C  within-state distance: state-stratified and leave-one-state-out checks
 D  joint model: bootstrap for pooled and same-year fits, floor sensitivity,
    within-state simple slope, bootstrap coverage simulation
 E  temporal lag contrast with installation-clustered interval
 F  'within own R_i' with the symmetric metric; near-coincident pairs
 G  Class 9 screen: installation-clustered Class 13 comparison; top-bin shares
 H  structural rules: full contrast table, common targets, restricted random
    comparator, fallback policy, signed log-ratios, underprediction shares
 I  extreme-value and return-period sensitivity of structural rule contrasts
 J  run-realisation stability on the 60 replicated installations; exponent CI
 K  manifests: accepted site-years, installation records, simulation checksums
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CACHE, OUT, quantile, haversine, load_dataset, representative, KIP_TO_KN  # noqa: E402
import mm_reml  # noqa: E402

RNG = np.random.default_rng(20261201)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


t04 = load("t04", "04_transferability.py")
t05 = load("t05", "05_load_effects.py")
T = pd.read_pickle(os.path.join(CACHE, "transfer_tables.pkl"))
M, DF = T["M"], T["df"]
N = len(DF)
POOL = np.arange(N)
GEO = ["nearest_any", "nearest_same_class", "nearest_same_state", "nearest_state_class"]
PRAC = GEO + ["closest_volume", "class_then_volume"]
OUTD = {}


def pci(v, d=2):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 2.5)), d), round(float(np.percentile(v, 97.5)), d)]


# ----------------------------------------------------------------- A
def section_A():
    donors = {r: t04.select(r, M, POOL) for r in PRAC + ["oracle_fleet_q95"]}
    A = np.abs(M["e_q95"])
    draws = [t04.random_donors(M, POOL, RNG) for _ in range(1000)]
    rand_err = np.array([A[POOL, d] for d in draws])            # draws x targets
    out = {"random_estimator": "mean over 1,000 draws of the median |e95| over targets"}
    comps = [("nearest_state_class", "random"), ("nearest_any", "random"), ("nearest_same_state", "random"),
             ("nearest_same_class", "random"), ("closest_volume", "random"), ("class_then_volume", "random"),
             ("nearest_state_class", "nearest_any"), ("nearest_same_state", "nearest_any"),
             ("nearest_same_state", "nearest_same_class"), ("oracle_fleet_q95", "nearest_any"),
             ("oracle_fleet_q95", "random")]
    rows = []
    for a, b in comps:
        da = donors[a]; oka = da >= 0; ea = np.where(oka, A[POOL, np.maximum(da, 0)], np.nan)
        own_a = np.nanmedian(ea)
        if b == "random":
            own_b = float(np.mean(np.median(rand_err, axis=1)))
            com_b = float(np.mean(np.median(rand_err[:, oka], axis=1)))
            com_a = own_a
        else:
            db = donors[b]; okb = db >= 0; eb = np.where(okb, A[POOL, np.maximum(db, 0)], np.nan)
            own_b = np.nanmedian(eb); both = oka & okb
            com_a, com_b = np.median(ea[both]), np.median(eb[both])
        rows.append({"a": a, "b": b, "own_diff": float(own_a - own_b), "common_diff": float(com_a - com_b),
                     "coverage_a": float(oka.mean())})
    out["point_estimates"] = rows
    # Holm adjustment of bootstrap two-sided p-values for the six rules vs random
    tf = json.load(open(os.path.join(OUT, "transferability.json")))
    diffs = {(d["a"], d["b"]): d for d in tf["D_rules"]["differences"]}
    ps = []
    for r in PRAC:
        sb = diffs[(r, "random")]["share_better"]
        ps.append((r, max(2 * min(sb, 1 - sb), 1 / 400)))
    order = sorted(ps, key=lambda x: x[1]); m = len(order); holm = {}
    run = 0.0
    for k, (r, p) in enumerate(order):
        run = max(run, min(1.0, (m - k) * p)); holm[r] = {"p_boot": p, "p_holm": run}
    out["holm_vs_random"] = holm
    # network-conditional bootstrap (targets resampled, full donor network fixed)
    cond = {}
    for a in ("nearest_state_class", "nearest_any", "nearest_same_state"):
        da = donors[a]; oka = da >= 0; ea = np.where(oka, A[POOL, np.maximum(da, 0)], np.nan)
        v = []
        sub = rand_err[:200]
        for _ in range(2000):
            s = RNG.integers(0, N, N)
            v.append(np.nanmedian(ea[s]) - np.mean(np.median(sub[:, s], axis=1)))
        cond[a] = {"ci95": pci(v), "share_better": float(np.mean(np.array(v) < 0))}
    out["network_conditional_bootstrap_vs_random"] = cond
    # resampled-network bootstrap with 2,000 samples for the borderline contrast
    v = []
    for _ in range(2000):
        s = RNG.integers(0, N, N)
        d = t04.select("nearest_state_class", M, s); ok = d >= 0
        ea = A[s[ok], d[ok]]
        rr = [np.median(A[s, t04.random_donors(M, s, RNG)]) for _ in range(10)]
        v.append(np.median(ea) - np.mean(rr))
    out["resampled_network_2000_state_class_vs_random"] = {"ci95": pci(v), "share_better": float(np.mean(np.array(v) < 0))}
    OUTD["A"] = out


# ----------------------------------------------------------------- B
def section_B():
    recs = load_dataset()["records"]
    by = {}
    for r in recs:
        by.setdefault(r["inst"], {})[r["year"]] = quantile(r["classes"][9], .95)
    insts = list(DF.inst); yrs = DF.year.to_numpy(); q_t = DF.q95.to_numpy()
    out = {}
    for mode in ("closest_year", "past_only"):
        E = np.full((N, N), np.nan); G = np.full((N, N), np.nan)
        for j, k in enumerate(insts):
            years = np.array(sorted(by[k]))
            for i in range(N):
                if i == j:
                    continue
                cand = years if mode == "closest_year" else years[years <= yrs[i]]
                if len(cand) == 0:
                    continue
                y = cand[np.argmin(np.abs(cand - yrs[i]) * 2 + (cand > yrs[i]))]   # ties -> earlier year
                E[i, j] = 100 * (by[k][y] / q_t[i] - 1); G[i, j] = abs(y - yrs[i])
        M2 = dict(M); M2["valid"] = M["valid"] & np.isfinite(E); M2["e_q95"] = np.where(np.isfinite(E), E, 0.0)
        res = {}
        for r in PRAC:
            d = t04.select(r, M2, POOL); ok = d >= 0
            e = np.abs(M2["e_q95"][POOL[ok], d[ok]])
            res[r] = {"coverage": float(ok.mean()), "median_abs": float(np.median(e)),
                      "p90_abs": float(np.percentile(e, 90)),
                      "median_year_gap": float(np.median(G[POOL[ok], d[ok]]))}
        rr = [np.median(np.abs(M2["e_q95"][POOL, t04.random_donors(M2, POOL, RNG)])) for _ in range(300)]
        res["random"] = {"coverage": 1.0, "median_abs": float(np.mean(rr))}
        bs = {r: [] for r in ("nearest_state_class", "nearest_any", "nearest_same_state")}
        for _ in range(300):
            s = RNG.integers(0, N, N)
            rnd = np.mean([np.median(np.abs(M2["e_q95"][s, t04.random_donors(M2, s, RNG)])) for _ in range(5)])
            for r in bs:
                d = t04.select(r, M2, s); ok = d >= 0
                bs[r].append(np.median(np.abs(M2["e_q95"][s[ok], d[ok]])) - rnd)
        for r in bs:
            res[r]["diff_vs_random"] = res[r]["median_abs"] - res["random"]["median_abs"]
            res[r]["diff_vs_random_ci95"] = pci(bs[r])
        out[mode] = res
    OUTD["B"] = out


# ----------------------------------------------------------------- C
def section_C():
    ia, ib = t04.pair_index(M, N)
    s = M["sep"][ia, ib]; y = M["d_q95"][ia, ib]; ss = M["same_state"][ia, ib]
    st = DF.state.to_numpy()
    per = []
    for code in np.unique(st[ia[ss]]):
        m = ss & (st[ia] == code)
        if m.sum() >= 10:
            per.append({"state": int(code), "pairs": int(m.sum()),
                        "rho": float(stats.spearmanr(s[m], y[m]).statistic),
                        "max_sep_km": float(s[m].max())})
    rhos = np.array([p["rho"] for p in per])
    # pooled within-state association after removing state-specific levels
    ly = np.log(np.maximum(y[ss], 0.05)); ls = np.log(s[ss]); codes = st[ia[ss]]
    ly_c = ly - pd.Series(ly).groupby(codes).transform("mean").to_numpy()
    ls_c = ls - pd.Series(ls).groupby(codes).transform("mean").to_numpy()
    # matched contrast leaving one state out
    def matched(keep):
        num = den = 0.0; nb = 0
        for lo, hi in t04.BANDS[:5]:
            mm = keep & (s >= lo) & (s < hi); a = mm & ss; b = mm & ~ss
            if a.sum() < 1 or b.sum() < 1:
                continue
            med = lambda v: t04.wmedian(v, np.ones(len(v)))      # same median definition as script 04
            nb += 1; wt = a.sum(); num += wt * np.log(med(y[a]) / med(y[b])); den += wt
        return 100 * (np.exp(num / den) - 1), nb
    loso = []
    for code in np.unique(st):
        keep = (st[ia] != code) & (st[ib] != code)
        loso.append(matched(keep)[0])
    est, nb = matched(np.ones(len(ia), bool))
    bands = []
    for lo, hi in t04.BANDS[:5]:
        mm = (s >= lo) & (s < hi)
        bands.append({"band": f"{lo}-{hi}", "same": int((mm & ss).sum()), "cross": int((mm & ~ss).sum())})
    OUTD["C"] = {"states_with_10plus_pairs": len(per), "median_within_state_rho": float(np.median(rhos)),
                 "states_negative_rho": int((rhos < 0).sum()), "states_positive_rho": int((rhos > 0).sum()),
                 "per_state": per,
                 "pooled_state_centred_spearman": float(stats.spearmanr(ls_c, ly_c).statistic),
                 "matched_estimate": float(est), "matched_bands_supported": nb, "matched_band_counts": bands,
                 "leave_one_state_out_range": [float(min(loso)), float(max(loso))]}


# ----------------------------------------------------------------- D
def boot_model(Mx, ia, ib, spec, nboot, terms, outcome="d_q95", floor=0.05, combine=None):
    n = N; res = []
    for _ in range(nboot):
        s = RNG.integers(0, n, n)
        pa, pb = np.triu_indices(n, 1)
        keep = (s[pa] != s[pb]) & Mx["valid"][s[pa], s[pb]] & np.isfinite(Mx[outcome][s[pa], s[pb]])
        pa, pb = pa[keep], pb[keep]
        X, names = t04.design(Mx, s[pa], s[pb], spec)
        yv = np.log(np.maximum(Mx[outcome][s[pa], s[pb]], floor))
        f = mm_reml.fit(yv, X, pa, pb, n, names)
        row = [f["beta"][t] for t in terms]
        if combine:
            row.append(sum(f["beta"][t] for t in combine))
        res.append(row)
    return np.array(res)


def section_D():
    out = {}
    ia, ib = t04.pair_index(M, N)
    X, names = t04.design(M, ia, ib, {})
    for fl in (0.01, 0.05, 0.2, 0.5):
        f = mm_reml.fit(np.log(np.maximum(M["d_q95"][ia, ib], fl)), X, ia, ib, N, names)
        out.setdefault("floor_sensitivity", {})[str(fl)] = {t: float(f["beta"][t]) for t in ("same_state", "log_sep", "same_class")}
    # within-state simple slope in the interaction model
    bs = boot_model(M, ia, ib, {"interaction": True}, 200, ["log_sep", "same_state_x_log_sep"],
                    combine=["log_sep", "same_state_x_log_sep"])
    X2, n2 = t04.design(M, ia, ib, {"interaction": True})
    f2 = mm_reml.fit(t04.outcome_log(M, ia, ib), X2, ia, ib, N, n2)
    out["within_state_slope"] = {"beta": float(f2["beta"]["log_sep"] + f2["beta"]["same_state_x_log_sep"]),
                                 "ci95": pci(bs[:, 2], 3),
                                 "cross_state_slope": float(f2["beta"]["log_sep"]), "cross_state_ci95": pci(bs[:, 0], 3)}
    # pooled representation, bootstrap
    dfp = t04.installations("pooled"); Mp = t04.matrices(dfp)
    bp = boot_model(Mp, ia, ib, {}, 200, ["same_state", "log_sep", "same_class"])
    out["pooled_bootstrap_ci95"] = {t: pci(bp[:, k], 3) for k, t in enumerate(["same_state", "log_sep", "same_class"])}
    # same-calendar-year representation, bootstrap
    by = dict(zip(range(N), DF.inst))
    recs = load_dataset()["records"]; qy = {}
    for r in recs:
        qy.setdefault(r["inst"], {})[r["year"]] = quantile(r["classes"][9], .95)
    D = np.full((N, N), np.nan)
    for a, b in zip(ia, ib):
        ya, yb = qy[by[a]], qy[by[b]]; common = set(ya) & set(yb)
        if common:
            v = np.median([100 * (max(ya[y], yb[y]) / min(ya[y], yb[y]) - 1) for y in common])
            D[a, b] = D[b, a] = v
    Mc = dict(M); Mc["d_q95"] = D
    bc = boot_model(Mc, ia, ib, {}, 200, ["same_state", "log_sep", "same_class"])
    out["same_year_bootstrap_ci95"] = {t: pci(bc[:, k], 3) for k, t in enumerate(["same_state", "log_sep", "same_class"])}
    # coverage simulation of the cluster bootstrap under the fitted model
    f = mm_reml.fit(t04.outcome_log(M, ia, ib), X, ia, ib, N, names)
    beta = f["beta_vec"]; su = math.sqrt(f["s2u"]); resid = f["resid"]
    cover = {"gaussian": {"same_state": 0, "log_sep": 0}, "empirical_residuals": {"same_state": 0, "log_sep": 0}}
    nsim, nb = 30, 100
    k_ss, k_ls = names.index("same_state"), names.index("log_sep")
    for kind in cover:
        for _ in range(nsim):
            u = RNG.normal(0, su, N)
            e = RNG.normal(0, math.sqrt(f["s2e"]), len(ia)) if kind == "gaussian" else RNG.choice(resid, len(ia))
            ysim = X @ beta + u[ia] + u[ib] + e
            Ys = np.full((N, N), np.nan); Ys[ia, ib] = Ys[ib, ia] = ysim
            vals = []
            for _b in range(nb):
                s = RNG.integers(0, N, N)
                pa, pb = np.triu_indices(N, 1)
                keep = (s[pa] != s[pb]) & np.isfinite(Ys[s[pa], s[pb]])
                pa, pb = pa[keep], pb[keep]
                Xb, _ = t04.design(M, s[pa], s[pb], {})
                fb = mm_reml.fit(Ys[s[pa], s[pb]], Xb, pa, pb, N, names)
                vals.append([fb["beta_vec"][k_ss], fb["beta_vec"][k_ls]])
            vals = np.array(vals)
            for k, t in ((0, "same_state"), (1, "log_sep")):
                lo, hi = np.percentile(vals[:, k], [2.5, 97.5])
                truth = beta[k_ss] if t == "same_state" else beta[k_ls]
                cover[kind][t] += int(lo <= truth <= hi)
        cover[kind] = {t: v / nsim for t, v in cover[kind].items()}
    out["bootstrap_coverage_95"] = {"simulated_datasets": nsim, "bootstrap_samples": nb, **cover}
    out["variance_share_formula"] = "2*s2u / (2*s2u + s2e): a pair carries two installation effects"
    OUTD["D"] = out


# ----------------------------------------------------------------- E, F
def section_EF():
    yp = pd.read_pickle(os.path.join(CACHE, "year_pairs.pkl"))
    insts = yp.inst.unique(); idx = {k: yp.index[yp.inst == k].to_numpy() for k in insts}
    v = []
    for _ in range(2000):
        s = RNG.choice(insts, len(insts))
        rows = np.concatenate([idx[k] for k in s]); sub = yp.loc[rows]
        v.append(sub.d_q95[sub.gap >= 10].median() - sub.d_q95[sub.gap == 1].median())
    est = yp.d_q95[yp.gap >= 10].median() - yp.d_q95[yp.gap == 1].median()
    OUTD["E"] = {"lag10plus_minus_lag1": float(est), "ci95": pci(v), "pairs_lag1": int((yp.gap == 1).sum()),
                 "pairs_lag10plus": int((yp.gap >= 10).sum())}
    R95 = DF.R95.to_numpy(); has = np.isfinite(R95)
    own = {}
    for r in PRAC + ["oracle_fleet_q95"]:
        d = t04.select(r, M, POOL); ok = (d >= 0) & has
        own[r] = float(np.mean(M["d_q95"][POOL[ok], d[ok]] <= R95[POOL[ok]]))
    A = M["d_q95"]; V = M["valid"]
    own["random"] = float(np.mean([(A[i, V[i]] <= R95[i]).mean() for i in range(N) if has[i]]))
    # near-coincident pairs
    close = [(int(i), int(j)) for i in range(N) for j in range(i + 1, N) if M["sep"][i, j] < 1.0]
    LEt = pd.read_pickle(os.path.join(CACHE, "load_effect_tables.pkl"))["LE"]
    iu = np.triu_indices(N, 1); keep = M["sep"][iu] >= 1.0
    change = []
    for k in range(12):
        d_all = t05.sym(LEt[iu[0], k], LEt[iu[1], k]); d_k = d_all[keep]
        change.append(max(abs(np.median(d_all) - np.median(d_k)), abs(np.percentile(d_all, 90) - np.percentile(d_k, 90))))
    OUTD["F"] = {"within_own_Ri_symmetric": own,
                 "close_pairs": [{"a": str(DF.inst[i]), "b": str(DF.inst[j]), "sep_m": round(1000 * M["sep"][i, j], 1),
                                  "same_state": bool(M["same_state"][i, j]), "same_class": bool(M["same_class"][i, j]),
                                  "d95_pct": round(float(M["d_q95"][i, j]), 2)} for i, j in close],
                 "table8_max_change_when_excluded_pp": float(max(change))}


# ----------------------------------------------------------------- G
def section_G():
    ds = load_dataset(); sy = ds["site_years"]
    g = pd.read_pickle(os.path.join(CACHE, "gvw.pkl"))
    K = ["STATE_CODE", "SHRP_ID", "YEAR"]; Bc = [f"B{i:02d}" for i in range(1, 51)]
    gk = g[g.VEHICLE_CLASS.between(5, 13)].groupby(K + ["VEHICLE_CLASS"])[Bc].sum()
    s5 = sy[(~sy.nonE) & (sy.UPLOAD_IMS_WT == "Y") & (sy.STATE_CODE <= 56) & sy.located & sy.covered
            & (sy.sro != "O") & (sy.days >= 210)]
    rows = []
    for r in s5.itertuples():
        key = (r.STATE_CODE, r.SHRP_ID, r.YEAR)
        if key + (13,) not in gk.index:
            continue
        v = gk.loc[key + (13,)].values.astype(float)
        if v.sum() < 200:
            continue
        rows.append({"inst": r.inst, "pass": bool(r.tail_ok) if pd.notna(r.tail_ok) else False,
                     "q13": quantile(v, .95) * KIP_TO_KN})
    d = pd.DataFrame(rows)
    insts = d.inst.unique(); idx = {k: d.index[d.inst == k].to_numpy() for k in insts}
    est = d.q13[~d["pass"]].median() - d.q13[d["pass"]].median()
    v = []
    for _ in range(2000):
        s = RNG.choice(insts, len(insts)); sub = d.loc[np.concatenate([idx[k] for k in s])]
        if (~sub["pass"]).sum() and sub["pass"].sum():
            v.append(sub.q13[~sub["pass"]].median() - sub.q13[sub["pass"]].median())
    top = {}
    recs = representative(ds["records"], "most_days")
    for c in range(5, 14):
        sh = [r["classes"][c][-1] / r["classes"][c].sum() for r in recs if r["classes"][c].sum() > 0]
        top[str(c)] = {"median_pct": float(100 * np.median(sh)), "max_pct": float(100 * np.max(sh)),
                       "p90_pct": float(100 * np.percentile(sh, 90))}
    OUTD["G"] = {"class13_q95_fail_minus_pass_kN": float(est), "clustered_ci95": pci(v, 1),
                 "site_years": int(len(d)), "installations": int(len(insts)), "top_bin_share_by_class": top}


# ----------------------------------------------------------------- H, I, J (structural)
def rules_on(LE, Mx, pool, rng, nrand=200):
    E = 100 * (LE[None, :, :] / LE[:, None, :] - 1)
    out = {}
    don = {r: t04.select(r, Mx, pool) for r in PRAC + ["oracle_fleet_q95"]}
    # full-coverage fallback: same state and class, else same state, else any
    fb = don["nearest_state_class"].copy()
    fb[fb < 0] = don["nearest_same_state"][fb < 0]; fb[fb < 0] = don["nearest_any"][fb < 0]
    don["fallback_state_class_state_any"] = fb
    rnd = [t04.random_donors(Mx, pool, rng) for _ in range(nrand)]
    return E, don, rnd


def summarise_rule(E, pool, d):
    ok = d >= 0
    e = E[pool[ok], d[ok], :]
    lr = 100 * np.log1p(e / 100)
    return {"coverage": float(ok.mean()), "median_abs": float(np.median(np.abs(e))),
            "p90_abs": float(np.percentile(np.abs(e), 90)), "median_signed": float(np.median(e)),
            "median_logratio": float(np.median(lr)), "mean_logratio": float(np.mean(lr)),
            "p10_logratio": float(np.percentile(lr, 10)), "share_below_minus10": float(np.mean(e < -10))}, ok


def section_H():
    lt = pd.read_pickle(os.path.join(CACHE, "load_effect_tables.pkl")); LE = lt["LE"]
    E, don, rnd = rules_on(LE, M, POOL, RNG)
    rules = {}
    for r, d in don.items():
        rules[r], _ = summarise_rule(E, POOL, d)
    re = np.array([np.abs(E[POOL, d, :]) for d in rnd])         # draws x targets x 12
    rules["random"] = {"median_abs": float(np.mean([np.median(x) for x in re])),
                       "share_below_minus10": float(np.mean([np.mean(E[POOL, d, :] < -10) for d in rnd])),
                       "median_logratio": float(np.mean([np.median(100 * np.log1p(E[POOL, d, :] / 100)) for d in rnd])),
                       "p10_logratio": float(np.mean([np.percentile(100 * np.log1p(E[POOL, d, :] / 100), 10) for d in rnd]))}
    comps = [(r, "random") for r in PRAC + ["fallback_state_class_state_any", "oracle_fleet_q95"]] + \
            [(a, b) for a, b in itertools.combinations(GEO, 2)] + [("oracle_fleet_q95", "nearest_state_class")]

    def contrast(Ex, dons, rnds, pool, a, b):
        da = dons[a]; oka = da >= 0
        ea = np.abs(Ex[pool[oka], da[oka], :])
        if b == "random":
            own_b = np.mean([np.median(np.abs(Ex[pool, d, :])) for d in rnds])
            com_b = np.mean([np.median(np.abs(Ex[pool[oka], d[oka], :])) for d in rnds])
            return np.median(ea) - own_b, np.median(ea) - com_b
        db = dons[b]; okb = db >= 0
        eb = np.abs(Ex[pool[okb], db[okb], :]); both = oka & okb
        return (np.median(ea) - np.median(eb),
                np.median(np.abs(Ex[pool[both], da[both], :])) - np.median(np.abs(Ex[pool[both], db[both], :])))
    point = {f"{a}|{b}": contrast(E, don, rnd, POOL, a, b) for a, b in comps}
    boot = {k: ([], []) for k in point}
    bshare = {r: [] for r in ("nearest_state_class", "nearest_any", "nearest_same_state", "nearest_same_class")}
    blr = {r: [] for r in bshare}
    for _ in range(300):
        s = RNG.integers(0, N, N)
        Eb, donb, rndb = rules_on(LE, M, s, RNG, nrand=10)
        for a, b in comps:
            o, c = contrast(Eb, donb, rndb, s, a, b)
            boot[f"{a}|{b}"][0].append(o); boot[f"{a}|{b}"][1].append(c)
        for r in bshare:
            sr, _ = summarise_rule(Eb, s, donb[r])
            bshare[r].append(sr["share_below_minus10"]); blr[r].append(sr["p10_logratio"])
    table = []
    for k, (o, c) in point.items():
        a, b = k.split("|")
        table.append({"a": a, "b": b, "own_diff": float(o), "own_ci95": pci(boot[k][0]),
                      "common_diff": float(c), "common_ci95": pci(boot[k][1]),
                      "share_better": float(np.mean(np.array(boot[k][0]) < 0))})
    for r in bshare:
        rules[r]["share_below_minus10_ci95"] = pci(bshare[r], 3)
        rules[r]["p10_logratio_ci95"] = pci(blr[r])
    OUTD["H"] = {"rules": rules, "contrasts": table,
                 "denominator": "pooled target x span-effect combinations (served targets x 12)"}


def char_variant(d, variant):
    out = []
    for s in t05.SPANS:
        mx = t05.blocks(d, s)
        for k in range(4):
            x = mx[:, k]
            if variant == "gumbel_75y":
                out.append(t05.gumbel_rl(x))
            elif variant == "gumbel_1y":
                beta = x.std(ddof=1) * math.sqrt(6) / math.pi; mu = x.mean() - 0.5772156649 * beta
                out.append(mu - beta * math.log(-math.log(1 - 1 / 365)))
            elif variant == "empirical_q95_daily_max":
                out.append(float(np.percentile(x, 95)))
            elif variant == "gev_75y":
                try:
                    c, loc, sc = stats.genextreme.fit(x)
                    g = stats.genextreme.ppf(1 - 1 / t05.N_RETURN, c, loc, sc)
                    rl = t05.gumbel_rl(x)
                    out.append(g if np.isfinite(g) and 0 < g <= 10 * rl else np.nan)
                except Exception:
                    out.append(np.nan)
    return np.array(out)


def section_I():
    recs, tags, runs = t05.load_runs()
    res = {}
    for variant in ("gumbel_75y", "gumbel_1y", "empirical_q95_daily_max", "gev_75y"):
        LE = np.array([char_variant(runs["A"][t], variant) for t in tags])
        finite_all = np.isfinite(LE).all(axis=1)
        Mx = dict(M); Mx["valid"] = M["valid"] & finite_all[None, :] & finite_all[:, None]
        pool = POOL[finite_all] if variant == "gev_75y" else POOL
        LEf = np.where(np.isfinite(LE), LE, 1.0)
        E, don, rnd = rules_on(LEf, Mx, pool, RNG, nrand=100)
        meds = {r: summarise_rule(E, pool, don[r])[0]["median_abs"] for r in ("nearest_state_class", "nearest_any",
                                                                             "nearest_same_state", "closest_volume")}
        meds["random"] = float(np.mean([np.median(np.abs(E[pool, d, :])) for d in rnd]))
        bs = {"nearest_state_class|random": [], "nearest_any|random": [], "nearest_state_class|nearest_any": []}
        for _ in range(200):
            s = pool[RNG.integers(0, len(pool), len(pool))]
            Eb, donb, rndb = rules_on(LEf, Mx, s, RNG, nrand=5)
            rm = np.mean([np.median(np.abs(Eb[s, d, :])) for d in rndb])
            sc_ = donb["nearest_state_class"]; na_ = donb["nearest_any"]
            ok1 = sc_ >= 0
            bs["nearest_state_class|random"].append(np.median(np.abs(Eb[s[ok1], sc_[ok1], :])) - rm)
            bs["nearest_any|random"].append(np.median(np.abs(Eb[s, na_, :])) - rm)
            bs["nearest_state_class|nearest_any"].append(np.median(np.abs(Eb[s[ok1], sc_[ok1], :]))
                                                         - np.median(np.abs(Eb[s[ok1], na_[ok1], :])))
        res[variant] = {"installations": int(len(pool)), "unstable_installations_excluded": int(N - len(pool)),
                        "unstable_fits": int((~np.isfinite(LE)).sum()), "rule_median_abs": meds,
                        "contrasts": {k: {"diff": float(np.median(v)), "ci95": pci(v)} for k, v in bs.items()}}
    OUTD["I"] = res


def section_J():
    recs, tags, runs = t05.load_runs()
    btags = sorted(runs["B"]); bi = np.array([tags.index(t) for t in btags])
    LEA = np.array([t05.char_values(runs["A"][t]) for t in btags])
    LEB = np.array([t05.char_values(runs["B"][t]) for t in btags])
    Mb = {k: (v[np.ix_(bi, bi)] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in M.items()}
    pool = np.arange(len(bi)); out = {}
    for label, LT, LD in (("A_targets_A_donors", LEA, LEA), ("B_targets_B_donors", LEB, LEB),
                          ("A_targets_B_donors", LEA, LEB)):
        E = 100 * (LD[None, :, :] / LT[:, None, :] - 1)
        res = {}
        for r in ("nearest_any", "nearest_same_state", "nearest_state_class", "closest_volume"):
            d = t04.select(r, Mb, pool); ok = d >= 0
            res[r] = {"coverage": float(ok.mean()), "median_abs": float(np.median(np.abs(E[pool[ok], d[ok], :])))}
        res["random"] = {"median_abs": float(np.mean([np.median(np.abs(E[pool, t04.random_donors(Mb, pool, RNG), :]))
                                                      for _ in range(200)]))}
        out[label] = res
    # exponent of the within-installation SD, with an installation bootstrap
    days = (20, 40, 60, 80, 100)
    lnA = {dd: np.log(np.array([t05.char_values(runs["A"][t], days=dd) for t in btags])) for dd in days}
    lnB = {dd: np.log(np.array([t05.char_values(runs["B"][t], days=dd) for t in btags])) for dd in days}

    def exponent(idx):
        sd = [np.median(np.sqrt(np.mean((lnA[dd][idx] - lnB[dd][idx]) ** 2, axis=0) / 2)) for dd in days]
        return np.polyfit(np.log(days), np.log(sd), 1)[0]
    v = [exponent(RNG.integers(0, len(bi), len(bi))) for _ in range(1000)]
    out["within_sd_exponent"] = {"estimate": float(exponent(np.arange(len(bi)))), "ci95": pci(v, 3)}
    out["installations"] = len(bi)
    # day/event bookkeeping
    nd, partial, empty = [], 0, 0
    for t in tags:
        d = runs["A"][t]
        for s in t05.SPANS:
            cnt = d[f"count_L{s}"]; nd.append(len(cnt)); partial += int((cnt < 0.5 * np.median(cnt)).sum())
            empty += int(100 - len(d[f"day_L{s}"][d[f"day_L{s}"] < 100]))
    out["bookkeeping"] = {"days_per_run_min_max": [int(min(nd)), int(max(nd))],
                          "partial_blocks_discarded": partial, "missing_days_within_first_100": empty}
    OUTD["J"] = out


# ----------------------------------------------------------------- K
def section_K():
    md = os.path.join(OUT, "manifest"); os.makedirs(md, exist_ok=True)
    ds = load_dataset()
    sy = ds["site_years"]
    sy[sy.accepted][["STATE_CODE", "SHRP_ID", "YEAR", "inst", "fclass", "days", "c9n", "c9mean"]].to_csv(
        os.path.join(md, "accepted_site_years.csv"), index=False)
    sim_cfg = load("s02", "02_simulate_load_effects.py")
    recs = representative(ds["records"], "most_days")
    rng = np.random.default_rng(sim_cfg.SEED)
    long_idx = set(rng.choice(len(recs), size=sim_cfg.LONG_SITES, replace=False).tolist())
    b_idx = set(rng.choice(len(recs), size=sim_cfg.B_SITES, replace=False).tolist())
    rows = [{"installation": f"{r['inst'][0]}_{r['inst'][1]}", "state_code": r["state"], "primary_year": r["year"],
             "days": r["days"], "lat": round(r["lat"], 5), "lon": round(r["lon"], 5), "func_class": r["fclass"],
             "trucks_per_day": round(r["trucks_per_day"], 1), "replicate_B": i in b_idx, "run_300_days": i in long_idx}
            for i, r in enumerate(recs)]
    pd.DataFrame(rows).to_csv(os.path.join(md, "installations_and_simulation_subsets.csv"), index=False)
    ck = []
    for f in sorted(os.listdir(os.path.join(CACHE, "sim"))):
        p = os.path.join(CACHE, "sim", f)
        d = np.load(p)
        ck.append({"file": f, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
                   "year": int(d["year"]), "days": int(d["days"])})
    pd.DataFrame(ck).to_csv(os.path.join(md, "simulation_checksums.csv"), index=False)
    OUTD["K"] = {"accepted_site_years": int(sy.accepted.sum()), "installations": len(rows),
                 "sim_files": len(ck), "selection_seed": sim_cfg.SEED,
                 "B_and_LONG_overlap": len(b_idx & long_idx)}


def section_L():
    """Multi-section installation-years: how many are exact copies of one record?"""
    ds = load_dataset(); sy = ds["site_years"]
    g = pd.read_pickle(os.path.join(CACHE, "gvw.pkl"))
    K = ["STATE_CODE", "SHRP_ID", "YEAR"]; Bc = [f"B{i:02d}" for i in range(1, 51)]
    c9 = g[g.VEHICLE_CLASS == 9].groupby(K)[Bc].sum()
    acc = sy[sy.accepted]
    multi = ident = 0
    for (inst, year), v in acc.groupby(["inst", "YEAR"]):
        if len(v) < 2:
            continue
        multi += 1
        rows = [c9.loc[(r.STATE_CODE, r.SHRP_ID, r.YEAR)].values for r in v.itertuples()]
        ident += int(all(np.array_equal(rows[0], x) for x in rows[1:]))
    OUTD["L"] = {"multi_section_installation_years": multi, "identical_copies": ident}


# ================================================================= v3 canonical sections
# Each v3 section uses its own seed so that it is reproducible on its own. Point estimates
# use one fixed set of random-donor draws shared by every statistic of the section; the
# bootstrap (resampled network, donor pool rebuilt) uses its own stream inside the section.
NRAND_POINT = 2000


def section_A3():
    """Distribution space (Tables 5-6): random comparator and all rule contrasts from one draw set."""
    rng = np.random.default_rng(30001)
    A = np.abs(M["e_q95"]); Dsym = M["d_q95"]; R95 = DF.R95.to_numpy(); has = np.isfinite(R95)
    donors = {r: t04.select(r, M, POOL) for r in PRAC + ["oracle_fleet_q95"]}
    draws = np.array([t04.random_donors(M, POOL, rng) for _ in range(NRAND_POINT)])
    rerr = A[POOL[None, :], draws]                          # draws x targets
    rsigned = M["e_q95"][POOL[None, :], draws]
    rand = {"median_abs": float(np.mean(np.median(rerr, axis=1))),
            "p90_abs": float(np.mean(np.percentile(rerr, 90, axis=1))),
            "mean_signed": float(np.mean(rsigned)),
            "share_within_10pct": float(np.mean(rerr <= 10)),
            "share_within_own_Ri_symmetric": float(np.mean(Dsym[POOL[None, has], draws[:, has]] <= R95[None, has]))}
    comps = [("nearest_state_class", "random"), ("nearest_any", "random"), ("nearest_same_state", "random"),
             ("nearest_same_class", "random"), ("closest_volume", "random"), ("class_then_volume", "random"),
             ("nearest_state_class", "nearest_any"), ("nearest_same_state", "nearest_any"),
             ("nearest_same_state", "nearest_same_class"), ("oracle_fleet_q95", "nearest_any"),
             ("oracle_fleet_q95", "random")]
    rows = []
    for a, b in comps:
        da = donors[a]; oka = da >= 0; ea = np.where(oka, A[POOL, np.maximum(da, 0)], np.nan)
        if b == "random":
            own = np.nanmedian(ea) - rand["median_abs"]
            com = np.nanmedian(ea) - float(np.mean(np.median(rerr[:, oka], axis=1)))
            n_common = int(oka.sum())
        else:
            db = donors[b]; okb = db >= 0; eb = np.where(okb, A[POOL, np.maximum(db, 0)], np.nan)
            both = oka & okb
            own = np.nanmedian(ea) - np.nanmedian(eb)
            com = np.median(ea[both]) - np.median(eb[both]); n_common = int(both.sum())
        rows.append({"a": a, "b": b, "own_diff": float(own), "common_diff": float(com),
                     "n_targets_a": int(oka.sum()), "n_common": n_common})
    OUTD["A3"] = {"seed": 30001, "random_draws": NRAND_POINT, "random": rand, "contrasts": rows,
                  "coverage_counts": {r: int((d >= 0).sum()) for r, d in donors.items()}, "n_targets": N}


def section_H3():
    """Structural (Table 9, S4, Sect. 6.4) from one canonical computation."""
    rng = np.random.default_rng(30002)
    lt = pd.read_pickle(os.path.join(CACHE, "load_effect_tables.pkl")); LE = lt["LE"]
    noise_p90 = np.array([c["noise_p90"] for c in json.load(open(os.path.join(OUT, "load_effects.json")))["cells_table"]])
    RULES = PRAC + ["oracle_fleet_q95", "fallback_state_class_state_any"]

    def evaluate(pool, nrand, rg):
        E, don, rnd = rules_on(LE, M, pool, rg, nrand=nrand)
        res = {}
        for r in RULES:
            d = don[r]; ok = d >= 0
            e = E[pool[ok], d[ok], :]
            sym = 100 * (np.exp(np.abs(np.log1p(e / 100))) - 1)
            res[r] = {"ok": ok, "abs": np.abs(e), "signed": e, "sym": sym}
        R_ = np.array([E[pool, d, :] for d in rnd])         # draws x targets x 12
        return res, R_

    def stats_rule(x):
        lr = 100 * np.log1p(x["signed"] / 100)
        return {"coverage": float(x["ok"].mean()), "served": int(x["ok"].sum()),
                "median_abs": float(np.median(x["abs"])), "p90_abs": float(np.percentile(x["abs"], 90)),
                "median_signed": float(np.median(x["signed"])), "mean_signed": float(np.mean(x["signed"])),
                "share_below_minus10": float(np.mean(x["signed"] < -10)),
                "mean_logratio": float(np.mean(lr)), "p10_logratio": float(np.percentile(lr, 10)),
                "share_sym_above_noise_p90": float(np.mean(x["sym"] > noise_p90[None, :]))}

    def stats_random(R_, mask=None):
        Rm = R_ if mask is None else R_[:, mask, :]
        lr = 100 * np.log1p(Rm / 100)
        sym = 100 * (np.exp(np.abs(lr / 100)) - 1)
        return {"median_abs": float(np.mean([np.median(np.abs(x)) for x in Rm])),
                "p90_abs": float(np.mean([np.percentile(np.abs(x), 90) for x in Rm])),
                "median_signed": float(np.mean([np.median(x) for x in Rm])),
                "mean_signed": float(np.mean(Rm)), "share_below_minus10": float(np.mean(Rm < -10)),
                "mean_logratio": float(np.mean(lr)),
                "p10_logratio": float(np.mean([np.percentile(x, 10) for x in lr])),
                "share_sym_above_noise_p90": float(np.mean(sym > noise_p90[None, None, :]))}

    res, R_ = evaluate(POOL, NRAND_POINT, rng)
    point = {r: stats_rule(res[r]) for r in RULES}
    point["random"] = stats_random(R_)
    comps = [(r, "random") for r in RULES] + [(a, b) for a, b in itertools.combinations(GEO, 2)] + \
            [("oracle_fleet_q95", "nearest_state_class")]

    def contrasts(res, R_):
        out = {}
        for a, b in comps:
            xa = res[a]; oka = xa["ok"]
            if b == "random":
                own = np.median(xa["abs"]) - np.mean([np.median(np.abs(x)) for x in R_])
                com = np.median(xa["abs"]) - np.mean([np.median(np.abs(x)) for x in R_[:, oka, :]])
                sh = np.mean(xa["signed"] < -10) - np.mean(R_[:, oka, :] < -10)
                nc = int(oka.sum())
            else:
                xb = res[b]; okb = xb["ok"]; both = oka & okb
                # rows of xa/xb are ordered by served targets; map common targets
                ia_ = np.cumsum(oka) - 1; ib_ = np.cumsum(okb) - 1
                ea = xa["abs"][ia_[both]]; eb = xb["abs"][ib_[both]]
                own = np.median(xa["abs"]) - np.median(xb["abs"])
                com = np.median(ea) - np.median(eb)
                sh = np.mean(xa["signed"][ia_[both]] < -10) - np.mean(xb["signed"][ib_[both]] < -10)
                nc = int(both.sum())
            out[f"{a}|{b}"] = (own, com, sh, nc)
        return out
    pc_ = contrasts(res, R_)
    boot = {k: [] for k in pc_}; bstat = {r: {k: [] for k in ("median_abs", "p90_abs", "share_below_minus10",
                                                           "p10_logratio")} for r in RULES + ["random"]}
    for _ in range(300):
        s = rng.integers(0, N, N)
        rb, Rb = evaluate(s, 10, rng)
        cb = contrasts(rb, Rb)
        for k in boot:
            boot[k].append(cb[k][:3])
        for r in RULES:
            st_ = stats_rule(rb[r])
            for k in bstat[r]:
                bstat[r][k].append(st_[k])
        sr = stats_random(Rb)
        for k in bstat["random"]:
            bstat["random"][k].append(sr[k])
    for r in bstat:
        for k, v in bstat[r].items():
            point[r][f"{k}_ci95"] = pci(v, 3)
    table = []
    for k, (own, com, sh, nc) in pc_.items():
        a, b = k.split("|"); v = np.array(boot[k])
        table.append({"a": a, "b": b, "own_diff": float(own), "own_ci95": pci(v[:, 0]),
                      "common_diff": float(com), "common_ci95": pci(v[:, 1]), "n_common": nc,
                      "share_below_minus10_diff_common": float(sh), "share_below_minus10_diff_ci95": pci(v[:, 2], 3),
                      "share_better": float(np.mean(v[:, 0] < 0))})
    OUTD["H3"] = {"seed": 30002, "random_draws_point": NRAND_POINT, "bootstrap": 300, "random_draws_per_sample": 10,
                  "rules": point, "contrasts": table, "n_targets": N,
                  "denominator": "served targets x 12 span-effect combinations"}


def section_I3():
    """Extreme-value / return-period variants: original-sample point estimates and intervals."""
    rng = np.random.default_rng(30003)
    recs, tags, runs = t05.load_runs()
    res = {}
    for variant in ("gumbel_75y", "gumbel_1y", "empirical_q95_daily_max"):
        LE = np.array([char_variant(runs["A"][t], variant) for t in tags])

        def contr(pool, nrand, rg):
            E, don, rnd = rules_on(LE, M, pool, rg, nrand=nrand)
            sc = don["nearest_state_class"]; na = don["nearest_any"]; ok = sc >= 0
            Rall = np.array([np.abs(E[pool, d, :]) for d in rnd])
            out = {"median_sc": np.median(np.abs(E[pool[ok], sc[ok], :])),
                   "median_any": np.median(np.abs(E[pool, na, :])),
                   "median_random": np.mean([np.median(x) for x in Rall])}
            out["sc_minus_random_common"] = out["median_sc"] - np.mean([np.median(x[ok]) for x in Rall])
            out["any_minus_random"] = out["median_any"] - out["median_random"]
            out["sc_minus_any_common"] = out["median_sc"] - np.median(np.abs(E[pool[ok], na[ok], :]))
            return out
        p = contr(POOL, 500, rng)
        bs = {k: [] for k in ("sc_minus_random_common", "any_minus_random", "sc_minus_any_common")}
        for _ in range(200):
            s = rng.integers(0, N, N); b_ = contr(s, 5, rng)
            for k in bs:
                bs[k].append(b_[k])
        res[variant] = {k: float(v) for k, v in p.items()}
        res[variant].update({f"{k}_ci95": pci(v) for k, v in bs.items()})
    OUTD["I3"] = {"seed": 30003, "random_draws_point": 500, "bootstrap": 200, **res}


def section_J3():
    """Run realisations on the 60 replicated installations: four combinations, common targets."""
    rng = np.random.default_rng(30004)
    recs, tags, runs = t05.load_runs()
    btags = sorted(runs["B"]); bi = np.array([tags.index(t) for t in btags])
    LEA = np.array([t05.char_values(runs["A"][t]) for t in btags])
    LEB = np.array([t05.char_values(runs["B"][t]) for t in btags])
    Mb = {k: (v[np.ix_(bi, bi)] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in M.items()}
    pool = np.arange(len(bi))
    rules = ("nearest_any", "nearest_same_state", "nearest_state_class")
    don = {r: t04.select(r, Mb, pool) for r in rules}
    common = np.all(np.array([don[r] >= 0 for r in rules]), axis=0)        # targets served by all three
    draws = [t04.random_donors(Mb, pool, rng) for _ in range(500)]          # same draws in every combination
    out = {"installations": len(bi), "common_targets": int(common.sum()),
           "coverage": {r: int((don[r] >= 0).sum()) for r in rules}}
    for label, LT, LD in (("A/A", LEA, LEA), ("B/B", LEB, LEB), ("A/B", LEA, LEB), ("B/A", LEB, LEA)):
        E = 100 * (LD[None, :, :] / LT[:, None, :] - 1)
        med = {r: float(np.median(np.abs(E[pool[common], don[r][common], :]))) for r in rules}
        med["random"] = float(np.mean([np.median(np.abs(E[pool[common], d[common], :])) for d in draws]))
        out[label] = {"median_abs_common": med,
                      "diff_vs_random": {r: med[r] - med["random"] for r in rules},
                      "rank": sorted(med, key=med.get)}
    OUTD["J3"] = {"seed": 30004, "random_draws": 500, **out}


def section_D3():
    """Cluster bootstrap for all terms of the pooled and same-year fits (Fig. 4)."""
    global RNG
    RNG = np.random.default_rng(30005)
    ia, ib = t04.pair_index(M, N)
    terms = ["same_state", "log_sep", "same_class", "same_urban", "abs_log_vol_ratio"]
    dfp = t04.installations("pooled"); Mp = t04.matrices(dfp)
    bp = boot_model(Mp, ia, ib, {}, 200, terms)
    by = dict(zip(range(N), DF.inst)); recs = load_dataset()["records"]; qy = {}
    for r in recs:
        qy.setdefault(r["inst"], {})[r["year"]] = quantile(r["classes"][9], .95)
    D = np.full((N, N), np.nan)
    for a, b in zip(ia, ib):
        ya, yb = qy[by[a]], qy[by[b]]; com = set(ya) & set(yb)
        if com:
            D[a, b] = D[b, a] = np.median([100 * (max(ya[y], yb[y]) / min(ya[y], yb[y]) - 1) for y in com])
    Mc = dict(M); Mc["d_q95"] = D
    bc = boot_model(Mc, ia, ib, {}, 200, terms)
    OUTD["D3"] = {"seed": 30005, "bootstrap": 200,
                  "pooled_ci95": {t: pci(bp[:, k], 4) for k, t in enumerate(terms)},
                  "same_year_ci95": {t: pci(bc[:, k], 4) for k, t in enumerate(terms)},
                  "same_year_outcome": "median over common calendar years of the pair-level d95, then modelled"}


def section_C3():
    """Distance-matched contrast restricted to bands with at least 10 pairs on each side."""
    rng = np.random.default_rng(30006)
    ia, ib = t04.pair_index(M, N)
    s = M["sep"][ia, ib]; y = M["d_q95"][ia, ib]; ss = M["same_state"][ia, ib]

    bands = [(lo, hi) for lo, hi in t04.BANDS[:5]
             if (((s >= lo) & (s < hi) & ss).sum() >= 10 and ((s >= lo) & (s < hi) & ~ss).sum() >= 10)]
    used = [f"{lo}-{hi}" for lo, hi in bands]       # chosen once on the original sample

    def matched(w):
        num = den = 0.0
        for lo, hi in bands:
            m = (s >= lo) & (s < hi); a = m & ss & (w > 0); b = m & ~ss & (w > 0)
            if a.sum() == 0 or b.sum() == 0:
                continue
            wt = w[a].sum(); num += wt * np.log(t04.wmedian(y[a], w[a]) / t04.wmedian(y[b], w[b])); den += wt
        return 100 * (np.exp(num / den) - 1)
    est = matched(np.ones(len(ia)))
    bs = []
    for _ in range(400):
        c = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        bs.append(matched(c[ia] * c[ib]))
    OUTD["C3"] = {"seed": 30006, "min_pairs_each_side": 10, "bands_used": used, "estimate": float(est),
                  "ci95": pci(bs)}


def section_I4():
    """Table S5 (upper rows): the three return-level summaries evaluated inside the SAME
    computation as Table 9 / Table S4 (section H3: seed 30002, 2,000 point draws, 300 resampled-network samples
    with 10 draws each). The three summaries are stacked along the last axis, so rules_on consumes the random
    stream exactly as in H3 and the 75-year slice reproduces the H3 numbers; this is asserted. Three geographic
    rules (the ones discussed in Section 6.2) are evaluated. Replaces section I3."""
    rng = np.random.default_rng(30002)
    LE75 = pd.read_pickle(os.path.join(CACHE, "load_effect_tables.pkl"))["LE"]
    recs, tags, runs = t05.load_runs()
    chk = np.array([char_variant(runs["A"][t], "gumbel_75y") for t in tags])
    assert np.allclose(chk, LE75, rtol=1e-9), "75-year values differ from load_effect_tables.pkl"
    LE1 = np.array([char_variant(runs["A"][t], "gumbel_1y") for t in tags])
    LEq = np.array([char_variant(runs["A"][t], "empirical_q95_daily_max") for t in tags])
    LE = np.concatenate([LE75, LE1, LEq], axis=1)
    V = {"gumbel_75y": slice(0, 12), "gumbel_1y": slice(12, 24), "empirical_q95_daily_max": slice(24, 36)}
    G3 = ("nearest_state_class", "nearest_same_state", "nearest_any")
    PAIRS = list(itertools.combinations(G3, 2))

    def evaluate(pool, nrand):
        E, don, rnd = rules_on(LE, M, pool, rng, nrand=nrand)
        out = {}
        for v, sl in V.items():
            Ev = np.abs(E[:, :, sl])
            Rv = np.array([Ev[pool, d, :] for d in rnd])
            o = {"random": float(np.mean([np.median(x) for x in Rv]))}
            ok = {}
            for r in G3:
                d = don[r]; ok[r] = d >= 0
                o[r] = float(np.median(Ev[pool[ok[r]], d[ok[r]], :]))
                o[f"{r}|random_own"] = o[r] - o["random"]
                o[f"{r}|random_common"] = o[r] - float(np.mean([np.median(x[ok[r]]) for x in Rv]))
            for a, b in PAIRS:
                both = ok[a] & ok[b]
                o[f"{a}|{b}_common"] = float(np.median(Ev[pool[both], don[a][both], :]) -
                                             np.median(Ev[pool[both], don[b][both], :]))
            o["served"] = {r: int(ok[r].sum()) for r in G3}
            out[v] = o
        return out

    point = evaluate(POOL, NRAND_POINT)
    boot = {v: {k: [] for k in point[v] if k != "served"} for v in V}
    for _ in range(300):
        s = rng.integers(0, N, N)
        b_ = evaluate(s, 10)
        for v in V:
            for k in boot[v]:
                boot[v][k].append(b_[v][k])
    res = {}
    for v in V:
        res[v] = {"point": point[v], "ci95": {k: pci(x) for k, x in boot[v].items()}}
    # identity with H3 (same estimand, same computation)
    h3 = {(c["a"], c["b"]): c for c in OUTD["H3"]["contrasts"]}
    p75, c75 = res["gumbel_75y"]["point"], res["gumbel_75y"]["ci95"]
    for r in G3:
        h = h3[(r, "random")]
        assert abs(p75[f"{r}|random_common"] - h["common_diff"]) < 1e-9, r
        assert c75[f"{r}|random_common"] == h["common_ci95"], (r, c75[f"{r}|random_common"], h["common_ci95"])
        assert abs(p75[f"{r}|random_own"] - h["own_diff"]) < 1e-9, r
        assert c75[f"{r}|random_own"] == h["own_ci95"], r
    OUTD["I4"] = {"seed": 30002, "same_computation_as": "H3", "random_draws_point": NRAND_POINT, "bootstrap": 300,
                  "random_draws_per_sample": 10, "rules": list(G3), "variants": res,
                  "check": "75-year slice identical to H3 own and common contrasts vs random (asserted)"}


def main():
    which = sys.argv[1:] or ["A", "B", "C", "D", "EF", "G", "H", "I", "J", "K"]
    path = os.path.join(OUT, "review_supplement.json")
    if os.path.exists(path):
        OUTD.update(json.load(open(path)))
    for w in which:
        globals()[f"section_{w}"]()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(OUTD, fh, indent=1, default=float)
        print("done", w, flush=True)


if __name__ == "__main__":
    main()
