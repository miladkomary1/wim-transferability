"""Between-installation transferability of Class 9 GVW distributions.

Each installation is represented by its accepted installation-year with the
most Class 9 trucks (the same record used in the load-effect simulation).

Conventions (used throughout the analysis)
* pair-level disagreement: d_q = 100 (max(q_a, q_b)/min(q_a, q_b) - 1)  [%]
* rule-level transfer error for target t and donor k:
      e_q = 100 (q_k / q_t - 1)   [%]   (signed; |e_q| is the absolute error)
* differences between two error statistics (e.g. two medians) are given in
  percentage points (pp); relative changes (ratio of two statistics minus 1)
  are given in percent and labelled "relative".

Analyses
 A  pair-level attribute contrasts (all pairs), installation-level bootstrap
 B  distance bands, overall, same-state and cross-state; distance-matched
    same- versus cross-state comparison
 C  joint multiple-membership mixed model for log d_95 (+ alternatives)
 D  rule-level leave-one-out evaluation of donor rules, oracle benchmarks,
    coverage, installation-level bootstrap of rule differences, error versus
    donor distance (test of a distance threshold)
 E  sensitivity: q90/q99, 50/200 km, fleet (Classes 5-13) q95 outcome

Output: outputs/transferability.json, cache/transfer_tables.pkl
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import (OUT, CACHE, KIP_TO_KN, quantile, mean, wasserstein, haversine,  # noqa: E402
                    MIN_SEPARATION_KM, load_dataset)
import mm_reml  # noqa: E402

NBOOT = 400
RNG = np.random.default_rng(20261129)
FLEET = list(range(5, 14))


# ---------------------------------------------------------------- data
def installations(how="most_days"):
    """One row per installation. how: most_days (primary), most_trucks, pooled."""
    from common import representative
    recs = load_dataset()["records"]
    best = {r["inst"]: r for r in representative(recs, "most_days" if how == "pooled" else how)}
    allyears = {}
    for r in recs:
        allyears.setdefault(r["inst"], []).append(r)
    ref = pd.read_pickle(os.path.join(CACHE, "reference_by_installation.pkl"))
    rows = []
    for k in sorted(best):
        r = best[k]
        if how == "pooled":
            c9 = sum(x["classes"][9] for x in allyears[k])
            fleet = sum(sum(x["classes"][c] for c in FLEET) for x in allyears[k])
        else:
            c9 = r["classes"][9]
            fleet = sum(r["classes"][c] for c in FLEET)
        rows.append({"inst": k, "state": r["state"], "year": r["year"], "lat": r["lat"],
                     "lon": r["lon"], "fclass": r["fclass"], "urban": r["urban"],
                     "tpd": r["trucks_per_day"], "q90": quantile(c9, .90),
                     "q95": quantile(c9, .95), "q99": quantile(c9, .99), "mean": mean(c9),
                     "fq95": quantile(fleet, .95), "p9": c9 / c9.sum(),
                     "R95": ref.R95.get(k, np.nan),
                     "share_11_13": (r["classes"][11].sum() + r["classes"][13].sum()) / fleet.sum(),
                     "q95_by_year": {x["year"]: quantile(x["classes"][9], .95) for x in allyears[k]}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- F: representation
def analysis_F(df_primary):
    """How much do the pair-level and rule-level results depend on the record
    chosen to represent an installation?"""
    out = {}
    for how in ("most_trucks", "pooled"):
        df = installations(how)
        M = matrices(df)
        rows, npairs = analysis_A(df, M, nboot=200)
        n = len(df); ia, ib = pair_index(M, n)
        X, names = design(M, ia, ib, {})
        f = mm_reml.fit(outcome_log(M, ia, ib), X, ia, ib, n, names)
        X2, names2 = design(M, ia, ib, {"interaction": True})
        f2 = mm_reml.fit(outcome_log(M, ia, ib), X2, ia, ib, n, names2)
        pool = np.arange(n); R95 = df.R95.to_numpy()
        rules = {}
        for rule in ["nearest_any", "nearest_same_class", "nearest_same_state",
                     "nearest_state_class", "closest_volume", "class_then_volume", "oracle_fleet_q95"]:
            d = select(rule, M, pool); e, ok = rule_errors(M, pool, d)
            rules[rule] = float(np.median(np.abs(e)))
        meds = []
        for _ in range(300):
            d = random_donors(M, pool, RNG); e, ok = rule_errors(M, pool, d)
            meds.append(np.median(np.abs(e)))
        rules["random"] = float(np.mean(meds))
        out[how] = {"contrasts": {a: {"sharing": r["median_sharing"], "not": r["median_not"],
                                      "rel": r["rel_change_tail"], "ci95": r["ci95"]}
                                  for a, r in rows.items()},
                    "model_main": {"beta": f["beta"], "se": f["se"]},
                    "model_interaction": {"beta": f2["beta"], "se": f2["se"]},
                    "rules_median_abs": rules}
    # contemporaneous pairs: same calendar year at both installations
    df = df_primary; M = matrices(df); n = len(df)
    ia, ib = pair_index(M, n)
    keep, dvals = [], []
    for a, b in zip(ia, ib):
        ya, yb = df.q95_by_year[a], df.q95_by_year[b]
        common = sorted(set(ya) & set(yb))
        if common:
            keep.append(True)
            dvals.append(np.median([100 * (max(ya[y], yb[y]) / min(ya[y], yb[y]) - 1) for y in common]))
        else:
            keep.append(False)
    keep = np.array(keep); ca, cb = ia[keep], ib[keep]
    Mc = dict(M); D = np.full((n, n), np.nan); D[ca, cb] = dvals; D[cb, ca] = dvals
    Mc["d_q95"] = D
    res = {}
    for a, lab in ATTRS.items():
        m = (M["sep"][ca, cb] < 100) if a == "near100" else M[a][ca, cb]
        y = D[ca, cb]
        res[a] = {"pairs_sharing": int(m.sum()), "sharing": float(np.median(y[m])),
                  "not": float(np.median(y[~m])),
                  "rel": float(100 * (np.median(y[m]) / np.median(y[~m]) - 1))}
    bs = {a: [] for a in ATTRS}
    for _ in range(200):
        c = boot_weights(n, RNG.integers(0, n, n)); w = c[ca] * c[cb]
        cc = contrasts(Mc, ca, cb, w)
        for a in ATTRS:
            bs[a].append(cc[a])
    for a in ATTRS:
        v = np.array(bs[a]); v = v[np.isfinite(v)]
        res[a]["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    X, names = design(M, ca, cb, {})
    f = mm_reml.fit(np.log(np.maximum(D[ca, cb], 0.05)), X, ca, cb, n, names)
    X2, names2 = design(M, ca, cb, {"interaction": True})
    f2 = mm_reml.fit(np.log(np.maximum(D[ca, cb], 0.05)), X2, ca, cb, n, names2)
    out["contemporaneous"] = {"pairs": int(len(ca)), "installations_involved":
                              int(len(set(ca) | set(cb))), "contrasts": res,
                              "median_d95": float(np.median(D[ca, cb])),
                              "model_main": {"beta": f["beta"], "se": f["se"]},
                              "model_interaction": {"beta": f2["beta"], "se": f2["se"]},
                              "median_sep_km": float(np.median(M["sep"][ca, cb]))}
    return out


def matrices(df):
    n = len(df)
    sep = np.zeros((n, n)); w1 = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sep[i, j] = sep[j, i] = haversine(df.lat[i], df.lon[i], df.lat[j], df.lon[j])
            w1[i, j] = w1[j, i] = wasserstein(df.p9[i], df.p9[j]) * KIP_TO_KN
    M = {"sep": sep, "w1": w1}
    for q in ("q90", "q95", "q99", "fq95", "mean"):
        v = df[q].to_numpy()
        M[f"d_{q}"] = 100 * (np.maximum.outer(v, v) / np.minimum.outer(v, v) - 1)
        M[f"e_{q}"] = 100 * (v[None, :] / v[:, None] - 1)        # row target, col donor
    st = df.state.to_numpy(); fc = df.fclass.to_numpy(); ur = df.urban.to_numpy()
    lv = np.log(df.tpd.to_numpy())
    M["same_state"] = st[:, None] == st[None, :]
    M["same_class"] = fc[:, None] == fc[None, :]
    M["same_urban"] = ur[:, None] == ur[None, :]
    M["lvr"] = np.abs(lv[:, None] - lv[None, :])
    M["similar_volume"] = M["lvr"] <= np.log(2)
    M["valid"] = (sep >= MIN_SEPARATION_KM) & ~np.eye(n, dtype=bool)
    return M


def wmedian(x, w):
    o = np.argsort(x); x = x[o]; w = w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


# ---------------------------------------------------------------- A: contrasts
ATTRS = {"same_state": "Same state", "same_class": "Same functional class",
         "same_urban": "Same urban/rural setting", "near100": "Separation < 100 km",
         "similar_volume": "Truck volume within a factor of 2"}


def pair_index(M, n):
    iu = np.triu_indices(n, 1)
    keep = M["valid"][iu]
    return iu[0][keep], iu[1][keep]


def contrasts(M, ia, ib, w=None, outcome="d_q95", near_km=100.0):
    y = M[outcome][ia, ib]
    if w is None:
        w = np.ones(len(ia))
    out = {}
    for a in ATTRS:
        m = (M["sep"][ia, ib] < near_km) if a == "near100" else M[a][ia, ib]
        if w[m].sum() == 0 or w[~m].sum() == 0:
            out[a] = np.nan; continue
        out[a] = 100 * (wmedian(y[m], w[m]) / wmedian(y[~m], w[~m]) - 1)
    return out


def boot_weights(n, s):
    c = np.bincount(s, minlength=n).astype(float)
    return c


def analysis_A(df, M, outcome="d_q95", near_km=100.0, nboot=NBOOT):
    n = len(df)
    ia, ib = pair_index(M, n)
    y = M[outcome][ia, ib]; yw = M["w1"][ia, ib]
    rows = {}
    for a, lab in ATTRS.items():
        m = (M["sep"][ia, ib] < near_km) if a == "near100" else M[a][ia, ib]
        rows[a] = {"label": lab, "pairs_sharing": int(m.sum()),
                   "median_sharing": float(np.median(y[m])),
                   "median_not": float(np.median(y[~m])),
                   "w1_sharing_kN": float(np.median(yw[m])), "w1_not_kN": float(np.median(yw[~m])),
                   "rel_change_tail": 100 * (np.median(y[m]) / np.median(y[~m]) - 1),
                   "rel_change_w1": 100 * (np.median(yw[m]) / np.median(yw[~m]) - 1)}
    bs = []
    for _ in range(nboot):
        c = boot_weights(n, RNG.integers(0, n, n))
        w = c[ia] * c[ib]
        bs.append(contrasts(M, ia, ib, w, outcome, near_km))
    for a in ATTRS:
        v = np.array([b[a] for b in bs]); v = v[np.isfinite(v)]
        rows[a]["ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return rows, int(len(ia))


# ---------------------------------------------------------------- B: distance
BANDS = [(1, 25), (25, 50), (50, 100), (100, 200), (200, 500), (500, 1e9)]


def analysis_B(df, M):
    n = len(df); ia, ib = pair_index(M, n)
    s = M["sep"][ia, ib]; y = M["d_q95"][ia, ib]; ss = M["same_state"][ia, ib]
    rows = []
    for lo, hi in BANDS:
        m = (s >= lo) & (s < hi)
        r = {"band": f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}", "pairs": int(m.sum()),
             "median_all": float(np.median(y[m])),
             "w1_all_kN": float(np.median(M["w1"][ia, ib][m])),
             "pairs_same": int((m & ss).sum()), "pairs_cross": int((m & ~ss).sum()),
             "median_same": float(np.median(y[m & ss])) if (m & ss).sum() >= 5 else None,
             "median_cross": float(np.median(y[m & ~ss])) if (m & ~ss).sum() >= 5 else None,
             "states_in_same": int(len(set(df.state.to_numpy()[ia[m & ss]])))}
        rows.append(r)

    # distance-matched: within bands up to 500 km, log ratio of medians,
    # weighted by the number of same-state pairs in the band
    def matched(w):
        num = den = 0.0
        for lo, hi in BANDS[:5]:
            m = (s >= lo) & (s < hi)
            a, b = m & ss, m & ~ss
            if w[a].sum() < 1 or w[b].sum() < 1:
                continue
            wt = w[a].sum()
            num += wt * np.log(wmedian(y[a], w[a]) / wmedian(y[b], w[b])); den += wt
        return 100 * (np.exp(num / den) - 1)
    est = matched(np.ones(len(ia)))
    bs = []
    for _ in range(NBOOT):
        c = boot_weights(n, RNG.integers(0, n, n))
        bs.append(matched(c[ia] * c[ib]))
    per_band = []
    for lo, hi in BANDS[:5]:
        m = (s >= lo) & (s < hi)
        a, b = m & ss, m & ~ss
        per_band.append({"band": f"{lo:g}-{hi:g}", "same": int(a.sum()), "cross": int(b.sum()),
                         "median_same": float(np.median(y[a])), "median_cross": float(np.median(y[b]))})
    # spearman of distance with d95 within same-state pairs
    from scipy.stats import spearmanr
    rho_same = spearmanr(s[ss], y[ss]).statistic
    rho_cross = spearmanr(s[~ss], y[~ss]).statistic
    return {"bands": rows, "matched_rel_change": float(est),
            "matched_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "matched_per_band": per_band,
            "spearman_distance_d95_same_state": float(rho_same),
            "spearman_distance_d95_cross_state": float(rho_cross),
            "median_sep_same_km": float(np.median(s[ss])), "median_sep_cross_km": float(np.median(s[~ss]))}


# ---------------------------------------------------------------- C: joint model
def design(M, ia, ib, spec):
    s = M["sep"][ia, ib]
    cols = {"intercept": np.ones(len(ia)),
            "same_state": M["same_state"][ia, ib].astype(float),
            "log_sep": np.log(s / 100.0),
            "same_class": M["same_class"][ia, ib].astype(float),
            "same_urban": M["same_urban"][ia, ib].astype(float),
            "abs_log_vol_ratio": M["lvr"][ia, ib]}
    if "interaction" in spec:
        cols["same_state_x_log_sep"] = cols["same_state"] * cols["log_sep"]
    drop = spec.get("drop", [])
    names = [k for k in cols if k not in drop]
    return np.column_stack([cols[k] for k in names]), names


def outcome_log(M, ia, ib, key="d_q95", floor=0.05):
    return np.log(np.maximum(M[key][ia, ib], floor))


def analysis_C(df, M, nboot=200):
    n = len(df); ia, ib = pair_index(M, n)
    specs = {"main": {}, "interaction": {"interaction": True},
             "no_volume": {"drop": ["abs_log_vol_ratio"]},
             "no_urban": {"drop": ["same_urban"]}}
    out = {"n_pairs": int(len(ia)), "n_installations": n,
           "floor_pct": 0.05, "n_at_floor": int((M["d_q95"][ia, ib] < 0.05).sum())}
    res = {}
    for name, spec in specs.items():
        X, names = design(M, ia, ib, spec)
        y = outcome_log(M, ia, ib)
        f = mm_reml.fit(y, X, ia, ib, n, names)
        res[name] = f
        out[name] = {"beta": f["beta"], "se": f["se"], "s2u": f["s2u"], "s2e": f["s2e"],
                     "share_var_installation": 2 * f["s2u"] / (2 * f["s2u"] + f["s2e"])}
    # cluster bootstrap for main and interaction
    for name in ("main", "interaction"):
        spec = specs[name]
        bs = []
        for _ in range(nboot):
            s = RNG.integers(0, n, n)
            pa, pb = np.triu_indices(n, 1)
            keep = (s[pa] != s[pb]) & M["valid"][s[pa], s[pb]]
            pa, pb = pa[keep], pb[keep]
            ga, gb = s[pa], s[pb]
            X, names = design(M, ga, gb, spec)
            y = outcome_log(M, ga, gb)
            f = mm_reml.fit(y, X, pa, pb, n, names)
            bs.append(f["beta_vec"])
        bs = np.array(bs)
        out[name]["boot_ci95"] = {nm: [float(np.percentile(bs[:, k], 2.5)),
                                       float(np.percentile(bs[:, k], 97.5))]
                                  for k, nm in enumerate(names)}
    # diagnostics on the main model
    f = res["main"]
    from scipy import stats as st
    r = f["resid"] / np.sqrt(f["s2e"])
    out["diagnostics_main"] = {
        "resid_skew": float(st.skew(r)), "resid_kurtosis_excess": float(st.kurtosis(r)),
        "resid_q01_q99": [float(np.percentile(r, 1)), float(np.percentile(r, 99))],
        "u_sd": float(np.std(f["u"])),
        "spearman_abs_resid_fitted": float(st.spearmanr(np.abs(r), f["fitted"]).statistic)}
    # alternative 1: median (quantile) regression with cluster bootstrap
    import statsmodels.api as sm
    X, names = design(M, ia, ib, {})
    y = outcome_log(M, ia, ib)
    qr = sm.QuantReg(y, X).fit(q=0.5, max_iter=10000)
    qb = []
    for _ in range(nboot):
        s = RNG.integers(0, n, n)
        pa, pb = np.triu_indices(n, 1)
        keep = (s[pa] != s[pb]) & M["valid"][s[pa], s[pb]]
        ga, gb = s[pa][keep], s[pb][keep]
        Xb, _ = design(M, ga, gb, {})
        qb.append(sm.QuantReg(outcome_log(M, ga, gb), Xb).fit(q=0.5, max_iter=10000).params)
    qb = np.array(qb)
    out["median_regression"] = {"beta": dict(zip(names, qr.params.tolist())),
                                "boot_ci95": {nm: [float(np.percentile(qb[:, k], 2.5)),
                                                   float(np.percentile(qb[:, k], 97.5))]
                                              for k, nm in enumerate(names)}}
    # alternative 2: other outcomes (bulk W1, q90, q99, fleet q95)
    alt = {}
    for key in ("w1", "d_q90", "d_q99", "d_fq95"):
        X, names = design(M, ia, ib, {})
        yk = np.log(np.maximum(M[key][ia, ib], 0.05))
        fk = mm_reml.fit(yk, X, ia, ib, n, names)
        alt[key] = {"beta": fk["beta"], "se": fk["se"]}
    out["other_outcomes"] = alt
    # covariate correlations among pairs
    X, names = design(M, ia, ib, {})
    cc = np.corrcoef(X[:, 1:].T)
    out["covariate_correlation"] = {"names": names[1:], "matrix": cc.round(3).tolist()}
    return out, res["main"], (ia, ib)


# ---------------------------------------------------------------- D: rules
RULES = ["nearest_any", "nearest_same_class", "nearest_same_state", "nearest_state_class",
         "closest_volume", "class_then_volume", "random", "oracle_fleet_q95", "ideal"]
RULE_LABELS = {
    "nearest_any": "Nearest installation, any class",
    "nearest_same_class": "Nearest, same functional class",
    "nearest_same_state": "Nearest, same state",
    "nearest_state_class": "Nearest, same state and class",
    "closest_volume": "Closest truck volume, any class",
    "class_then_volume": "Same class, closest truck volume",
    "random": "Random installation (no information)",
    "oracle_fleet_q95": "Oracle: closest fleet q95 (benchmark)",
    "ideal": "Ideal donor: minimum error (bound)"}


def select(rule, M, pool, target_ok=None):
    """Donor index for each row of the (resampled) pool, or -1.

    pool: array of installation indices (with possible repeats); a target may
    not select any copy of itself or a co-located installation."""
    P = len(pool)
    sub = lambda key: M[key][np.ix_(pool, pool)]
    valid = sub("valid") & (pool[:, None] != pool[None, :])
    sep = np.where(valid, sub("sep"), np.inf)
    if rule == "nearest_any":
        cost = sep
    elif rule == "nearest_same_class":
        cost = np.where(sub("same_class"), sep, np.inf)
    elif rule == "nearest_same_state":
        cost = np.where(sub("same_state"), sep, np.inf)
    elif rule == "nearest_state_class":
        cost = np.where(sub("same_state") & sub("same_class"), sep, np.inf)
    elif rule == "closest_volume":
        cost = np.where(valid, sub("lvr"), np.inf)
    elif rule == "class_then_volume":
        cost = np.where(valid & sub("same_class"), sub("lvr"), np.inf)
    elif rule == "oracle_fleet_q95":
        cost = np.where(valid, np.abs(np.log(1 + sub("e_fq95") / 100)), np.inf)
    elif rule == "ideal":
        cost = np.where(valid, np.abs(sub("e_q95")), np.inf)
    else:
        raise ValueError(rule)
    j = np.argmin(cost, axis=1)
    ok = np.isfinite(cost[np.arange(P), j])
    return np.where(ok, pool[j], -1)


def random_donors(M, pool, rng):
    P = len(pool)
    valid = M["valid"][np.ix_(pool, pool)] & (pool[:, None] != pool[None, :])
    r = rng.random((P, P)); r[~valid] = -1
    return pool[np.argmax(r, axis=1)]


def rule_errors(M, pool, donors, key="e_q95"):
    ok = donors >= 0
    return M[key][pool[ok], donors[ok]], ok


def summary(e, ok, pool, R95):
    a = np.abs(e)
    rt = R95[pool[ok]]
    has = np.isfinite(rt)
    return {"coverage": float(ok.mean()), "served": int(ok.sum()),
            "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)),
            "mean_signed": float(np.mean(e)), "median_signed": float(np.median(e)),
            "share_within_own_reference": float(np.mean(a[has] <= rt[has])),
            "share_within_10pct": float(np.mean(a <= 10.0))}


def analysis_D(df, M, nboot=NBOOT):
    n = len(df); pool = np.arange(n); R95 = df.R95.to_numpy()
    res, donors_all = {}, {}
    for rule in RULES:
        if rule == "random":
            meds, p90s, means, cov = [], [], [], []
            for _ in range(1000):
                d = random_donors(M, pool, RNG)
                e, ok = rule_errors(M, pool, d)
                s = summary(e, ok, pool, R95)
                meds.append(s["median_abs"]); p90s.append(s["p90_abs"]); means.append(s["mean_signed"])
            s.update({"median_abs": float(np.mean(meds)), "p90_abs": float(np.mean(p90s)),
                      "mean_signed": float(np.mean(means))})
            # expected shares over all valid donors
            V = M["valid"]; A = np.abs(M["e_q95"])
            s["share_within_10pct"] = float(np.mean([(A[i, V[i]] <= 10).mean() for i in range(n)]))
            hasr = np.isfinite(R95)
            s["share_within_own_reference"] = float(np.mean(
                [(A[i, V[i]] <= R95[i]).mean() for i in range(n) if hasr[i]]))
            res[rule] = s
            continue
        d = select(rule, M, pool)
        donors_all[rule] = d
        e, ok = rule_errors(M, pool, d)
        s = summary(e, ok, pool, R95)
        okd = d >= 0
        s["median_donor_km"] = float(np.median(M["sep"][pool[okd], d[okd]]))
        s["share_donor_same_state"] = float(np.mean(M["same_state"][pool[okd], d[okd]]))
        s["share_donor_same_class"] = float(np.mean(M["same_class"][pool[okd], d[okd]]))
        s["median_w1_kN"] = float(np.median(M["w1"][pool[okd], d[okd]]))
        res[rule] = s

    # installation-level bootstrap of rule statistics and differences
    comps = [("nearest_state_class", "random"), ("nearest_any", "random"),
             ("nearest_same_state", "random"), ("nearest_same_class", "random"),
             ("closest_volume", "random"), ("class_then_volume", "random"),
             ("nearest_state_class", "nearest_any"), ("nearest_same_state", "nearest_any"),
             ("nearest_same_state", "nearest_same_class"),
             ("oracle_fleet_q95", "nearest_any"), ("oracle_fleet_q95", "random"),
             ("ideal", "nearest_any")]
    boot = {r: [] for r in RULES}; bdiff = {c: [] for c in comps}; bdiff_common = {c: [] for c in comps}
    for _ in range(nboot):
        s = RNG.integers(0, n, n)
        per, perr = {}, {}
        for rule in RULES:
            if rule == "random":
                vals = []; errs = []
                for _k in range(20):
                    d = random_donors(M, s, RNG)
                    e, ok = rule_errors(M, s, d)
                    vals.append(np.median(np.abs(e))); errs.append((np.abs(e), ok))
                per[rule] = float(np.mean(vals)); perr[rule] = errs
            else:
                d = select(rule, M, s)
                e, ok = rule_errors(M, s, d)
                per[rule] = float(np.median(np.abs(e)))
                full = np.full(n, np.nan); full[ok] = np.abs(e)
                perr[rule] = full
            boot[rule].append(per[rule])
        for a, b in comps:
            bdiff[(a, b)].append(per[a] - per[b])
            # common-target comparison (targets served by both)
            if b == "random":
                fa = perr[a]
                vals = []
                for ab, ok in perr["random"]:
                    fb = np.full(n, np.nan); fb[ok] = ab
                    m = np.isfinite(fa) & np.isfinite(fb)
                    vals.append(np.median(fa[m]) - np.median(fb[m]))
                bdiff_common[(a, b)].append(float(np.mean(vals)))
            else:
                fa, fb = perr[a], perr[b]
                m = np.isfinite(fa) & np.isfinite(fb)
                bdiff_common[(a, b)].append(float(np.median(fa[m]) - np.median(fb[m])))
    for rule in RULES:
        v = np.array(boot[rule])
        res[rule]["median_abs_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    diffs = []
    for a, b in comps:
        v = np.array(bdiff[(a, b)]); vc = np.array(bdiff_common[(a, b)])
        diffs.append({"a": a, "b": b, "diff_pp": res[a]["median_abs"] - res[b]["median_abs"],
                      "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                      "share_better": float(np.mean(v < 0)),
                      "rel_change": 100 * (res[a]["median_abs"] / res[b]["median_abs"] - 1),
                      "common_targets_diff_ci95": [float(np.percentile(vc, 2.5)),
                                                   float(np.percentile(vc, 97.5))],
                      "common_targets_diff_median": float(np.median(vc))})

    # error versus donor distance, nearest-in-state rule: is a threshold useful?
    d = donors_all["nearest_same_state"]; ok = d >= 0
    dist = np.where(ok, M["sep"][pool, np.maximum(d, 0)], np.nan)
    err = np.where(ok, np.abs(M["e_q95"][pool, np.maximum(d, 0)]), np.nan)
    thresholds = [25, 50, 100, 150, 200, 300, 500]
    thr = []
    for D in thresholds:
        within = ok & (dist <= D); beyond = ok & (dist > D)
        row = {"D_km": D, "coverage": float(within.mean()),
               "median_within": float(np.median(err[within])) if within.sum() else None,
               "median_beyond": float(np.median(err[beyond])) if beyond.sum() else None,
               "n_within": int(within.sum()), "n_beyond": int(beyond.sum())}
        bs = []
        for _ in range(NBOOT):
            s = RNG.integers(0, n, n)
            ww, bb = within[s], beyond[s]
            if ww.sum() >= 3 and bb.sum() >= 3:
                bs.append(np.median(err[s][ww]) - np.median(err[s][bb]))
        if bs and row["median_within"] is not None and row["median_beyond"] is not None:
            row["diff_pp"] = row["median_within"] - row["median_beyond"]
            row["diff_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        thr.append(row)
    from scipy.stats import spearmanr
    rho = spearmanr(dist[ok], err[ok]).statistic
    # same for the nearest-any rule
    d2 = donors_all["nearest_any"]
    dist2 = M["sep"][pool, d2]; err2 = np.abs(M["e_q95"][pool, d2]); ss2 = M["same_state"][pool, d2]
    any_by_state = {"donor_same_state_median": float(np.median(err2[ss2])),
                    "donor_cross_state_median": float(np.median(err2[~ss2])),
                    "n_same": int(ss2.sum()), "n_cross": int((~ss2).sum()),
                    "spearman_distance_error": float(spearmanr(dist2, err2).statistic)}
    tables = {"donors": donors_all,
              "rule_err": {r: (np.abs(M["e_q95"][pool[donors_all[r] >= 0],
                                                  donors_all[r][donors_all[r] >= 0]]))
                           for r in donors_all},
              "state_rule_dist": dist, "state_rule_err": err}
    return {"rules": res, "differences": diffs, "threshold_state_rule": thr,
            "spearman_donor_distance_error_state_rule": float(rho),
            "nearest_any_by_donor_state": any_by_state,
            "labels": RULE_LABELS}, tables


# ---------------------------------------------------------------- E: sensitivity
def analysis_E(df, M):
    out = {}
    for q in ("d_q90", "d_q99", "d_fq95"):
        rows, _ = analysis_A(df, M, outcome=q, nboot=200)
        out[f"contrasts_{q}"] = {a: {"rel": r["rel_change_tail"], "ci95": r["ci95"]} for a, r in rows.items()}
    for km in (50.0, 200.0):
        rows, _ = analysis_A(df, M, near_km=km, nboot=200)
        out[f"near_{int(km)}km"] = {"rel": rows["near100"]["rel_change_tail"],
                                    "ci95": rows["near100"]["ci95"],
                                    "pairs_sharing": rows["near100"]["pairs_sharing"]}
    pool = np.arange(len(df)); R95 = df.R95.to_numpy()
    for key in ("e_q90", "e_q99", "e_fq95"):
        out[f"rules_{key}"] = {}
        for rule in ["nearest_any", "nearest_same_class", "nearest_same_state",
                     "nearest_state_class", "closest_volume", "class_then_volume"]:
            d = select(rule, M, pool)
            e, ok = rule_errors(M, pool, d, key)
            out[f"rules_{key}"][rule] = float(np.median(np.abs(e)))
        meds = []
        for _ in range(300):
            d = random_donors(M, pool, RNG)
            e, ok = rule_errors(M, pool, d, key)
            meds.append(np.median(np.abs(e)))
        out[f"rules_{key}"]["random"] = float(np.mean(meds))
    return out


def main():
    df = installations()
    M = matrices(df)
    print(f"{len(df)} installations")
    A, npairs = analysis_A(df, M)
    print("A done", npairs)
    B = analysis_B(df, M); print("B done")
    C, fit_main, (ia, ib) = analysis_C(df, M); print("C done")
    D, tables = analysis_D(df, M); print("D done")
    E = analysis_E(df, M); print("E done")
    F = analysis_F(df); print("F done")
    out = {"n_installations": len(df), "n_pairs": npairs, "representation": "most_days",
           "installation_summary": {
               "states": int(df.state.nunique()),
               "urban_share": float(df.urban.mean()),
               "fclass_counts": {str(k): int(v) for k, v in df.fclass.value_counts().items()},
               "median_q95_kN": float(df.q95.median() * KIP_TO_KN),
               "q95_kN_p10_p90": [float(df.q95.quantile(.1) * KIP_TO_KN), float(df.q95.quantile(.9) * KIP_TO_KN)],
               "median_trucks_per_day": float(df.tpd.median())},
           "A_contrasts": A, "B_distance": B, "C_joint_model": C, "D_rules": D, "E_sensitivity": E,
           "F_representation": F}
    with open(os.path.join(OUT, "transferability.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    pd.to_pickle({"df": df.drop(columns=["p9", "q95_by_year"]), "M": {k: v for k, v in M.items()},
                  "fit_main": {k: v for k, v in fit_main.items() if k != "cov"},
                  "pairs": (ia, ib), "tables": tables},
                 os.path.join(CACHE, "transfer_tables.pkl"))
    print(json.dumps({"A": {k: (round(v["rel_change_tail"], 1), [round(x, 1) for x in v["ci95"]])
                            for k, v in A.items()}}, indent=0))


if __name__ == "__main__":
    main()

