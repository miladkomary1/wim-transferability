"""Quality cascade and the accepted WIM dataset.

Applies the screening stages directly to LTPP SDR 39, reports every stage, and
builds the installation-level dataset used by all later scripts.

Definitions used throughout the analysis
----------------------------------------
site-year          one LTPP test section (STATE_CODE, SHRP_ID) in one calendar
                   year, as stored in the annual tables. This is the unit of
                   the cascade.
installation       one WIM installation, identified by SHRP_INFO.WIM_SITE of the
                   record period covering the year (several test sections can
                   be served by one installation).
installation-year  the accepted site-years of one installation in one year,
                   averaged over the sections it serves (most are identical
                   copies of the same instrument record).

Stages (each applied to the survivors of the previous one)
 S1 all Class 9 site-years in YY_GVW
 S2 every Class 9 row has RECORD_STATUS = 'E' (completeness, not quality)
 S3 TRAFFIC_ANALYSIS_TRACKER.UPLOAD_IMS_WT = 'Y' (accepted by LTPP review;
    'N' unsuitable, 'C' copied from another site)
 S4 United States (state code <= 56), section has coordinates, a SHRP_INFO
    period covers the year, and SRO_WEIGHT != 'O' (weighing equipment not on a
    different traffic stream)
 S5 at least MIN_DAYS days of weight data (sum over weekdays of
    NUM_DAY_OCCURRENCES; LTPP research-quality definition, 210 days)
 S6 published rational Class 9 axle-load checks: single axles <=10% below
    5 kips and <=10% at or above 21 kips; tandem axles <=10% below 8 kips and
    <=20% at or above 34 kips
 S7 at least 5,000 Class 9 trucks in the site-year and a mean Class 9 gross
    weight of at least 30 kips (133 kN; an empty five-axle tractor-semitrailer)

Outputs: outputs/qc_cascade.json, cache/dataset.pkl
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
from common import KIP_TO_KN  # noqa: E402

K = ["STATE_CODE", "SHRP_ID", "YEAR"]
B = [f"B{i:02d}" for i in range(1, 51)]
A = [f"A{i:02d}" for i in range(1, 41)]
CLASSES = list(range(4, 14))
MIN_TRUCKS = 5000
MIN_MEAN_KIPS = 30.0


def build(min_days=210):
    g = pd.read_pickle(os.path.join(CACHE, "gvw.pkl"))
    ax = pd.read_pickle(os.path.join(CACHE, "ax.pkl"))
    tr = pd.read_pickle(os.path.join(CACHE, "tracker.pkl"))
    si = pd.read_pickle(os.path.join(CACHE, "shrp_info.pkl"))
    co = pd.read_pickle(os.path.join(CACHE, "coords.pkl"))
    for df in (g, ax, tr, si, co):
        df["STATE_CODE"] = df["STATE_CODE"].astype(int)
    for df in (g, ax, tr):
        df["YEAR"] = df["YEAR"].astype(int)

    g9 = g[g.VEHICLE_CLASS == 9]
    sy = g9.groupby(K).agg(nonE=("RECORD_STATUS", lambda s: (s != "E").any())
                           ).reset_index()
    days = (g9.groupby(K + ["DAY_OF_WEEK"]).NDAYS.max()
            .groupby(level=[0, 1, 2]).sum().rename("days").reset_index())
    sy = sy.merge(days, on=K).merge(tr[K + ["UPLOAD_IMS_WT"]], on=K, how="left")

    coords = {(int(r.STATE_CODE), r.SHRP_ID): (float(r.LATITUDE), float(r.LONGITUDE))
              for r in co.itertuples()
              if r.LATITUDE is not None and r.LONGITUDE is not None}
    si = si.copy()
    si["start"] = pd.to_datetime(si.START_DATE).dt.year.fillna(0).astype(int)
    si["end"] = pd.to_datetime(si.END_DATE).dt.year.fillna(9999).astype(int)
    info = {k: v for k, v in si.sort_values("START_DATE").groupby(["STATE_CODE", "SHRP_ID"])}

    inst, fcl, sro, covd = [], [], [], []
    for r in sy.itertuples():
        p = info.get((r.STATE_CODE, r.SHRP_ID))
        c = None if p is None else p[(p.start <= r.YEAR) & (p.end >= r.YEAR)]
        if c is None or len(c) == 0:
            inst.append((r.STATE_CODE, r.SHRP_ID)); fcl.append(None); sro.append(None)
            covd.append(False); continue
        c = c.iloc[-1]
        w = str(c.WIM_SITE).strip() if c.WIM_SITE and str(c.WIM_SITE).strip() else None
        inst.append((r.STATE_CODE, w) if w else (r.STATE_CODE, r.SHRP_ID))
        fcl.append(int(c.FUNC_CLASS) if c.FUNC_CLASS is not None else None)
        sro.append(c.SRO_WEIGHT); covd.append(True)
    sy["inst"], sy["fclass"], sy["sro"], sy["covered"] = inst, fcl, sro, covd
    sy["located"] = [(s, h) in coords for s, h in zip(sy.STATE_CODE, sy.SHRP_ID)]

    # Class 9 axle-load tail checks
    a9 = ax[ax.VEHICLE_CLASS == 9].groupby(K + ["AXLE_GROUP"])[A].sum()

    def share(grp, lo, hi):
        x = a9.xs(grp, level="AXLE_GROUP")
        return (x[[f"A{i:02d}" for i in range(lo, hi + 1)]].sum(axis=1)
                / x.sum(axis=1)).rename(f"s{grp}_{lo}_{hi}")
    t = pd.concat([share(1, 1, 5), share(1, 22, 40), share(2, 1, 4),
                   share(2, 18, 40)], axis=1).reset_index()
    sy = sy.merge(t, on=K, how="left")
    sy["tail_ok"] = ((sy.s1_1_5 <= 0.10) & (sy.s1_22_40 <= 0.10)
                     & (sy.s2_1_4 <= 0.10) & (sy.s2_18_40 <= 0.20))

    c9 = g9.groupby(K)[B].sum()
    cent = np.arange(2.0, 200.0, 4.0); cent[-1] = 210.0
    tot = c9.sum(axis=1)
    s = pd.DataFrame({"c9n": tot, "c9mean": (c9.values * cent).sum(1) / tot}).reset_index()
    sy = sy.merge(s, on=K, how="left")

    stages = [
        ("S1", "All Class 9 site-years in the release", np.ones(len(sy), bool)),
        ("S2", "All Class 9 records at LTPP record status E", ~sy.nonE.values),
        ("S3", "Accepted by LTPP analyst review (UPLOAD_IMS_WT = Y)",
         (sy.UPLOAD_IMS_WT == "Y").values),
        ("S4", "United States, located, metadata period, weighed on own traffic stream",
         ((sy.STATE_CODE <= 56) & sy.located & sy.covered & (sy.sro != "O")).values),
        ("S5", f"At least {min_days} days of weight data", (sy.days >= min_days).values),
        ("S6", "Passes published Class 9 axle-load checks", sy.tail_ok.fillna(False).values),
        ("S7", "At least 5,000 Class 9 trucks and mean Class 9 GVW >= 133 kN",
         ((sy.c9n >= MIN_TRUCKS) & (sy.c9mean >= MIN_MEAN_KIPS)).values),
    ]
    m = np.ones(len(sy), bool)
    rows = []
    for code, label, cond in stages:
        before = m.copy()
        m = m & cond
        rows.append({"stage": code, "label": label, "site_years": int(m.sum()),
                     "removed": int((before & ~m).sum()),
                     "installations": int(pd.Series(sy.inst[m]).nunique()),
                     "sections": int(sy.loc[m, ["STATE_CODE", "SHRP_ID"]]
                                     .drop_duplicates().shape[0])})
    # breakdown of S4
    pre4 = np.ones(len(sy), bool)
    for _, _, cond in stages[:3]:
        pre4 &= cond
    s4 = {"non_US": int((pre4 & (sy.STATE_CODE > 56).values).sum()),
          "US_without_coordinates": int((pre4 & (sy.STATE_CODE <= 56).values
                                         & ~sy.located.values).sum()),
          "US_located_but_SRO_WEIGHT_O": int((pre4 & (sy.STATE_CODE <= 56).values
                                              & sy.located.values
                                              & (sy.sro == "O").values).sum()),
          "SRO_WEIGHT_O_any": int((pre4 & (sy.sro == "O").values).sum())}
    s2_any_E = int(sy.shape[0] - ((g9.groupby(K).RECORD_STATUS
                                   .apply(lambda s: not (s == "E").any())).sum()))
    sy["accepted"] = m
    return sy, rows, s4, s2_any_E, g, ax, coords


def installation_dataset(sy, g, ax, coords):
    acc = sy[sy.accepted]
    gk = g[g.VEHICLE_CLASS.isin(CLASSES)].groupby(K + ["VEHICLE_CLASS"])[B].sum()
    g9d = g[g.VEHICLE_CLASS == 9].groupby(K + ["DAY_OF_WEEK"])[B].sum()
    axk = ax[ax.VEHICLE_CLASS.isin(CLASSES)].groupby(K + ["VEHICLE_CLASS", "AXLE_GROUP"])[A].sum()

    recs = []
    for (inst, year), v in acc.groupby(["inst", "YEAR"]):
        n = len(v)
        cls = {}
        for c in CLASSES:
            arr = np.zeros(50)
            for r in v.itertuples():
                key = (r.STATE_CODE, r.SHRP_ID, r.YEAR, c)
                if key in gk.index:
                    arr += gk.loc[key].values.astype(float)
            cls[c] = arr / n
        dow = {}
        for d in range(1, 8):
            arr = np.zeros(50)
            for r in v.itertuples():
                key = (r.STATE_CODE, r.SHRP_ID, r.YEAR, d)
                if key in g9d.index:
                    arr += g9d.loc[key].values.astype(float)
            dow[d] = arr / n
        axles = {}
        for c in CLASSES:
            for grp in (1, 2, 3, 4):
                arr = np.zeros(40)
                for r in v.itertuples():
                    key = (r.STATE_CODE, r.SHRP_ID, r.YEAR, c, grp)
                    if key in axk.index:
                        arr += axk.loc[key].values.astype(float)
                axles[(c, grp)] = arr / n
        own = coords.get(inst)
        lat, lon = own if own else (
            float(np.mean([coords[(r.STATE_CODE, r.SHRP_ID)][0] for r in v.itertuples()])),
            float(np.mean([coords[(r.STATE_CODE, r.SHRP_ID)][1] for r in v.itertuples()])))
        fc = pd.Series(v.fclass).mode().iloc[0]
        days = float(v.days.max())
        trucks = float(sum(a.sum() for a in cls.values()))
        recs.append({"inst": inst, "state": int(inst[0]), "year": int(year),
                     "sections": n, "lat": lat, "lon": lon,
                     "located_by_installation": own is not None,
                     "fclass": int(fc), "urban": bool(int(fc) >= 11),
                     "days": days, "trucks": trucks, "trucks_per_day": trucks / days,
                     "classes": cls, "class9_dow": dow, "axles": axles})
    return recs


def main():
    os.makedirs(OUT, exist_ok=True)
    sy, rows, s4, s2_any_E, g, ax, coords = build()
    for r in rows:
        print(f"{r['stage']} {r['label'][:62]:62s} {r['site_years']:6,d} "
              f"(-{r['removed']:5,d})  inst {r['installations']:4d}")
    print("S4 breakdown:", s4)
    recs = installation_dataset(sy, g, ax, coords)
    n_inst = len({r["inst"] for r in recs})
    yrs = pd.Series([r["inst"] for r in recs]).value_counts()
    print(f"{len(recs)} installation-years at {n_inst} installations; "
          f"{int((yrs >= 2).sum())} with two or more accepted years")
    acc = sy[sy.accepted]
    summary = {
        "stages": rows, "stage4_breakdown": s4,
        "site_years_with_at_least_one_E_record": s2_any_E,
        "accepted_site_years": int(acc.shape[0]),
        "accepted_installation_years": len(recs),
        "accepted_installations": n_inst,
        "installations_with_2plus_years": int((yrs >= 2).sum()),
        "median_days_accepted_installation_year": float(np.median([r["days"] for r in recs])),
        "median_days_all_site_years": float(sy.days.median()),
        "share_reaching_S5_meeting_210_days": float(
            rows[4]["site_years"] / rows[3]["site_years"]),
        "years_span": [int(min(r["year"] for r in recs)), int(max(r["year"] for r in recs))],
        "states_represented": int(len({r["state"] for r in recs})),
        "min_trucks": MIN_TRUCKS, "min_mean_kN": MIN_MEAN_KIPS * KIP_TO_KN,
    }
    with open(os.path.join(OUT, "qc_cascade.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    pd.to_pickle({"records": recs, "site_years": sy.drop(columns=["inst"]).assign(
        inst=[str(i) for i in sy.inst])}, os.path.join(CACHE, "dataset.pkl"))
    print(json.dumps({k: v for k, v in summary.items() if k != "stages"}, indent=1))


if __name__ == "__main__":
    main()
