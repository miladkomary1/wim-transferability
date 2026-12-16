"""Extract the LTPP SDR 39 tables used in the analysis into a local cache.

Reads the Microsoft Access databases distributed with LTPP Standard Data
Release 39 (September 2025) and writes compact pickles to ``cache/``. Nothing
is filtered here except the aggregation over lane, direction and (for the axle
table) day of week, so every quality decision is made, and counted, in
``01_quality_cascade.py``.

Requires the 64-bit "Microsoft Access Driver (*.mdb, *.accdb)" and pyodbc.

Input  : **/Annual_Traffic_*.accdb and **/Administration.accdb under the folder
         given by the environment variable LTPP_SDR39_DIR (default:
         ../source_data/LTPP_SDR39 relative to this script)
Output : cache/gvw.pkl, cache/ax.pkl, cache/tracker.pkl, cache/shrp_info.pkl,
         cache/coords.pkl
"""
from __future__ import annotations

import glob
import os

import pandas as pd
import pyodbc

HERE = os.path.dirname(os.path.abspath(__file__))
LTPP = os.path.normpath(os.environ.get("LTPP_SDR39_DIR") or
                        os.path.join(HERE, "..", "source_data", "LTPP_SDR39"))
CACHE = os.path.join(HERE, "cache")


def connect(path):
    return pyodbc.connect(
        r"DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};DBQ="
        + os.path.abspath(path) + ";")


def find(pattern):
    hits = sorted(glob.glob(os.path.join(LTPP, "**", pattern), recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {LTPP}")
    return hits


def read(path, sql):
    cn = connect(path)
    try:
        cur = cn.cursor()
        cur.execute(sql)
        cols = [c[0] for c in cur.description]
        rows = cur.fetchall()
    finally:
        cn.close()
    return pd.DataFrame.from_records([tuple(r) for r in rows], columns=cols)


def main():
    os.makedirs(CACHE, exist_ok=True)
    annual = find("Annual_Traffic_*.accdb")

    # Gross vehicle weight: 50 bins of 4 kips, top bin open at 196 kips.
    # Aggregated over lane and direction, kept by day of week and record status.
    bins = ", ".join(f"SUM(BIN{i:02d}) AS B{i:02d}" for i in range(1, 51))
    sql = (f"SELECT STATE_CODE, SHRP_ID, [YEAR], VEHICLE_CLASS, DAY_OF_WEEK, "
           f"RECORD_STATUS, MAX(NUM_DAY_OCCURRENCES) AS NDAYS, COUNT(*) AS NROWS, "
           f"{bins} FROM YY_GVW GROUP BY STATE_CODE, SHRP_ID, [YEAR], "
           f"VEHICLE_CLASS, DAY_OF_WEEK, RECORD_STATUS")
    gvw = pd.concat([read(p, sql) for p in annual], ignore_index=True)
    gvw["SHRP_ID"] = gvw["SHRP_ID"].astype(str).str.strip()
    gvw.to_pickle(os.path.join(CACHE, "gvw.pkl"))
    print("YY_GVW groups:", len(gvw))

    # Axle groups: 40 bins; 1, 2 and 3 kip wide for single, tandem and
    # tridem/quad groups (HRT-21-038, YY_AX and DD_AX descriptions).
    bins = ", ".join(f"SUM(AX_CT_{i:02d}) AS A{i:02d}" for i in range(1, 41))
    sql = (f"SELECT STATE_CODE, SHRP_ID, [YEAR], VEHICLE_CLASS, AXLE_GROUP, "
           f"RECORD_STATUS, {bins} FROM YY_AX GROUP BY STATE_CODE, SHRP_ID, "
           f"[YEAR], VEHICLE_CLASS, AXLE_GROUP, RECORD_STATUS")
    ax = pd.concat([read(p, sql) for p in annual], ignore_index=True)
    ax["SHRP_ID"] = ax["SHRP_ID"].astype(str).str.strip()
    ax.to_pickle(os.path.join(CACHE, "ax.pkl"))
    print("YY_AX groups:", len(ax))

    tr = pd.concat([read(p, "SELECT STATE_CODE, SHRP_ID, [YEAR], RECORD_STATUS, "
                            "UPLOAD_IMS_WT, UPLOAD_IMS_CL FROM "
                            "TRAFFIC_ANALYSIS_TRACKER") for p in annual],
                   ignore_index=True).drop_duplicates()
    tr["SHRP_ID"] = tr["SHRP_ID"].astype(str).str.strip()
    tr.to_pickle(os.path.join(CACHE, "tracker.pkl"))
    print("TRAFFIC_ANALYSIS_TRACKER rows:", len(tr))

    admin = find("Administration.accdb")[0]
    si = read(admin, "SELECT STATE_CODE, SHRP_ID, START_DATE, END_DATE, WIM_SITE, "
                     "CLASS_SITE, SRO_WEIGHT, SRO_CLASS, FUNC_CLASS, LTPP_DIR, "
                     "LANES_LTPP_DIR, LANES_NON_LTPP_DIR FROM SHRP_INFO")
    si["SHRP_ID"] = si["SHRP_ID"].astype(str).str.strip()
    si.to_pickle(os.path.join(CACHE, "shrp_info.pkl"))
    co = read(admin, "SELECT STATE_CODE, SHRP_ID, LATITUDE, LONGITUDE FROM "
                     "SECTION_COORDINATES")
    co["SHRP_ID"] = co["SHRP_ID"].astype(str).str.strip()
    co.to_pickle(os.path.join(CACHE, "coords.pkl"))
    print("SHRP_INFO rows:", len(si), " SECTION_COORDINATES rows:", len(co))


if __name__ == "__main__":
    main()
