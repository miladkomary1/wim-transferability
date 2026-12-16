"""Shared definitions for the analysis.

Units: LTPP stores weights in US customary units (bins of 4 kips for gross
vehicle weight). All analysis is done on the native bins and every reported
force is converted to SI with KIP_TO_KN (1 kip = 4.4482216 kN).
"""
from __future__ import annotations

import math
import os

import numpy as np

KIP_TO_KN = 4.4482216152605
LB_TO_KN = KIP_TO_KN / 1000.0

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "outputs")

BINS = 50
BIN_KIPS = 4.0
EDGES = np.arange(0, (BINS + 1) * BIN_KIPS, BIN_KIPS)      # kips
CENTRES = EDGES[:-1] + BIN_KIPS / 2.0
TOP_BIN_KIPS = 210.0   # representative weight of the open top bin (>=196 kips)

AX_WIDTH_KIPS = {1: 1.0, 2: 2.0, 3: 3.0, 4: 3.0}            # single, tandem, tridem, quad
EARTH_RADIUS_KM = 6371.0088
MIN_SEPARATION_KM = 1.0   # co-located installations are not distinct places


def quantile(counts, q, top=TOP_BIN_KIPS):
    """q-quantile (kips) of a binned GVW distribution, linear within the bin."""
    tot = counts.sum()
    if tot <= 0:
        return float("nan")
    p = counts / tot
    cdf = np.cumsum(p)
    k = int(np.searchsorted(cdf, q))
    if k >= BINS - 1:
        return float(top)
    below = cdf[k - 1] if k > 0 else 0.0
    within = (q - below) / p[k] if p[k] > 0 else 0.0
    return float(EDGES[k] + within * BIN_KIPS)


def mean(counts, top=TOP_BIN_KIPS):
    c = CENTRES.copy(); c[-1] = top
    return float((c * counts).sum() / counts.sum())


def wasserstein(pa, pb):
    """First Wasserstein distance (kips) between two distributions on the GVW grid."""
    pa = pa / pa.sum(); pb = pb / pb.sum()
    return float(np.abs(np.cumsum(pa) - np.cumsum(pb)).sum() * BIN_KIPS)


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def pct_abs_logratio(a, b):
    """Symmetric relative difference in percent: 100 (max(a/b, b/a) - 1)."""
    return 100.0 * (np.exp(np.abs(np.log(np.asarray(a) / np.asarray(b)))) - 1.0)


def load_dataset():
    import pandas as pd
    return pd.read_pickle(os.path.join(CACHE, "dataset.pkl"))


def representative(recs, how="most_days"):
    """One installation-year per installation.

    most_days  : the accepted year with the most days of weight data, ties
                 broken by the number of Class 9 trucks (primary);
    most_trucks: the year with the most Class 9 trucks (sensitivity).
    """
    best = {}
    for r in recs:
        key = ((r["days"], r["classes"][9].sum()) if how == "most_days"
               else (r["classes"][9].sum(),))
        if r["inst"] not in best or key > best[r["inst"]][0]:
            best[r["inst"]] = (key, r)
    return [best[k][1] for k in sorted(best)]
