"""Between- versus within-installation disagreement at matched year separations (Table S3).

Reads cache/transfer_tables.pkl (script 04) and cache/year_pairs.pkl (script 03).
Output: outputs/gap_matched.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CACHE, OUT  # noqa: E402


def main():
    T = pd.read_pickle(os.path.join(CACHE, "transfer_tables.pkl"))
    df, M = T["df"], T["M"]; ia, ib = T["pairs"]
    yr = df.year.to_numpy(); gap = np.abs(yr[ia] - yr[ib]); d = M["d_q95"][ia, ib]
    yp = pd.read_pickle(os.path.join(CACHE, "year_pairs.pkl"))
    out = {"median_gap_between_installations": float(np.median(gap))}
    for lo, hi in [(0, 0), (1, 1), (2, 4), (5, 9), (10, 99)]:
        m = (gap >= lo) & (gap <= hi); r = (yp.gap >= max(lo, 1)) & (yp.gap <= hi)
        out[f"gap_{lo}_{hi}"] = {"between_median": float(np.median(d[m])), "n_between": int(m.sum()),
                                 "same_site_median": float(yp.d_q95[r].median()) if r.sum() else None,
                                 "n_same": int(r.sum())}
    out["between_all_median"] = float(np.median(d))
    out["between_all_p90"] = float(np.percentile(d, 90))
    with open(os.path.join(OUT, "gap_matched.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
