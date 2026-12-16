"""Axle-group load sharing statistics used in Section 6.1 and Table S2.

For each class: measured axle groups per truck (median over installations),
the steering/first-axle share and group shares produced by Eq. (5), and a
consistency check: the GVW implied by sum(n_g * w_g) divided by the measured
mean GVW, for the template-count formulation (used) and for the measured-count
formulation (sensitivity).

Output: outputs/axle_sharing.json
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, load_dataset, representative, mean, AX_WIDTH_KIPS  # noqa: E402

spec = importlib.util.spec_from_file_location("s02", os.path.join(HERE, "02_simulate_load_effects.py"))
s02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s02)


def main():
    recs = representative(load_dataset()["records"], "most_days")
    out = {}
    for c in range(5, 14):
        t = s02.TEMPLATES[c]
        first, ngrp, r_tmpl, r_meas, first_meas = [], {1: [], 2: [], 3: []}, [], [], []
        for r in recs:
            trucks = r["classes"][c].sum()
            if trucks < 500:
                continue
            sh, ok = s02.axle_shares(r, c)
            if ok:
                first.append(sh[0])
            mg = mean(r["classes"][c]); stmp = smeas = 0.0; single_meas = 0.0; tot_meas_tmpl_types = 0.0
            for g in (1, 2, 3):
                cnt = r["axles"].get((c, g), np.zeros(40))
                if cnt.sum() == 0:
                    continue
                w = float(((np.arange(40) + 0.5) * AX_WIDTH_KIPS[g] * cnt).sum() / cnt.sum())
                nm = cnt.sum() / trucks
                ngrp[g].append(nm); smeas += nm * w
                if g in t["groups"]:
                    stmp += t["groups"].count(g) / g * w
                    tot_meas_tmpl_types += nm * w
                    if g == 1:
                        single_meas = nm * w
            r_tmpl.append(stmp / mg); r_meas.append(smeas / mg)
            # measured-count formulation: all single-group load on the template's single axles
            n_single_axles = t["groups"].count(1)
            if tot_meas_tmpl_types > 0 and n_single_axles:
                first_meas.append(single_meas / tot_meas_tmpl_types / n_single_axles)
        out[str(c)] = {
            "installations": len(first),
            "first_axle_share_p10_p50_p90": [float(np.percentile(first, q)) for q in (10, 50, 90)] if first else None,
            "groups_per_truck_median": {str(g): float(np.median(v)) for g, v in ngrp.items() if v},
            "first_axle_share_measured_counts_median": float(np.median(first_meas)) if first_meas else None,
            "implied_over_measured_gvw_template_counts": float(np.median(r_tmpl)) if r_tmpl else None,
            "implied_over_measured_gvw_measured_counts": float(np.median(r_meas)) if r_meas else None}
    with open(os.path.join(OUT, "axle_sharing.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out["9"], indent=1))


if __name__ == "__main__":
    main()
