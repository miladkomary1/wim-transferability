"""Influence-line simulation of characteristic load effects at every accepted installation.

Design:

* every installation passing the quality cascade (215), each represented by
  its accepted year with the most days of weight data (ties: most Class 9
  trucks), the same record used in the distribution analysis;
* fleet: the measured class mix (FHWA classes 5-13) and the measured GVW
  distribution of each class at that installation-year;
* axle-group load sharing measured at the installation (Eq. 5):
  share of GVW carried by each group type g = n_g * w_g / sum_h n_h * w_h, with
  n_g the number of type-g groups in the class layout and w_g the mean load
  of a type-g group measured at the installation;
  layout, within-group split and axle spacings from a class template;
* replicate A (100 days) at every installation; an independent replicate B
  (100 days, fresh garage) at B_SITES installations drawn at random (seeded).
  Two installations' A runs are independent realisations, so a transfer
  comparison carries the same simulation noise as the same-site noise floor
  (A versus B at one installation);
* LONG_SITES installations drawn at random (seeded) and run for LONG_DAYS days
  for the convergence check.

Traffic held constant everywhere: two lanes in opposite directions, 60
trucks/h/lane (2,880 trucks/day), free-flowing headways, mean speed 80 km/h,
no cars. Bridge: simply supported and two-span continuous beams with spans of
15, 25 and 35 m; four built-in PyBTLS influence lines; each lane carries the
full influence line (lane weight 1.0), so the load effect is the total for
the two-lane cross-section; no multiple-presence or dynamic factor is applied.

Stored per run: daily maxima of each load effect (event start time grouped by
calendar day) and the number of events per day. Event files are deleted after
parsing. Output: cache/sim/<tag>.npz
"""
from __future__ import annotations

import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CACHE, EDGES, BIN_KIPS, KIP_TO_KN, AX_WIDTH_KIPS  # noqa: E402

SIM = os.path.join(CACHE, "sim")
WORK = os.path.join(CACHE, "btls_work")

SPANS_M = (15.0, 25.0, 35.0)
LOAD_EFFECTS = (1, 3, 2, 5)       # PyBTLS built-in IL ids, in output column order
DAYS = 100
LONG_DAYS = 300
LONG_SITES = 20
B_SITES = 60       # second independent replicate: noise floor and within-site variance
TRUCKS_PER_HOUR_PER_LANE = 60
GARAGE = 10000
SEED = 20261129

# Template layouts. group: 1 single, 2 tandem, 3 tridem. Within-group split
# equal unless stated (class 5 front/rear split kept from the original template).
TEMPLATES = {
    5:  {"groups": [1, 1], "within": [0.35, 0.65], "spacings": [4.30]},
    6:  {"groups": [1, 2, 2], "within": None, "spacings": [4.60, 1.35]},
    7:  {"groups": [1, 3, 3, 3], "within": None, "spacings": [4.60, 1.35, 1.35]},
    8:  {"groups": [1, 2, 2, 1], "within": None, "spacings": [4.90, 1.35, 8.50]},
    9:  {"groups": [1, 2, 2, 2, 2], "within": None, "spacings": [4.60, 1.32, 9.15, 1.32]},
    10: {"groups": [1, 2, 2, 3, 3, 3], "within": None,
         "spacings": [4.60, 1.32, 8.50, 1.32, 1.32]},
    11: {"groups": [1, 1, 1, 1, 1], "within": None, "spacings": [4.90, 6.70, 3.00, 6.70]},
    12: {"groups": [1, 2, 2, 1, 1, 1], "within": None,
         "spacings": [4.90, 1.35, 6.70, 3.00, 6.70]},
    13: {"groups": [1, 2, 2, 2, 2, 1, 2, 2], "within": None,
         "spacings": [4.90, 1.35, 6.70, 1.35, 3.00, 6.70, 1.35]},
}
# Common-template shares, used only as
# the fallback where a class has no axle data at an installation.
TEMPLATE_SHARES = {
    5: [0.35, 0.65], 6: [0.25, 0.375, 0.375], 7: [0.20, 0.2667, 0.2667, 0.2666],
    8: [0.20, 0.30, 0.30, 0.20], 9: [0.17, 0.2075, 0.2075, 0.2075, 0.2075],
    10: [0.15, 0.19, 0.19, 0.1567, 0.1567, 0.1566], 11: [0.2] * 5,
    12: [0.17, 0.166, 0.166, 0.166, 0.166, 0.166], 13: [0.125] * 8,
}


def representative_records():
    from common import representative
    ds = pd.read_pickle(os.path.join(CACHE, "dataset.pkl"))["records"]
    return representative(ds, "most_days")


def axle_shares(rec, cls):
    """Per-axle GVW shares for one class at one installation (Eq. 5)."""
    t = TEMPLATES[cls]
    trucks = rec["classes"][cls].sum()
    types = sorted(set(t["groups"]))
    n, w = {}, {}
    for g in types:
        counts = rec["axles"].get((cls, g), np.zeros(40))
        if counts.sum() <= 0 or trucks <= 0:
            return list(TEMPLATE_SHARES[cls]), False
        width = AX_WIDTH_KIPS[g]
        centres = (np.arange(40) + 0.5) * width
        # Groups of type g in the template layout (axles of type g / axles per
        # group). The measured groups per truck (counts.sum()/trucks) agree with
        # the template for classes 6, 7, 9, 10 and 12 and are reported by script
        # 05; for mixed classes (8, 13) the template count keeps the load
        # consistent with the layout it is applied to.
        n[g] = t["groups"].count(g) / g
        w[g] = float((centres * counts).sum() / counts.sum())
    tot = sum(n[g] * w[g] for g in types)
    gshare = {g: n[g] * w[g] / tot for g in types}
    shares = []
    for i, g in enumerate(t["groups"]):
        members = [j for j, h in enumerate(t["groups"]) if h == g]
        if t["within"] is not None:
            sub = np.array([t["within"][j] for j in members]); sub = sub / sub.sum()
            shares.append(gshare[g] * sub[members.index(i)])
        else:
            shares.append(gshare[g] / len(members))
    return shares, True


def build_garage(rec, rng, size=GARAGE):
    import pybtls as pb
    classes = [c for c in TEMPLATES if rec["classes"][c].sum() > 0]
    mix = np.array([rec["classes"][c].sum() for c in classes], float)
    mix /= mix.sum()
    shares = {c: axle_shares(rec, c)[0] for c in classes}
    garage = []
    for c in rng.choice(classes, size=size, p=mix):
        c = int(c)
        p = rec["classes"][c] / rec["classes"][c].sum()
        b = int(rng.choice(50, p=p))
        width = BIN_KIPS if b < 49 else 28.0     # open top bin: 196-224 kips
        gvw = (EDGES[b] + rng.random() * width) * KIP_TO_KN
        t = TEMPLATES[c]
        v = pb.Vehicle(no_axles=len(t["groups"]))
        v.set_axle_weights([gvw * s for s in shares[c]])
        v.set_axle_spacings(list(t["spacings"]) + [0.0])
        v.set_axle_widths([2.4] * len(t["groups"]))
        garage.append(v)
    return garage


def run(tag, rec, days, rng):
    import pybtls as pb
    out = os.path.join(SIM, f"{tag}.npz")
    if os.path.exists(out):
        return "skip"
    work = os.path.join(WORK, tag)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    garage = build_garage(rec, rng)
    gen = pb.VehicleGenGarage(garage=garage, kernel=[[1.0, 0.02], [1.0, 0.02], [1.0, 0.02]])
    sim = pb.Simulation(work)
    for span in SPANS_M:
        traffic = pb.TrafficGenerator(no_lane=2)
        for idx, d in enumerate((1, 2), start=1):
            lfc = pb.LaneFlowComposition(lane_index=idx, lane_dir=d)
            lfc.assign_lane_data(hourly_truck_flow=[TRUCKS_PER_HOUR_PER_LANE] * 24,
                                 hourly_car_flow=[0] * 24,
                                 hourly_speed_mean=[80 / 3.6 * 10] * 24,
                                 hourly_speed_std=[10.0] * 24)
            traffic.add_lane(vehicle_gen=gen, headway_gen=pb.HeadwayGenFreeflow(), lfc=lfc)
        br = pb.Bridge(length=span, no_lane=2)
        for ident in LOAD_EFFECTS:
            il = pb.InfluenceLine("built-in")
            il.set_IL(id=ident, length=span)
            br.add_load_effect(inf_line_surf=il)
        oc = pb.OutputConfig()
        oc.set_event_output(write_time_history=False, write_each_event=True)
        sim.add_sim(bridge=br, traffic=traffic, no_day=days, output_config=oc,
                    time_step=0.1, tag=f"L{span:.0f}")
    sim.run(no_core=3)
    result = {}
    for span in SPANS_M:
        path = os.path.join(work, f"L{span:.0f}", f"BL_{span:.0f}_AllEvents.txt")
        ev = pd.read_csv(path, sep=r"\s+", header=None, engine="c").values
        day = np.floor(ev[:, 0] / 86400.0).astype(int)
        u, inv, cnt = np.unique(day, return_inverse=True, return_counts=True)
        mx = np.full((len(u), len(LOAD_EFFECTS)), -np.inf)
        for k in range(len(LOAD_EFFECTS)):
            np.maximum.at(mx[:, k], inv, ev[:, 2 + k])
        result[f"max_L{span:.0f}"] = mx
        result[f"count_L{span:.0f}"] = cnt
        result[f"day_L{span:.0f}"] = u
    result["year"] = np.array(rec["year"])
    result["days"] = np.array(days)
    np.savez_compressed(out, **result)
    shutil.rmtree(work, ignore_errors=True)
    return "done"


def main():
    os.makedirs(SIM, exist_ok=True)
    recs = representative_records()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    rng_pick = np.random.default_rng(SEED)
    long_idx = sorted(rng_pick.choice(len(recs), size=LONG_SITES, replace=False))
    b_idx = sorted(rng_pick.choice(len(recs), size=B_SITES, replace=False))
    jobs = []
    if which in ("all", "A"):
        jobs += [("A", i, DAYS) for i in range(len(recs))]
    if which in ("all", "B"):
        jobs += [("B", i, DAYS) for i in b_idx]
    if which in ("all", "LONG"):
        jobs += [("LONG", i, LONG_DAYS) for i in long_idx]
    if which == "test":
        jobs = [("TEST", 0, 3)]
    t0 = time.time()
    for n, (rep, i, days) in enumerate(jobs, 1):
        rec = recs[i]
        tag = f"{rep}_{rec['inst'][0]}_{rec['inst'][1]}"
        seed = [SEED, {"A": 1, "B": 2, "LONG": 3, "TEST": 9}[rep], int(rec["inst"][0]),
                int("".join(ch for ch in rec["inst"][1] if ch.isdigit()) or 0)]
        status = run(tag, rec, days, np.random.default_rng(seed))
        print(f"[{n}/{len(jobs)}] {tag} {status}  elapsed {time.time() - t0:7.0f}s", flush=True)


if __name__ == "__main__":
    main()
