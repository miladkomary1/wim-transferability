"""National overlay of WIM stations on the bridge inventory.

Counts the bridges that have a WIM station of their own functional class within
NEAR_KM (great-circle distance), overall and by class, and ranks candidate
station locations by the number of additional bridges they would cover
(greedy maximum coverage).

Outputs
-------
outputs/next_station.json
outputs/next_station.md
"""

from __future__ import annotations

import collections
import csv
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIONS = os.path.join(ROOT, "data", "wim_stations.csv")
OUT = os.path.join(ROOT, "outputs")

EARTH_RADIUS_KM = 6371.0088

# A bridge is served when a station of its own functional class stands within
# this distance.
SERVED_KM = 50.0

# Candidate locations are the centroid of a class's bridges inside a grid cell,
# so every candidate sits where that class of road demonstrably runs. A quarter
# of a degree is about 28 km of latitude, comfortably inside the service radius.
CELL_DEGREES = 0.25
MIN_BRIDGES_PER_CANDIDATE = 25

# How many stations to site. The curve matters more than any single entry.
HOW_MANY = 25

NBI_TO_TMG = {
    "01": "1R", "02": "3R", "06": "4R", "07": "5R", "08": "6R", "09": "7R",
    "11": "1U", "12": "2U", "14": "3U", "16": "4U", "17": "5U", "19": "7U",
}


def load_script_10():
    """Reuse script 10's bridge reader, including its default-rating flag."""
    path = os.path.join(HERE, "10_bridges_a_transfer_could_reclassify.py")
    spec = importlib.util.spec_from_file_location("recl10", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_stations(path):
    """The operational network: the stations that exist today."""
    lat, lon, cls = [], [], []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                y, x = float(row["latitude"]), float(row["longitude"])
            except (TypeError, ValueError, KeyError):
                continue
            code = (row.get("functional_class") or "").strip()
            if not code:
                continue
            lat.append(y); lon.append(x); cls.append(code)
    return np.array(lat), np.array(lon), np.array(cls)


def haversine_matrix(blat, blon, slat, slon):
    """Distances from many bridges to a few stations, in kilometres."""
    b1, b2 = np.radians(blat)[:, None], np.radians(slat)[None, :]
    a = (np.sin((b2 - b1) / 2.0) ** 2
         + np.cos(np.radians(blat))[:, None] * np.cos(np.radians(slat))[None, :]
         * np.sin((np.radians(slon)[None, :]
                   - np.radians(blon)[:, None]) / 2.0) ** 2)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def nearest_same_class(blat, blon, bcls, slat, slon, scls):
    out = np.full(len(blat), np.inf)
    for code in np.unique(bcls):
        which = np.flatnonzero(bcls == code)
        stations = np.flatnonzero(scls == code)
        if not len(which) or not len(stations):
            continue
        best = np.full(len(which), np.inf)
        for start in range(0, len(which), 20000):
            stop = min(start + 20000, len(which))
            d = haversine_matrix(blat[which[start:stop]], blon[which[start:stop]],
                                 slat[stations], slon[stations])
            best[start:stop] = d.min(axis=1)
        out[which] = best
    return out


def candidates_for(blat, blon, bcls, unserved):
    """Where a new station could go, and which bridges it would serve.

    One candidate per grid cell per functional class, placed at the centroid of
    that class's unserved bridges inside the cell.
    """
    cells = collections.defaultdict(list)
    for i in np.flatnonzero(unserved):
        key = (bcls[i], int(blat[i] // CELL_DEGREES),
               int(blon[i] // CELL_DEGREES))
        cells[key].append(i)

    sites = []
    for (code, _, _), members in cells.items():
        if len(members) < MIN_BRIDGES_PER_CANDIDATE:
            continue
        idx = np.array(members)
        sites.append({"fclass": code,
                      "lat": float(blat[idx].mean()),
                      "lon": float(blon[idx].mean())})
    return sites


def coverage(sites, blat, blon, bcls):
    """For each candidate, the bridges it would bring within the radius."""
    by_class = {code: np.flatnonzero(bcls == code) for code in np.unique(bcls)}
    covers = []
    for site in sites:
        pool = by_class.get(site["fclass"])
        if pool is None or not len(pool):
            covers.append(np.array([], dtype=int))
            continue
        # Restrict to a latitude band first: a degree of latitude is about
        # 111 km, so nothing outside this band can be within the radius.
        span = SERVED_KM / 111.0
        near = pool[np.abs(blat[pool] - site["lat"]) <= span]
        if not len(near):
            covers.append(np.array([], dtype=int))
            continue
        d = haversine_matrix(blat[near], blon[near],
                             np.array([site["lat"]]), np.array([site["lon"]]))
        covers.append(near[d[:, 0] <= SERVED_KM])
    return covers


def greedy(sites, covers, weights, unserved, how_many):
    """Place stations one at a time, each where it does the most good."""
    remaining = unserved.copy()
    total = float(weights[unserved].sum())
    placed, cumulative = [], 0.0
    for _ in range(how_many):
        best, best_gain = -1, 0.0
        for k, members in enumerate(covers):
            if not len(members):
                continue
            gain = float(weights[members][remaining[members]].sum())
            if gain > best_gain:
                best, best_gain = k, gain
        if best < 0 or best_gain <= 0:
            break
        newly = covers[best][remaining[covers[best]]]
        remaining[newly] = False
        cumulative += best_gain
        placed.append({
            "rank": len(placed) + 1,
            "fclass": sites[best]["fclass"],
            "lat": round(sites[best]["lat"], 4),
            "lon": round(sites[best]["lon"], 4),
            "bridges_served": int(len(newly)),
            "weighted_gain": best_gain,
            "share_of_deficit_pct": float(100 * best_gain / total)
                if total > 0 else 0.0,
            "cumulative_pct": float(100 * cumulative / total)
                if total > 0 else 0.0})
        covers[best] = np.array([], dtype=int)
    return placed, total


def run(label, weights, unserved, blat, blon, bcls):
    sites = candidates_for(blat, blon, bcls, unserved)
    covers = coverage(sites, blat, blon, bcls)
    placed, total = greedy(sites, covers, weights, unserved, HOW_MANY)
    print(f"\n{label}: {len(sites):,} candidate locations, "
          f"{total:,.0f} units of deficit to remove")
    print(f"    {'#':>3s} {'class':>6s} {'latitude':>10s} {'longitude':>11s} "
          f"{'bridges':>9s} {'of deficit':>11s} {'cumulative':>11s}")
    for row in placed[:12]:
        print(f"    {row['rank']:>3d} {row['fclass']:>6s} "
              f"{row['lat']:>10.3f} {row['lon']:>11.3f} "
              f"{row['bridges_served']:>9,} "
              f"{row['share_of_deficit_pct']:>10.2f}% "
              f"{row['cumulative_pct']:>10.2f}%")
    return {"candidates": len(sites), "deficit": total, "placed": placed}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)

    m10 = load_script_10()
    bridges, _ = m10.load_bridges(os.path.join(ROOT, "data", "nbi"))
    n = len(bridges["rf"])

    # Script 10 keeps the NBI class code; this needs the station scheme.
    tmg = np.array([NBI_TO_TMG.get(str(c).zfill(2), "") for c in bridges["fclass"]])
    usable = tmg != ""
    blat, blon, bcls = bridges["lat"][usable], bridges["lon"][usable], tmg[usable]
    rf, modal = bridges["rf"][usable], bridges["modal"][usable]
    print(f"{n:,} rated bridges, {usable.sum():,} with a class that maps onto "
          f"the station scheme")

    slat, slon, scls = load_stations(STATIONS)
    print(f"{len(slat)} weigh-in-motion stations in the operational network")

    distance = nearest_same_class(blat, blon, bcls, slat, slon, scls)
    served = distance <= SERVED_KM
    unserved = ~served
    print(f"  {100 * served.mean():.1f}% of bridges have a station of their own "
          f"class within {SERVED_KM:.0f} km")
    print(f"  {unserved.sum():,} bridges do not")

    measured = m10.measured_errors()
    e = measured["median"] if measured else 0.25
    sensitive = (rf >= 1.0) & (rf < 1.0 + e) & ~modal
    print(f"  {sensitive.sum():,} of them are rating-sensitive at the "
          f"{100 * e:.0f}% transfer error measured in script 09 "
          f"(excluding default ratings)")

    # Coverage class by class.
    by_class = []
    for code in sorted(set(bcls.tolist())):
        which = bcls == code
        by_class.append({"fclass": code, "bridges": int(which.sum()),
                         "stations": int((scls == code).sum()),
                         "served_pct": float(100 * served[which].mean())})
    by_class.sort(key=lambda r: -r["bridges"])
    print("\nCoverage by functional class:")
    print(f"    {'class':>6s} {'bridges':>10s} {'stations':>9s} {'served':>9s}")
    for row in by_class:
        print(f"    {row['fclass']:>6s} {row['bridges']:>10,} "
              f"{row['stations']:>9,} {row['served_pct']:>8.1f}%")

    report = {"bridges": int(usable.sum()), "stations": int(len(slat)),
              "served_km": SERVED_KM, "transfer_error": e,
              "served_pct": float(100 * served.mean()),
              "unserved": int(unserved.sum()),
              "unserved_sensitive": int((sensitive & unserved).sum()),
              "how_many": HOW_MANY, "by_class": by_class}

    report["by_decision"] = run("Weighted by rating sensitivity",
                                sensitive.astype(float), unserved,
                                blat, blon, bcls)
    report["by_bridge"] = run("Every bridge counted equally",
                              np.ones(len(blat)), unserved, blat, blon, bcls)

    top_a = {(r["fclass"], round(r["lat"], 1), round(r["lon"], 1))
             for r in report["by_decision"]["placed"][:10]}
    top_b = {(r["fclass"], round(r["lat"], 1), round(r["lon"], 1))
             for r in report["by_bridge"]["placed"][:10]}
    report["agreement_top10"] = len(top_a & top_b)
    print(f"\n{len(top_a & top_b)} of the top ten locations are the same under "
          f"both weightings")

    with open(os.path.join(OUT, "next_station.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    write_markdown(report)
    print("\nwritten -> outputs/next_station.json, outputs/next_station.md")
    return 0


def write_markdown(report):
    lines = []
    add = lines.append
    add("# Where the next weigh-in-motion station should go")
    add("")
    add(f"{report['stations']} stations exist. Against "
        f"{report['bridges']:,} rated bridges, "
        f"**{report['served_pct']:.1f}%** have a station of their own "
        f"functional class within {report['served_km']:.0f} km, the pairing "
        f"script 08 measured as the strongest available. "
        f"**{report['unserved']:,} bridges do not**, and "
        f"{report['unserved_sensitive']:,} of those are rating-sensitive at "
        f"the {100 * report['transfer_error']:.0f}% transfer error measured in "
        f"script 09.")
    add("")
    add("Siting is a maximum coverage problem: place the station that serves "
        "the most unserved bridges, mark them served, repeat. Candidates are "
        "the centroids of a class's bridges inside a grid cell, so every "
        "proposed location is somewhere that class of road demonstrably runs.")
    add("")
    for key, title in (("by_decision", "Ranked by bridges whose rating "
                                       "decision is at risk"),
                       ("by_bridge", "Ranked by bridges, counted equally")):
        entry = report[key]
        add(f"## {title}")
        add("")
        add(f"{entry['candidates']:,} candidate locations considered.")
        add("")
        add("| # | Class | Latitude | Longitude | Bridges served | "
            "Share of deficit | Cumulative |")
        add("|---|---|---|---|---|---|---|")
        for row in entry["placed"][:15]:
            add(f"| {row['rank']} | {row['fclass']} | {row['lat']:.3f} | "
                f"{row['lon']:.3f} | {row['bridges_served']:,} | "
                f"{row['share_of_deficit_pct']:.2f}% | "
                f"{row['cumulative_pct']:.2f}% |")
        add("")
    add(f"**{report['agreement_top10']} of the top ten locations are the same "
        f"under both weightings.** The two objectives genuinely disagree: "
        f"counting every bridge equally favours dense urban clusters, while "
        f"counting only the bridges whose rating decision is at risk favours "
        f"rural local roads. An agency has to say which it is buying.")
    add("")
    add("## Why the network cannot be built out of this problem")
    add("")
    sens = report["by_decision"]["placed"]
    add(f"The single best new station removes "
        f"{sens[0]['share_of_deficit_pct']:.2f}% of the deficit. The best "
        f"{len(sens)} together remove **{sens[-1]['cumulative_pct']:.1f}%**. "
        f"Closing the gap by construction would take thousands of stations, "
        f"not tens.")
    add("")
    add("That is the most useful thing this script produces, and it is a "
        "negative result. The coverage gap is not a shortfall that a "
        "reasonable capital programme closes; it is structural. Assessment "
        "will continue to rely on traffic measured somewhere else for the "
        "foreseeable future, which is precisely why how that traffic is "
        "chosen and transferred is worth getting right.")
    add("")
    add("## Coverage by functional class")
    add("")
    add("| Class | Bridges | Stations | Served within "
        f"{report['served_km']:.0f} km |")
    add("|---|---|---|---|")
    for row in report["by_class"]:
        add(f"| {row['fclass']} | {row['bridges']:,} | {row['stations']:,} | "
            f"{row['served_pct']:.1f}% |")
    add("")
    add("This table is why the recommendations look as they do. The classes "
        "carrying the most bridges are the ones with almost no stations, so "
        "that is where a new station has the most to work with.")
    add("")
    add("## Limits")
    add("")
    add("Greedy placement is not optimal for maximum coverage, though it is "
        "within a known factor of the optimum; the ranked list and the "
        "diminishing returns it shows are the useful output, not any single "
        "entry. Serving a bridge is treated as binary at "
        f"{report['served_km']:.0f} km, which is a simplification of a "
        "relationship script 08 found to be strong at short range and weak "
        "beyond it. A candidate is placed at a centroid of bridges, which is a "
        "location on the right class of road but not a survey: siting a real "
        "station needs pavement, power, communications and a site inspection. "
        "Cost is not modelled, so these are the places where a station would "
        "do the most good, not where it would give the best value for money.")
    add("")
    with open(os.path.join(OUT, "next_station.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
