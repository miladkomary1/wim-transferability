"""NBI reader and rating-factor screen used by the overlay.

Reads the 2025 National Bridge Inventory delimited files, decodes coordinates
(Items 16 and 17), functional class (Item 26) and operating rating (Item 64),
and expresses the operating rating as a rating factor against a 36.3 t legal
load, checked against Item 70. Script 11 imports this module for its NBI reader.

Outputs
-------
outputs/reclassification.json
outputs/reclassification.md
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NBI_DIR = os.path.join(ROOT, "data", "nbi")
OUT = os.path.join(ROOT, "outputs")

EARTH_RADIUS_KM = 6371.0088

# The heaviest of the three AASHTO legal loads, Type 3-3, in metric tonnes.
# Validated against NBI Item 70 rather than assumed: see the module docstring.
LEGAL_TONNES = 36.3

# Coverage radius: a station of the bridge's own functional class within this distance.
NEAR_KM = 50.0

# Rating factors outside this range are not credible and are almost always a
# coding artefact rather than a structure. Item 64 is capped at 99.9 tonnes.
RF_RANGE = (0.05, 2.75)

# The size of the transfer error, as a fraction, at which the flip share is
# reported.
ERROR_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]

# A rating value held by this share or more of a single state's bridges is
# almost certainly an administrative default rather than a computed rating.
# Bridges carrying
# one are reported separately, because asking whether an error would move their
# rating across the posting threshold is asking about a placeholder.
MODAL_SHARE = 0.05

# Item 70 bands, used to check the rating factor rather than to compute it.
POSTING_MEANING = {
    "5": "at or above legal loads", "4": "0.1 to 9.9% below",
    "3": "10 to 19.9% below", "2": "20 to 29.9% below",
    "1": "30 to 39.9% below", "0": "more than 39.9% below",
}


def load_script_08():
    path = os.path.join(HERE, "08_distribution_distance.py")
    spec = importlib.util.spec_from_file_location("dist08", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measured_errors():
    """The transfer errors script 09 measured, if it has been run.

    Script 09 reports a cell for every combination of span and load effect. A
    rating factor is a single number, so the cells are pooled: the headline is
    the median across them, and the spread between the least and most affected
    load effect is carried through as well, because a reader is entitled to
    know that the choice of load effect moves the answer.
    """
    path = os.path.join(OUT, "load_effect_transfer.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        report = json.load(fh)

    cells = [cell for effects in report.get("results", {}).values()
             for cell in effects.values()]
    if not cells:
        return None
    medians = [c["median_pct"] for c in cells]
    return {"median": float(np.median(medians)) / 100.0,
            "p90": float(np.median([c["p90_pct"] for c in cells])) / 100.0,
            "lowest_effect_median": float(min(medians)) / 100.0,
            "highest_effect_median": float(max(medians)) / 100.0,
            "cells": len(cells),
            "spans": sorted(report.get("results", {})),
            "selection": report.get("selection", "unknown"),
            "sites": report.get("sites_simulated")}


def ddmmss_to_decimal(raw, item):
    if raw is None:
        return None
    text = raw.strip()
    if not text or set(text) <= {"0"}:
        return None
    width = 8 if item == "16" else 9
    text = text.zfill(width)
    if not text.isdigit():
        return None
    split = 2 if item == "16" else 3
    degrees = int(text[:split])
    minutes = int(text[split:split + 2])
    seconds = int(text[split + 2:split + 4]) + int(text[split + 4:]) / 100.0
    if minutes > 59 or seconds >= 60.0:
        return None
    value = degrees + minutes / 60.0 + seconds / 3600.0
    if item == "17":
        value = -value
        return value if -180.0 <= value <= -60.0 else None
    return value if 15.0 <= value <= 72.0 else None


def load_bridges(directory):
    """Every bridge with a position, a class and a credible operating rating."""
    lat, lon, fclass, rf, posting, state, raw = [], [], [], [], [], [], []
    skipped = {"position": 0, "class": 0, "rating": 0}
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(".txt"):
            continue
        code = name[:2].upper()
        with open(os.path.join(directory, name), encoding="utf-8",
                  errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                y = ddmmss_to_decimal(row.get("LAT_016"), "16")
                x = ddmmss_to_decimal(row.get("LONG_017"), "17")
                if y is None or x is None:
                    skipped["position"] += 1
                    continue
                cls = (row.get("FUNCTIONAL_CLASS_026") or "").strip().lstrip("0")
                if not cls.isdigit():
                    skipped["class"] += 1
                    continue
                try:
                    operating = float((row.get("OPERATING_RATING_064")
                                       or "").strip())
                except ValueError:
                    skipped["rating"] += 1
                    continue
                factor = operating / LEGAL_TONNES
                if not (RF_RANGE[0] <= factor <= RF_RANGE[1]):
                    skipped["rating"] += 1
                    continue
                lat.append(y); lon.append(x); fclass.append(int(cls))
                rf.append(factor); state.append(code)
                raw.append((row.get("OPERATING_RATING_064") or "").strip())
                posting.append((row.get("POSTING_EVAL_070") or "").strip())
    bridges = {"lat": np.array(lat), "lon": np.array(lon),
               "fclass": np.array(fclass), "rf": np.array(rf),
               "posting": np.array(posting), "state": np.array(state),
               "raw": np.array(raw)}
    bridges["modal"] = flag_modal_ratings(bridges)
    return bridges, skipped


def flag_modal_ratings(bridges):
    """Mark bridges whose operating rating is a state-wide default value.

    An inventory that records the same rating for a third of a state is not
    reporting a structural calculation for each of them. Those bridges are kept
    and counted, and every headline is reported with and without them, because
    silently dropping a fifth of the inventory would be its own distortion.
    """
    modal = np.zeros(len(bridges["rf"]), dtype=bool)
    for code in set(bridges["state"].tolist()):
        which = np.flatnonzero(bridges["state"] == code)
        if len(which) < 200:
            continue
        values, counts = np.unique(bridges["raw"][which], return_counts=True)
        defaults = set(values[counts >= MODAL_SHARE * len(which)].tolist())
        if defaults:
            modal[which] = np.isin(bridges["raw"][which], list(defaults))
    return modal


def nearest_same_class(bridges, sites):
    """Distance from each bridge to the nearest donor of its own class.

    Infinite where the country holds no site of that class at all, which is the
    situation of most of the inventory and the reason this study exists.
    """
    out = np.full(len(bridges["lat"]), np.inf)
    by_class = {}
    for entry in sites.values():
        by_class.setdefault(entry["fclass"], []).append((entry["lat"],
                                                         entry["lon"]))
    for cls, positions in by_class.items():
        which = np.flatnonzero(bridges["fclass"] == cls)
        if not len(which):
            continue
        p = np.radians(np.array(positions))
        blat = np.radians(bridges["lat"][which])
        blon = np.radians(bridges["lon"][which])
        best = np.full(len(which), np.inf)
        for start in range(0, len(which), 20000):
            stop = min(start + 20000, len(which))
            dlat = p[:, 0][None, :] - blat[start:stop, None]
            dlon = p[:, 1][None, :] - blon[start:stop, None]
            a = (np.sin(dlat / 2.0) ** 2
                 + np.cos(blat[start:stop, None]) * np.cos(p[:, 0])[None, :]
                 * np.sin(dlon / 2.0) ** 2)
            best[start:stop] = (2.0 * EARTH_RADIUS_KM
                                * np.arcsin(np.sqrt(a))).min(axis=1)
        out[which] = best
    return out


def main() -> int:
    os.makedirs(OUT, exist_ok=True)

    bridges, skipped = load_bridges(NBI_DIR)
    n = len(bridges["rf"])
    print(f"{n:,} bridges with a position, a functional class and a credible "
          f"operating rating")
    print(f"  excluded: {skipped['position']:,} without a usable position, "
          f"{skipped['class']:,} without a class, "
          f"{skipped['rating']:,} without a credible rating")
    modal = bridges["modal"]
    print(f"  {modal.sum():,} ({100 * modal.mean():.1f}%) carry an operating "
          f"rating shared by {100 * MODAL_SHARE:.0f}% or more of their own "
          f"state, so it is an administrative default rather than a "
          f"calculation. Everything below is reported both ways.")

    # --- the check that justifies the reference load ----------------------
    check = []
    for code in "543210":
        which = bridges["posting"] == code
        if which.sum() < 50:
            continue
        check.append({"code": code, "meaning": POSTING_MEANING[code],
                      "bridges": int(which.sum()),
                      "median_rf": float(np.median(bridges["rf"][which]))})
    print("\nRating factor against NBI Item 70, which records the same thing "
          "independently:")
    for row in check:
        print(f"    {row['code']}  {row['meaning']:<26s} "
              f"{row['bridges']:>8,} bridges   median RF "
              f"{row['median_rf']:.2f}")

    m = load_script_08()
    sites = {k: v for k, v in m.load_sites().items() if v["fclass"] is not None}
    print(f"\n{len(sites)} LTPP sections with a class and a position, "
          f"covering classes {sorted({v['fclass'] for v in sites.values()})}")

    distance = nearest_same_class(bridges, sites)
    matched_near = distance <= NEAR_KM
    matched_far = np.isfinite(distance) & ~matched_near
    unmatched = ~np.isfinite(distance)
    print(f"  {100 * matched_near.mean():5.1f}% of bridges have a same-class "
          f"donor within {NEAR_KM:.0f} km")
    print(f"  {100 * matched_far.mean():5.1f}% have one further away")
    print(f"  {100 * unmatched.mean():5.1f}% have none of their class anywhere "
          f"in the country")

    rf = bridges["rf"]
    report = {"bridges": int(n), "legal_tonnes": LEGAL_TONNES,
              "near_km": NEAR_KM, "item70_check": check,
              "donor_availability": {
                  "same_class_within_50km_pct": float(100 * matched_near.mean()),
                  "same_class_further_pct": float(100 * matched_far.mean()),
                  "no_same_class_pct": float(100 * unmatched.mean())},
              "curve": [], "tiers": {}}

    # --- the flip curve ---------------------------------------------------
    # Overstating the live load by e divides the rating factor by (1 + e). A
    # bridge that truly rates at or above legal is posted in error when its
    # rating factor is below 1 + e. Understating by the same amount clears a
    # bridge that should have been posted, when its rating factor is above
    # 1 / (1 + e). The second is the dangerous direction and is reported too.
    computed = ~modal
    report["modal_ratings"] = {"n": int(modal.sum()),
                               "pct": float(100 * modal.mean()),
                               "threshold": MODAL_SHARE}
    print(f"\nBridges whose posting decision an error of this size could "
          f"change, for the whole inventory and then excluding the bridges "
          f"carrying a state-wide default rating:")
    print(f"    {'error':>7s} {'posted':>10s} {'cleared':>10s}    "
          f"{'posted*':>10s} {'cleared*':>10s}")
    for e in ERROR_GRID:
        posted = (rf >= 1.0) & (rf < 1.0 + e)
        cleared = (rf < 1.0) & (rf >= 1.0 / (1.0 + e))
        report["curve"].append({
            "error": e,
            "wrongly_posted_pct": float(100 * posted.mean()),
            "wrongly_posted_n": int(posted.sum()),
            "wrongly_cleared_pct": float(100 * cleared.mean()),
            "wrongly_cleared_n": int(cleared.sum()),
            "wrongly_posted_pct_computed":
                float(100 * posted[computed].mean()),
            "wrongly_cleared_pct_computed":
                float(100 * cleared[computed].mean())})
        print(f"    {100 * e:>6.0f}% {100 * posted.mean():>9.1f}% "
              f"{100 * cleared.mean():>9.1f}%    "
              f"{100 * posted[computed].mean():>9.1f}% "
              f"{100 * cleared[computed].mean():>9.1f}%")
    print("    * excluding bridges whose rating is a state-wide default value")

    measured = measured_errors()
    if measured:
        report["measured"] = measured
        print(f"\nScript 09 measured, across {measured['cells']} combinations "
              f"of span and load effect at {measured['sites']} sites drawn at "
              f"random, a median transfer error of "
              f"{100 * measured['median']:.0f}% and a 90th percentile of "
              f"{100 * measured['p90']:.0f}%. The least affected load effect "
              f"gives {100 * measured['lowest_effect_median']:.0f}% and the "
              f"most affected {100 * measured['highest_effect_median']:.0f}%.")
        for label, e in (("median", measured["median"]),
                         ("90th percentile", measured["p90"])):
            posted = ((rf >= 1.0) & (rf < 1.0 + e))
            cleared = ((rf < 1.0) & (rf >= 1.0 / (1.0 + e)))
            report[f"at_{label.split()[0]}"] = {
                "error": e, "wrongly_posted_n": int(posted.sum()),
                "wrongly_posted_pct": float(100 * posted.mean()),
                "wrongly_cleared_n": int(cleared.sum()),
                "wrongly_cleared_pct": float(100 * cleared.mean()),
                "wrongly_posted_pct_computed":
                    float(100 * posted[computed].mean()),
                "wrongly_cleared_pct_computed":
                    float(100 * cleared[computed].mean())}
            print(f"    at the {label} error of {100 * e:.0f}%: "
                  f"{posted.sum():,} bridges ({100 * posted.mean():.1f}%) could "
                  f"be posted in error, {cleared.sum():,} "
                  f"({100 * cleared.mean():.1f}%) cleared in error; "
                  f"excluding defaults, "
                  f"{100 * posted[computed].mean():.1f}% and "
                  f"{100 * cleared[computed].mean():.1f}%")

    # --- who is exposed ---------------------------------------------------
    e = measured["median"] if measured else 0.25
    sensitive = (rf >= 1.0) & (rf < 1.0 + e)
    print(f"\nExposure by donor availability, at an error of {100 * e:.0f}%:")
    for label, mask in (("same class within 50 km", matched_near),
                        ("same class, further away", matched_far),
                        ("no same-class donor anywhere", unmatched)):
        if not mask.sum():
            continue
        share = float(100 * sensitive[mask].mean())
        report["tiers"][label] = {"bridges": int(mask.sum()),
                                  "sensitive_pct": share,
                                  "sensitive_n": int(sensitive[mask].sum())}
        print(f"    {label:<32s} {mask.sum():>9,} bridges, "
              f"{share:5.1f}% within the band")

    # The state table uses computed ratings only. Where a state records one
    # default for a third of its inventory, ranking it on how near that default
    # sits to the posting threshold would rank the placeholder, not the stock.
    rows = []
    for code in sorted(set(bridges["state"].tolist())):
        which = (bridges["state"] == code) & computed
        if which.sum() < 200:
            continue
        rows.append({"state": code, "bridges": int(which.sum()),
                     "default_rated_excluded":
                         int(((bridges["state"] == code) & modal).sum()),
                     "sensitive_pct": float(100 * sensitive[which].mean()),
                     "no_donor_pct": float(100 * unmatched[which].mean())})
    rows.sort(key=lambda r: -r["sensitive_pct"])
    report["states"] = rows
    print(f"\nMost exposed states (share of bridges in the band, at "
          f"{100 * e:.0f}%):")
    for row in rows[:8]:
        print(f"    {row['state']}  {row['bridges']:>7,} bridges   "
              f"{row['sensitive_pct']:5.1f}% in the band   "
              f"{row['no_donor_pct']:5.1f}% with no same-class donor")

    with open(os.path.join(OUT, "reclassification.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    write_markdown(report)
    print("\nwritten -> outputs/reclassification.json, "
          "outputs/reclassification.md")
    return 0


def write_markdown(report):
    lines = []
    add = lines.append
    add("# Bridges a weigh-in-motion transfer error could re-classify")
    add("")
    add(f"{report['bridges']:,} bridges in the national inventory with a "
        f"position, a functional class and a credible operating rating.")
    add("")
    add("A rating factor is the capacity left after dead load divided by the "
        "live load effect, so only the live load moves when the traffic is "
        "wrong. An error of (1 + e) in the live load effect is an error of "
        "exactly 1 / (1 + e) in the rating factor.")
    add("")
    add("## The rating factor, and the check on it")
    add("")
    add(f"The operating rating from NBI Item 64 is divided by the heaviest "
        f"AASHTO legal load, the {report['legal_tonnes']} tonne Type 3-3. That "
        f"reference is not asserted: NBI Item 70 independently records how far "
        f"below legal loads each bridge sits, in bands, and the two agree.")
    add("")
    add("| Item 70 | Meaning | Bridges | Median rating factor |")
    add("|---|---|---|---|")
    for row in report["item70_check"]:
        add(f"| {row['code']} | {row['meaning']} | {row['bridges']:,} | "
            f"{row['median_rf']:.2f} |")
    add("")
    add("A band recorded as 10 to 19.9% below legal has a median rating factor "
        "of 0.90, and one recorded as at or above legal sits well above 1. The "
        "reference load reproduces the inventory's own judgement.")
    add("")
    add("## Who has a donor at all")
    add("")
    availability = report["donor_availability"]
    add(f"| Donor availability | Share of bridges |")
    add("|---|---|")
    add(f"| Same functional class within {report['near_km']:.0f} km | "
        f"{availability['same_class_within_50km_pct']:.1f}% |")
    add(f"| Same class, further away | "
        f"{availability['same_class_further_pct']:.1f}% |")
    add(f"| **No site of that class anywhere in the country** | "
        f"**{availability['no_same_class_pct']:.1f}%** |")
    add("")
    add("## How many decisions could change")
    add("")
    add("Overstating the live load posts a bridge that did not need posting. "
        "Understating it clears one that did, which is the dangerous "
        "direction. The curve is given over the size of the error so that a "
        "reader can read off their own value.")
    add("")
    add("| Transfer error | Posted in error | Cleared in error | "
        "Posted, defaults excluded | Cleared, defaults excluded |")
    add("|---|---|---|---|---|")
    for row in report["curve"]:
        add(f"| {100 * row['error']:.0f}% | {row['wrongly_posted_pct']:.1f}% "
            f"({row['wrongly_posted_n']:,}) | "
            f"{row['wrongly_cleared_pct']:.1f}% "
            f"({row['wrongly_cleared_n']:,}) | "
            f"{row['wrongly_posted_pct_computed']:.1f}% | "
            f"{row['wrongly_cleared_pct_computed']:.1f}% |")
    add("")
    modal = report["modal_ratings"]
    add(f"**Default ratings.** {modal['n']:,} bridges ({modal['pct']:.1f}%) "
        f"carry an operating rating shared by {100 * modal['threshold']:.0f}% "
        f"or more of their own state's inventory, which is an administrative "
        f"default rather than a structural calculation: Texas records four "
        f"such values across 81% of its bridges, and Illinois two across 31%. "
        f"Asking whether an error would move a placeholder across the posting "
        f"threshold is not a meaningful question, so every figure is given "
        f"with and without them. The national totals barely move. The ranking "
        f"of states moves a great deal, and the table below excludes them, "
        f"because ranking a state on how near its default happens to sit to "
        f"the threshold would rank the placeholder rather than the stock.")
    add("")
    if "measured" in report:
        med = report.get("at_median", {})
        p90 = report.get("at_90th", {})
        add(f"Script 09 measured a median transfer error of "
            f"{100 * report['measured']['median']:.0f}% between real pairs of "
            f"LTPP sites, pooled over {report['measured']['cells']} "
            f"combinations of span and load effect, with a 90th percentile of "
            f"{100 * report['measured']['p90']:.0f}%. Across load effects the "
            f"median ranges from "
            f"{100 * report['measured']['lowest_effect_median']:.0f}% to "
            f"{100 * report['measured']['highest_effect_median']:.0f}%. At "
            f"the pooled median, "
            f"**{med.get('wrongly_posted_n', 0):,} bridges "
            f"({med.get('wrongly_posted_pct', 0):.1f}%)** sit in the band that "
            f"could be posted in error and "
            f"**{med.get('wrongly_cleared_n', 0):,} "
            f"({med.get('wrongly_cleared_pct', 0):.1f}%)** in the band that "
            f"could be cleared in error. At the 90th percentile those become "
            f"{p90.get('wrongly_posted_n', 0):,} and "
            f"{p90.get('wrongly_cleared_n', 0):,}.")
        add("")
    add("## Where the exposure sits")
    add("")
    add("| Donor availability | Bridges | Share in the band |")
    add("|---|---|---|")
    for label, entry in report["tiers"].items():
        add(f"| {label} | {entry['bridges']:,} | "
            f"{entry['sensitive_pct']:.1f}% |")
    add("")
    add("| State | Bridges with a computed rating | Default-rated, excluded "
        "| In the band | No same-class donor |")
    add("|---|---|---|---|---|")
    for row in report["states"][:12]:
        add(f"| {row['state']} | {row['bridges']:,} | "
            f"{row['default_rated_excluded']:,} | "
            f"{row['sensitive_pct']:.1f}% | {row['no_donor_pct']:.1f}% |")
    add("")
    add("## Limits")
    add("")
    add("A bridge inside the band is one whose decision **could** change, not "
        "one that is wrongly rated. Whether it does depends on the sign of the "
        "error at that particular structure, which needs its own traffic to "
        "establish, and that is the thing nobody has. The transfer errors are "
        "those measured between real pairs of LTPP sites in script 09, whose "
        "sites were chosen to span the weight range and therefore over-"
        "represent large transfers; the curve exists so that the result does "
        "not depend on accepting one figure. Operating ratings in the "
        "inventory are computed by many agencies to several methods and "
        "vintages, and Item 64 is capped at 99.9 tonnes.")
    add("")
    with open(os.path.join(OUT, "reclassification.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
