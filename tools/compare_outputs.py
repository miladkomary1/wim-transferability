"""Compare re-computed outputs with the stored reference outputs.

usage: python tools/compare_outputs.py <reference_dir> <recomputed_dir> [--rtol 1e-9]

Every *.json file present in both folders is compared value by value (numbers
with a relative tolerance, everything else exactly); *.csv files are compared
line by line. Files present in only one folder are listed. Exit code 0 means no
difference was found in the files compared.
"""
import argparse
import json
import math
import os
import sys


def walk(a, b, path, rtol, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: present in only one file")
            else:
                walk(a[k], b[k], f"{path}/{k}", rtol, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", rtol, diffs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            return
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        diffs.append(f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference"); ap.add_argument("recomputed")
    ap.add_argument("--rtol", type=float, default=1e-9)
    a = ap.parse_args()
    ref = {f for f in os.listdir(a.reference) if f.endswith((".json", ".csv"))}
    new = {f for f in os.listdir(a.recomputed) if f.endswith((".json", ".csv"))}
    bad = 0
    for f in sorted(ref | new):
        if f not in ref or f not in new:
            print(f"{f}: only in {'reference' if f in ref else 'recomputed'}")
            continue
        pa, pb = os.path.join(a.reference, f), os.path.join(a.recomputed, f)
        diffs = []
        if f.endswith(".json"):
            with open(pa, encoding="utf-8") as fa, open(pb, encoding="utf-8") as fb:
                walk(json.load(fa), json.load(fb), "", a.rtol, diffs)
        else:
            with open(pa, encoding="utf-8") as fa, open(pb, encoding="utf-8") as fb:
                la, lb = fa.read().splitlines(), fb.read().splitlines()
            if la != lb:
                n = sum(1 for x, y in zip(la, lb) if x != y) + abs(len(la) - len(lb))
                diffs.append(f"{n} differing lines")
        print(f"{f}: {'identical' if not diffs else f'{len(diffs)} differences'}")
        for d in diffs[:10]:
            print("   ", d)
        bad += bool(diffs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
