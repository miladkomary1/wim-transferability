"""Download the 2025 National Bridge Inventory for every state.

The national overlay needs all of them. Files already on the machine can be
reused rather than downloaded again (see NBI_CACHE).

Each file is recorded in a manifest with its source address, retrieval date,
byte count and SHA-256 digest, so that any number derived from it can be traced
back to a specific download rather than to "the NBI".

Outputs
-------
data/nbi/{STATE}25.txt
data/nbi/manifest.json
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "nbi")

# An optional local cache of previously downloaded releases. Set it if the
# files are already on the machine; leave it empty and everything is fetched.
EXISTING = os.environ.get("NBI_CACHE", "")

YEAR, YY = 2025, "25"
URL = "https://www.fhwa.dot.gov/bridge/nbi/{year}/delimited/{state}{yy}.txt"
UA = "bridge-research/1.0"

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI",
    "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN",
    "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH",
    "OK", "OR", "PA", "PR", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA",
    "WA", "WV", "WI", "WY",
]


def digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    manifest_path = os.path.join(OUT, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)

    ok, reused, failed = 0, 0, []
    for state in STATES:
        name = f"{state}{YY}.txt"
        target = os.path.join(OUT, name)
        if os.path.isfile(target) and state in manifest:
            ok += 1
            continue

        local = os.path.join(EXISTING, name) if EXISTING else ""
        if local and os.path.isfile(local):
            shutil.copyfile(local, target)
            manifest[state] = {"source": f"taken from a local cache, "
                                         f"originally "
                                         f"{URL.format(year=YEAR, state=state, yy=YY)}",
                               "bytes": os.path.getsize(target),
                               "sha256": digest(target),
                               "retrieved": "reused"}
            reused += 1
            print(f"  {state}  reused  {os.path.getsize(target):>10,} bytes")
            continue

        url = URL.format(year=YEAR, state=state, yy=YY)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(request, timeout=300) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            failed.append((state, f"HTTP {exc.code}"))
            print(f"  {state}  FAILED  HTTP {exc.code}")
            continue
        except Exception as exc:
            failed.append((state, f"{type(exc).__name__}: {exc}"))
            print(f"  {state}  FAILED  {type(exc).__name__}")
            continue

        if payload[:200].lstrip().lower().startswith(b"<!doctype") or len(payload) < 5000:
            failed.append((state, f"returned {len(payload)} bytes, not a data file"))
            print(f"  {state}  FAILED  implausible response")
            continue

        with open(target, "wb") as fh:
            fh.write(payload)
        manifest[state] = {"source": url, "bytes": len(payload),
                           "sha256": digest(target), "retrieved": "2026-08-24"}
        ok += 1
        print(f"  {state}  ok      {len(payload):>10,} bytes")

    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(f"\n{ok + reused} of {len(STATES)} states available "
          f"({reused} reused, {ok} downloaded)")
    for state, why in failed:
        print(f"  missing {state}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
