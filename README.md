# wim-transferability

Code, input manifests and stored simulation runs for the manuscript

> Pashaei Marani J, Komarizadehasl S, Xia Y. *Evaluating surrogate weigh-in-motion sites for bridge traffic-load assessment against a same-installation temporal benchmark.* Manuscript under review.

The scripts compute the analysis from public U.S. federal data. Source data are not redistributed here: they are listed in Section 2 with the SHA-256 digest of every file used. The one exception is a snapshot of the WIM station layer (public domain, CC0), included because the live service is updated in place. Results are not stored in this repository; running the scripts writes them to `Analysis_Code/outputs/`.

## 1. Contents

| Folder | What |
|---|---|
| `Analysis_Code/` | Analysis scripts `00`–`08`, shared helpers (`common.py`) and the mixed-model solver (`mm_reml.py`) |
| `Analysis_Code/outputs/manifest/` | Input manifests: the accepted site-years and their installation assignment (`accepted_site_years.csv`), the installations of each simulation subset (`installations_and_simulation_subsets.csv`), and the SHA-256 of every stored simulation run (`simulation_checksums.csv`) |
| `Analysis_Code/cache/sim/` | Stored PyBTLS daily maxima of every simulation run (295 files, 2.9 MB) |
| `Figures/source_scripts/` | Scripts that draw the figures from the outputs |
| `overlay/` | National WIM–bridge overlay: scripts and the WIM station snapshot |
| `source_data/` | Download records (URL, size, SHA-256) of the public source data |
| `tools/compare_outputs.py` | Compares two output folders value by value |

**Simulation runs.** Scripts `05` and `08` compute the load-effect statistics from the stored daily maxima, so the simulations need not be rerun; they also need the accepted dataset built by scripts `00`–`04`. PyBTLS 1.0.1 does not expose its internal random seed, so re-simulating (`02_simulate_load_effects.py`, about 3–5 h) reproduces the statistics within simulation noise, not digit for digit. Script `02` skips any run whose `.npz` file already exists; to re-simulate, move `cache/sim/` aside first.

## 2. Source data (download separately)

| Data | Used by | Where to get it | Files and checksums |
|---|---|---|---|
| LTPP Standard Data Release 39 (September 2025), FHWA | `00_extract_ltpp.py` | https://infopave.fhwa.dot.gov/Data/StandardDataRelease. Volumes "SDR39 - ANNUAL_TRAFFIC_AL_MS", "SDR39 - ANNUAL_TRAFFIC_MO_SK" and "SDR39 - ADMINISTRATION" | `source_data/ltpp_sdr39_download_manifest.json`: download URL, tracker URL, byte count and SHA-256 of each ZIP, retrieved 2026-08-25 |
| National Bridge Inventory 2025, delimited files, FHWA | overlay | https://www.fhwa.dot.gov/bridge/nbi/2025/delimited/{STATE}25.txt (52 files: 50 states, DC, PR); `overlay/scripts/00_download_nbi.py` downloads them into `overlay/data/nbi/` | `source_data/nbi_2025_download_manifest.json`: URL, byte count and SHA-256 per file, retrieved 2026-08-24 |
| NTAD Weigh-in-Motion Stations (BTS/FHWA, attributes as of end-2024, 763 stations), https://doi.org/10.21949/1520836 | overlay | **Included**: `overlay/data/wim_stations.csv` (public domain, CC0) | `overlay/data/wim_stations_source.json`: service URL, retrieval date 2026-08-24, field list |

To check a download: `shasum -a 256 <file>.zip` (macOS/Linux) or `Get-FileHash <file>.zip -Algorithm SHA256` (PowerShell).

## 3. Software

- **Operating system:** 64-bit Windows for `00_extract_ltpp.py`, which reads the LTPP Microsoft Access databases through `pyodbc` and the 64-bit "Microsoft Access Driver (*.mdb, *.accdb)". Every other script is plain Python and runs on any system once `00_extract_ltpp.py` has written its cache.
- **Python:** 3.13 (tested with 3.13.5) with the pinned versions in `requirements.txt`:

```
py -3.13 -m pip install -r requirements.txt
```

## 4. Running the analysis

1. Download the three LTPP ZIP volumes (Section 2) and extract them into `source_data/LTPP_SDR39/` (subfolders are fine), or set `LTPP_SDR39_DIR` to the folder that holds them.
2. From `Analysis_Code/`, in this order:

   ```
   py -3.13 00_extract_ltpp.py
   py -3.13 01_quality_cascade.py
   py -3.13 03_temporal_reference.py
   py -3.13 04_transferability.py
   py -3.13 04b_gap_matched.py
   py -3.13 06_screening_sensitivity.py
   py -3.13 07_axle_sharing.py
   py -3.13 02_simulate_load_effects.py all   # with cache/sim present: confirms the 295 stored runs, simulates nothing
   py -3.13 05_load_effects.py
   py -3.13 08_review_supplement.py
   ```

   Results are written to `Analysis_Code/outputs/`. Script `08` also rewrites the three manifests; compare them with the stored ones:

   ```
   py -3.13 ..\tools\compare_outputs.py <copy of the stored manifest folder> outputs\manifest
   ```

3. Figures, from `Figures/source_scripts/`: `fig_distribution.py` and `fig_load_effects.py` (written to `Figures/`).
4. Overlay, from `overlay/scripts/`: `00_download_nbi.py`, then `11_where_the_next_station_should_go.py` (written to `overlay/outputs/`).

## 5. Notes

- `overlay/scripts/` come from an earlier version of the project's pipeline and contain code beyond the coverage count. Script 11 imports script 10 for its NBI reader; script 10 can also load a script 08 that is not included, which script 11 never calls. Without `overlay/outputs/load_effect_transfer.json`, script 11 uses a default transfer error of 25%, which affects only its `unserved_sensitive`, `how_many`, `by_decision` and `agreement_top10` fields.
- Text files are stored with LF line endings; `simulation_checksums.csv` covers the binary `.npz` files, which are unaffected.
- `MANIFEST.csv` lists every file in this repository with its size, SHA-256 and purpose.

## Licence

MIT (see `LICENSE`). The public source data carry their own terms (Section 2). PyBTLS, imported by script `02` and `fig_distribution.py`, is distributed separately under its own licence.
