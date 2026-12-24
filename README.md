# Solhelm

Leak-free geomagnetic disturbance (GMD) forecasting, causal physics coupling, and conformal DC-blocker switching control on synthetic IEEE transmission networks.

See [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) for the complete technical and mathematical specification, and [`AGENTS.md`](AGENTS.md) for engineering invariants.

## Environment Setup (Python 3.12)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## Quick Commands

```powershell
# Run the physics voltage-collapse smoke test on case24_ieee_rts
python scripts/smoke_test_grid.py

# Regenerate all 6 publication figures, master tables (MD + LaTeX), and reports (read-only)
python scripts/reproduce.py   # or: make reproduce

# Run the automated verification suite
pytest -v                     # or: make test
```

## Repository Layout

```
solhelm/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── configs/default.yaml
├── docs/MATH_SPEC.md
├── src/solhelm/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── supermag.py
│   │   └── solar_wind.py
│   ├── sim/
│   │   ├── impedance.py
│   │   ├── gic_solver.py
│   │   └── grid_env.py
│   ├── models/__init__.py
│   └── control/__init__.py
├── scripts/smoke_test_grid.py
└── tests/
    ├── test_causality.py
    ├── test_physics_monotonicity.py
    └── test_conformal_edge_cases.py
```

## Known `pandapower` Deprecation Warnings

Running `pytest -v` on `pandapower 3.3.3` with the built-in `case24_ieee_rts` network emits 608 `DeprecationWarning` instances from two source sites (304 each):

1. `pandapower/build_branch.py:465` (`_calc_r_x_y_from_dataframe`): `tap_dependency_table is missing in net...`
2. `pandapower/build_branch.py:884` (`_calc_r_x_from_dataframe`): `tap_dependency_table is missing in net...`

Both warnings trigger solely because the built-in `case24_ieee_rts` DataFrame does not include the `tap_dependency_table` column introduced in `pandapower 3.0`. Neither site affects this network because no transformer uses spline characteristics: `net["characteristic"]` is empty (`shape=(0, 1)`), `net.trafo3w` has 0 rows, and `net.trafo` contains no characteristic or spline columns. Both sites therefore fall back directly to the fixed `vk_percent` / `vkr_percent` values.

## Sensitivity results

Sensitivity of storm-range voltage crossings: see `docs/MATH_SPEC.md`.

## Running the Storm Replay Dashboard

The Phase 5B Storm Replay Dashboard (`app/dashboard.py`) is strictly **read-only**: it performs zero model inference, zero power-flow re-solving, and zero writes to locked artifacts. All local `data/raw/` artifacts (verified by SHA-256 against `data/raw/MANIFEST.json`) must exist locally, since raw/derived telemetry and replay CSVs are git-ignored.

```powershell
# Activate the Python 3.12 virtual environment
.venv\Scripts\Activate.ps1

# Install pinned dependencies (includes streamlit and plotly)
pip install -r requirements.txt

# Launch locally on http://127.0.0.1:8501
streamlit run app/dashboard.py
```

The app exposes four preset storm stories, availability-constrained manual selectors, synchronized playback, the schematic `case24_ieee_rts` network map (per-bus states available for `DST0429` `01:30–03:00 UTC` only), the full `summary_nh5.json` results table, and a SHA-256 provenance drawer. Provisional holdout events are sealed and never referenced or loaded.

## Data sources & how to reproduce

Raw SuperMAG and ACE/DSCOVR data are **not redistributed** in this repository. Both providers attach attribution and redistribution terms, so `data/raw/` is git-ignored and the repository documents the inputs instead: `data/raw/MANIFEST.json` records each raw file's provenance (source dataset, request URL with the SuperMAG logon redacted, retrieval time) and its SHA-256 hash.

To reproduce the raw inputs, pull them yourself:

1. **SuperMAG magnetometer data.** Create a free SuperMAG account, copy `.env.example` to `.env` (git-ignored), and set `SUPERMAG_USER_ID=<your SuperMAG user id>`. `src/solhelm/data/supermag.py` reads the id from the environment or `.env` and never prints it. Then fetch the DST0319 Ottawa (OTT) record and record its provenance in the manifest with:

   ```powershell
   python scripts/dst0319_ott_report.py --pull
   ```

   Without `--pull`, the same script reports completeness from the cached file.

2. **ACE/DSCOVR solar-wind data.** Download the ACE Level 2 MFI (`AC_H0_MFI`, BGSM) and SWE (`AC_H0_SWE`, Np, Vp) data from NASA CDAWeb, for example through its HAPI endpoint (`https://cdaweb.gsfc.nasa.gov/hapi/data?...&format=csv`), and save the CSVs under `data/raw/` at the paths listed in `data/raw/MANIFEST.json` (for DST0319, `data/raw/ace_pilot/`). `scripts/report_l1_completeness.py` then reports L1 completeness.

3. **Storm catalog.** The hourly Dst catalog under `data/catalog/` is tracked; rebuild the storm event list with `python scripts/build_catalog.py`.

4. **Verify downloads.** Compare the SHA-256 of each downloaded file with the hash recorded in `data/raw/MANIFEST.json`.

5. **Run the analysis scripts** on the cached data:

   ```powershell
   python scripts/dst0319_ott_report.py
   python scripts/dst0319_vertical_slice.py
   python scripts/dst0321_gate.py
   python scripts/report_l1_completeness.py
   ```

**Citation.** If you use SuperMAG data, acknowledge SuperMAG and cite Gjerloev, J. W. (2012), The SuperMAG data processing technique, *J. Geophys. Res.*, 117, A09213, doi:10.1029/2012JA017683, following SuperMAG's acknowledgement rules. Also cite NASA CDAWeb and the ACE mission (ACE MAG and SWEPAM instrument teams) for the solar-wind data.

## WDC Kyoto + observatory acknowledgment

The Dst index data used in this project are provided by the World Data Center for Geomagnetism, Kyoto. Please cite: Nose, M., Iyemori, T., Sugiura, M., Kamei, T. (2015), *Geomagnetic Dst index*, doi:10.17593/14515-74000.

We thank the observatories that contribute to the Dst index (Hermanus, Kakioka, Honolulu, and San Juan) and the institutes that operate them.

The raw hourly Dst files are not redistributed in this repository because of WDC Kyoto's terms of use. To reproduce the catalog, download the hourly Dst data from https://wdc.kugi.kyoto-u.ac.jp/, place it at `data/catalog/dst_hourly_with_quality.csv` as described in `docs/STORM_PROTOCOL.md`, and run `python scripts/build_catalog.py`.
