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

# Run the automated verification suite
pytest -v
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

