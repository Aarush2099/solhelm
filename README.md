# Solhelm

**[Open the Solhelm web platform](https://solhelm-web.pages.dev/)** to explore directional exposure, replay historical storms and compare the two validation cohorts.

[![Open the Python companion dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://solhelm.streamlit.app/)

[Cite v1.2.0 on Zenodo](https://doi.org/10.5281/zenodo.25638769) · [GitHub release](https://github.com/Aarush2099/solhelm/releases/tag/v1.2.0)

> **Research Prototype — Not for Operational Grid Control.**
> Solhelm is an academic research codebase and replay demonstration built on a **synthetic test network** (`case24_ieee_rts`). Power-system counterfactuals assume a resistive uniform `1e-4 S/m` earth (with NERC TPL-007-4 Quebec 1D layered-earth sensitivity reported alongside it; under the Quebec 1D model `DST0429` does not cross danger thresholds on `case24_ieee_rts`). Thermal results are **illustrative delta-only parameter sweeps** for a generic large power transformer (not OEM curves or utility warranties). **Provisional Holdout events (`DST0445`–`DST0447`) remain sealed** with zero content downloaded or read.

Geomagnetic disturbance (GMD) forecasting, regime-conditional (Mondrian) log-space conformal prediction, causal DC-blocker switching control, and physics-realism sensitivity analyses.

**Evaluation scope.** The chronological training, calibration and test partitions clear the 72-hour buffer. Historical internal validation folds group by event ID, but some windows in different folds are closer than 72 hours. Treat Tables 1 and 2 as historical diagnostics. See the [split audit and release checklist](docs/RELEASE_READINESS.md).

---

## Visual Showcase

### Storm Replay Dashboard (Synthetic `case24_ieee_rts`, May 2024 Gannon `DST0429` Peak `02:06 UTC`)

| Solhelm Mondrian q95 (T3 Fleet, `3.848 V/km`) | Do Nothing (Unblocked Counterfactual) |
| :---: | :---: |
| ![Solhelm Armed at Gannon 02:06Z](docs/assets/01_gannon_hero_0206Z_solhelm.png) | ![Do Nothing at Gannon 02:06Z](docs/assets/02_gannon_hero_0206Z_donothing.png) |

| Naive Placement KCL Trap (`K3` Non-Transformer Buses `16, 18, 21`) |
| :---: |
| ![Naive Placement KCL Trap](docs/assets/04_naive_kcl_trap.png) |

### Key Publication Figures

![Figure 1 — The Quiet-Minute Trap: Regime & Tail Coverage Collapse](docs/figures/fig1_quiet_minute_trap.png)

![Figure 3 — May 2024 Gannon G5 Closed-Loop Case Study](docs/figures/fig3_gannon_closed_loop.png)

All 6 figures (300 DPI PNG + vector SVG) live under [`docs/figures/`](docs/figures/).

---

## Headline Results (Strictly Side-by-Side — Never Merged)

**Preregistration timing.** The recorded GitHub push preceded the first secondary NCEI download by 82 seconds. The [earliest confirmed Bitcoin timestamp](docs/RELEASE_READINESS.md#publication-order) came 22 minutes 21 seconds after the download, so the receipt alone cannot establish that ordering.

Values below summarize the [master results](docs/RESULTS_TABLES.md) and [secondary evaluation](docs/SECONDARY_EVAL_v1.2.0.md).

| Metric | Locked `v1.1.4` Primary Test (`CDAWeb`) | Pre-Registered `v1.2.0` Secondary (`NCEI DSCOVR`) |
| --- | ---: | ---: |
| Storm Events (`PASS / FAIL`) | `14 / 14` (of `28`) | `7 / 7` (of `14`) |
| Valid Rows (`H=30` / `H=60`) | `23,462` / `23,288` | `22,517` / `22,316` |
| Tail Rows `Y ≥ 2.086 V/km` (`H=30` / `H=60`) | `558` (`2` storms) / `801` (`2` storms) | `40` (`1` storm) / `69` (`1` storm) |
| **Mondrian LogCQR q95** Marginal Coverage (`H=30` / `H=60`) | `95.27%` / `95.28%` | `96.17%` / `96.28%` |
| **Mondrian LogCQR q95** `R2` Storm Coverage (`H=30` / `H=60`) | `94.27%` / `95.75%` | `74.29%` / `90.57%` |
| **Mondrian LogCQR q95** Tail Coverage (`H=30` / `H=60`) | `78.32%` / `78.90%` | `15.00%` / `10.14%` |
| Marginal LogCQR q95 Tail Coverage (ablation, `H=30` / `H=60`) | `42.47%` / `43.45%` | `10.00%` / `8.70%` |
| Closed-Loop `DST0429` (`T3`, `3.848 V/km`, `k=1.18, s=F, nh=5`) | `105.75 → 59.40 A/ph`, `2 → 0` min `<0.92 p.u.` | — |
| Closed-Loop `DST0432` (`T3`, `3.848 V/km`, `k=1.18, s=F, nh=5`) | — | `87.78 → 42.35 A/ph`, `1 → 0` min `<0.92 p.u.` |

**Phase 7B.1 Physics Realism (`DST0429` May 2024 Gannon):**
- Under the converged `256`-tap **NERC TPL-007-4 Quebec 1D** reference earth, peak `|E|` is `1.496 V/km` (`ratio = 0.1924×` vs. uniform `1e-4 S/m` peak `7.776 V/km`, `r(|E|) = 0.9496`), and `case24_ieee_rts` does **not** reach danger thresholds (`Do Nothing` peaks at `20.30 A/ph`, `V_min = 0.946110 p.u.` at `k=1.18`).
- Uniform `1e-4 S/m` represents a **`5.197×` resistive worst-case stress scenario** relative to Quebec 1D (`75 A/ph` at `3.695×`, `V_min < 0.92 p.u.` at `4.582×` at `k_ref=1.18, split=F`).
- Illustrative generic LPT thermal delta (`DST0429 T3`, `3.848 V/km`, assumed `slope=0.75 °C/(A/ph), τ=5.0 min`): `Δ Peak Θ_H = -17.31 °C` (Solhelm − Do Nothing); Naive `K3` (`2.086 V/km`): `+0.67 °C`.

---

## Documentation Index

- [`docs/STORM_PROTOCOL.md`](docs/STORM_PROTOCOL.md) — Protocol locks (`v1.1.0`–`v1.1.6`)
- [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) — Mathematical & physics specification
- [`docs/PREREG_v1.2.0.md`](docs/PREREG_v1.2.0.md) (+ [`.ots`](docs/PREREG_v1.2.0.md.ots) OpenTimestamps proof) — Pre-registration for Secondary Evaluation `v1.2.0`
- [`docs/SECONDARY_EVAL_v1.2.0.md`](docs/SECONDARY_EVAL_v1.2.0.md) — Bridge Check & `v1.2.0` Secondary Evaluation report
- [`docs/PHYSICS_REALISM.md`](docs/PHYSICS_REALISM.md) — Phase 7B.1 layered-earth, geology threshold & delta-only thermal report
- [`docs/RESULTS_TABLES.md`](docs/RESULTS_TABLES.md) — Auto-generated Master Results Pack (plus LaTeX fragments in [`docs/tables/`](docs/tables/))

---

## Quickstart

### Environment Setup (Python 3.12)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### Verify Inputs and Reproduce Figures, Tables & Reports

A public clone includes the reports. Regeneration and data-dependent tests require the private local artifact cache, including model files, calibration scores, derived products and licensed telemetry. See [input requirements](docs/RELEASE_READINESS.md). Verification alone leaves the reports unchanged.

```powershell
python scripts/reproduce.py --verify-only
python scripts/reproduce.py   # rewrites generated files under docs/
```

The full run checks 95 locked artifacts and four additional report inputs, then regenerates all six figures, the master results, six LaTeX tables, the secondary evaluation and the v2 physics report. The locked models and evaluation artifacts stay unchanged.

### Run the Test Suite

```powershell
python -m pytest -v           # or: make test
```

### Launch the Read-Only Storm Replay Dashboard

```powershell
streamlit run app/dashboard.py
```

Launches locally on `http://127.0.0.1:8501` with 4 preset storm stories, availability-constrained selectors, synchronized playback, the schematic `case24_ieee_rts` network map, and a SHA-256 provenance drawer.

---

## Known `pandapower` Deprecation Warnings

Running `pytest -v` on `pandapower 3.3.3` with the built-in `case24_ieee_rts` network emits 608 `DeprecationWarning` instances from `pandapower/build_branch.py` (`tap_dependency_table is missing in net...`). Neither site affects results because no transformer uses spline characteristics; both fall back directly to fixed `vk_percent` / `vkr_percent` values.

---

## Data Sources, Licensing & Acknowledgments

- **Code License:** [MIT License](LICENSE) © 2026 Aarush Mahajan.
- **SuperMAG (Gjerloev 2012):** Ground magnetometer data from station `OTT` are used under the SuperMAG Rules of the Road. **Raw SuperMAG data are not redistributed in this repository.** Acknowledge SuperMAG and cite: Gjerloev, J. W. (2012), *The SuperMAG data processing technique*, J. Geophys. Res., 117, A09213, doi:10.1029/2012JA017683.
- **WDC for Geomagnetism, Kyoto (`Dst` Index):** Hourly `Dst` index data are provided by the World Data Center for Geomagnetism, Kyoto, for **non-commercial research use**. **Raw WDC Kyoto CSV files are not redistributed in this repository**; users must obtain them directly from WDC Kyoto. Cite: Nose, M., Iyemori, T., Sugiura, M., & Kamei, T. (2015), *Geomagnetic Dst index*, doi:10.17593/14515-74000, and thank the contributing observatories (Hermanus, Kakioka, Honolulu, and San Juan).
- **NASA CDAWeb:** Level-2 solar-wind magnetic and plasma data (`AC_H0_MFI`, `AC_H0_SWE`, `WI_H0_MFI`, `WI_H1_SWE`, `WI_OR_PRE`, `DSCOVR_H0_MAG`, `DSCOVR_H1_FC`).
- **NOAA NCEI Space Weather Archive:** Operational DSCOVR `f1m`/`m1m` 1-minute data used in Secondary Evaluation `v1.2.0` (`https://archive.data.noaa.gov/satellite-spaceweather`).
- **NERC TPL-007-4 Attachment 1 Table 4:** Reference Quebec 1D layered-earth resistivity model used for Phase 7B.1 sensitivity checks.
