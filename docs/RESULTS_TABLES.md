# Solhelm — Master Results Tables (Auto-Generated)

> **Provenance:** Generated programmatically by `scripts/generate_results_tables.py` from SHA-256 verified JSON artifacts under `data/raw/`. Zero hand-typed metrics. `v1.1.4` Primary Test and `v1.2.0` Secondary Evaluation are kept strictly **side-by-side** (never merged). Provisional Holdout (`DST0445`–`DST0447`) remains sealed.

## Table 1 — Training 5-Fold Group CV (`H=30`, `1998–2002`)

> **Tables 1 and 2.** Historical folds separate event IDs but do not consistently separate padded windows by 72 hours. See the [split audit](RELEASE_READINESS.md).

- **Storms / Rows:** `48` storms, `140204` rows (`n_high_act>=1.0 = 5281`, `n_tail>=2.086 = 1365`), `5` folds.
- **Raw quantile crossings before monotonic repair:** `25508` rows (`18.19%`).

| Quantile | LGBM Pinball (All) | Pers. Pinball (All) | LGBM Pinball (≥1.0) | Pers. Pinball (≥1.0) | LGBM Cov (All) | LGBM Cov (≥2.086) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q50 | 0.0419 | 0.0665 | 0.3928 | 0.6110 | — | — |
| q90 | 0.0348 | 0.1180 | 0.4556 | 1.0888 | 83.96% | 24.03% |
| q95 | 0.0267 | 0.1244 | 0.3914 | 1.1485 | 89.77% | 32.38% |

## Table 2 — Calibration 5-Fold Cross-Calibration (`2003–2016`, `40` PASS Storms) & Locked Offsets

- **Locked Mondrian Log-Space CQR `q95` (`stride=1`) offsets:**
  - `H=30`: `R0 = +0.014081`, `R1 = +0.042880`, `R2 = +0.302186` (`n_valid = 101847`, `n_tail = 1299`).
  - `H=60`: `R0 = +0.027217`, `R1 = +0.029967`, `R2 = +0.282448` (`n_valid = 100800`, `n_tail = 1930`).

| Horizon | Policy | Marginal % | R0 Quiet % | R1 Elevated % | R2 Storm % | Tail ≥2.086 % | n_inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H=30 | Raw q95 | 91.90% | 92.11% | 93.43% | 82.72% | 28.79% | 0 |
| H=30 | Marginal LogCQR q95 | 95.00% | 95.91% | 94.37% | 83.82% | 31.10% | 0 |
| H=30 | Mondrian LogCQR q90 | 89.89% | 89.99% | 90.04% | 87.71% | 41.88% | 0 |
| H=30 | Mondrian LogCQR q95 | 94.93% | 94.99% | 95.01% | 93.68% | 64.67% | 0 |
| H=30 | Mondrian+ACI q95 (γ=0.02) | 90.23% | 90.15% | 90.52% | 90.30% | 57.43% | 0 |
| H=60 | Raw q95 | 91.58% | 91.58% | 93.31% | 85.40% | 41.61% | 0 |
| H=60 | Marginal LogCQR q95 | 95.01% | 95.73% | 95.32% | 87.05% | 46.63% | 0 |
| H=60 | Mondrian LogCQR q90 | 89.73% | 89.95% | 89.88% | 87.14% | 46.63% | 0 |
| H=60 | Mondrian LogCQR q95 | 94.95% | 95.05% | 94.86% | 94.36% | 72.80% | 0 |
| H=60 | Mondrian+ACI q95 (γ=0.02) | 87.70% | 87.46% | 87.54% | 90.51% | 61.40% | 0 |

## Table 3 — Locked `v1.1.4` Primary Test (`14 PASS / 14 FAIL` of `28`)

- **First Test download UTC:** `2026-12-23T13:12:15Z` | **H=30 valid rows:** `23462` (`n_tail = 558` across `2` storms) | **H=60 valid rows:** `23288` (`n_tail = 801`).

### Table 3a — Coverage

| Horizon | Policy | Marginal % | R0 Quiet % | R1 Elevated % | R2 Storm % | Tail ≥2.086 % | n_inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H=30 | Raw q90 | 87.64% | 88.92% | 87.89% | 69.62% | 27.60% | 0 |
| H=30 | Raw q95 | 92.00% | 93.14% | 91.90% | 77.10% | 38.71% | 0 |
| H=30 | Marginal LogCQR q95 | 94.99% | 96.74% | 92.90% | 78.78% | 42.47% | 0 |
| H=30 | Mondrian LogCQR q90 | 91.13% | 91.82% | 89.79% | 86.64% | 60.39% | 0 |
| H=30 | Mondrian LogCQR q95 (PRIM) | 95.27% | 95.85% | 93.32% | 94.27% | 78.32% | 0 |
| H=30 | Mondrian+ACI q95 (γ=0.02) | 90.71% | 91.06% | 89.09% | 91.60% | 72.94% | 0 |
| H=60 | Raw q90 | 86.48% | 88.40% | 86.20% | 67.94% | 32.21% | 0 |
| H=60 | Raw q95 | 91.92% | 93.81% | 91.53% | 74.03% | 38.70% | 0 |
| H=60 | Marginal LogCQR q95 | 94.49% | 96.84% | 92.69% | 77.02% | 43.45% | 0 |
| H=60 | Mondrian LogCQR q90 | 90.95% | 92.43% | 88.11% | 86.03% | 60.80% | 0 |
| H=60 | Mondrian LogCQR q95 (PRIM) | 95.28% | 96.23% | 92.47% | 95.75% | 78.90% | 0 |
| H=60 | Mondrian+ACI q95 (γ=0.02) | 88.95% | 90.06% | 85.87% | 88.76% | 67.67% | 0 |

### Table 3b — Operational Scoreboard (`H=30`, `D_min = 15 min`)

| Tier (V/km) | Policy | Miss ep/tot | Miss min/tot | FA ep/tot alert | Duty % |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2.086 | Do Nothing | 14/14 | 558/558 | 0/0 | 0.00% |
| 2.086 | Naive \|E\| >= 0.5x* | 0/14 | 148/558 | 19/46 | 3.30% |
| 2.086 | Naive q50 >= 0.5x* | 0/14 | 48/558 | 19/24 | 6.02% |
| 2.086 | Raw LGB q95 | 0/14 | 53/558 | 13/18 | 4.56% |
| 2.086 | Marginal LogCQR q95 | 0/14 | 52/558 | 14/20 | 4.77% |
| 2.086 | Mondrian LogCQR q95 (PRIM) | 0/14 | 46/558 | 15/18 | 6.18% |
| 2.086 | Mondrian+ACI q95 (g=0.02) | 0/14 | 49/558 | 21/25 | 6.38% |
| 3.848 | Do Nothing | 5/5 | 170/170 | 0/0 | 0.00% |
| 3.848 | Naive \|E\| >= 0.5x* | 0/5 | 61/170 | 14/22 | 1.45% |
| 3.848 | Naive q50 >= 0.5x* | 0/5 | 5/170 | 19/24 | 3.06% |
| 3.848 | Raw LGB q95 | 0/5 | 84/170 | 9/15 | 1.04% |
| 3.848 | Marginal LogCQR q95 | 0/5 | 58/170 | 11/19 | 1.39% |
| 3.848 | Mondrian LogCQR q95 (PRIM) | 0/5 | 1/170 | 13/17 | 3.72% |
| 3.848 | Mondrian+ACI q95 (g=0.02) | 0/5 | 3/170 | 17/21 | 3.14% |
| 4.300 | Do Nothing | 5/5 | 131/131 | 0/0 | 0.00% |
| 4.300 | Naive \|E\| >= 0.5x* | 0/5 | 57/131 | 13/19 | 1.24% |
| 4.300 | Naive q50 >= 0.5x* | 0/5 | 22/131 | 15/22 | 2.32% |
| 4.300 | Raw LGB q95 | 4/5 | 126/131 | 3/4 | 0.26% |
| 4.300 | Marginal LogCQR q95 | 4/5 | 116/131 | 3/4 | 0.28% |
| 4.300 | Mondrian LogCQR q95 (PRIM) | 0/5 | 7/131 | 14/19 | 2.96% |
| 4.300 | Mondrian+ACI q95 (g=0.02) | 0/5 | 6/131 | 17/22 | 2.59% |
| 5.400 | Do Nothing | 1/1 | 29/29 | 0/0 | 0.00% |
| 5.400 | Naive \|E\| >= 0.5x* | 0/1 | 28/29 | 11/12 | 0.78% |
| 5.400 | Naive q50 >= 0.5x* | 0/1 | 15/29 | 9/11 | 0.87% |
| 5.400 | Raw LGB q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 5.400 | Marginal LogCQR q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 5.400 | Mondrian LogCQR q95 (PRIM) | 0/1 | 3/29 | 17/19 | 1.39% |
| 5.400 | Mondrian+ACI q95 (g=0.02) | 1/1 | 29/29 | 10/10 | 1.07% |
| 6.258 | Do Nothing | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.258 | Naive \|E\| >= 0.5x* | 0/1 | 28/29 | 8/9 | 0.58% |
| 6.258 | Naive q50 >= 0.5x* | 0/1 | 27/29 | 3/4 | 0.26% |
| 6.258 | Raw LGB q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.258 | Marginal LogCQR q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.258 | Mondrian LogCQR q95 (PRIM) | 1/1 | 29/29 | 3/3 | 0.19% |
| 6.258 | Mondrian+ACI q95 (g=0.02) | 1/1 | 29/29 | 8/8 | 0.69% |
| 6.900 | Do Nothing | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.900 | Naive \|E\| >= 0.5x* | 0/1 | 28/29 | 8/9 | 0.58% |
| 6.900 | Naive q50 >= 0.5x* | 0/1 | 28/29 | 0/1 | 0.06% |
| 6.900 | Raw LGB q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.900 | Marginal LogCQR q95 | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.900 | Mondrian LogCQR q95 (PRIM) | 1/1 | 29/29 | 0/0 | 0.00% |
| 6.900 | Mondrian+ACI q95 (g=0.02) | 1/1 | 29/29 | 5/5 | 0.46% |

## Table 4 — Exact `GridEnv` Counterfactuals & Phase 5A.2 Closed-Loop `_nh5` Ledger (`DST0429`, `k=1.18, split=F`)

- **Unblocked `DST0429` (`k=1.18, split=F`):** `E(0.92) = 4.3 V/km`, `V_min = 0.914092 p.u.`, `2` min `< 0.92 p.u.`, `0` non-converged steps. Solver: `nr`, `max_iteration=100`, warm-start, `recycle=False`, `nan_hold_min=5`.

| Fleet | Thr (V/km) | Policy | Peak \|I_eff\| | ≥75A | V_min (p.u.) | <0.92 | Sw (old→new) | Duty % | FA sw |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K3 | 2.086 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| K3 | 2.086 | Naive \|E\| 0.5× | 107.53 | 8 | 0.914140 | 2 | 48→44 | 13.90% | 12 |
| K3 | 2.086 | Marginal q95 | 107.53 | 8 | 0.914140 | 2 | 54→13 | 20.05% | 6 |
| K3 | 2.086 | Solhelm Mond95 | 107.53 | 8 | 0.914140 | 2 | 63→14 | 23.55% | 9 |
| T2 | 2.086 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| T2 | 2.086 | Naive \|E\| 0.5× | 81.69 | 1 | 0.940293 | 0 | 48→44 | 13.90% | 12 |
| T2 | 2.086 | Marginal q95 | 81.69 | 1 | 0.939794 | 0 | 54→13 | 20.05% | 6 |
| T2 | 2.086 | Solhelm Mond95 | 81.69 | 1 | 0.939800 | 0 | 63→14 | 23.55% | 9 |
| T3 | 2.086 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| T3 | 2.086 | Naive \|E\| 0.5× | 26.28 | 0 | 0.942512 | 0 | 48→44 | 13.90% | 12 |
| T3 | 2.086 | Marginal q95 | 33.63 | 0 | 0.939794 | 0 | 54→13 | 20.05% | 6 |
| T3 | 2.086 | Solhelm Mond95 | 33.63 | 0 | 0.939800 | 0 | 63→14 | 23.55% | 9 |
| T2 | 3.848 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| T2 | 3.848 | Naive \|E\| 0.5× | 81.69 | 1 | 0.928068 | 0 | 22→22 | 6.37% | 13 |
| T2 | 3.848 | Marginal q95 | 81.69 | 2 | 0.922006 | 0 | 22→21 | 6.48% | 12 |
| T2 | 3.848 | Solhelm Mond95 | 81.69 | 1 | 0.932553 | 0 | 45→16 | 17.29% | 11 |
| T3 | 3.848 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| T3 | 3.848 | Naive \|E\| 0.5× | 72.95 | 0 | 0.928068 | 0 | 22→22 | 6.37% | 13 |
| T3 | 3.848 | Marginal q95 | 78.02 | 1 | 0.922006 | 0 | 22→21 | 6.48% | 12 |
| T3 | 3.848 | Solhelm Mond95 | 59.40 | 0 | 0.932553 | 0 | 45→16 | 17.29% | 11 |
| T3 | 4.300 | Do Nothing | 105.75 | 8 | 0.914092 | 2 | 0→0 | 0.00% | 0 |
| T3 | 4.300 | Naive \|E\| 0.5× | 72.95 | 0 | 0.928068 | 0 | 19→19 | 5.48% | 12 |
| T3 | 4.300 | Marginal q95 | 105.75 | 8 | 0.914092 | 2 | 4→4 | 1.19% | 3 |
| T3 | 4.300 | Solhelm Mond95 | 59.40 | 0 | 0.932553 | 0 | 41→22 | 14.71% | 16 |

## Table 5 — Pre-Registered `v1.2.0` Secondary Evaluation (`7 PASS / 7 FAIL`, Side-by-Side with `v1.1.4`)

- **Prereg commit:** `c8612db` (pushed `2026-12-23T21:33:23Z`). **Never merged** with locked `v1.1.4`.
- **Bridge Check:** Group A (`n=3`) `med Δv_sw = 9.21 km/s`, `med ΔBz = -0.036 nT` (**NO MATERIAL SHIFT**); Group B (`n=11`) `med Δv_sw = 1.23 km/s`, `med ΔBz = 0.010 nT` (**NO MATERIAL SHIFT**).
- **DST0432 Tier 1 (`3.848 V/km`, `T3, k=1.18, split=F, nan_hold=5`):** Do Nothing / Marginal `87.78 A/ph` vs. Solhelm `42.35 A/ph` (`1` switch, `0.37%` duty).

| Horizon | Metric | v1.2.0 Secondary (NCEI) | v1.1.4 Primary (locked) |
| --- | --- | ---: | ---: |
| H=30 | Valid rows / storms | 22517 / 7 | 23462 / 14 |
| H=30 | Tail rows (Y ≥ 2.086) / storms | 40 / 1 | 558 / 2 |
| H=30 | Mondrian q95 Marginal % | 96.17% | 95.27% |
| H=30 | Mondrian q95 R2 Storm % | 74.29% | 94.27% |
| H=30 | Mondrian q95 Tail ≥2.086 % | 15.00% | 78.32% |
| H=30 | Marginal LogCQR q95 Tail % | 10.00% | 42.47% |
| H=60 | Valid rows / storms | 22316 / 7 | 23288 / 14 |
| H=60 | Tail rows (Y ≥ 2.086) / storms | 69 / 1 | 801 / 2 |
| H=60 | Mondrian q95 Marginal % | 96.28% | 95.28% |
| H=60 | Mondrian q95 R2 Storm % | 90.57% | 95.75% |
| H=60 | Mondrian q95 Tail ≥2.086 % | 10.14% | 78.90% |
| H=60 | Marginal LogCQR q95 Tail % | 8.70% | 43.45% |

## Table 6 — Phase 7B.1 Physics Realism (256-Tap Quebec 1D & Delta-Only Thermal Sensitivity)

- **Headline:** Uniform `1e-4 S/m` sits at `5.197×` NERC Quebec 1D (`7.776` vs. `1.496 V/km` on `DST0429`). At `k_ref=1.18, split=F`, thresholds relative to Quebec 1D are `1.232×` (`25 A/ph`), `3.695×` (`75 A/ph`), and `4.582×` (`V_min < 0.92 p.u.`).

### Table 6a — Converged `256`-Tap Quebec 1D vs. Uniform `1e-4 S/m`

| Event | Dst (nT) | Uniform \|E\| (V/km) | Quebec 1D 256-tap (V/km) | Ratio (Q1D/Unif) | r(\|E\|) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DST0429 | -406 | 7.776 | 1.496 | 0.1924 | 0.9496 |
| DST0432 | -188 | 4.144 | 0.779 | 0.1880 | 0.9425 |
| DST0321 | -205 | 9.021 | 1.583 | 0.1755 | 0.9427 |

### Table 6b — Illustrative Thermal Model (Delta Only, Assumed Parameter Sweep)

> Illustrative generic Large Power Transformer (LPT) thermal model using an ASSUMED parameter sweep (slopes 0.45/0.75/1.05 degC/(A/ph), tau 2.5/5.0/10.0 min, T_base 80/95/110 degC). Not OEM curves or site-specific utility warranties.

| Case | T_base | Δ Peak Θ_H (°C) | Saved min ≥140°C | Δ Excess Aging (hr) |
| --- | ---: | ---: | ---: | ---: |
| DST0429_T3_3.848 | 80C | -17.31 | 0 | -2.4866 |
| DST0429_T3_3.848 | 95C | -17.31 | 0 | -11.2675 |
| DST0429_T3_3.848 | 110C | -17.31 | 34 | -45.7118 |
| DST0429_T3_4.300 | 80C | -17.31 | 0 | -2.3464 |
| DST0429_T3_4.300 | 95C | -17.31 | 0 | -10.5811 |
| DST0429_T3_4.300 | 110C | -17.31 | 34 | -42.7431 |
| DST0429_K3_2.086 | 80C | +0.67 | 0 | +0.1299 |
| DST0429_K3_2.086 | 95C | +0.67 | 0 | +0.5501 |
| DST0429_K3_2.086 | 110C | +0.67 | -1 | +2.1020 |
| DST0432_T3_3.848 | 80C | -21.25 | 0 | -0.1363 |
| DST0432_T3_3.848 | 95C | -21.25 | 0 | -0.6052 |
| DST0432_T3_3.848 | 110C | -21.25 | 3 | -2.4056 |
