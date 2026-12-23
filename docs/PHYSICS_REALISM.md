# Solhelm — Physics Realism Pack (Phase 7B)

> **Caveats:** All grid counterfactuals run on the synthetic `case24_ieee_rts` test network. The hot-spot thermal model is an **illustrative generic LPT parameterization using an assumed parameter sweep** (not proprietary OEM curves or site-specific utility warranties). Layered-earth checks apply the **same frozen uniform-earth switching schedule under different ground physics**; forecasts and thresholds are never re-thresholded with layered-earth `|E|`.

## 1. 1D Layered Quebec Earth Sensitivity (Wait Recursion)

- **Source model:** NERC TPL-007-4 Attachment 1, Table 4 — Reference Earth Model (Quebec) (Fernberg 2012 / NERC TPL-007-4).
- **Uniform `10,000 ohm-m` reduction max relative error:** `8.057e-16`.

| Event | Dst (nT) | Uniform Peak \|E\| (UTC) | Quebec 1D Peak \|E\| (UTC) | Ratio (Q1D/Unif) | Pearson r(\|E\|) | r(E_N) | r(E_E) | r(FIR vs FFT) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `DST0429` | `-406` | `7.776` (`2024-05-11T02:06:00Z`) | `1.493` (`2024-05-11T02:06:00Z`) | `0.1920` | `0.9498` | `0.9354` | `0.9042` | `0.9425` |
| `DST0432` | `-188` | `4.144` (`2024-08-12T06:19:00Z`) | `0.778` (`2024-08-12T06:19:00Z`) | `0.1877` | `0.9426` | `0.9203` | `0.9089` | `0.9569` |
| `DST0321` | `-205` | `9.021` (`1998-05-04T04:16:00Z`) | `1.583` (`1998-05-04T04:16:00Z`) | `0.1754` | `0.9431` | `0.8911` | `0.8974` | `0.9302` |

### Same Frozen Switching Schedule Under Quebec 1D Ground Physics (`peak |I_eff|` and `V_min`)

| Event | `k_ref` | Schedule | Do Nothing Peak \|I_eff\| | Do Nothing `V_min` | Solhelm Peak \|I_eff\| | Solhelm `V_min` | NC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `DST0429` | `1.00` | v1.1.4/v1.1.6 frozen DST0429 T3 3.848 V/km (uniform-earth) schedule | `20.29` | `0.946965` | `0.00` | `0.951676` | `0` |
| `DST0429` | `1.18` | v1.1.4/v1.1.6 frozen DST0429 T3 3.848 V/km (uniform-earth) schedule | `20.29` | `0.946116` | `0.00` | `0.951676` | `0` |
| `DST0432` | `1.00` | v1.2.0 frozen DST0432 T3 3.848 V/km (uniform-earth) schedule | `15.94` | `0.946643` | `8.04` | `0.949398` | `0` |
| `DST0432` | `1.18` | v1.2.0 frozen DST0432 T3 3.848 V/km (uniform-earth) schedule | `15.94` | `0.945735` | `8.04` | `0.948988` | `0` |

## 2. Illustrative Transformer Hot-Spot Thermal & Aging Model (Assumed Parameter Sweep)

> Illustrative generic Large Power Transformer (LPT) thermal model using an ASSUMED parameter sweep (slopes 0.45/0.75/1.05 degC/(A/ph), tau 2.5/5.0/10.0 min, T_base 80/95/110 degC). Not OEM curves or site-specific utility warranties.

### Relative Results First: Solhelm vs Do Nothing (Central `slope=0.75 °C/(A/ph)`, `tau=5.0 min`)

| Case | `T_base` | Δ Peak `Θ_H` (°C) | Saved min ≥140°C | Saved min ≥180°C | Saved min ≥200°C | Δ Excess Aging (hr) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DST0429_T3_3.848` | `80C` | `-17.31` | `0` | `0` | `0` | `-2.4866` |
| `DST0429_T3_3.848` | `95C` | `-17.31` | `0` | `0` | `0` | `-11.2675` |
| `DST0429_T3_3.848` | `110C` | `-17.31` | `34` | `0` | `0` | `-45.7118` |
| `DST0429_T3_4.300` | `80C` | `-17.31` | `0` | `0` | `0` | `-2.3464` |
| `DST0429_T3_4.300` | `95C` | `-17.31` | `0` | `0` | `0` | `-10.5811` |
| `DST0429_T3_4.300` | `110C` | `-17.31` | `34` | `0` | `0` | `-42.7431` |
| `DST0429_K3_2.086` | `80C` | `+0.67` | `0` | `0` | `0` | `+0.1299` |
| `DST0429_K3_2.086` | `95C` | `+0.67` | `0` | `0` | `0` | `+0.5501` |
| `DST0429_K3_2.086` | `110C` | `+0.67` | `-1` | `0` | `0` | `+2.1020` |
| `DST0432_T3_3.848` | `80C` | `-21.25` | `0` | `0` | `0` | `-0.1363` |
| `DST0432_T3_3.848` | `95C` | `-21.25` | `0` | `0` | `0` | `-0.6052` |
| `DST0432_T3_3.848` | `110C` | `-21.25` | `3` | `0` | `0` | `-2.4056` |

### Absolute Policy Results Under Assumption (`slope=0.75 °C/(A/ph)`, `tau=5.0 min`, `T_base=95 °C`)

| Case | Policy | Peak `Θ_H` (°C) | min ≥140°C | min ≥180°C | min ≥200°C | EqLoL (hr) | Excess Aging (hr) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DST0429_T3_3.848` | `do_nothing` | `135.05` | `0` | `0` | `0` | `32.8148` | `14.3756` |
| `DST0429_T3_3.848` | `naive_e_05x` | `117.91` | `0` | `0` | `0` | `23.6943` | `5.2550` |
| `DST0429_T3_3.848` | `marginal_q95` | `127.94` | `0` | `0` | `0` | `25.6257` | `7.1865` |
| `DST0429_T3_3.848` | `solhelm_mond95` | `117.74` | `0` | `0` | `0` | `21.5473` | `3.1081` |
| `DST0429_T3_4.300` | `do_nothing` | `135.05` | `0` | `0` | `0` | `32.8148` | `14.3756` |
| `DST0429_T3_4.300` | `naive_e_05x` | `118.22` | `0` | `0` | `0` | `24.2168` | `5.7775` |
| `DST0429_T3_4.300` | `marginal_q95` | `135.05` | `0` | `0` | `0` | `31.8407` | `13.4015` |
| `DST0429_T3_4.300` | `solhelm_mond95` | `117.74` | `0` | `0` | `0` | `22.2337` | `3.7945` |
| `DST0429_K3_2.086` | `do_nothing` | `135.05` | `0` | `0` | `0` | `32.8148` | `14.3756` |
| `DST0429_K3_2.086` | `naive_e_05x` | `135.72` | `0` | `0` | `0` | `33.3238` | `14.8845` |
| `DST0429_K3_2.086` | `marginal_q95` | `135.72` | `0` | `0` | `0` | `33.3530` | `14.9138` |
| `DST0429_K3_2.086` | `solhelm_mond95` | `135.72` | `0` | `0` | `0` | `33.3650` | `14.9257` |
| `DST0432_T3_3.848` | `do_nothing` | `128.77` | `0` | `0` | `0` | `15.8379` | `2.2617` |
| `DST0432_T3_3.848` | `marginal_q95` | `128.77` | `0` | `0` | `0` | `15.8379` | `2.2617` |
| `DST0432_T3_3.848` | `solhelm_mond95` | `107.52` | `0` | `0` | `0` | `15.2326` | `1.6565` |

## 3. Read-Only Diagnostic: `DST0432` Tail Undercoverage (`H=30` & `H=60`)

- **Observed peak `|E|`:** `4.144 V/km` at `2024-08-12T06:19:00Z`.

| Horizon | Tail Rows (`Y ≥ 2.086`) | Covered | Tail Coverage % | First `u95_mond ≥ 2.086` | First `u95_mond ≥ 3.848` | Lead v2 at `2.086` (min) | Lead v2 at `3.848` (min) | Relation at `3.848` |
| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `h30` | `40` | `6` | `15.00%` | `2024-08-12T06:10:00Z` | `2024-08-12T06:17:00Z` | `n/a` | `n/a` | `missed` |
| `h60` | `69` | `7` | `10.14%` | `2024-08-12T03:11:00Z` | `2024-08-12T06:18:00Z` | `n/a` | `n/a` | `missed` |
