# Solhelm — Physics Realism Pack (Phase 7B.1)

> **Headline finding:** Under the NERC TPL-007-4 Quebec 1D reference earth (`peak |E| = 1.496 V/km` during May 2024 Gannon `DST0429`), the synthetic `case24_ieee_rts` grid **does not reach danger thresholds** (`Do Nothing` peaks at `20.30 A/ph` and `V_min = 0.946110 p.u.` at `k=1.18`). The earlier `105.75 A/ph` and `<0.92 p.u.` results are a **resistive worst-case (`uniform 1e-4 S/m`, `5.20×` Quebec 1D) stress scenario**.

## 1. FIR Convergence (`64, 256, 1024, 4096` Taps vs. Matched-`dB/dt` FFT)

- **Selected Quebec 1D length:** `256 taps` (shortest length where peak |E| changes < 1% and r(FIR vs FFT same dB/dt) > 0.995 across all 3 storms). Locked uniform pipeline unchanged.

| Model | Event | Taps | Peak \|E\| (V/km) | Δ Peak % | `r(FIR vs FFT)` |
| --- | --- | ---: | ---: | ---: | ---: |
| `quebec_1d` | `DST0429` | `64` | `1.4899` | `n/a` | `0.995814` |
| `quebec_1d` | `DST0429` | `256` | `1.4963` | `0.42` | `0.995957` |
| `quebec_1d` | `DST0429` | `1024` | `1.4934` | `0.19` | `0.996024` |
| `quebec_1d` | `DST0429` | `4096` | `1.4934` | `0.00` | `0.996048` |
| `quebec_1d` | `DST0432` | `64` | `0.7797` | `n/a` | `0.997160` |
| `quebec_1d` | `DST0432` | `256` | `0.7790` | `0.08` | `0.997414` |
| `quebec_1d` | `DST0432` | `1024` | `0.7791` | `0.01` | `0.997478` |
| `quebec_1d` | `DST0432` | `4096` | `0.7791` | `0.01` | `0.997511` |
| `quebec_1d` | `DST0321` | `64` | `1.5825` | `n/a` | `0.996989` |
| `quebec_1d` | `DST0321` | `256` | `1.5829` | `0.02` | `0.997119` |
| `quebec_1d` | `DST0321` | `1024` | `1.5829` | `0.00` | `0.997158` |
| `quebec_1d` | `DST0321` | `4096` | `1.5826` | `0.02` | `0.997175` |
| `uniform_1e-4` | `DST0429` | `64` | `7.7764` | `n/a` | `0.960315` |
| `uniform_1e-4` | `DST0429` | `256` | `8.1578` | `4.91` | `0.972753` |
| `uniform_1e-4` | `DST0429` | `1024` | `7.9795` | `2.19` | `0.978405` |
| `uniform_1e-4` | `DST0429` | `4096` | `7.9792` | `0.00` | `0.980292` |
| `uniform_1e-4` | `DST0432` | `64` | `4.1437` | `n/a` | `0.961096` |
| `uniform_1e-4` | `DST0432` | `256` | `4.1619` | `0.44` | `0.973055` |
| `uniform_1e-4` | `DST0432` | `1024` | `4.1694` | `0.18` | `0.980673` |
| `uniform_1e-4` | `DST0432` | `4096` | `4.1675` | `0.04` | `0.983740` |
| `uniform_1e-4` | `DST0321` | `64` | `9.0207` | `n/a` | `0.971553` |
| `uniform_1e-4` | `DST0321` | `256` | `9.0484` | `0.31` | `0.978629` |
| `uniform_1e-4` | `DST0321` | `1024` | `9.0430` | `0.06` | `0.981761` |
| `uniform_1e-4` | `DST0321` | `4096` | `9.0249` | `0.20` | `0.983836` |

## 2. Quebec 1D (`256` taps) vs. Uniform `1e-4 S/m`

| Event | Dst (nT) | Uniform Peak \|E\| (UTC) | Quebec 1D Peak \|E\| (UTC) | Ratio (Q1D/Unif) | `r(\|E\|)` |
| --- | ---: | --- | --- | ---: | ---: |
| `DST0429` | `-406` | `7.776` (`2024-05-11T02:06:00Z`) | `1.496` (`2024-05-11T02:06:00Z`) | `0.1924` | `0.9496` |
| `DST0432` | `-188` | `4.144` (`2024-08-12T06:19:00Z`) | `0.779` (`2024-08-12T06:19:00Z`) | `0.1880` | `0.9425` |
| `DST0321` | `-205` | `9.021` (`1998-05-04T04:16:00Z`) | `1.583` (`1998-05-04T04:16:00Z`) | `0.1755` | `0.9427` |

### Same Frozen Schedule Under Quebec 1D Ground Physics (`DST0429`)

- **Why `0.00 A/ph` appeared in `01:30–03:00Z`:** No bug. The uniform 59.40 A/ph peak occurred at 2024-05-12T04:33:00Z when Solhelm was DISARMED. Inside the 2024-05-11T01:30-03:00Z peak window, Solhelm T3 was ARMED on 91/91 minutes, blocking all 3 HV transformer buses to y_floor_S=1e-9 S (~2.6e-7 A/ph uniform, ~5e-8 A/ph Quebec 1D -> 0.00 A/ph rounded).

| Window | `k_ref` | Do Nothing Peak \|I_eff\| | Do Nothing `V_min` | Solhelm Peak \|I_eff\| | Solhelm `V_min` | NC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `peak_0130_0300Z` | `1.00` | `20.30` | `0.946960` | `0.00` | `0.951676` | `0` |
| `peak_0130_0300Z` | `1.18` | `20.30` | `0.946110` | `0.00` | `0.951676` | `0` |
| `full_storm` | `1.00` | `20.30` | `0.946249` | `12.98` | `0.948296` | `0` |
| `full_storm` | `1.18` | `20.30` | `0.945271` | `12.98` | `0.947687` | `0` |

## 3. Geology Threshold Scale (Relative to Quebec 1D `DST0429` Peak)

- **Uniform `1e-4 S/m` sits at `5.197×` Quebec 1D** (`7.776` vs. `1.496 V/km`).

| `k_ref` | `\|I_eff\|` at `1×` Q1D | Scale for `25 A/ph` | Scale for `75 A/ph` | Scale for `V_min < 0.92 p.u.` |
| ---: | ---: | ---: | ---: | ---: |
| `1.00` | `20.30` | `1.232×` (`1.84 V/km`) | `3.695×` (`5.53 V/km`) | `5.407×` (`8.09 V/km`) |
| `1.18` | `20.30` | `1.232×` (`1.84 V/km`) | `3.695×` (`5.53 V/km`) | `4.582×` (`6.86 V/km`) |

## 4. Illustrative Transformer Hot-Spot Thermal Model (Assumed Parameter Sweep)

> Illustrative generic Large Power Transformer (LPT) thermal model using an ASSUMED parameter sweep (slopes 0.45/0.75/1.05 degC/(A/ph), tau 2.5/5.0/10.0 min, T_base 80/95/110 degC). Not OEM curves or site-specific utility warranties.

| Case | `T_base` | Δ Peak `Θ_H` (°C) | Saved min ≥140°C | Δ Excess Aging (hr) |
| --- | ---: | ---: | ---: | ---: |
| `DST0429_T3_3.848` | `80C` | `-17.31` | `0` | `-2.4866` |
| `DST0429_T3_3.848` | `95C` | `-17.31` | `0` | `-11.2675` |
| `DST0429_T3_3.848` | `110C` | `-17.31` | `34` | `-45.7118` |
| `DST0429_T3_4.300` | `80C` | `-17.31` | `0` | `-2.3464` |
| `DST0429_T3_4.300` | `95C` | `-17.31` | `0` | `-10.5811` |
| `DST0429_T3_4.300` | `110C` | `-17.31` | `34` | `-42.7431` |
| `DST0429_K3_2.086` | `80C` | `+0.67` | `0` | `+0.1299` |
| `DST0429_K3_2.086` | `95C` | `+0.67` | `0` | `+0.5501` |
| `DST0429_K3_2.086` | `110C` | `+0.67` | `-1` | `+2.1020` |
| `DST0432_T3_3.848` | `80C` | `-21.25` | `0` | `-0.1363` |
| `DST0432_T3_3.848` | `95C` | `-21.25` | `0` | `-0.6052` |
| `DST0432_T3_3.848` | `110C` | `-21.25` | `3` | `-2.4056` |

## 5. `DST0432` Tail Undercoverage Diagnostic (`H=30` & `H=60`)

- **Observed peak `|E|`:** `4.144 V/km` at `2024-08-12T06:19:00Z`. On this single storm, Solhelm exhibited **tail undercoverage** (`15.00%` at `H=30`; `10.14%` at `H=60`) with `lead_time_v2` **missed**. The observed closed-loop reduction came from a **late (`2-min` pre-spike at `H=30`, `1-min` at `H=60`) arming held by the dwell controller**.

| Horizon | Tail Rows (`Y ≥ 2.086`) | Covered | Tail Coverage % | First `u95_mond ≥ 3.848` | Lead v2 at `3.848` |
| ---: | ---: | ---: | ---: | --- | --- |
| `h30` | `40` | `6` | `15.00%` | `2024-08-12T06:17:00Z` | `missed` |
| `h60` | `69` | `7` | `10.14%` | `2024-08-12T06:18:00Z` | `missed` |
