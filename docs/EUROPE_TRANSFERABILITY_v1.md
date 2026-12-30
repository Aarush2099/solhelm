# European geology sensitivity

Illustrative research extension on synthetic case24_ieee_rts — not actuarial pricing or operational guidance.

Ottawa Gannon forcing, causal Wait FIR at the Quebec reference length. No separate European convergence claim. Ratios compare peak magnitudes and Pearson r compares minute magnitudes. Synthetic grid, split off, fixed original T3 dispatch, no local reforecast.

256 taps · k = 1.18 · primary conductivity 0.0001 S/m. Base is unblocked and T3 follows the locked Gannon schedule.

| Profile | Cell | Peak V/km | Base A/ph | T3 A/ph | Base pu | T3 pu |
| --- | --- | --- | --- | --- | --- | --- |
| Shield | 25 | 0.560159 | 7.726798 | 4.388407 | 0.94903819 | 0.95034561 |
| Basin | 3 | 0.502814 | 6.708246 | 4.065745 | 0.94971821 | 0.95042522 |

## Fennoscandian shield · cell 25 · PDF page 5

Peak 0.560159 V/km at 2024-05-11T02:05:00+00:00 across 5460 minutes. Non-converged minutes, unblocked / scheduled: 0 / 0.

| Reference | Peak ratio | Pearson r |
| --- | --- | --- |
| uniform | 0.072033 | 0.959785 |
| quebec | 0.374374 | 0.967638 |

| Top km | Thickness km | Resistivity Ω m |
| --- | --- | --- |
| 0 | 30 | 5000 |
| 30 | Half-space | 20 |

## Pannonian Basin · cell 3 · PDF page 2

Peak 0.502814 V/km at 2024-05-11T02:06:00+00:00 across 5460 minutes. Non-converged minutes, unblocked / scheduled: 0 / 0.

| Reference | Peak ratio | Pearson r |
| --- | --- | --- |
| uniform | 0.064659 | 0.963272 |
| quebec | 0.336048 | 0.97988 |

| Top km | Thickness km | Resistivity Ω m |
| --- | --- | --- |
| 0 | 3 | 5 |
| 3 | 57 | 1000 |
| 60 | Half-space | 10 |

## European grid transferability

| Reusable approach | Local inputs required |
| --- | --- |
| Audit direction at fixed field magnitude | TSO 380/400 kV meshed topology and line resistances |
| Verify placement against KCL redistribution | Substation earthing and neutral measurements |
| Test Mondrian tail alerting after local validation | Autotransformer, offshore wind GSU and HVDC converter transformer specifications |
| Scale impedance with layered geology | Nordic and continental electrojet gradients and local magnetic records |

The comparison changes geology under the same Canadian forcing. It cannot estimate European site losses or validate local alert coverage.

[Ádám et al. (2012), EURISGIC EURHOM 1.0, Figure 1 and Table 1](https://real.mtak.hu/2957/1/EURHOM_1.0_dat.pdf) · [Paper](https://doi.org/10.1556/AGeod.47.2012.4.1)

Source PDF SHA-256 `129ab97cb62a623b1fe2386101f1f28d696465e0d658f15a24dee48fb4b352ba`

## Uniform 1e-4 S/m High-Resistivity Stress Baseline

The 10,000 Ω·m half-space is a conservative stress case for this comparison. Gannon reached 7.7764 V/km and 105.75 A/ph unblocked. The 8.00 V/km sweep peaked at 170.08 A/ph at 155°.

| Ottawa forcing | Peak V/km | Unblocked A/ph | T3 A/ph |
| --- | --- | --- | --- |
| Uniform 1e-4 S/m | 7.78 | 105.75 | 59.40 |
| Quebec 1D | 1.50 | 20.30 | 12.98 |
| EURHOM Model 25 · Shield | 0.56 | 7.73 | 4.39 |
| EURHOM Model 3 · Basin | 0.50 | 6.71 | 4.07 |

Under identical Ottawa forcing, Shield and Basin peak fields reach 7.20% and 6.47% of uniform. Layered 1D profiles miss lateral contrasts that can amplify fields in 3D, as in Sweden. Check local conductivity and network data before applying these results to an asset.

## Regional century estimates and observed context

The 7.78 V/km Gannon replay and 8.00 V/km benchmark overlap the Swedish scenario range. The 12.00 V/km tier reaches local gradient peaks. The 20.00 V/km tier matches the high-latitude resistive 10-second estimate. These magnitudes are stress tests, neither typical 1D sedimentary basin fields nor local return periods.

The 100-year global |Dst| estimate of 725.83 nT (90% CI 577.64–910.96) extrapolates beyond 69 years (1957–2025). There is no single conversion to regional V/km. Magnetic latitude, local substorm dB/dt, sampling interval and lateral geology all matter.

| Region | Basis | Evidence | Primary source |
| --- | --- | --- | --- |
| High latitudes | 100-year maximum · 10 s | 20 V/km on poorly conducting ground, 5 V/km on conductive ground | [Pulkkinen et al. (2012), S04003 p. 1, abstract](https://doi.org/10.1029/2011SW000750) |
| UK | 100-year thin-sheet scenario | 1,350 nT electrojet input at a two-minute period. No field peak assigned here. | [Beggan et al. (2013), Table 2 and Fig. 6](https://doi.org/10.1002/swe.20065) |
| Sweden | 100-year scaled storm · Case 1 | About 2 V/km in the north. At 55–58° MLAT, about 6–10 V/km with local peaks of 12–15 V/km near sharp conductivity changes. | [Lanabere et al. (2026), p. 250, Table 2 and Fig. 6](https://doi.org/10.5194/angeo-44-245-2026) |
| US Mid-Atlantic | 100-year estimates · minute magnetic input | Site estimates range from 0.04 V/km in southern Pennsylvania to 24.29 V/km in central Virginia. | [Love et al. (2018), p. 5, abstract](https://doi.org/10.1002/2017GL076042) |
| Eskdalemuir, UK | Observation only · October 2024 | Measured peak of 1.56 V/km | [Lyon et al. (2025), p. 300, Fig. 5](https://doi.org/10.5194/gi-14-295-2025) |

## Reproduction

From the verified local research checkout, run `python scripts/build_risk_v1_data.py --simulate-europe` for the full solve, then `python scripts/build_risk_v1_data.py --phase8c` for the exports. Use `python scripts/reproduce.py` to check locked hashes and regenerate the documents in memory for comparison without repeating the grid solves.
