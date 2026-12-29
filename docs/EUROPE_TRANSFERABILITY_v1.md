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

## Reproduction

From the verified local research checkout, run `python scripts/build_risk_v1_data.py --simulate-europe` for the full solve, then `python scripts/build_risk_v1_data.py --phase8c` for the exports. Use `python scripts/reproduce.py` to check locked hashes and regenerate the documents in memory for comparison without repeating the grid solves.
