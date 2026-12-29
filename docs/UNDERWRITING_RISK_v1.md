# Directional exposure and catalog extremes

> **Illustrative research extension on synthetic case24_ieee_rts — not actuarial pricing or operational guidance.**

Rebuild with `python scripts/build_risk_v1_data.py` from verified local inputs, then run `python -m pytest -v`. The static bundle includes derived replays and two Oasis LMF-inspired illustrative schema tables. These tables have no loss or policy terms.

## Directional exposure

The sweep uses k = 1.18, split = False, fields of 1.0 and 8.0 V/km and steps of 5 degrees clockwise from north. All 576 solves converged. Case bus fleets are {'Unblocked': [], 'Naive_K3': [21, 16, 18], 'T2': [24, 11], 'T3': [24, 11, 12]}. Transformer HV buses in index order are [24, 11, 12, 11, 12].

Solhelm Asset Exposure Score = 100 x (0.50 C(max A/ph / screening_a) + 0.30 C((v_warn_pu - minimum local voltage)/(v_warn_pu - v_policy_pu)) + 0.20 fraction of directions at or above breadth_a), where C clips to [0,1]. Judgment weights emphasize current severity over voltage and breadth. Substation current is absolute neutral current divided by three, a proxy outside HV buses. With split off each transformer inherits the full bus proxy. Ratio = max / max(min, current_floor_a).

Screening and breadth use 75 and 25 A/ph. Warning and policy voltages are 0.95 and 0.92 pu. The ratio floor is 0.1 A/ph. The benchmark table gives the first current maximum on the sampled grid and the independent minimum local voltage. Near-zero blocked currents reflect the numerical floor. Their directions carry little information.

| fleet | case_bus | min_a_ph | median_a_ph | p95_a_ph | max_a_ph | worst_deg | v_min_pu | ratio | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unblocked | 11 | 4.24584 | 120.263785 | 169.39447 | 170.078675 | 155 | 0.887463 | 40.057723 | 98.3333 |
| Unblocked | 12 | 2.75751 | 75.502384 | 106.346145 | 106.776496 | 140 | 0.91302 | 38.722065 | 96.6667 |
| Unblocked | 24 | 3.344251 | 67.793698 | 95.480788 | 95.874767 | 0 | 0.90931 | 28.668529 | 96.6667 |
| Naive_K3 | 11 | 4.085133 | 122.097235 | 171.978894 | 172.671565 | 155 | 0.886046 | 42.268284 | 98.3333 |
| Naive_K3 | 12 | 2.748382 | 75.470525 | 106.301341 | 106.73144 | 140 | 0.912867 | 38.834282 | 96.6667 |
| Naive_K3 | 24 | 0.157069 | 68.136437 | 95.991428 | 96.359473 | 5 | 0.909234 | 613.486138 | 96.6667 |
| T2 | 11 | 0.0 | 0.0 | 0.0 | 0.0 | 155 | 0.985674 | 4e-06 | 0.0 |
| T2 | 12 | 1.369175 | 72.173105 | 101.66785 | 102.068184 | 140 | 0.935522 | 74.547225 | 81.7003 |
| T2 | 24 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0.980297 | 5e-06 | 0.0 |
| T3 | 11 | 0.0 | 0.0 | 0.0 | 0.0 | 155 | 0.995926 | 4e-06 | 0.0 |
| T3 | 12 | 0.0 | 0.0 | 0.0 | 0.0 | 140 | 1.010374 | 2e-06 | 0.0 |
| T3 | 24 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0.985589 | 5e-06 | 0.0 |

Each direction counts simultaneous transformer exceedances at both thresholds and bus voltages below 0.94 and 0.92 pu. Shared HV buses count each transformer separately.

## Scalar trigger basis risk

A scalar field trigger misses direction and current redistribution. Static maxima are always-armed. Gannon uses the same forcing with different trigger schedules. Thermal values use the generic central 95C case, null where unavailable. Deltas relative to unblocked are not premium credits.

| fleet | trigger_vkm | static_peak_a_ph | delta_static_peak_a_ph | gannon_peak_a_ph | delta_gannon_peak_a_ph | peak_c | delta_peak_c |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unblocked | unavailable | 170.078675 | 0.0 | 105.75 | 0.0 | 135.05 | 0.0 |
| Naive_K3 | 2.086 | 172.671565 | 2.59289 | 107.53 | 1.78 | 135.72 | 0.67 |
| T2 | 3.848 | 102.068184 | -68.010492 | 81.69 | -24.06 | unavailable | unavailable |
| T3 | 3.848 | 0.0 | -170.078675 | 59.4 | -46.35 | 117.74 | -17.31 |

**Synthetic-Grid Modeling Artifact (T3 Static Sweep)** Blocking all 3 HV neutrals at case buses 11, 12, 24 removes every modeled transformer GIC path in the 5-transformer case24_ieee_rts grid. Static T3 therefore gives approximately 0.00 A/ph and minimum voltage 0.95168 p.u. through 20 V/km. This reflects the synthetic model, not physical invulnerability. Closed-loop Gannon T3 reached 59.40 A/ph while disarmed, when the Mondrian upper forecast was below the 3.848 V/km trigger.

At 2024-05-11T02:06:00Z the unblocked HV bus currents in A/ph were bus 11 = 105.75, bus 12 = 84.74, bus 24 = 22.85. Source is DST0429_peak_substation_gic_long_nh5.csv, do_nothing, absolute neutral / three. A common field can imply different local exposures. The topology fleet increases peak current while transformer fleets reduce it in this replay.

The uniform model gives 7.7764 V/km versus 1.4963 V/km for the converged 256-tap Quebec model. The latter gives an unblocked peak of 20.3 A/ph. Geology changes the trigger input even with the same magnetic disturbance.

## Catalog return levels

444 eligible WDC Kyoto storms span 1957 through 2025. Excluding provisional and cutoff-era events leaves 430 peaks strictly above 100 nT. The annual rate is 6.23188. Shape is 0.22182 and scale is 43.82351 nT. The bootstrap uses 1000 draws with seed 812.

Strict excesses only. Inclusive calendar years approximate exposure including partial endpoints. Rate = strict storm count / years. GPD location fixed at zero. Return level = threshold + inverse survival at 1/(rate x period). Event bootstrap percentile 90% intervals condition on fixed rate and stationary independent excesses. Upper-tail intervals are wide. Periods longer than coverage extrapolate. No Dst-to-field conversion.

| years | estimate_nt | lo_nt | hi_nt |
| --- | --- | --- | --- |
| 10 | 396.505712 | 353.270642 | 440.551391 |
| 25 | 507.858678 | 434.381982 | 590.066975 |
| 50 | 608.481489 | 501.583454 | 735.443427 |
| 100 | 725.82804 | 577.643511 | 910.961628 |

## Static stress matrix

Common worst direction maximizes unblocked transformer current at benchmark field. Other directions are north and east. Static fleets, no switching. Each NR path starts at solved zero field. On failure e_vkm is first failed step, voltage is null. No CPF module in pandapower. Failure is not evidence of collapse. The common angle is 155 degrees. The field increment is 0.5 V/km. The Gannon tier reuses the observed magnitude only. The benchmark and illustrative tiers are independent of the catalog fit.

| scenario | fleet | azimuth_deg | target_vkm | e_vkm | peak_a_ph | v_min_pu | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gannon May 2024 uniform field peak | Unblocked | 155 | 7.7764 | 7.7764 | 165.324976 | 0.890518 | converged |
| NERC TPL-007-4 century benchmark | Unblocked | 155 | 8.0 | 8.0 | 170.078675 | 0.887463 | converged |
| 1989 Quebec-class illustrative scaling | Unblocked | 155 | 12.0 | 12.0 | 255.118013 | 0.832515 | converged |
| Carrington-class illustrative upper bound | Unblocked | 155 | 20.0 | 20.0 | 425.196688 | 0.720062 | converged |
| Gannon May 2024 uniform field peak | Unblocked | 0 | 7.7764 | 7.7764 | 151.57953 | 0.892671 | converged |
| NERC TPL-007-4 century benchmark | Unblocked | 0 | 8.0 | 8.0 | 155.937997 | 0.890942 | converged |
| 1989 Quebec-class illustrative scaling | Unblocked | 0 | 12.0 | 12.0 | 233.906996 | 0.847533 | converged |
| Carrington-class illustrative upper bound | Unblocked | 0 | 20.0 | 20.0 | 389.844993 | 0.746054 | converged |
| Gannon May 2024 uniform field peak | Unblocked | 90 | 7.7764 | 7.7764 | 66.128869 | 0.93019 | converged |
| NERC TPL-007-4 century benchmark | Unblocked | 90 | 8.0 | 8.0 | 68.030316 | 0.929247 | converged |
| 1989 Quebec-class illustrative scaling | Unblocked | 90 | 12.0 | 12.0 | 102.045475 | 0.912307 | converged |
| Carrington-class illustrative upper bound | Unblocked | 90 | 20.0 | 20.0 | 170.075791 | 0.870433 | converged |
| Gannon May 2024 uniform field peak | Naive_K3 | 155 | 7.7764 | 7.7764 | 167.845395 | 0.88914 | converged |
| NERC TPL-007-4 century benchmark | Naive_K3 | 155 | 8.0 | 8.0 | 172.671565 | 0.886046 | converged |
| 1989 Quebec-class illustrative scaling | Naive_K3 | 155 | 12.0 | 12.0 | 259.007348 | 0.83038 | converged |
| Carrington-class illustrative upper bound | Naive_K3 | 155 | 20.0 | 20.0 | 431.678914 | unavailable | non_converged |
| Gannon May 2024 uniform field peak | Naive_K3 | 0 | 7.7764 | 7.7764 | 153.797786 | 0.892416 | converged |
| NERC TPL-007-4 century benchmark | Naive_K3 | 0 | 8.0 | 8.0 | 158.220036 | 0.890679 | converged |
| 1989 Quebec-class illustrative scaling | Naive_K3 | 0 | 12.0 | 12.0 | 237.330054 | 0.845586 | converged |
| Carrington-class illustrative upper bound | Naive_K3 | 0 | 20.0 | 20.0 | 395.550091 | 0.742751 | converged |
| Gannon May 2024 uniform field peak | Naive_K3 | 90 | 7.7764 | 7.7764 | 67.335623 | 0.92948 | converged |
| NERC TPL-007-4 century benchmark | Naive_K3 | 90 | 8.0 | 8.0 | 69.271769 | 0.928516 | converged |
| 1989 Quebec-class illustrative scaling | Naive_K3 | 90 | 12.0 | 12.0 | 103.907653 | 0.911202 | converged |
| Carrington-class illustrative upper bound | Naive_K3 | 90 | 20.0 | 20.0 | 173.179422 | 0.869771 | converged |
| Gannon May 2024 uniform field peak | T2 | 155 | 7.7764 | 7.7764 | 96.17916 | 0.93628 | converged |
| NERC TPL-007-4 century benchmark | T2 | 155 | 8.0 | 8.0 | 98.944663 | 0.935513 | converged |
| 1989 Quebec-class illustrative scaling | T2 | 155 | 12.0 | 12.0 | 148.416995 | 0.901424 | converged |
| Carrington-class illustrative upper bound | T2 | 155 | 20.0 | 20.0 | 247.361658 | 0.828369 | converged |
| Gannon May 2024 uniform field peak | T2 | 0 | 7.7764 | 7.7764 | 76.858879 | 0.941629 | converged |
| NERC TPL-007-4 century benchmark | T2 | 0 | 8.0 | 8.0 | 79.068853 | 0.941018 | converged |
| 1989 Quebec-class illustrative scaling | T2 | 0 | 12.0 | 12.0 | 118.60328 | 0.923366 | converged |
| Carrington-class illustrative upper bound | T2 | 0 | 20.0 | 20.0 | 197.672134 | 0.865105 | converged |
| Gannon May 2024 uniform field peak | T2 | 90 | 7.7764 | 7.7764 | 62.754882 | 0.944098 | converged |
| NERC TPL-007-4 century benchmark | T2 | 90 | 8.0 | 8.0 | 64.559315 | 0.943879 | converged |
| 1989 Quebec-class illustrative scaling | T2 | 90 | 12.0 | 12.0 | 96.838972 | 0.936097 | converged |
| Carrington-class illustrative upper bound | T2 | 90 | 20.0 | 20.0 | 161.398287 | 0.891861 | converged |
| Gannon May 2024 uniform field peak | T3 | 155 | 7.7764 | 7.7764 | 0.0 | 0.951676 | converged |
| NERC TPL-007-4 century benchmark | T3 | 155 | 8.0 | 8.0 | 0.0 | 0.951676 | converged |
| 1989 Quebec-class illustrative scaling | T3 | 155 | 12.0 | 12.0 | 1e-06 | 0.951676 | converged |
| Carrington-class illustrative upper bound | T3 | 155 | 20.0 | 20.0 | 1e-06 | 0.951676 | converged |
| Gannon May 2024 uniform field peak | T3 | 0 | 7.7764 | 7.7764 | 0.0 | 0.951676 | converged |
| NERC TPL-007-4 century benchmark | T3 | 0 | 8.0 | 8.0 | 0.0 | 0.951676 | converged |
| 1989 Quebec-class illustrative scaling | T3 | 0 | 12.0 | 12.0 | 1e-06 | 0.951676 | converged |
| Carrington-class illustrative upper bound | T3 | 0 | 20.0 | 20.0 | 1e-06 | 0.951676 | converged |
| Gannon May 2024 uniform field peak | T3 | 90 | 7.7764 | 7.7764 | 0.0 | 0.951676 | converged |
| NERC TPL-007-4 century benchmark | T3 | 90 | 8.0 | 8.0 | 0.0 | 0.951676 | converged |
| 1989 Quebec-class illustrative scaling | T3 | 90 | 12.0 | 12.0 | 0.0 | 0.951676 | converged |
| Carrington-class illustrative upper bound | T3 | 90 | 20.0 | 20.0 | 0.0 | 0.951676 | converged |

## Evidence

CDAWeb v1.1.4 passed input quality checks for 14 of 28 events. NCEI v1.2.0 passed for 7 of 14. Replay v1.1.6 and physics phase 7B.1 remain fixed. [Zenodo release](https://doi.org/10.5281/zenodo.25638769)

Conformal intervals describe operational 30-min forecast uncertainty. The catalog intervals describe long-term catalog return-period uncertainty. Marginal LogCQR is an ablation only.
