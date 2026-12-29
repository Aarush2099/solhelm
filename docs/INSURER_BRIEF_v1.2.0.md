# Solhelm · Transformer accumulation and interruption risk

Illustrative research extension on synthetic case24_ieee_rts — not actuarial pricing or operational guidance.

Could sites drawing on the same spare pool need replacement at once? NEMA reported 12–24 months for large transformer production in 2015. Use this historical range to question procurement assumptions. It does not predict outage duration. [NEMA submission](https://www.energy.gov/sites/prod/files/2015/09/f26/NEMA_Submision_RFI_Transformer%20Reserve.pdf#page=5)

## A scalar trigger misses direction

At 8.0 V/km and 155°, 5/5 HV transformers simultaneously reached at least 75 A/ph. Bus 11 had a 40.06× directional spread at fixed field magnitude. These are synthetic stress indicators, not damage probabilities.

## Placement changes peak stress

Gannon changes relative to unblocked operation were Naive_K3 +1.78 A/ph and +0.67 °C versus T3 -46.35 A/ph and -17.31 °C. Thermal deltas are illustrative. Static T3 removes every modeled HV neutral path, producing approximately 0.00 A/ph and 0.95168 pu through 20.0 V/km. This synthetic artifact does not carry over to switching. T3 reached 59.40 A/ph while disarmed.

## Catalog extremes

444 eligible storms span 69 calendar years. The 100-year estimate extrapolates beyond that record. Bootstrap intervals condition on a fixed exceedance rate and are distinct from forecast intervals.

| Years | Absolute Dst (nT) | 90% lower | 90% upper |
| --- | --- | --- | --- |
| 10 | 396.51 | 353.27 | 440.55 |
| 25 | 507.86 | 434.38 | 590.07 |
| 50 | 608.48 | 501.58 | 735.44 |
| 100 | 725.83 | 577.64 | 910.96 |

<div style="break-after:page"></div>

# Solhelm · Geology sensitivity

Illustrative research extension on synthetic case24_ieee_rts — not actuarial pricing or operational guidance.

Ottawa Gannon forcing, causal Wait FIR at the Quebec reference length. No separate European convergence claim. Ratios compare peak magnitudes and Pearson r compares minute magnitudes. Synthetic grid, split off, fixed original T3 dispatch, no local reforecast. Base means unblocked. T3 follows the locked schedule. [Ádám et al. (2012), EURISGIC EURHOM 1.0, Figure 1 and Table 1](https://real.mtak.hu/2957/1/EURHOM_1.0_dat.pdf)

| Profile | Cell | Peak V/km | Base A/ph | T3 A/ph | Base pu | T3 pu |
| --- | --- | --- | --- | --- | --- | --- |
| Shield | 25 | 0.560159 | 7.726798 | 4.388407 | 0.94903819 | 0.95034561 |
| Basin | 3 | 0.502814 | 6.708246 | 4.065745 | 0.94971821 | 0.95042522 |

## Separate validation cohorts

Primary CDAWeb and pre-registered secondary NCEI rows show input quality and Mondrian upper coverage. Marginal LogCQR remains an ablation. The timestamp receipt followed the first evaluation download by 22m 21s and cannot prove pre-download timing.

| Evaluation | Pass / fail | 30 min Marginal % | 30 min Tail % | 60 min Marginal % | 60 min Tail % |
| --- | --- | --- | --- | --- | --- |
| v1.1.4 | 14 / 14 | 95.27 | 78.32 | 95.28 | 78.90 |
| v1.2.0 | 7 / 7 | 96.17 | 15.00 | 96.28 | 10.14 |

## Interpretation limits

Naive_K3 at 20.0 V/km and 155° did not converge in Newton–Raphson. Pandapower has no CPF module. This numerical result cannot identify a physical failure. The provisional holdout remains sealed.

## Next validation

Request TSO 380/400 kV meshed topology and line resistances, Substation earthing and neutral measurements, Autotransformer, offshore wind GSU and HVDC converter transformer specifications, Nordic and continental electrojet gradients and local magnetic records. Match measured neutral currents to outage logs, spare availability, policy terms and interruption claims before estimating loss.

## Research record

[Zenodo 10.5281/zenodo.25638769](https://doi.org/10.5281/zenodo.25638769) · [Web platform](https://solhelm-web.pages.dev/) · [Python companion](https://solhelm.streamlit.app/)
