# Solhelm — Storm Catalog & Split Protocol (v1.1.2)

> **Pre-registration notice (v1.1, 2026-12-22):** Pre-registered prior to any model fitting, hyperparameter tuning, or Calibration (2003–2016) / Test (2017+) data pull.

## 2. Storm Event Identification & Midpoint Boundary Rule

- **Source:** Kyoto WDC hourly Dst index (`hour_dst`, Best Available: Final `20` > Provisional `10` > Real-time `0`), retrieved at `2026-12-21T19:18:05Z`, `data/catalog/dst_hourly.csv` (SHA-256 `43f13a9e005d68607715f79dd4577d4fd9320d02c79dba14f0b4740c49fa2092`). The provenance-annotated derived copy used by `scripts/build_catalog.py` is `data/catalog/dst_hourly_with_quality.csv` (SHA-256 `33c02d82c3fe678125ec58e3d498fffa8a81c7198ee7157a7a5298f5b2096e09`), adding `dst_quality` from HAPI `versionCode` (`0` = real-time, `10` = provisional, `20` = final).
- **Event definition:** Contiguous period where `Dst <= -100 nT`.
- **Merge rule:** Merge consecutive storm periods separated by strictly less than `24 hours` (`onset_next - end_prev < 24 h`).
- **Padding rule:** Pad each merged event period by `±24 hours` (`[onset - 24 h, end + 24 h]`).
- **Overlap boundary rule (v1.0.1):** For each pair of adjacent events whose padded windows overlap (`window_end_i > window_start_{i+1}`), set the boundary at the midpoint of the overlap. The earlier event's `window_end_utc` becomes the midpoint, and the later event's `window_start_utc` becomes the midpoint. For odd-minute overlaps, round the midpoint down to the earlier minute (`window_start_{i+1} + floor((window_end_i - window_start_{i+1}) / 2)` in whole minutes). This adjustment applies **only to the padded window** (so affected padded windows are midpoint-adjusted rather than full `±24 h`, affecting which quiet-time minutes count toward false-alarm evaluation); no adjustment falls inside any core storm period (`[onset, end]`).
- **Provisional flag:** Events with `onset_utc >= 2025-12-21T19:18:05Z` (12 months before the Dst retrieval timestamp `2026-12-21T19:18:05Z`) are flagged `provisional = yes`.

## 3. L1 Telemetry Gating, Causal Resampling & Quality Rules (v1.0.3)

- **Wind fallback gate:** Wind may be used as a fallback only when **both** conditions hold: (1) Wind spacecraft GSE X position `>= 150 R_E`, and (2) date `>= 2004-07-01`. If the position file cannot be retrieved, Wind fallback is disabled for that event.
- **Causal resampling:** Native cadences (e.g., 16 s, 64 s) are binned onto a 1-minute UTC grid using right-closed bins `(t - 60 s, t]`, taking the mean of valid samples in each bin. Empty bins are masked (`NaN`), never interpolated. No centered windows. SWE samples occur at `mod60 ∈ {1, 5, ..., 57}`; the left-edge behavior of the right-closed rule (a sample exactly at `:00.000Z`) is not exercised by `DST0319` data and is untested on real data.
- **Dynamic pressure formula:** `p_dyn = 1.6726e-6 * n_p * v_sw^2`, with `p_dyn` in `nPa`, `n_p` in `cm⁻³`, and `v_sw` in `km/s`. Derivation from proton mass `m_p = 1.6726219e-27 kg`: `p_dyn [Pa] = m_p [kg] × (n_p [cm⁻³] × 1e6 m⁻³/cm⁻³) × (v_sw [km/s] × 1e3 m/s/(km/s))² = 1.6726219e-15 × n_p × v_sw² Pa`; multiplying by `1e9 nPa/Pa` gives `1.673e-6 nPa` to four significant figures (`1.6726e-6` used in code).
- **Independent causality checker & tolerance:** `scripts/check_causality_independent.py` (stdlib-only; zero repo package references), SHA-256 `304890fadb0548eb913bcf6fe0f13595c71a57b4d831c87f2d725824920b0335` (commit `f0f725d`; new run with seed-population size `360` edge bins, distinct from the earlier `180`-bin run at `3f76875`). Update this SHA-256 in the same commit as any future checker change. Causality comparison tolerance: `1e-9` relative-or-absolute (`|recomp - stored| <= 1e-9 * max(1.0, |recomp|)`), introduced in commit `29b13b1` (`2026-12-21T20:06:42Z` / original IST `2026-12-22T01:36:42+05:30`). This tolerance was set **after** the `DST0319` comparison, so it applies prospectively.
- **ACE status flags:** Samples flagged as degraded by the instrument's quality indicators are treated as invalid and counted explicitly in the completeness table.
- **Completeness floors (§3.1, core window `onset - 6 h` to `end`):** `B_z >= 90%`, `v_sw >= 85%`. The `85%` `v_sw` floor corresponds to approximately `0.907 ×` the `93.75%` cadence ceiling for `64 s` SWE sampled onto `1-minute` bins (where the ceiling is computed as `60 s / Δt_native`).
- **Post-onset audit period (§3.1, v1.0.4, prospective only):** `[onset_utc, window_end_utc]`. This definition applies to events whose rules are committed on or after the `v1.0.4` commit date (`2026-12-22`). `DST0319` is reported under both definitions (`[onset, core_end]`: `0` masked `v_sw` bins since `onset == core_end`; `[onset, window_end]`: `152` masked `v_sw` bins).
- **Fill-value exclusion rule (§3.1, v1.0.4):** A raw row value is treated as fill/invalid if `v <= -1.0e30` for any variable (covering the documented `AC_H0_MFI` / `AC_H0_SWE` fill value `-1.0e31`), or if `Np <= 0` or `Vp <= 0`. Invalid values are excluded from all valid sample counts and bin means, and are reported separately as fill-row counts.
- **Wind `X_GSE` gate status (§3.1, verified in Phase 3B):** Verified against real CDAWeb Wind ephemeris (`WI_OR_PRE`, `X_GSE_RE = GSE_POS[0] / 6371.2`) across all 36 post-2004-07-01 Calibration events (`DST0381`–`DST0416`); observed `X_GSE` spans `194.08–261.33 R_E` (100% `>= 150 R_E`), while all 8 pre-2004-07-01 events (`DST0373`–`DST0380`) remain strictly ACE-only.


### 3.2 SuperMAG Ground Magnetometer Completeness Floor (v1.1)

- **Sentinel masking:** SuperMAG missing-data sentinels (`999999`, masked for any `|value| >= 99999.0` in either `B_N` or `B_E`) must be converted to `NaN` in **both** components via `solhelm.data.supermag.mask_supermag_sentinels()` prior to running `solhelm.sim.impedance.b_to_e_causal()`. Missing samples are never interpolated.
- **OTT completeness floor (§3.2):** Require `>= 90%` valid 1-minute OTT samples over the full padded `±24 h` event window (`[window_start_utc, window_end_utc]`), measured **after** sentinel masking.
- **Locked ACE-era training partition (1998–2002, 54 catalog events):** Applying §3.1 (`B_z >= 90%`, `v_sw >= 85%` over core window) and §3.2 (`OTT >= 90%` over full padded window) locks the training set at **48 PASS / 6 FAIL**:
  - **Excluded under §3.1 (`v_sw < 85%`, 5 events):** `DST0337` (59.95%), `DST0349` (76.48%), `DST0352` (6.39%), `DST0357` (33.60%), `DST0358` (54.57%).
  - **Excluded under §3.2 (`OTT < 90%`, 1 event):** `DST0370` (88.55% over full window, 82.35% over main phase; 450 sentinel minutes + 64-tap FIR spread = 514 masked `|E|` minutes).
  - Note: `DST0322` has 96.53% OTT completeness (100 sentinel minutes + 64-tap FIR spread = 164 masked `|E|` minutes; 100.00% over main phase) and **PASSES** §3.2.

## 5. Locked Chronological Splits (Option B, Pending Approval)

Defined strictly by event `onset_utc` from the Dst catalog (no L1, SuperMAG, or model data used). The single holdout rule uses `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and the held-out split:

| Split | Onset Cutoff (UTC) | Event Count |
| --- | --- | ---: |
| `train` | `< 2003-01-01T00:00:00Z` | 372 |
| `calibration` | `[2003-01-01T00:00:00Z, 2017-01-01T00:00:00Z)` | 44 |
| `test` (primary) | `[2017-01-01T00:00:00Z, 2025-12-21T19:18:05Z)` | 28 |
| `test` (provisional, held out) | `>= 2025-12-21T19:18:05Z` | 3 |
| **Total** | `1957–2026` | **447** |

The held-out set is provisional. All held-out Dst values carry `dst_quality = 10` at retrieval. Results on this set will be recomputed when the Dst record is finalized, and the finalized values will be reported alongside.


## 6. Three-Tier Operational Alert Thresholds (v1.1.1)

Locked benchmark grid: `case24_ieee_rts` (`k_ref_500kv = 0.92 MVAR/A`, `r_ground_ohm = 0.2 ohm`, `line_r_ohm_per_km = 0.025 ohm/km`, `earth_conductivity_S_per_m = 1e-4 S/m`, `sweep_field_azimuth_deg = 0.0°`). All per-phase current thresholds use true 3-phase physics (`I_neutral = 3 × I_phase`; never label `75 A` neutral as `75 A/phase`).

- **Tier 0 — Operational Advisory (`25 A/phase` = `75 A` neutral):**
  - `split_shared_hv_bus = True`: **`2.086 V/km`** (14 storms / 1,365 valid `H = 30 min` training rows — provides dense positive events for statistical false-alarm benchmarking).
  - `split_shared_hv_bus = False`: **`1.283 V/km`**.
- **Tier 1 — NERC TPL-007-4 Thermal (`75 A/phase` = `225 A` neutral):**
  - `split_shared_hv_bus = True`: **`6.258 V/km`** (`6.3 V/km` on 0.1 V/km grid; limiting unit: trafo 0 at HV bus 23, `35.9530 A_neutral / (V/km)`).
  - `split_shared_hv_bus = False`: **`3.848 V/km`** (`3.9 V/km` on 0.1 V/km grid; limiting unit: trafo 1 at HV bus 10, `58.4767 A_neutral / (V/km)`).
- **Tier 2 — Bulk Voltage (`V_min < 0.92 p.u.` primary / `0.90 p.u.` sensitivity):**
  - `split_shared_hv_bus = True`: **`6.9 / 11.1 V/km`** (at `k_ref = 0.92`).
  - `split_shared_hv_bus = False`: **`5.4 / 8.8 V/km`** (at `k_ref = 0.92`).

## 7. Alert Evaluation & Forecasting Protocol (v1.1.1)

- Forecasters are trained on continuous peak geoelectric field targets `Y_t = max_{tau in (t, t+H]} |E(tau)|` (primary horizon `H = 30 min`, parameterized for `H = 60 min`) across the 48 passing Training storms (1998–2002).
- Because the forecaster outputs a continuous upper prediction bound `U_hat_t(alpha)` in V/km, **all three tiers (Tier 0, Tier 1, Tier 2) are scored from one unified model without retraining**, using the locked chronological splits in §5.


## 8. Phase 3B Conformal Calibration & Causal Alert Controller (v1.1.2)

Pre-registered prior to pulling or inspecting the Calibration (2003–2016) or Test (2017+) partitions.

### 8.1 Split CQR Variants (One-Sided Upper Calibration)

Both variants calibrate the raw LightGBM upper quantile heads `qhat_{1-alpha}(X_t)` for `alpha in {0.10, 0.05}` (`q90`, `q95`), evaluated at both `stride = 1` (all valid Calibration minutes) and diagnostic `stride = H` (non-overlapping `H`-minute blocks to quantify temporal autocorrelation). The finite-sample conformal quantile uses `ceil((n + 1)(1 - alpha)) / n` (returning `+inf` if `> 1`):

1. **Additive Split CQR (raw V/km):**
   - Calibration nonconformity score: `s_i = Y_i - qhat_{1-alpha}(X_i)`
   - Calibrated upper bound: `U_hat_t(alpha) = max(qhat_{1-alpha}(X_t) + delta_raw, 0)`
2. **Log-Space (Multiplicative) Split CQR (primary candidate):**
   - Calibration nonconformity score: `s_tilde_i = log(1 + Y_i) - log(1 + qhat_{1-alpha}(X_i))`
   - Calibrated upper bound: `U_hat_t(alpha) = max((1 + qhat_{1-alpha}(X_t)) * exp(delta_log) - 1, 0)`

### 8.2 Causal Alert Controller (`src/solhelm/control/`) & Baselines

- **Hysteresis / minimum dwell time:** `D_min = 15 min` once an alert turns on (`u_t = 1`), preventing minute-to-minute chatter.
- **Evaluated policies on Calibration:**
  1. `Do Nothing` (`u_t = 0` always)
  2. `Naive Threshold` (swept across fixed cutoffs `tau` on raw `|E(t)|` and on raw `qhat_{0.50}(X_t)` to trace a fair Pareto frontier)
  3. `Uncalibrated LightGBM` (`q90` / `q95` directly vs. tier threshold)
  4. `Additive Split CQR` (`U_hat_t^{raw}(alpha)` vs. tier threshold)
  5. `Log-Space Split CQR` (`U_hat_t^{log}(alpha)` vs. tier threshold)
- All policies are evaluated across Tier 0 (`2.086 V/km`), Tier 1 (`6.258 / 3.848 V/km`), and Tier 2 (`6.9 / 5.4 V/km`) at `k_ref = 0.92` (plus sensitivity bracket) by counting **missed crossings** and **false-alarm episodes**.

## 9. Reporting

Raw file integrity is verified against the manifest; source-to-raw fidelity is not independently verified for the pilot.

## Changelog

- **v1.0.1 (2026-12-22):** year cutoffs set at 2003 and 2017 after catalog-only counts; single holdout rule set at `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and held-out split; exact midpoint overlap boundary rule written with odd-minute floor rounding. No L1, SuperMAG, or model data used.
- **v1.0.2 (2026-12-22):** committed §5 provisional holdout handling note; recorded Kyoto WDC `hour_dst` Best Available version (`0`/`10`/`20`), retrieval timestamp (`2026-12-21T19:18:05Z`), and SHA-256 hashes of both `dst_hourly.csv` and `dst_hourly_with_quality.csv` directly in §2; clarified that midpoint-adjusted padded windows affect quiet-time minutes used for false-alarm counting while leaving all core periods intact; corrected the record on `DST0447`: both `37bd904` and `HEAD` have `447` rows ending at `DST0447`, and the earlier "ends at DST0446" statement misread the merged-events list.
- **v1.0.3 (2026-12-22):** added §3 rules for Wind fallback gating (GSE X `>= 150 R_E` and date `>= 2004-07-01`; disabled if position file unavailable), causal right-closed `(t - 60 s, t]` 1-minute resampling (empty bins masked, never interpolated, no centered windows), ACE degraded-flag invalidation counted in completeness tables, and §3.1 completeness floors (`B_z >= 90%`, `v_sw >= 85%` over `onset - 6 h` to `end`).
- **v1.0.4 (`6264718`, committed `2026-12-21T20:02:03Z` / original IST `2026-12-22T01:32:03+05:30`, prospective; pre-registered before any second event):** kept `v_sw >= 85%` unchanged and documented its relationship to the `64 s` SWE cadence ceiling (`60 s / Δt_native = 93.75%`, `85% ≈ 0.907 × 93.75%`); defined the post-onset audit period as `[onset_utc, window_end_utc]` prospectively for events committed on or after `2026-12-22` (with `DST0319` reported under both definitions); documented fill/invalid exclusion (`v <= -1.0e30` for any variable, covering documented `-1.0e31`, or `Np <= 0` or `Vp <= 0`). DST0319 was analyzed under v1.0.3 and reported under both definitions in v1.0.4; it is not a v1.0.4 result.
- **v1.1 (2026-12-22, pre-registered before any modeling or Calibration/Test pull):** formally added §3.2 SuperMAG OTT `>= 90%` completeness floor over the full `±24 h` padded window after `|·| >= 99999` sentinel masking (locking ACE-era training set at 48 PASS / 6 FAIL: `DST0370` excluded on OTT 88.55%, plus 5 `v_sw < 85%` exclusions under §3.1); added §6–§7 two-tier alert thresholds combining Tier 1 NERC TPL-007-4 (`|I_eff| >= 75 A/phase` = `225 A` neutral; exact `case24_ieee_rts` `E_75A = 6.258 V/km` for `split = True`, `3.848 V/km` for `split = False`) with locked Tier 2 voltage thresholds (`V_min < 0.92 / 0.90 p.u.`).
- **v1.1.1 (2026-12-22, pre-registered clarification before Phase 3A training):** refined §6–§7 into three accurately named per-phase tiers — Tier 0 Operational Advisory (`25 A/phase` = `75 A` neutral: `2.086 / 1.283 V/km`), Tier 1 NERC TPL-007-4 Thermal (`75 A/phase` = `225 A` neutral: `6.258 / 3.848 V/km`), and Tier 2 Bulk Voltage (`V_min < 0.92 / 0.90 p.u.`: `6.9 / 11.1 V/km` split=True, `5.4 / 8.8 V/km` split=False) — and noted that one unified continuous `U_hat_t(alpha)` forecaster scores all three tiers without retraining.
- **v1.1.2 (2026-12-23, pre-registered prior to Calibration pull):** added §8 pre-registering one-sided Additive Split CQR and primary Log-Space (Multiplicative) Split CQR at `alpha in {0.10, 0.05}` (`stride = 1` and diagnostic `stride = H`), plus the causal alert controller (`D_min = 15 min` dwell) and five Calibration baselines (`Do Nothing`, `Naive Threshold` Pareto sweep on `|E(t)|` and `q50`, `Uncalibrated q90/q95`, `Additive CQR`, `Log-Space CQR`).
