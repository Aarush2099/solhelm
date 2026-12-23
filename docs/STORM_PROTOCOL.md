# Solhelm — Storm Catalog & Split Protocol (v1.1.6)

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
- **Wind `X_GSE` gate status (§3.1, verified in Phase 3B):** Verified against real CDAWeb Wind ephemeris (`WI_OR_PRE`, `X_GSE_RE = GSE_POS[0] / 6371.2`) across all 36 post-2004-07-01 Calibration events (`DST0381`–`DST0416`); observed `X_GSE` spans `194.08–261.33 R_E` (rounded minimum `194.1 R_E` in `cal_44_summary.json`; 100% `>= 150 R_E`), while all 8 pre-2004-07-01 events (`DST0373`–`DST0380`) remain strictly ACE-only.
- **ACE `AC_H0_MFI` `Q_FLAG` status (§3.1, documented in v1.1.3):** CDAWeb HAPI `AC_H0_MFI` does not expose `Q_FLAG`, so fill-value (`-1e31`) masking was used. Audited against all 54 daily CDF flag files in `data/raw/ace_flags/`: `0` extra non-fill rows/bins were flagged by `Q_FLAG` across the Training partition.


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

- **Test first opened (UTC):** `2026-12-23T13:12:15Z` (after commit `2b6f0bb`, `2026-12-23T13:11:15Z` / `2026-12-23T18:41:15+05:30`)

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

### 8.3 Phase 3C: Storm-Regime (Mondrian) Log-Space CQR & Online ACI (v1.1.3)

Pre-registered prior to computing any Calibration Mondrian or ACI offsets, using the **same frozen 48-storm LightGBM models** (`lgbm_train48_h{30,60}_q{05,50,90,95}.txt`; no refitting; `H = 30` primary, `H = 60` ablation). Marginal Log-Space Split CQR (§8.1) is retained in the comparison as an explicit ablation.

1. **Storm-Regime (Mondrian) Log-Space CQR:**
   - Regimes are assigned causally from the frozen model's own monotonic upper quantile `qhat_0.95(X_t)` (never `Y_t`):
     - `R0 Quiet`: `qhat_0.95 < 0.5 V/km`
     - `R1 Elevated`: `0.5 <= qhat_0.95 < 1.5 V/km`
     - `R2 Storm`: `qhat_0.95 >= 1.5 V/km`
   - **Pre-Calibration Training-OOF bin-count check** (5-fold event-grouped CV on the 48 passing Training storms, `seed = 42`; rule: lower the upper cutoff using Training OOF only if `R2` has `< 600` rows or `< 20` stride-30 blocks):
     - `H = 30` (`140,204` rows): `R0 = 110,967` (`s30 = 3,723`), `R1 = 25,115` (`s30 = 834`), `R2 = 4,122` (`s30 = 142`, `25` storms, `1,154` rows with `Y >= 2.086`).
     - `H = 60` (`138,992` rows): `R0 = 100,364` (`s60 = 1,699`), `R1 = 33,281` (`s60 = 557`), `R2 = 5,347` (`s60 = 86`, `27` storms, `1,779` rows with `Y >= 2.086`).
     - Both horizons clear the minimum thresholds; **final locked cutoffs remain `(0.5, 1.5) V/km`**.
   - Log-space nonconformity scores per quantile head `qhat_{1-alpha}(X_i)` (`alpha in {0.10, 0.05}`): `s_tilde_i = log(1 + max(Y_i, 0)) - log(1 + max(qhat_{1-alpha}(X_i), 0))`.
   - Separate one-sided offset `delta_{log,r}(alpha)` per regime `r in {0, 1, 2}` using exact finite-sample quantile `ceil((n_r + 1)(1 - alpha)) / n_r` (`-> +inf` if `> 1`).
   - Calibrated upper bound: `U_hat_t(alpha) = max((1 + max(qhat_{1-alpha}(X_t), 0)) * exp(delta_{log,r_t}(alpha)) - 1, 0)`.

2. **Mondrian + Online Adaptive Conformal Inference (ACI):**
   - `alpha_t` is initialized to nominal `alpha` at the start of each storm.
   - At each step `t`, `alpha_t` is mapped to the empirical finite-sample `(1 - alpha_t)`-quantile (`ceil((n_r + 1)(1 - alpha_t)) / n_r`, `-> +inf` if `> 1`) of the matching regime `r_t`'s calibration log-space scores.
   - Update strictly **after** the `H`-minute target resolves (strict `H`-step feedback delay; no target inside `(t - H, t]` may be used):
     `err_{t-H} = 1[Y_{t-H} > U_{t-H}]`, `alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_{t-H}), 0.005, 0.30)`.
   - Primary step size: `gamma = 0.02`. Sensitivity runs at `gamma in {0.01, 0.05}` are reported as Calibration-only sensitivity (not selected on results).

3. **Out-of-Storm Evaluation & Locking Protocol:**
   - 5-fold event-grouped cross-calibration (`seed = 42`) on the 40 PASS Calibration storms: each storm is scored using offsets/score pools fit only on the other 32 storms.
   - Final full-40-storm locked offsets `delta_{log,r}` at `stride = 1` and diagnostic `stride = 30` (with `n_r`) are saved to gitignored artifacts with SHA-256 recorded in `data/raw/MANIFEST.json`, ready to freeze before Test (2017–2025).
   - Alert controller remains `D_min = 15 min` dwell (`src/solhelm/control/alert_controller.py`).

### 8.4 Pre-Unseal Test Evaluation Lock (v1.1.4)

Committed **prior to any download or read of the Primary Test partition (`2017–2025`, `DST0417`–`DST0444`)**. Provisional Holdout (`DST0445`–`DST0447`, `onset_utc >= 2025-12-21T19:18:05Z`) remains strictly sealed (zero downloads, zero reads).

- **Primary policy:** Static **Mondrian Log-Space CQR `q95`** using the frozen full-40 Calibration `stride = 1` offsets (no refitting, no recalibration, no cutoff/parameter changes after Test opens; regime cutoffs locked at `(0.5, 1.5) V/km`; `D_min = 15 min` dwell):
  - **`H = 30` (primary):** `R0_Quiet = +0.014081`, `R1_Elevated = +0.042880`, `R2_Storm = +0.302186`
  - **`H = 60` (ablation):** `R0_Quiet = +0.027217`, `R1_Elevated = +0.029967`, `R2_Storm = +0.282448`
  - Artifact provenance: `data/raw/phase3c_locked_offsets.json` (SHA-256 `afd742961512f7fb2896a8f6045db7f0a8436b252f808fa880064dfaba28a9f5`) and `data/raw/phase3c_cal_scores_h{30,60}.npz` (recorded in `data/raw/MANIFEST.json`).
- **Comparison suite (scored identically across all PASS Test storms):**
  1. `Do Nothing`
  2. Primary naive baselines: `Naive |E| >= 0.5 × thr` and `Naive q50 >= 0.5 × thr` (full multiplier sweep `1.0 / 0.5 / 0.25` for `|E|` and `1.0 / 0.5 / 0.35` for `q50` reported for Pareto context)
  3. `Raw LGB q90` and `Raw LGB q95`
  4. `Marginal LogCQR q95` (ablation, frozen full-40 `s1` offset)
  5. `Mondrian LogCQR q90` (sensitivity, frozen full-40 `s1` offsets)
  6. `Mondrian+ACI q95 (gamma = 0.02)` (ablation, frozen full-40 `s1` score pools, `alpha_t in [0.005, 0.30]`, strict `H`-step timestamp delay)
- **Full tier ladder (`V/km`, `D_min = 15 min` dwell):** `2.086`, `3.848`, `4.300`, `5.400`, `6.258`, `6.900`, `8.800`, `9.600`, `11.100`, `15.500`. Report both **episode-level** (`miss_ep/tot`, `FA_ep/tot_alert`, `duty%`) and **minute-level** missed crossings (`miss_min/tot_min`), consistent with §7.1–§7.2.
- **Per-variable unshifted L1 source priority (2017–2025; `DSCOVR_H1_FC` ends `2019-06-27T23:58:59Z`):**
  - **Magnetic field (`B_x, B_y, B_z` GSM):** `DSCOVR_H0_MAG` (rotated GSE→GSM via Hapgood/Russell dipole transform, `FLAG1 == 0`) → `AC_H0_MFI` (`BGSM`) → `WI_H0_MFI@0` (`BGSM`).
  - **Plasma (`V_sw, N_p`):** `DSCOVR_H1_FC` (`DQF == 0`, speed `|V_GSE|`, available only through `2019-06-27`) → `AC_H0_SWE` (`Np, Vp`) → `WI_H1_SWE` (`Proton_V_nonlin, Proton_Np_nonlin`, `fit_flag` valid).
  - **Wind ephemeris gate:** Wind data allowed **only** when live `WI_OR_PRE` satisfies `X_GSE_RE = GSE_POS[0] / 6371.2 >= 150.0 R_E`. Mixing sources across variables within the same minute is allowed strictly per this priority order; per-storm source shares are logged for both magnetic field and plasma separately.
- **Bug/deviation rule:** After the first Test file is downloaded, if a bug is discovered, do **not** silently fix and re-score; document the deviation and, if a fix is unavoidable, report original and fixed results side by side.

### 8.5 Phase 5A (diagnostic, post-Test) (v1.1.5)

**Diagnostic only:** Nothing in Phase 5A alters any locked `v1.1.4` Primary Test coverage metric, scoreboard number, exclusion, threshold, regime cutoff, conformal offset, `gamma`, or `D_min`. `data/raw/test_frozen_eval.json` and `data/raw/test_counterfactuals_exact_gridenv.json` are immutable; all Phase 5A outputs are written to new files. Provisional Holdout (`DST0445`–`DST0447`) remains sealed.

- **Corrected lead-time definition (new helper, preserving the original function):** For a crossing minute `t_cross` (first raw `|E| >= thr`), `alert_lead_min = t_cross - t_ep_start`, where `t_ep_start` is the start of the contiguous alert episode that is either active at `t_cross` or ended within `[t_cross - H, t_cross]`. Return `None` (= missed) if no such episode exists. Never chain back to an unrelated earlier false-alarm episode.
- **Topology-only partial-blocker fleet selection:** Compute unblocked per-substation `|GIC|` on `case24_ieee_rts` at unit `E = 1.0 V/km` for **both** a northward (`0°`) and an eastward (`90°`) field (`k_ref = 0.92`, `split = True`). Rank substations by `max(|GIC_N|, |GIC_E|)` — strictly from network topology, never from Test storm outcomes. Fleet `K = 2` and `K = 3` are the top-ranked substations; all other substations remain normally grounded (never all-blocked).
- **Causal closed-loop dispatcher arming rules:** Consumes only the chosen policy's causal `alert_t` series (never `Y_t` or future `E`). Blockers engage on the rising edge of `alert_t` and enforce `D_min = 15 min` minimum dwell before disengaging. One arming threshold per run (`Tier 0 = 2.086`, `Tier 1 = 3.848`, sensitivity `4.300 V/km`). Switching-cost ledger records rising-edge engagements, total armed minutes, armed duty %, and false-alarm engagements (engagement episodes with no crossing within `H`).
- **Exact AC power flow:** All Phase 5A counterfactuals and full-storm replays use exact `GridEnv.run_power_flow_with_gic` with **no `pandapower` `recycle` flag** anywhere.

### 8.6 Phase 5A.2 (diagnostic) (v1.1.6)

**Diagnostic only:** Does **not** alter any locked `v1.1.4` Primary Test coverage/scoreboard metric, exclusion, threshold, regime cutoff, conformal offset, `gamma`, or `D_min`. All `v1.1.4` and `v1.1.5` artifacts remain untouched; every Phase 5A.2 output is written to a **new** filename suffixed `_nh5`. Provisional Holdout (`DST0445`–`DST0447`) remains sealed.

- **Causal `nan_hold` rule (applied identically to every policy — Naive, Marginal, Solhelm):** Added `nan_hold_min: int = 5` to the dwell controller using only data at timestamps `<= t`:
  - If **armed** and `alert_t` is `NaN` (telemetry gap), remain armed while the consecutive-`NaN` run length is `<= nan_hold_min`. Once it reaches `nan_hold_min + 1`, treat the input as `alert_t = 0` and de-arm normally once `D_min = 15 min` dwell has expired.
  - If **disarmed** and `alert_t` is `NaN`, remain disarmed (a `NaN` never arms a blocker).
  - A held minute counts toward armed minutes and duty %, and never creates a new rising edge.
  - `nan_hold_min = 0` reproduces the exact `v1.1.5` behavior (including `63` Solhelm switches on `DST0429` at Tier 0).
- **Transformer-targeted fleet rule (`T2`, `T3`):** Candidates are restricted strictly to substations hosting HV transformers on `case24_ieee_rts`. Rank those candidate substations by unblocked unit-`E` (`1.0 V/km`) `max` over northward (`0°`) and eastward (`90°`) fields of the maximum `|I_eff|` (A/phase) among the transformers at each substation (`k_ref = 0.92`, `split = True`). `T2` = top 2 transformer substations; `T3` = all 3 transformer substations. All other substations stay normally grounded. Naive topology-only fleets `K2/K3` (`(20, 15)` / `(20, 15, 17)`) are re-run under identical `nan_hold_min = 5` for apples-to-apples comparison.
- **AC power-flow solver settings:** Exact `GridEnv.run_power_flow_with_gic` with **no `pandapower` `recycle`**, `algorithm = "nr"`, `max_iteration = 100`, **warm-started** from the previous converged step (previous `E` step in sweeps; previous minute within each storm run — parallelized across runs, never within a single run).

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
- **v1.1.3 (2026-12-23, pre-registered prior to Calibration Mondrian/ACI evaluation):** updated §3.1 with live Wind `WI_OR_PRE` ephemeris verification (`194.1 R_E` min in `cal_44_summary.json`) and `AC_H0_MFI` missing `Q_FLAG` documentation (`0` extra non-fill bins flagged across 54 Training CDF flag files); added §8.3 pre-registering Storm-Regime (Mondrian) Log-Space CQR (`qhat_0.95` causal cutoffs locked at `(0.5, 1.5) V/km` after Training-OOF bin check) and Mondrian + Online ACI (strict `H`-step delay, `alpha_t in [0.005, 0.30]`, primary `gamma = 0.02`, sensitivity `gamma in {0.01, 0.05}`), retaining Marginal Log-Space CQR as an explicit ablation, evaluated via 5-fold event-grouped cross-calibration (`seed = 42`) across the 40 PASS Calibration storms.
- **v1.1.4 (2026-12-23, pre-unseal lock committed prior to any Test download):** added §8.4 locking Primary Policy as Static Mondrian Log-Space CQR `q95` with frozen full-40 `s1` offsets (`H=30`: `+0.014081 / +0.042880 / +0.302186`; `H=60`: `+0.027217 / +0.029967 / +0.282448`), comparison suite, full 10-threshold tier ladder (`2.086`–`15.500 V/km`), per-variable unshifted L1 source priority for 2017–2025 (`DSCOVR_H1_FC` ending `2019-06-27`), and post-unseal deviation rule; added `Test first opened (UTC)` field to §5. Provisional Holdout (`DST0445`–`DST0447`) remains sealed.
- **v1.1.5 (2026-12-23, diagnostic post-Test; does not alter locked v1.1.4 metrics):** added §8.5 specifying Phase 5A corrected lead-time definition, topology-only `K=2/K=3` partial-blocker fleet selection (`max(|GIC_N|, |GIC_E|)` at unit `E = 1 V/km`), causal `D_min = 15 min` dispatcher arming rules and switching-cost ledger, and exact `GridEnv` AC power flow (no `pandapower` `recycle`).
- **v1.1.6 (2026-12-23, diagnostic post-Test; does not alter locked v1.1.4 metrics):** added §8.6 specifying Phase 5A.2 causal `nan_hold_min = 5` rule (applied identically to Naive, Marginal, Solhelm), transformer-targeted fleets `T2`/`T3`, and deterministic warm-start NR solver settings (`max_iteration = 100`, no `pandapower` `recycle`).
