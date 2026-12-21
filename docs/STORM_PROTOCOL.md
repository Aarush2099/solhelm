# Solhelm — Storm Catalog & Split Protocol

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
- **Wind `X_GSE` gate status (§3.1):** The Wind `X_GSE >= 150 R_E` gate is unverified against real position data until a Wind position file is read; the gate is currently date-only in practice.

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

## 9. Reporting

Raw file integrity is verified against the manifest; source-to-raw fidelity is not independently verified for the pilot.

## Changelog

- **v1.0.1 (2026-12-22):** year cutoffs set at 2003 and 2017 after catalog-only counts; single holdout rule set at `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and held-out split; exact midpoint overlap boundary rule written with odd-minute floor rounding. No L1, SuperMAG, or model data used.
- **v1.0.2 (2026-12-22):** committed §5 provisional holdout handling note; recorded Kyoto WDC `hour_dst` Best Available version (`0`/`10`/`20`), retrieval timestamp (`2026-12-21T19:18:05Z`), and SHA-256 hashes of both `dst_hourly.csv` and `dst_hourly_with_quality.csv` directly in §2; clarified that midpoint-adjusted padded windows affect quiet-time minutes used for false-alarm counting while leaving all core periods intact; corrected the record on `DST0447`: both `37bd904` and `HEAD` have `447` rows ending at `DST0447`, and the earlier "ends at DST0446" statement misread the merged-events list.
- **v1.0.3 (2026-12-22):** added §3 rules for Wind fallback gating (GSE X `>= 150 R_E` and date `>= 2004-07-01`; disabled if position file unavailable), causal right-closed `(t - 60 s, t]` 1-minute resampling (empty bins masked, never interpolated, no centered windows), ACE degraded-flag invalidation counted in completeness tables, and §3.1 completeness floors (`B_z >= 90%`, `v_sw >= 85%` over `onset - 6 h` to `end`).
- **v1.0.4 (`6264718`, committed `2026-12-21T20:02:03Z` / original IST `2026-12-22T01:32:03+05:30`, prospective; pre-registered before any second event):** kept `v_sw >= 85%` unchanged and documented its relationship to the `64 s` SWE cadence ceiling (`60 s / Δt_native = 93.75%`, `85% ≈ 0.907 × 93.75%`); defined the post-onset audit period as `[onset_utc, window_end_utc]` prospectively for events committed on or after `2026-12-22` (with `DST0319` reported under both definitions); documented fill/invalid exclusion (`v <= -1.0e30` for any variable, covering documented `-1.0e31`, or `Np <= 0` or `Vp <= 0`). DST0319 was analyzed under v1.0.3 and reported under both definitions in v1.0.4; it is not a v1.0.4 result.
