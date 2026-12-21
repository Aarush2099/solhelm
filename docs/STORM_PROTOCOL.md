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
- **Causal resampling:** Native cadences (e.g., 16 s, 64 s) are binned onto a 1-minute UTC grid using right-closed bins `(t - 60 s, t]`, taking the mean of valid samples in each bin. Empty bins are masked (`NaN`), never interpolated. No centered windows.
- **ACE status flags:** Samples flagged as degraded by the instrument's quality indicators are treated as invalid and counted explicitly in the completeness table.
- **Completeness floors (§3.1, core window `onset - 6 h` to `end`):** `B_z >= 90%`, `v_sw >= 85%`.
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

## Changelog

- **v1.0.1 (2026-12-22):** year cutoffs set at 2003 and 2017 after catalog-only counts; single holdout rule set at `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and held-out split; exact midpoint overlap boundary rule written with odd-minute floor rounding. No L1, SuperMAG, or model data used.
- **v1.0.2 (2026-12-22):** committed §5 provisional holdout handling note; recorded Kyoto WDC `hour_dst` Best Available version (`0`/`10`/`20`), retrieval timestamp (`2026-12-21T19:18:05Z`), and SHA-256 hashes of both `dst_hourly.csv` and `dst_hourly_with_quality.csv` directly in §2; clarified that midpoint-adjusted padded windows affect quiet-time minutes used for false-alarm counting while leaving all core periods intact; corrected the record on `DST0447`: both `37bd904` and `HEAD` have `447` rows ending at `DST0447`, and the earlier "ends at DST0446" statement misread the merged-events list.
- **v1.0.3 (2026-12-22):** added §3 rules for Wind fallback gating (GSE X `>= 150 R_E` and date `>= 2004-07-01`; disabled if position file unavailable), causal right-closed `(t - 60 s, t]` 1-minute resampling (empty bins masked, never interpolated, no centered windows), ACE degraded-flag invalidation counted in completeness tables, and §3.1 completeness floors (`B_z >= 90%`, `v_sw >= 85%` over `onset - 6 h` to `end`).
