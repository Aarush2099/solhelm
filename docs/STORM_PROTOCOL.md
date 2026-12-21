# Solhelm — Storm Catalog & Split Protocol

## 2. Storm Event Identification & Midpoint Boundary Rule

- **Source:** Kyoto WDC hourly Dst index (`hour_dst`, Best Available: Final > Provisional > Real-time) stored in `data/catalog/dst_hourly.csv` (provenance-annotated derived copy in `data/catalog/dst_hourly_with_quality.csv` with `dst_quality` from HAPI `versionCode`: `0` = real-time, `1` = provisional, `2` = final major code).
- **Event definition:** Contiguous period where `Dst <= -100 nT`.
- **Merge rule:** Merge consecutive storm periods separated by strictly less than `24 hours` (`onset_next - end_prev < 24 h`).
- **Padding rule:** Pad each merged event period by `±24 hours` (`[onset - 24 h, end + 24 h]`).
- **Overlap boundary rule (v1.0.1):** For each pair of adjacent events whose padded windows overlap (`window_end_i > window_start_{i+1}`), set the boundary at the midpoint of the overlap. The earlier event's `window_end_utc` becomes the midpoint, and the later event's `window_start_utc` becomes the midpoint. For odd-minute overlaps, round the midpoint down to the earlier minute (`window_start_{i+1} + floor((window_end_i - window_start_{i+1}) / 2)` in whole minutes). This adjustment applies **only to the padded window**, never to the underlying storm event period (`[onset, end]`).
- **Provisional flag:** Events with `onset_utc >= 2025-12-21T19:18:05Z` (12 months before the Dst retrieval timestamp `2026-12-21T19:18:05Z`) are flagged `provisional = yes`.

## 5. Locked Chronological Splits (Option B, Pending Approval)

Defined strictly by event `onset_utc` from the Dst catalog (no L1, SuperMAG, or model data used). The single holdout rule uses `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and the held-out split:

| Split | Onset Cutoff (UTC) | Event Count |
| --- | --- | ---: |
| `train` | `< 2003-01-01T00:00:00Z` | 372 |
| `calibration` | `[2003-01-01T00:00:00Z, 2017-01-01T00:00:00Z)` | 44 |
| `test` (primary) | `[2017-01-01T00:00:00Z, 2025-12-21T19:18:05Z)` | 28 |
| `test` (provisional, held out) | `>= 2025-12-21T19:18:05Z` | 3 |
| **Total** | `1957–2026` | **447** |

## Changelog

- **v1.0.1 (2026-12-22):** year cutoffs set at 2003 and 2017 after catalog-only counts; single holdout rule set at `onset_utc >= 2025-12-21T19:18:05Z` (12 months before retrieval timestamp `2026-12-21T19:18:05Z`) for both `provisional = yes` and held-out split; exact midpoint overlap boundary rule written with odd-minute floor rounding. No L1, SuperMAG, or model data used.
