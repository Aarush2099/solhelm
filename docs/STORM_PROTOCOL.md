# Solhelm — Storm Catalog & Split Protocol

## 2. Storm Event Identification & Window-Clipping Rule

- **Source:** Kyoto WDC hourly Dst index (`hour_dst`, Best Available: Final > Provisional > Real-time) stored in `data/catalog/dst_hourly.csv` (provenance-annotated derived copy in `data/catalog/dst_hourly_with_quality.csv` with `dst_quality` from HAPI `versionCode`: `0` = real-time, `1` = provisional, `2` = final major code).
- **Event definition:** Contiguous period where `Dst <= -100 nT`.
- **Merge rule:** Merge consecutive storm periods separated by strictly less than `24 hours` (`onset_next - end_prev < 24 h`).
- **Padding rule:** Pad each merged event period by `±24 hours` (`[onset - 24 h, end + 24 h]`).
- **Window-clipping rule (v1.0.1):** When two consecutive padded windows overlap (`window_end_i > window_start_{i+1}`), clip both padded windows symmetrically at the midpoint between `window_end_i` and `window_start_{i+1}` so no minute belongs to two event windows. Clipping applies **only to the padded window**, never to the underlying storm event period (`[onset, end]`).
- **Provisional flag:** Events with onset in the 12 months before the Dst retrieval timestamp (`2026-12-21T19:18:05Z`) are flagged `provisional = yes`.

## 5. Locked Chronological Splits (Option B, Pending Approval)

Defined strictly by event `onset_utc` from the Dst catalog (no L1, SuperMAG, or model data used):

| Split | Onset Cutoff (UTC) | Event Count |
| --- | --- | ---: |
| `train` | `< 2003-01-01` | 372 |
| `calibration` | `[2003-01-01, 2017-01-01)` | 44 |
| `test` (primary) | `[2017-01-01, 2026-01-01)` | 28 |
| `test` (provisional, held out) | `>= 2026-01-01` | 3 |
| **Total** | `1957–2026` | **447** |

## Changelog

- **v1.0.1 (2026-12-22):** year cutoffs set at 2003 and 2017 after catalog-only counts; 2026 events held out as provisional; windows clipped to avoid overlap. No L1, SuperMAG, or model data used.
