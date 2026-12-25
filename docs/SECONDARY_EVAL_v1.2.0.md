# Solhelm — Secondary Evaluation Report (v1.2.0)

> **Scope:** Secondary Evaluation on operational NOAA NCEI DSCOVR (`f1m`/`m1m`) telemetry. **Never replaces or merges into** locked `v1.1.4` Primary Test numbers.

## 1. Pre-Registration & Provenance

- **Pre-registration commit:** `c8612db7769320b5092c0580b488ff510b5266ef`
- **Official GitHub push UTC:** `2026-12-23T21:33:23Z`
- **OpenTimestamps proof:** `docs/PREREG_v1.2.0.md.ots`
- **First post-prereg NCEI download UTC:** `2026-12-23T21:34:45Z`
- **Archive base URL:** `https://archive.data.noaa.gov/satellite-spaceweather`
- **Verified timestamp shift:** `+1 min` causal shift (NCEI left-edge `[t, t+60s)` → Solhelm right-edge `(t-60s, t]`; proven on `DST0416` `2016-10-13` `m1m` vs `cal_1min`).
- **Step 0 Calibration-only schema files excluded from post-prereg check by name:** `oe_f1m_dscovr_s20161013000000_e20161013235959_p20161014022622_pub.nc.gz`, `oe_m1m_dscovr_s20161013000000_e20161013235959_p20161014022316_pub.nc.gz`
- **NCEI missing daily files (outages/unarchived):** `0`

## 2. Two-Part Bridge Check (Diagnostic Only)

| Group | Storms | med Δv_sw (km/s) | IQR Δv_sw | med ΔBz (nT) | IQR ΔBz | Δmarg q95 (pp) | Δtail q95 (pp) | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Group A (DSCOVR vs DSCOVR) | `3` | `9.21` | `16.31` | `-0.036` | `0.125` | `0.60` | `n/a` | **NO MATERIAL SHIFT** |
| Group B (ACE/Wind plasma vs NCEI) | `11` | `1.23` | `34.92` | `0.010` | `0.128` | `-1.61` | `-0.54` | **NO MATERIAL SHIFT** |

Flags per group:
- **group_a:** none
- **group_b:** none

### DST0429 (May 2024 Gannon) Lead Time v2 — v1.1.4 vs NCEI Bridge

| Threshold (V/km) | v1.1.4 lead (min) | NCEI lead (min) | NCEI relation |
| ---: | ---: | ---: | --- |
| `3.848` | `207.0` | `174.0` | `active_at_crossing` |
| `4.300` | `8.0` | `73.0` | `active_at_crossing` |
| `5.400` | `15.0` | `2.0` | `active_at_crossing` |
| `6.258` | `n/a` | `38.0` | `ended_within_H` |
| `6.900` | `n/a` | `n/a` | `missed` |

## 3. Secondary Storm Completeness Table (`DST0431`–`DST0444`)

**Total:** `7 PASS` / `7 FAIL` out of `14` events.

| Event | Onset UTC | Dst (nT) | Peak \|E\| (V/km) | Bz % | Vsw % | Np % | OTT % | Status | Reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `DST0431` | `2024-08-04T17:29:30Z` | `-100` | `0.583` | `99.72` | `99.17` | `99.17` | `100.00` | **PASS** | — |
| `DST0432` | `2024-08-12T05:29:30Z` | `-188` | `4.144` | `100.00` | `99.27` | `99.27` | `100.00` | **PASS** | — |
| `DST0433` | `2024-09-12T13:29:30Z` | `-121` | `0.582` | `100.00` | `98.99` | `98.99` | `100.00` | **PASS** | — |
| `DST0434` | `2024-09-17T03:29:30Z` | `-121` | `1.533` | `82.50` | `80.24` | `80.24` | `100.00` | **FAIL** | bz<90% (82.50%); v_sw<85% (80.24%) |
| `DST0435` | `2024-10-08T01:29:30Z` | `-148` | `1.917` | `84.69` | `84.27` | `84.27` | `100.00` | **FAIL** | bz<90% (84.69%); v_sw<85% (84.27%) |
| `DST0436` | `2024-10-10T18:29:30Z` | `-333` | `5.971` | `91.13` | `81.40` | `81.40` | `100.00` | **FAIL** | v_sw<85% (81.40%) |
| `DST0437` | `2024-11-09T12:29:30Z` | `-101` | `0.309` | `100.00` | `99.44` | `99.44` | `100.00` | **PASS** | — |
| `DST0438` | `2025-01-01T12:29:30Z` | `-212` | `1.278` | `80.76` | `78.94` | `78.94` | `100.00` | **FAIL** | bz<90% (80.76%); v_sw<85% (78.94%) |
| `DST0439` | `2025-04-16T14:29:30Z` | `-138` | `0.793` | `100.00` | `99.74` | `99.74` | `100.00` | **PASS** | — |
| `DST0440` | `2025-06-01T10:29:30Z` | `-119` | `1.617` | `100.00` | `98.18` | `98.18` | `100.00` | **PASS** | — |
| `DST0441` | `2025-06-13T20:29:30Z` | `-101` | `0.700` | `100.00` | `99.76` | `99.76` | `100.00` | **PASS** | — |
| `DST0442` | `2025-09-30T07:29:30Z` | `-106` | `0.653` | `0.00` | `0.00` | `0.00` | `99.76` | **FAIL** | bz<90% (0.00%); v_sw<85% (0.00%) |
| `DST0443` | `2025-11-06T06:29:30Z` | `-116` | `0.717` | `15.28` | `10.00` | `10.00` | `100.00` | **FAIL** | bz<90% (15.28%); v_sw<85% (10.00%) |
| `DST0444` | `2025-11-12T02:29:30Z` | `-217` | `3.642` | `86.84` | `52.50` | `52.50` | `100.00` | **FAIL** | bz<90% (86.84%); v_sw<85% (52.50%) |

## 4. Coverage Comparison: v1.2.0 Secondary vs Locked v1.1.4 Primary (Side-by-Side, Never Merged)

| Horizon | Metric | v1.2.0 Secondary (NCEI) | v1.1.4 Primary (locked) |
| ---: | --- | ---: | ---: |
| H=30 | Valid rows / storms | `22517` / `7` | — |
| H=30 | Tail rows (`Y >= 2.086`) / storms | `40` / `1` | `558` / `2` |
| H=30 | Mondrian q95 Marginal % | `96.17%` | `95.27%` |
| H=30 | Mondrian q95 R0_Quiet % | `96.15%` | `95.85%` |
| H=30 | Mondrian q95 R1_Elevated % | `96.36%` | `93.32%` |
| H=30 | Mondrian q95 R2_Storm % | `74.29%` | `94.27%` |
| H=30 | Mondrian q95 Tail (`Y >= 2.086`) % | `15.00%` | `78.32%` |
| H=30 | Marginal LogCQR q95 Tail % (ablation) | `10.00%` | `42.47%` |
| H=60 | Valid rows / storms | `22316` / `7` | — |
| H=60 | Tail rows (`Y >= 2.086`) / storms | `69` / `1` | `801` / `2` |
| H=60 | Mondrian q95 Marginal % | `96.28%` | `95.28%` |
| H=60 | Mondrian q95 R0_Quiet % | `96.71%` | `96.23%` |
| H=60 | Mondrian q95 R1_Elevated % | `95.50%` | `92.47%` |
| H=60 | Mondrian q95 R2_Storm % | `90.57%` | `95.75%` |
| H=60 | Mondrian q95 Tail (`Y >= 2.086`) % | `10.14%` | `78.90%` |
| H=60 | Marginal LogCQR q95 Tail % (ablation) | `8.70%` | `43.45%` |

### H=30 Scoreboard (`v1.2.0` Secondary, Tier 0 `2.086 V/km`)

| Policy | Miss ep / tot | Miss min / tot | FA ep / tot alert | Duty % |
| --- | ---: | ---: | ---: | ---: |
| Do Nothing | `1/1` | `40/40` | `0/0` | `0.00%` |
| Naive \|E\| >= 0.5x | `0/1` | `26/40` | `3/4` | `0.28%` |
| Naive q50 >= 0.5x | `0/1` | `26/40` | `0/1` | `0.16%` |
| Raw LGB q95 | `0/1` | `26/40` | `1/2` | `0.15%` |
| Marginal LogCQR q95 | `0/1` | `26/40` | `1/2` | `0.16%` |
| Mondrian LogCQR q90 | `0/1` | `25/40` | `1/2` | `0.18%` |
| Mondrian LogCQR q95 (PRIMARY) | `0/1` | `25/40` | `4/5` | `0.39%` |

## 5. Spotlight: `DST0436` (Oct 2024)

- **Catalog Dst min:** `-333 nT` | **Onset:** `2024-10-10T18:29:30Z` | **Peak \|E\|:** `5.971 V/km`
- **Completeness:** `Bz = 91.13%`, `Vsw = 81.40%`, `Np = 81.40%`, `OTT = 100.00%` → **FAIL** (`v_sw<85% (81.40%)`)

## 6. Additional Tier-0 Closed-Loop Counterfactuals (`k=1.18, split=F, T3, nan_hold=5`)

### `DST0432` (`max_cond=32.5528`, `NC=0`)

| Threshold | Policy | Peak \|I_eff\| | `≥75` | `V_min` | `<0.92` | Switches | Duty % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2.086` | `do_nothing` | `87.78` | `1` | `0.919878` | `1` | `0` | `0.00%` |
| `2.086` | `naive_e_05x` | `12.55` | `0` | `0.947090` | `0` | `2` | `0.82%` |
| `2.086` | `marginal_q95` | `15.78` | `0` | `0.946522` | `0` | `2` | `0.87%` |
| `2.086` | `solhelm_mond95` | `15.78` | `0` | `0.946522` | `0` | `2` | `1.04%` |
| `3.848` | `do_nothing` | `87.78` | `1` | `0.919878` | `1` | `0` | `0.00%` |
| `3.848` | `naive_e_05x` | `21.73` | `0` | `0.945964` | `0` | `1` | `0.37%` |
| `3.848` | `marginal_q95` | `87.78` | `1` | `0.919878` | `1` | `0` | `0.00%` |
| `3.848` | `solhelm_mond95` | `42.35` | `0` | `0.937428` | `0` | `1` | `0.37%` |


## 7. Provisional Holdout File-Existence Check (Metadata Only — Zero Content Downloaded)

Checked at `2026-12-23T21:35:23Z` via `S3 ListObjectsV2 HTTP directory listing only (zero file contents downloaded)`.

| Event | Window Days | DSCOVR `f1m` | DSCOVR `m1m` | SOLAR-1 `SWIPS` | SOLAR-1 `MAG` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DST0445` | `5` | `5/5` | `5/5` | `5/5` | `5/5` |
| `DST0446` | `3` | `3/3` | `3/3` | `3/3` | `0/3` |
| `DST0447` | `3` | `0/3` | `0/3` | `3/3` | `3/3` |

## 8. Limitations

Operational NOAA NCEI DSCOVR `f1m`/`m1m` files differ from CDAWeb science-quality L1 products (including different processing revisions and real-time operational flags). This Secondary Evaluation does not replace or merge into the locked `v1.1.4` Primary Test results. Grid counterfactuals use the synthetic `case24_ieee_rts` test network with fixed `k_ref` and split assumptions; they represent a what-if analysis in this synthetic test grid, not utility operational claims. Provisional Holdout events (`DST0445`–`DST0447`) remain sealed with zero file contents downloaded.
