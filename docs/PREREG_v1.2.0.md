# Solhelm — Pre-Registration for Secondary Evaluation (v1.2.0)

**Status:** PRE-REGISTERED AND LOCKED prior to downloading any Bridge (`DST0417`–`DST0430`) or Secondary (`DST0431`–`DST0444`) NOAA NCEI DSCOVR file.  
**Relationship to v1.1.4 Primary Test:** This document defines a **Secondary Evaluation** on an operational L1 product (NOAA NCEI DSCOVR `f1m`/`m1m`). It **never replaces, modifies, or merges into** the locked `v1.1.4` Primary Test numbers (`test_frozen_eval.json`, `test_counterfactuals_exact_gridenv.json`, `test_spotlight_leadtime_v2.json`).  
**Provisional Holdout:** `DST0445`–`DST0447` (onset ≥ `2025-12-21T19:18:05Z`) remain **SEALED**. Zero file contents are downloaded or read for those windows; only HTTP directory listings / HEAD existence checks are permitted.

---

## 1. Storm Set (Fixed in Advance)

Exactly the **14 events** `DST0431`–`DST0444` as defined in `data/catalog/events_dst_le_m100.csv` (no additions, substitutions, or removals after inspecting NCEI data):

`DST0431`, `DST0432`, `DST0433`, `DST0434`, `DST0435`, `DST0436`, `DST0437`, `DST0438`, `DST0439`, `DST0440`, `DST0441`, `DST0442`, `DST0443`, `DST0444`.

Bridge Check diagnostic storms (previously opened under `v1.1.4` Primary Test, never re-tuned):
- **Group A (`DST0417`–`DST0419`, 3 storms, 2017–2018):** same-spacecraft CDAWeb DSCOVR (MAG + Plasma) vs. NCEI DSCOVR (MAG + Plasma).
- **Group B (`DST0420`–`DST0430`, 11 storms, 2021–2024, incl. `DST0423` & `DST0429`):** `v1.1.4` (DSCOVR MAG + ACE/Wind plasma) vs. NCEI DSCOVR (MAG + Plasma).

---

## 2. Input Source, Verified Schema & Causal Alignment (Step 0 Calibration-Only Proof)

The legacy URL `https://www.ngdc.noaa.gov/dscovr/data/` redirects to the NOAA NCEI cloud archive portal:
- **Archive Base URL (S3-compatible HTTP):** `https://archive.data.noaa.gov/satellite-spaceweather`
- **Plasma 1-min prefix (`f1m`):** `DSCOVR/DSCOVR/FC/f1m/YYYY/MM/oe_f1m_dscovr_sYYYYMMDD000000_eYYYYMMDD235959_p*_pub.nc.gz`
- **Magnetometer 1-min prefix (`m1m`):** `DSCOVR/DSCOVR/MAG/m1m/YYYY/MM/oe_m1m_dscovr_sYYYYMMDD000000_eYYYYMMDD235959_p*_pub.nc.gz`
- **SOLAR-1 (`SWFO-L1`) prefix (existence check only):** `SWFO/SOLAR-1/{SWIPS,MAG}/`

Verified pre-prereg on strictly **one Calibration-era day (`2016-10-13`, inside `DST0416`)**:
- `oe_f1m_dscovr_s20161013000000_e20161013235959_p20161014022622_pub.nc.gz` (`sha256: af86e6e9aebd414d7c077c911b2413c6ad20c3055fad4ce34a68d33f4d7d2c15`, `pre_prereg_calibration_only: true`)
- `oe_m1m_dscovr_s20161013000000_e20161013235959_p20161014022316_pub.nc.gz` (`sha256: eb9845528e4d853fdb46c0324b30d47f4706d3320babbb60d84606f4739e27a7`, `pre_prereg_calibration_only: true`)

### Variable Mapping
| Solhelm Column | NCEI NetCDF Variable | File | Units | Coordinate Frame |
| --- | --- | --- | --- | --- |
| `bx_gsm` | `bx_gsm` | `m1m` | nT | GSM |
| `by_gsm` | `by_gsm` | `m1m` | nT | GSM |
| `bz_gsm` | `bz_gsm` | `m1m` | nT | GSM |
| `v_sw_kms` | `proton_speed` | `f1m` | km/s | scalar speed |
| `np_cm3` | `proton_density` | `f1m` | cm⁻³ | scalar density |
| `p_dyn_npa` | `1.6726e-6 * np_cm3 * v_sw_kms**2` | derived causally | nPa | — |

### Fill-Value & Quality-Flag Masking Rule (Locked)
- **MAG (`m1m`):** Mask a sample to `NaN` if `val <= -99990.0` (`missing_value = -99999.0`), `not isfinite(val)`, `fill_flag != 0`, `overall_quality == 2` (error), `calibration_mode_flag != 0`, `maneuver_flag != 0`, or `possible_saturation_flag != 0`. (Note: `overall_quality == 1` suspect is logged in diagnostics; `overall_quality == 2` and explicit error/mode flags are masked.)
- **Plasma (`f1m`):** Mask a sample to `NaN` if `val <= -99990.0` (`missing_value = -99999.0`), `not isfinite(val)`, `val <= 0.0` (for both `proton_speed` and `proton_density`), `fill_flag != 0`, `overall_quality == 2` (error), `calibration_mode_flag != 0`, `maneuver_flag != 0`, or the variable's explicit bad flag (`bad_proton_speed_flag != 0` for speed, `bad_proton_density_flag != 0` for density).
- **Gap handling:** Strict **no interpolation**. Missing minutes remain `NaN`, identical to `v1.1.4`.
- **Multiple revisions:** When multiple `p*_pub.nc.gz` processing timestamps exist for the same UTC day, select the lexicographically latest (most recent `p*`) file and log its exact URL and SHA-256.

### Verified Bin-Edge Timestamp Convention & Causal Shift (`+1 min`)
On `2016-10-13`, NCEI `time` runs `2016-10-13T00:00:00Z .. 2016-10-13T23:59:00Z` (`step = 60000 ms`, `1440` rows). Cross-checking `m1m` GSM magnetic field components against the already-cached `DST0416` right-closed `(t - 60 s, t]` `cal_1min` series yielded:
- `bx_gsm`: `shift = 0 min` → `r = 0.989047` (`mean|Δ| = 0.389 nT`); **`shift = +1 min` → `r = 0.999900` (`mean|Δ| = 0.196 nT`)**
- `by_gsm`: `shift = 0 min` → `r = 0.997402` (`mean|Δ| = 0.448 nT`); **`shift = +1 min` → `r = 0.999987` (`mean|Δ| = 0.143 nT`)**
- `bz_gsm`: `shift = 0 min` → `r = 0.997248` (`mean|Δ| = 0.330 nT`); **`shift = +1 min` → `r = 0.999976` (`mean|Δ| = 0.045 nT`)**

Therefore, NCEI 1-minute timestamps are **left-edge bin-start `[t, t + 60 s)`**. To satisfy Solhelm's strict right-edge `(t - 60 s, t]` causality invariant, **every NCEI `f1m` and `m1m` timestamp is shifted by exactly `+1 minute` (`timestamp_utc = raw_time + 1 min`)** before aligning to the 1-minute storm grid.

---

## 3. Completeness & Feature Floors (Identical to v1.1.4)

- **§3.1 L1 core-window floors** (`[onset_utc - 6 h, end_utc]`): `B_z ≥ 90.0%` valid and `v_sw ≥ 85.0%` valid.
- **§3.2 Ground OTT full-window floor:** `OTT ≥ 90.0%` valid (using `mask_supermag_sentinels()`).
- **Feature validity (`feat_ok`):** Identical `build_storm_feature_frame(...)` logic from `src/solhelm/models/features.py` (no changes).
- **Failure reporting:** Any storm failing §3.1 or §3.2 (including post-July-15-2025 spacecraft safe-hold/bus anomaly gaps) is reported explicitly as `FAIL` with its exact cause and measured fractions—never silently dropped.

---

## 4. Frozen Models, Locked Offsets, Tiers & Metrics

Read verbatim from `data/raw/models/frozen_models_manifest.json` (`8` LightGBM quantile models, `n_train_storms = 48`, `n_features = 154`, `seed = 42`):

| Horizon | Quantile | File Path | SHA-256 |
| ---: | ---: | --- | --- |
| 30 min | 0.05 | `data/raw/models/lgbm_train48_h30_q05.txt` | `74f2e6039769619a6a0eb4a25bc47313bbf0800886d10f8bb36fd1d47d50eed3` |
| 30 min | 0.50 | `data/raw/models/lgbm_train48_h30_q50.txt` | `663a8cf187ccd9132991f2ce09cda26c7fb1667787fd75120d6b5cb97fcc972c` |
| 30 min | 0.90 | `data/raw/models/lgbm_train48_h30_q90.txt` | `6f87da31cc2631a183e5ca7586c4a216183e47de7c8de4ca2d1a59cecbf4aca2` |
| 30 min | 0.95 | `data/raw/models/lgbm_train48_h30_q95.txt` | `3a0088c3d25765b8bc4008c744283e5a910570778139ff8837982e5f3774a8ea` |
| 60 min | 0.05 | `data/raw/models/lgbm_train48_h60_q05.txt` | `edf4e9f928cae6acef05b2f6099a4251378bd7e6aeb88d7b0c2276cccefed982` |
| 60 min | 0.50 | `data/raw/models/lgbm_train48_h60_q50.txt` | `81c1ffb187b5d8f3cd19b71efded9d69003408e1828d3150d7bb6053ae44fd5d` |
| 60 min | 0.90 | `data/raw/models/lgbm_train48_h60_q90.txt` | `68b6cf33bc31b314a54f7aeee0e7727d43ee3ed984053fc36fb80c0a8598bbd2` |
| 60 min | 0.95 | `data/raw/models/lgbm_train48_h60_q95.txt` | `73d0895aa8fcc4aba6f7bb4d7a14ce7dd9854b031ffd1329ccb9fbc72faef73d` |

Locked conformal offsets (`data/raw/phase3c_locked_offsets.json`, SHA-256 `afd742961512f7fb2896a8f6045db7f0a8436b252f808fa880064dfaba28a9f5`):
- **H=30 (primary) Mondrian `q95` `s1`:** `R0_Quiet = +0.014081`, `R1_Elevated = +0.042880`, `R2_Storm = +0.302186`
- **H=30 Marginal `q95` `s1`:** `+0.022452`
- **H=30 Mondrian `q90` `s1`:** `R0_Quiet = +0.006251`, `R1_Elevated = +0.026360`, `R2_Storm = +0.233939`
- **H=60 (secondary) Mondrian `q95` `s1`:** `R0_Quiet = +0.027217`, `R1_Elevated = +0.029967`, `R2_Storm = +0.282448`
- **H=60 Marginal `q95` `s1`:** `+0.036289`
- **H=60 Mondrian `q90` `s1`:** `R0_Quiet = +0.012957`, `R1_Elevated = +0.027359`, `R2_Storm = +0.232373`

**Tier Ladder (V/km):** `2.086`, `3.848`, `4.300`, `5.400`, `6.258`, `6.900`, `8.800`, `9.600`, `11.100`, `15.500`.  
**Dwell & NaN-hold:** `D_min = 15 min` (scoreboard uses `v1.1.4` `apply_hysteresis_dwell`; closed-loop `GridEnv` counterfactuals use `v1.1.6` `nan_hold_min = 5`, `max_iteration = 100` warm-start, no `recycle`, `k_ref = 1.18`, `split = False`, `T3` fleet).  
**Metrics:** marginal, `R0_Quiet`, `R1_Elevated`, `R2_Storm`, and tail (`Y >= 2.086 V/km`) coverage; episode- and minute-level missed crossings; false-alarm episodes; duty %; and `v2` non-chaining lead times.

---

## 5. Two-Part Bridge Check & Material-Shift Thresholds (Locked Now)

Evaluated separately on **Group A (`DST0417`–`DST0419`)** and **Group B (`DST0420`–`DST0430`)** as diagnostic checks only (no recalibration or tuning allowed).

Data-source shift is declared **MATERIAL** on a group if **any** of the following thresholds is exceeded:
1. `|median Δv_sw| > 15.0 km/s`
2. `|median ΔBz| > 0.5 nT`
3. `|Δ marginal q95 coverage| > 2.0 pp` (Primary Mondrian Log-Space CQR `q95`, `H=30`)
4. On Group B (where `Y >= 2.086 V/km` tail exists): `|Δ tail coverage| > 5.0 pp` (`H=30`)

---

## 6. Timestamp Ordering Proof

The official pre-registration timestamp is the **UTC time this commit reached GitHub** (recorded from the GitHub API after push and stored in `data/raw/ncei/MANIFEST_ncei.json["prereg_pushed_utc"]`), independently anchored by the OpenTimestamps proof `docs/PREREG_v1.2.0.md.ots`. Every Bridge (`DST0417`–`DST0430`) and Secondary (`DST0431`–`DST0444`) NCEI download timestamp MUST be strictly greater than `prereg_pushed_utc`. The two Step 0 `DST0416` Calibration schema-check files are logged in `MANIFEST_ncei.json["schema_check_files"]` with `pre_prereg_calibration_only: true` and excluded from the post-prereg assertion **by explicit filename**.
