"""Headless tests for Phase 5B Storm Replay Dashboard data loader, ledgers, mapping, and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.app_data import (
    PEAK_MAP_END,
    PEAK_MAP_START,
    POLICY_KEYS,
    PRESETS,
    SEALED_HOLDOUT_IDS,
    build_availability_matrix,
    build_forecast_figure,
    build_grid_map_figure,
    build_voltage_gic_figure,
    compute_ledger_from_df,
    format_map_title_and_pill,
    format_regime_label,
    format_utc_clock,
    get_case24_topology,
    load_peak_bus_maps,
    load_replay_df,
    load_summary_nh5,
    load_target_y,
    naive_utc_to_index,
    timestamp_to_naive_utc,
    verify_manifest_artifacts,
    window_bounds,
)


def test_manifest_provenance_all_verified_and_holdout_absent() -> None:
    rows = verify_manifest_artifacts()
    assert len(rows) > 0
    bad = [r for r in rows if not r["verified"]]
    assert bad == [], f"Manifest verification failed: {bad}"
    for r in rows:
        for hid in SEALED_HOLDOUT_IDS:
            assert hid not in r["file"]


def test_all_four_presets_load_expected_schema_and_no_unexpected_nans() -> None:
    avail = build_availability_matrix()
    assert not avail.empty
    for hid in SEALED_HOLDOUT_IDS:
        assert hid not in set(avail["storm_id"])

    required_cols = {
        "timestamp_utc", "fleet_id", "bz_gsm", "v_sw_kms", "p_dyn_npa", "e_mag_vkm",
        "q50", "q95_raw", "u95_marginal", "u95_mondrian", "regime",
        "alert_naive", "alert_marginal", "alert_solhelm",
        "blocker_state_naive", "blocker_state_marginal", "blocker_state_solhelm",
        "nan_hold_active",
        "v_min_unblocked", "v_min_naive", "v_min_marginal", "v_min_solhelm",
        "max_ieff_unblocked", "max_ieff_naive", "max_ieff_marginal", "max_ieff_solhelm",
    }
    non_nan_cols = (
        "timestamp_utc", "fleet_id",
        "blocker_state_naive", "blocker_state_marginal", "blocker_state_solhelm",
        "nan_hold_active",
    )

    for p in PRESETS:
        m = avail[
            (avail["storm_id"] == p.storm_id)
            & (avail["k_ref"] == p.k_ref)
            & (avail["split"] == p.split)
            & (avail["fleet_id"] == p.fleet_id)
            & np.isclose(avail["threshold_vkm"], p.threshold_vkm)
        ]
        assert len(m) == 1, f"Preset {p.preset_id} missing or ambiguous in availability matrix"
        df = load_replay_df(m["file_path"].iloc[0])
        assert required_cols.issubset(df.columns)
        assert len(df) > 100
        for col in non_nan_cols:
            assert not df[col].isna().any(), f"Unexpected NaN in {col} for {p.preset_id}"
        # Grid output columns must be mostly finite (no all-NaN columns)
        for col in ("e_mag_vkm", "v_min_unblocked", "v_min_solhelm", "max_ieff_unblocked", "max_ieff_solhelm"):
            assert df[col].notna().sum() > 0.8 * len(df), f"Column {col} unexpectedly sparse in {p.preset_id}"


def test_full_storm_and_cumulative_end_ledgers_match_summary_nh5_exactly() -> None:
    avail = build_availability_matrix()
    summary = load_summary_nh5()
    fields = (
        "peak_ieff_a_phase", "min_ge_75a", "min_ge_25a",
        "v_min_pu", "min_lt_0.92", "switches", "armed_minutes", "armed_duty_pct", "fa_switches",
    )
    for p in PRESETS:
        m = avail[
            (avail["storm_id"] == p.storm_id)
            & (avail["k_ref"] == p.k_ref)
            & (avail["split"] == p.split)
            & (avail["fleet_id"] == p.fleet_id)
            & np.isclose(avail["threshold_vkm"], p.threshold_vkm)
        ]
        df = load_replay_df(m["file_path"].iloc[0])
        y_arr = load_target_y(p.storm_id, df["timestamp_utc"])

        full_calc = compute_ledger_from_df(df, y_arr, p.threshold_vkm, end_idx=None)
        cum_end = compute_ledger_from_df(df, y_arr, p.threshold_vkm, end_idx=len(df))
        ckey = f"{p.storm_id}_k{p.k_ref:.2f}_split{p.split}_{p.fleet_id}"
        ref = summary["ledgers"][ckey][f"{p.threshold_vkm:.3f}"]

        for pk in POLICY_KEYS:
            for fld in fields:
                assert full_calc[pk][fld] == ref[pk][fld], (
                    f"{p.preset_id} {pk} {fld}: app={full_calc[pk][fld]} != summary={ref[pk][fld]}"
                )
                assert cum_end[pk][fld] == full_calc[pk][fld], (
                    f"{p.preset_id} {pk} {fld}: cum_end={cum_end[pk][fld]} != full={full_calc[pk][fld]}"
                )


def test_bus_number_mapping_matches_case24_convention() -> None:
    topo = get_case24_topology()
    fm = topo["fleet_mapping"]
    assert sorted(fm["T3"]["bus_indices"]) == [10, 11, 23]
    assert sorted(fm["T3"]["case_buses"]) == [11, 12, 24]
    assert fm["T2"]["case_buses"] == [24, 11]
    assert sorted(fm["K3"]["bus_indices"]) == [15, 17, 20]
    assert sorted(fm["K3"]["case_buses"]) == [16, 18, 21]
    assert fm["K2"]["case_buses"] == [21, 16]


def test_figures_render_headlessly_at_gannon_peak() -> None:
    avail = build_availability_matrix()
    p0 = PRESETS[0]
    m = avail[
        (avail["storm_id"] == p0.storm_id)
        & (avail["k_ref"] == p0.k_ref)
        & (avail["split"] == p0.split)
        & (avail["fleet_id"] == p0.fleet_id)
        & np.isclose(avail["threshold_vkm"], p0.threshold_vkm)
    ]
    df = load_replay_df(m["file_path"].iloc[0])
    topo = get_case24_topology()
    vdf, gdf = load_peak_bus_maps()

    ts_target = "2024-05-11T02:06:00Z"
    idxs = np.where(df["timestamp_utc"].to_numpy() == ts_target)[0]
    assert len(idxs) == 1
    t_idx = int(idxs[0])
    ws, we = window_bounds(df, p0.storm_id, "Peak")
    assert PEAK_MAP_START <= df["ts"].iloc[t_idx] <= PEAK_MAP_END

    fig_fc = build_forecast_figure(df, p0.threshold_vkm, t_idx, ws, we)
    assert len(json.loads(fig_fc.to_json())["data"]) >= 5

    fig_vg = build_voltage_gic_figure(df, t_idx, ws, we, show_naive=True)
    assert len(json.loads(fig_vg.to_json())["data"]) == 8

    for armed_flag, label in ((0, "Do Nothing"), (1, "Solhelm armed")):
        bv = vdf[
            (vdf["k_ref"] == p0.k_ref)
            & (vdf["split"] == p0.split)
            & (vdf["fleet_id"] == p0.fleet_id)
            & (vdf["armed"] == armed_flag)
            & (vdf["timestamp_utc"] == ts_target)
        ].drop_duplicates(subset=["bus_id"])
        bg = gdf[
            (gdf["k_ref"] == p0.k_ref)
            & (gdf["split"] == p0.split)
            & (gdf["fleet_id"] == p0.fleet_id)
            & (gdf["armed"] == armed_flag)
            & (gdf["timestamp_utc"] == ts_target)
        ].drop_duplicates(subset=["bus_id"])
        assert len(bv) == 24
        assert len(bg) == 24
        fig_map = build_grid_map_figure(
            topology=topo,
            fleet_id=p0.fleet_id,
            armed=bool(armed_flag),
            split=p0.split,
            compare_label=label,
            bus_volt_rows=bv,
            bus_gic_rows=bg,
        )
        parsed = json.loads(fig_map.to_json())
        assert len(parsed["data"]) >= 4


def test_regime_label_mapping_float_int_and_nan() -> None:
    assert format_regime_label(0)[0] == "R0 Quiet"
    assert format_regime_label(0.0)[0] == "R0 Quiet"
    assert format_regime_label(1)[0] == "R1 Elevated"
    assert format_regime_label(1.0)[0] == "R1 Elevated"
    assert format_regime_label(2)[0] == "R2 Storm"
    assert format_regime_label(2.0)[0] == "R2 Storm"
    assert format_regime_label(np.nan)[0] == "Gap / NaN"
    assert format_regime_label(None)[0] == "Gap / NaN"
    # Distinct colors for R0/R1/R2
    assert format_regime_label(0)[1] == "#10B981"
    assert format_regime_label(1)[1] == "#F59E0B"
    assert format_regime_label(2)[1] == "#EF4444"


def test_naive_utc_slider_helpers_have_zero_timezone_drift() -> None:
    ts_utc = pd.Timestamp("2024-05-11T02:06:00Z")
    # Also simulate an IST timestamp pointing to the exact same instant
    ts_ist = ts_utc.tz_convert("Asia/Kolkata")
    dt_from_utc = timestamp_to_naive_utc(ts_utc)
    dt_from_ist = timestamp_to_naive_utc(ts_ist)
    assert dt_from_utc.tzinfo is None
    assert dt_from_ist.tzinfo is None
    assert dt_from_utc == dt_from_ist
    assert (dt_from_utc.hour, dt_from_utc.minute) == (2, 6)
    assert format_utc_clock(ts_utc) == "2024-05-11 02:06 UTC"
    assert format_utc_clock(ts_ist) == "2024-05-11 02:06 UTC"

    # Round-trip on a full 5460-minute window
    grid = pd.Series(pd.date_range("2024-05-09T19:30:00Z", periods=5460, freq="1min", tz="UTC"))
    idx_target = 3276  # 2024-05-11 02:06 UTC
    dt = timestamp_to_naive_utc(grid.iloc[idx_target])
    assert naive_utc_to_index(dt, grid, 0, len(grid) - 1) == idx_target


def test_map_title_and_pill_consistency_and_neutral_legend() -> None:
    # Do Nothing view NEVER says SOLHELM ARMED even when Solhelm is armed at t
    dn_when_armed = format_map_title_and_pill("T3", "Do Nothing", True)
    dn_when_disarmed = format_map_title_and_pill("T3", "Do Nothing", False)
    assert dn_when_armed == dn_when_disarmed
    assert dn_when_armed["use_armed"] is False
    assert dn_when_armed["title"] == "case24_ieee_rts • Do Nothing — Unblocked counterfactual"
    assert "SOLHELM" not in dn_when_armed["pill_text"]

    # Solhelm view reflects armed/disarmed identically in title and pill
    sol_on = format_map_title_and_pill("T3", "Solhelm armed", True)
    assert sol_on["use_armed"] is True
    assert sol_on["title"] == "case24_ieee_rts • Solhelm policy — Fleet T3 ARMED"
    assert sol_on["pill_text"] == "SOLHELM ARMED"

    sol_off = format_map_title_and_pill("T3", "Solhelm armed", False)
    assert sol_off["use_armed"] is False
    assert sol_off["title"] == "case24_ieee_rts • Solhelm policy — Fleet T3 DISARMED"
    assert sol_off["pill_text"] == "SOLHELM DISARMED"

    # Legend shape swatch for HV Trafo Bus must remain neutral #94A3B8 regardless of stress color
    topo = get_case24_topology()
    vdf, gdf = load_peak_bus_maps()
    ts_target = "2024-05-11T02:06:00Z"
    bv = vdf[(vdf["k_ref"] == 1.18) & (vdf["split"] == 0) & (vdf["fleet_id"] == "T3") & (vdf["armed"] == 0) & (vdf["timestamp_utc"] == ts_target)].drop_duplicates("bus_id")
    bg = gdf[(gdf["k_ref"] == 1.18) & (gdf["split"] == 0) & (gdf["fleet_id"] == "T3") & (gdf["armed"] == 0) & (gdf["timestamp_utc"] == ts_target)].drop_duplicates("bus_id")
    fig_dn = build_grid_map_figure(topo, "T3", False, 0, "Do Nothing", bv, bg, title_override=dn_when_armed["title"])
    hv_leg = [tr for tr in json.loads(fig_dn.to_json())["data"] if tr.get("name") == "HV Trafo Bus (11, 12, 24)"]
    assert len(hv_leg) == 1
    assert hv_leg[0]["marker"]["color"] == "#94A3B8"
