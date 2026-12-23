"""Unit tests for Phase 5A partial-blocker fleet, causal dispatcher, and lead-time v2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.control.dispatcher import (
    apply_hysteresis_dwell_with_nan_hold,
    compute_alert_lead_time_v2,
    dispatch_partial_blockers,
    per_trafo_ieff_a_per_phase,
    select_topology_fleet,
    select_transformer_blocker_fleet,
)
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv


def test_partial_fleet_reduces_blocked_gic_and_preserves_unblocked_kcl() -> None:
    cfg = load_config()
    env = GridEnv(cfg)
    fleet = select_topology_fleet(env, cfg, k=2)
    assert len(fleet.fleet_bus_indices) == 2
    assert not fleet.blocked_mask.all()

    # Check both N and E orientations at 8.0 V/km
    g_unb = solve_gic(env.gic_network, 8.0, 0.0, cfg, blocked_mask=None)
    g_blk = solve_gic(env.gic_network, 8.0, 0.0, cfg, blocked_mask=fleet.blocked_mask)
    assert g_blk.condition_number < float(cfg["grid"]["cond_number_limit"])

    # Blocked substations drop essentially to 0
    for idx in fleet.fleet_bus_indices:
        assert abs(g_blk.substation_gic_A[idx]) < 1e-3 * max(1.0, abs(g_unb.substation_gic_A[idx]))

    # Unblocked substations still carry nonzero KCL-conserving currents (sum ~ 0)
    unb_mask = ~fleet.blocked_mask
    assert np.max(np.abs(g_blk.substation_gic_A[unb_mask])) > 1.0
    assert abs(float(np.sum(g_blk.substation_gic_A))) < 1e-6

    # Transformer |I_eff| helper returns 3-phase A/phase values
    ieff_u = per_trafo_ieff_a_per_phase(env, g_unb.substation_gic_A, split_shared_hv_bus=True)
    assert ieff_u.shape == (len(env.trafo_hv_bus_idx),)
    assert np.all(ieff_u >= 0.0)


def test_dispatcher_is_strictly_causal_with_dwell_15() -> None:
    n = 60
    alert = np.zeros(n, dtype=bool)
    alert[10] = True  # single rising edge at t=10 -> must hold [10..24] (15 min)
    y_base = np.zeros(n, dtype=np.float64)

    res_base = dispatch_partial_blockers(alert, d_min=15, y_target=y_base, tier_threshold_vkm=2.086)
    assert not res_base.blocker_state[:10].any()
    assert res_base.blocker_state[10:25].all()
    assert not res_base.blocker_state[25:].any()

    # Perturb future alerts after t=18 and ALL Y targets -> past switch states [0..18] unchanged
    alert_pert = alert.copy()
    alert_pert[19:] = True
    y_pert = np.full(n, 99.0, dtype=np.float64)
    res_pert = dispatch_partial_blockers(alert_pert, d_min=15, y_target=y_pert, tier_threshold_vkm=2.086)
    assert np.array_equal(res_base.blocker_state[:19], res_pert.blocker_state[:19])


def test_dispatcher_ledger_hand_built_sequence() -> None:
    # Two separate rising edges (after dwell=15):
    #   ep1: trigger at 5 -> armed [5..19] (15 min); Y crosses inside [5..19] -> TRUE hit
    #   ep2: trigger at 30, 31 -> armed [30..44] (15 min); Y never crosses -> FALSE alarm
    alert = np.zeros(50, dtype=bool)
    alert[5] = True
    alert[30] = True
    alert[31] = True
    y = np.zeros(50, dtype=np.float64)
    y[12] = 3.0

    res = dispatch_partial_blockers(alert, d_min=15, y_target=y, tier_threshold_vkm=2.086)
    assert res.ledger.rising_edge_engagements == 2
    assert res.ledger.total_armed_minutes == 30
    assert np.isclose(res.ledger.armed_duty_pct, 60.0)
    assert res.ledger.false_alarm_engagements == 1


def test_lead_time_v2_never_chains_to_earlier_false_alarm() -> None:
    ts = pd.date_range("2024-05-11T00:00:00Z", periods=200, freq="1min", tz="UTC")
    on = np.zeros(200, dtype=bool)
    # Unrelated early false alarm [10..24] (ends 125 min before crossing at 150)
    on[10:25] = True
    cr = np.zeros(200, dtype=bool)
    cr[150] = True

    r_miss = compute_alert_lead_time_v2(ts, on, cr, horizon_min=30)
    assert r_miss["lead_min"] is None
    assert r_miss["relation"] == "missed"

    # Episode ending within [150-30, 150]: [110..124] -> lead = 150 - 110 = 40.0 min
    on[110:125] = True
    r_rec = compute_alert_lead_time_v2(ts, on, cr, horizon_min=30)
    assert r_rec["lead_min"] == 40.0
    assert r_rec["relation"] == "ended_within_H"

    # Active episode at crossing: [140..160] takes precedence -> lead = 150 - 140 = 10.0 min
    on[140:161] = True
    r_act = compute_alert_lead_time_v2(ts, on, cr, horizon_min=30)
    assert r_act["lead_min"] == 10.0
    assert r_act["relation"] == "active_at_crossing"


def test_nan_hold_single_nan_inside_alert_gives_one_switch() -> None:
    # Alert ON [5..25], 1-min NaN at t=22 (after dwell expired at t=19)
    alert = np.zeros(35, dtype=np.float64)
    alert[5:26] = 1.0
    alert[22] = np.nan

    # With nan_hold_min=0: NaN de-arms at 22, alert=1 re-arms at 23 -> 2 switches
    r0 = dispatch_partial_blockers(alert, d_min=15, nan_hold_min=0)
    assert r0.ledger.rising_edge_engagements == 2

    # With nan_hold_min=5: NaN at 22 is held -> 1 switch, held[22]=True
    r5 = dispatch_partial_blockers(alert, d_min=15, nan_hold_min=5)
    assert r5.ledger.rising_edge_engagements == 1
    assert r5.blocker_state[5:26].all()
    assert bool(r5.nan_hold_active[22])
    assert int(r5.nan_hold_active.sum()) == 1


def test_nan_hold_six_min_gap_dearms_after_dwell() -> None:
    # Alert ON [0..19] (dwell expired), then 6 consecutive NaNs [20..25], then 0s
    alert = np.zeros(35, dtype=np.float64)
    alert[:20] = 1.0
    alert[20:26] = np.nan

    state, held = apply_hysteresis_dwell_with_nan_hold(alert, d_min=15, nan_hold_min=5)
    assert state[:25].all()          # held through 5th consecutive NaN (t=24)
    assert held[20:25].all()
    assert not state[25]             # 6th consecutive NaN (t=25) treated as 0 -> de-arms
    assert not held[25]


def test_nan_hold_strict_causality_and_never_arms_disarmed() -> None:
    n = 40
    alert = np.full(n, np.nan, dtype=np.float64)
    # Leading NaNs must never arm a disarmed blocker
    r_all_nan = dispatch_partial_blockers(alert, d_min=15, nan_hold_min=5)
    assert not r_all_nan.blocker_state.any()
    assert r_all_nan.ledger.rising_edge_engagements == 0

    alert[10:26] = 1.0
    alert[26:29] = np.nan
    alert[29:] = 0.0
    y_base = np.zeros(n, dtype=np.float64)
    rb = dispatch_partial_blockers(alert, d_min=15, y_target=y_base, tier_threshold_vkm=2.086, nan_hold_min=5)

    # Perturb everything > t=27 (both alert and Y) -> state[:28] & held[:28] unchanged
    alert_p = alert.copy()
    alert_p[28:] = 1.0
    rp = dispatch_partial_blockers(alert_p, d_min=15, y_target=np.full(n, 99.0), tier_threshold_vkm=2.086, nan_hold_min=5)
    assert np.array_equal(rb.blocker_state[:28], rp.blocker_state[:28])
    assert np.array_equal(rb.nan_hold_active[:28], rp.nan_hold_active[:28])


def test_transformer_blocker_fleet_restricts_to_hv_trafo_buses() -> None:
    cfg = load_config()
    env = GridEnv(cfg)
    trafo_buses = set(env.trafo_hv_bus_idx.tolist())
    t2 = select_transformer_blocker_fleet(env, cfg, k=2)
    t3 = select_transformer_blocker_fleet(env, cfg, k=3)
    assert len(t2.fleet_bus_indices) == 2
    assert len(t3.fleet_bus_indices) == 3
    assert set(t2.fleet_bus_indices).issubset(trafo_buses)
    assert set(t3.fleet_bus_indices) == trafo_buses
    assert not t3.blocked_mask.all()
