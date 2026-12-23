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
    compute_alert_lead_time_v2,
    dispatch_partial_blockers,
    per_trafo_ieff_a_per_phase,
    select_topology_fleet,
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
