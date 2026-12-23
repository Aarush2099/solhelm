"""Topology-only partial-blocker fleet selection, causal dispatcher, and lead-time v2 (Phase 5A).

Follows STORM_PROTOCOL.md v1.1.5 §8.5 (diagnostic post-Test; does not alter locked v1.1.4 metrics).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from solhelm.control.alert_controller import _contiguous_runs, apply_hysteresis_dwell
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv


@dataclass(frozen=True)
class FleetSelection:
    """Topology-only ranked partial-blocker fleet on a GIC network."""

    k: int
    blocked_mask: np.ndarray
    fleet_bus_indices: tuple[int, ...]
    fleet_bus_ids: tuple[int, ...]
    unit_gic_n_abs: np.ndarray
    unit_gic_e_abs: np.ndarray
    unit_gic_max_abs: np.ndarray
    ranking: list[dict[str, Any]]


@dataclass(frozen=True)
class DispatchLedger:
    """Switching-cost ledger for a causal partial-blocker deployment."""

    rising_edge_engagements: int
    total_armed_minutes: int
    total_minutes: int
    armed_duty_pct: float
    false_alarm_engagements: int | None


@dataclass(frozen=True)
class DispatchResult:
    """Causal blocker arming vector and post-hoc switching-cost ledger."""

    blocker_state: np.ndarray
    ledger: DispatchLedger


def per_trafo_ieff_a_per_phase(
    env: GridEnv,
    substation_gic_a: np.ndarray,
    split_shared_hv_bus: bool = True,
) -> np.ndarray:
    """Return per-transformer |I_eff| in A/phase (3-phase: I_neutral = 3 * I_phase)."""
    i_sub = np.asarray(substation_gic_a, dtype=np.float64)
    i_neut = np.abs(i_sub[env.trafo_hv_bus_idx])
    if split_shared_hv_bus:
        i_neut = i_neut / env.trafo_hv_bus_share
    return i_neut / 3.0


def select_topology_fleet(
    env: GridEnv,
    cfg: dict[str, Any],
    k: int,
) -> FleetSelection:
    """Select top-K substations strictly from unblocked unit-E topology (N and E orientations).

    Never uses Test storm outcomes and never allows blocking all substations.
    """
    n_buses = env.gic_network.n_buses
    if k < 0 or k >= n_buses:
        raise ValueError(f"Fleet size k must satisfy 0 <= k < {n_buses}, got {k}")

    g_n = solve_gic(env.gic_network, 1.0, 0.0, cfg, blocked_mask=None)
    g_e = solve_gic(env.gic_network, 0.0, 1.0, cfg, blocked_mask=None)
    abs_n = np.abs(np.asarray(g_n.substation_gic_A, dtype=np.float64))
    abs_e = np.abs(np.asarray(g_e.substation_gic_A, dtype=np.float64))
    score = np.maximum(abs_n, abs_e)

    # Deterministic tie-break by bus index ascending
    order = sorted(range(n_buses), key=lambda i: (-float(score[i]), int(i)))
    fleet_idx = tuple(order[:k])
    fleet_ids = tuple(int(env.bus_ids[i]) for i in fleet_idx)

    blocked = np.zeros(n_buses, dtype=bool)
    for idx in fleet_idx:
        blocked[idx] = True

    ranking = [
        {
            "rank": rank + 1,
            "bus_idx": int(idx),
            "bus_id": int(env.bus_ids[idx]),
            "unit_gic_north_A": round(float(abs_n[idx]), 4),
            "unit_gic_east_A": round(float(abs_e[idx]), 4),
            "unit_gic_max_A": round(float(score[idx]), 4),
            "selected": idx in fleet_idx,
        }
        for rank, idx in enumerate(order)
    ]
    return FleetSelection(
        k=int(k),
        blocked_mask=blocked,
        fleet_bus_indices=fleet_idx,
        fleet_bus_ids=fleet_ids,
        unit_gic_n_abs=abs_n,
        unit_gic_e_abs=abs_e,
        unit_gic_max_abs=score,
        ranking=ranking,
    )


def dispatch_partial_blockers(
    raw_alert: np.ndarray,
    d_min: int = 15,
    y_target: np.ndarray | None = None,
    tier_threshold_vkm: float | None = None,
) -> DispatchResult:
    """Strictly causal partial-blocker dispatcher driven ONLY by `raw_alert` with dwell `d_min`.

    `y_target` and `tier_threshold_vkm`, when supplied, are inspected strictly post-hoc
    for counting false-alarm engagements (armed episodes with no crossing within H).
    """
    trig = np.asarray(raw_alert, dtype=bool)
    state = apply_hysteresis_dwell(trig, d_min=d_min)
    runs = _contiguous_runs(state)
    n = len(state)
    armed_min = int(np.sum(state))
    duty = 100.0 * armed_min / n if n > 0 else 0.0

    fa_eng: int | None = None
    if y_target is not None and tier_threshold_vkm is not None:
        y_arr = np.asarray(y_target, dtype=np.float64)
        if y_arr.shape != state.shape:
            raise ValueError("y_target shape must match raw_alert shape")
        cross = y_arr >= float(tier_threshold_vkm)
        fa_eng = sum(1 for a, b in runs if not np.any(cross[a:b]))

    ledger = DispatchLedger(
        rising_edge_engagements=len(runs),
        total_armed_minutes=armed_min,
        total_minutes=n,
        armed_duty_pct=duty,
        false_alarm_engagements=fa_eng,
    )
    return DispatchResult(blocker_state=state, ledger=ledger)


def compute_alert_lead_time_v2(
    timestamps: pd.DatetimeIndex | np.ndarray,
    alert_on: np.ndarray,
    raw_crossing: np.ndarray,
    horizon_min: int = 30,
) -> dict[str, Any]:
    """Corrected Phase 5A lead-time helper (v1.1.5 §8.5).

    For the first crossing minute `t_cross`:
      lead_min = t_cross - t_ep_start
    where `t_ep_start` is the start of the contiguous alert episode either active
    at `t_cross` or ending within `[t_cross - horizon_min, t_cross]`.
    Returns `lead_min = None` if no such episode exists (missed). Never chains back
    to an unrelated earlier false-alarm episode.
    """
    ts = pd.DatetimeIndex(timestamps)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    on = np.asarray(alert_on, dtype=bool)
    cr = np.asarray(raw_crossing, dtype=bool)
    if not (len(ts) == len(on) == len(cr)):
        raise ValueError("timestamps, alert_on, and raw_crossing must share equal length")

    if not np.any(cr):
        return {"crossed": False, "t_cross_utc": None, "t_ep_start_utc": None, "t_ep_end_utc": None, "relation": "no_crossing", "lead_min": None}

    idx_cross = int(np.where(cr)[0][0])
    t_cross = ts[idx_cross]
    t_win_lo = t_cross - pd.Timedelta(minutes=horizon_min)

    runs = _contiguous_runs(on)
    active_ep: tuple[int, int] | None = None
    recent_ep: tuple[int, int] | None = None
    for a, b in runs:
        if a <= idx_cross < b:
            active_ep = (a, b)
            break
        ep_end = ts[b - 1]
        if t_win_lo <= ep_end <= t_cross:
            recent_ep = (a, b)  # keep latest ending inside [t_cross - H, t_cross]

    chosen = active_ep if active_ep is not None else recent_ep
    if chosen is None:
        return {
            "crossed": True,
            "t_cross_utc": t_cross.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "t_ep_start_utc": None,
            "t_ep_end_utc": None,
            "relation": "missed",
            "lead_min": None,
        }

    a, b = chosen
    t_start = ts[a]
    t_end = ts[b - 1]
    lead_min = round((t_cross - t_start).total_seconds() / 60.0, 1)
    return {
        "crossed": True,
        "t_cross_utc": t_cross.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t_ep_start_utc": t_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t_ep_end_utc": t_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "relation": "active_at_crossing" if active_ep is not None else "ended_within_H",
        "lead_min": lead_min,
    }
