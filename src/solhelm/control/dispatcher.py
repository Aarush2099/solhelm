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
    """Causal blocker arming vector, NaN-hold indicator, and post-hoc switching-cost ledger."""

    blocker_state: np.ndarray
    ledger: DispatchLedger
    nan_hold_active: np.ndarray | None = None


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
    """Select top-K substations strictly from unblocked unit-E topology (N and E orientations)."""
    n_buses = env.gic_network.n_buses
    if k < 0 or k >= n_buses:
        raise ValueError(f"Fleet size k must satisfy 0 <= k < {n_buses}, got {k}")

    g_n = solve_gic(env.gic_network, 1.0, 0.0, cfg, blocked_mask=None)
    g_e = solve_gic(env.gic_network, 0.0, 1.0, cfg, blocked_mask=None)
    abs_n = np.abs(np.asarray(g_n.substation_gic_A, dtype=np.float64))
    abs_e = np.abs(np.asarray(g_e.substation_gic_A, dtype=np.float64))
    score = np.maximum(abs_n, abs_e)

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


def transformer_mapping_table(env: GridEnv) -> list[dict[str, Any]]:
    """Return consistent mapping of HV transformers with 0-based indices and case24 bus numbers."""
    rows: list[dict[str, Any]] = []
    for ti, trow in env.base_net.trafo.iterrows():
        hv_idx = int(trow["hv_bus"])
        lv_idx = int(trow["lv_bus"])
        hv_name = str(env.base_net.bus.loc[hv_idx, "name"])
        lv_name = str(env.base_net.bus.loc[lv_idx, "name"])
        hv_kv = float(env.base_net.bus.loc[hv_idx, "vn_kv"])
        lv_kv = float(env.base_net.bus.loc[lv_idx, "vn_kv"])
        rows.append({
            "trafo_idx": int(ti),
            "hv_bus_idx": hv_idx,
            "hv_bus_name": hv_name,
            "hv_label": f"{hv_idx} (case bus {hv_name})",
            "hv_kv": hv_kv,
            "lv_bus_idx": lv_idx,
            "lv_bus_name": lv_name,
            "lv_label": f"{lv_idx} (case bus {lv_name})",
            "lv_kv": lv_kv,
        })
    return rows


def select_transformer_blocker_fleet(
    env: GridEnv,
    cfg: dict[str, Any],
    k: int,
) -> FleetSelection:
    """Select top-K transformer-hosting substations ranked by unit-E max |I_eff| (A/phase).

    Strictly restricts candidates to substations hosting HV transformers on `case24_ieee_rts`.
    Ranks candidates by max over northward (0°) and eastward (90°) unit E = 1.0 V/km fields
    of the max |I_eff| among transformers at each substation (at k_ref=0.92, split=True).
    """
    trafo_bus_indices = sorted({int(i) for i in env.trafo_hv_bus_idx.tolist()})
    if k < 0 or k > len(trafo_bus_indices):
        raise ValueError(f"Transformer fleet size k must satisfy 0 <= k <= {len(trafo_bus_indices)}, got {k}")

    c_rank = dict(cfg)
    c_grid = dict(cfg["grid"])
    c_grid["k_ref_500kv"] = 0.92
    c_rank["grid"] = c_grid

    g_n = solve_gic(env.gic_network, 1.0, 0.0, c_rank, blocked_mask=None)
    g_e = solve_gic(env.gic_network, 0.0, 1.0, c_rank, blocked_mask=None)
    ie_n = per_trafo_ieff_a_per_phase(env, g_n.substation_gic_A, split_shared_hv_bus=True)
    ie_e = per_trafo_ieff_a_per_phase(env, g_e.substation_gic_A, split_shared_hv_bus=True)

    sub_n: dict[int, float] = {}
    sub_e: dict[int, float] = {}
    sub_max: dict[int, float] = {}
    for bi in trafo_bus_indices:
        t_mask = env.trafo_hv_bus_idx == bi
        vn = float(np.max(ie_n[t_mask]))
        ve = float(np.max(ie_e[t_mask]))
        sub_n[bi] = vn
        sub_e[bi] = ve
        sub_max[bi] = max(vn, ve)

    order = sorted(trafo_bus_indices, key=lambda i: (-sub_max[i], i))
    fleet_idx = tuple(order[:k])
    fleet_ids = tuple(int(env.bus_ids[i]) for i in fleet_idx)

    n_buses = env.gic_network.n_buses
    blocked = np.zeros(n_buses, dtype=bool)
    for idx in fleet_idx:
        blocked[idx] = True

    abs_n_all = np.zeros(n_buses, dtype=np.float64)
    abs_e_all = np.zeros(n_buses, dtype=np.float64)
    max_all = np.zeros(n_buses, dtype=np.float64)
    for bi in trafo_bus_indices:
        abs_n_all[bi] = sub_n[bi]
        abs_e_all[bi] = sub_e[bi]
        max_all[bi] = sub_max[bi]

    ranking = [
        {
            "rank": rank + 1,
            "bus_idx": int(idx),
            "bus_id": int(env.bus_ids[idx]),
            "case_bus_name": str(env.base_net.bus.loc[idx, "name"]),
            "label": f"{idx} (case bus {env.base_net.bus.loc[idx, 'name']})",
            "unit_ieff_north_A_phase": round(sub_n[idx], 4),
            "unit_ieff_east_A_phase": round(sub_e[idx], 4),
            "unit_ieff_max_A_phase": round(sub_max[idx], 4),
            "selected": idx in fleet_idx,
        }
        for rank, idx in enumerate(order)
    ]
    return FleetSelection(
        k=int(k),
        blocked_mask=blocked,
        fleet_bus_indices=fleet_idx,
        fleet_bus_ids=fleet_ids,
        unit_gic_n_abs=abs_n_all,
        unit_gic_e_abs=abs_e_all,
        unit_gic_max_abs=max_all,
        ranking=ranking,
    )


def apply_hysteresis_dwell_with_nan_hold(
    raw_alert: np.ndarray,
    d_min: int = 15,
    nan_hold_min: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal dwell controller with bounded NaN-gap hold (STORM_PROTOCOL v1.1.6 §8.6).

    - When armed and alert_t is NaN: stay armed while consecutive-NaN run <= nan_hold_min.
      Once it reaches nan_hold_min + 1, treat as alert=0 and de-arm once dwell expires.
    - When disarmed and alert_t is NaN: stay disarmed (NaN never arms).
    - Held minutes count as armed minutes and duty; they never create a new rising edge.
    - nan_hold_min = 0 reproduces exact v1.1.5 behavior (NaN immediately treated as 0).
    """
    if d_min < 1:
        raise ValueError(f"d_min must be >= 1, got {d_min}")
    if nan_hold_min < 0:
        raise ValueError(f"nan_hold_min must be >= 0, got {nan_hold_min}")

    arr = np.asarray(raw_alert, dtype=np.float64)
    n = len(arr)
    u = np.zeros(n, dtype=bool)
    held = np.zeros(n, dtype=bool)

    on = False
    dwell_remaining = 0
    nan_run = 0
    for t in range(n):
        val = arr[t]
        is_nan = bool(np.isnan(val))
        if is_nan:
            nan_run += 1
            if on:
                if nan_run <= nan_hold_min:
                    u[t] = True
                    held[t] = True
                    if dwell_remaining > 0:
                        dwell_remaining -= 1
                else:
                    if dwell_remaining > 0:
                        u[t] = True
                        dwell_remaining -= 1
                    else:
                        on = False
                        u[t] = False
            else:
                u[t] = False
        else:
            nan_run = 0
            trig = bool(val >= 0.5)
            if not on:
                if trig:
                    on = True
                    dwell_remaining = d_min - 1
                    u[t] = True
            else:
                if dwell_remaining > 0:
                    u[t] = True
                    dwell_remaining -= 1
                else:
                    if trig:
                        u[t] = True
                    else:
                        on = False
                        u[t] = False
    return u, held


def dispatch_partial_blockers(
    raw_alert: np.ndarray,
    d_min: int = 15,
    y_target: np.ndarray | None = None,
    tier_threshold_vkm: float | None = None,
    nan_hold_min: int = 0,
) -> DispatchResult:
    """Strictly causal partial-blocker dispatcher driven ONLY by `raw_alert` with dwell `d_min`.

    `y_target` and `tier_threshold_vkm`, when supplied, are inspected strictly post-hoc
    for counting false-alarm engagements (armed episodes with no crossing within H).
    """
    if nan_hold_min > 0 or np.issubdtype(np.asarray(raw_alert).dtype, np.floating):
        state, held = apply_hysteresis_dwell_with_nan_hold(raw_alert, d_min=d_min, nan_hold_min=nan_hold_min)
    else:
        state = apply_hysteresis_dwell(np.asarray(raw_alert, dtype=bool), d_min=d_min)
        held = np.zeros(len(state), dtype=bool)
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
    return DispatchResult(blocker_state=state, ledger=ledger, nan_hold_active=held)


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
