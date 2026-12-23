"""Strictly causal alert controller with minimum dwell hysteresis (D_min = 15 min)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EpisodeMetrics:
    """Operational alert evaluation metrics at a single physical threshold."""

    threshold_vkm: float
    total_crossing_minutes: int
    missed_crossing_minutes: int
    total_crossing_episodes: int
    missed_crossing_episodes: int
    total_alert_episodes: int
    false_alarm_episodes: int
    alert_minutes: int
    total_minutes: int
    duty_cycle_pct: float


def apply_hysteresis_dwell(raw_trigger: np.ndarray, d_min: int = 15) -> np.ndarray:
    """Strictly causal minimum-dwell controller.

    When raw_trigger[t] becomes True while currently OFF, alert turns ON at t and
    remains ON for at least d_min consecutive minutes (t .. t + d_min - 1). While ON,
    if raw_trigger[t] remains True past d_min, the alert stays ON until raw_trigger
    drops to False. Uses ONLY inputs s <= t.
    """
    trig = np.asarray(raw_trigger, dtype=bool)
    n = len(trig)
    u = np.zeros(n, dtype=bool)
    if d_min < 1:
        raise ValueError(f"d_min must be >= 1, got {d_min}")

    on = False
    dwell_remaining = 0
    for t in range(n):
        if not on:
            if trig[t]:
                on = True
                dwell_remaining = d_min - 1
                u[t] = True
        else:
            if dwell_remaining > 0:
                u[t] = True
                dwell_remaining -= 1
            else:
                if trig[t]:
                    u[t] = True
                else:
                    on = False
                    u[t] = False
    return u


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of [start, end) index slices for contiguous True runs."""
    m = np.asarray(mask, dtype=bool)
    if len(m) == 0:
        return []
    padded = np.concatenate(([False], m, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def evaluate_alert_policy(
    signals_by_storm: Sequence[np.ndarray],
    targets_by_storm: Sequence[np.ndarray],
    signal_cutoff: float,
    tier_threshold_vkm: float,
    d_min: int = 15,
) -> EpisodeMetrics:
    """Evaluate a causal threshold + dwell policy across a list of storms."""
    tot_cross_min = 0
    miss_cross_min = 0
    tot_cross_ep = 0
    miss_cross_ep = 0
    tot_alert_ep = 0
    fa_ep = 0
    alert_min = 0
    tot_min = 0

    for sig, y in zip(signals_by_storm, targets_by_storm):
        s_arr = np.asarray(sig, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        u = apply_hysteresis_dwell(s_arr >= signal_cutoff, d_min=d_min)
        cross = y_arr >= tier_threshold_vkm

        tot_min += len(y_arr)
        alert_min += int(np.sum(u))
        tot_cross_min += int(np.sum(cross))
        miss_cross_min += int(np.sum(cross & ~u))

        for a, b in _contiguous_runs(cross):
            tot_cross_ep += 1
            if not np.any(u[a:b]):
                miss_cross_ep += 1

        for a, b in _contiguous_runs(u):
            tot_alert_ep += 1
            if not np.any(cross[a:b]):
                fa_ep += 1

    duty = 100.0 * alert_min / tot_min if tot_min > 0 else 0.0
    return EpisodeMetrics(
        threshold_vkm=float(tier_threshold_vkm),
        total_crossing_minutes=tot_cross_min,
        missed_crossing_minutes=miss_cross_min,
        total_crossing_episodes=tot_cross_ep,
        missed_crossing_episodes=miss_cross_ep,
        total_alert_episodes=tot_alert_ep,
        false_alarm_episodes=fa_ep,
        alert_minutes=alert_min,
        total_minutes=tot_min,
        duty_cycle_pct=duty,
    )
