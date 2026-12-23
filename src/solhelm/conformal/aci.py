"""Mondrian + Online Adaptive Conformal Inference (ACI) with strict H-step feedback delay.

Follows STORM_PROTOCOL.md v1.1.3 §8.3:
  - alpha_t initialized to nominal alpha at each storm start.
  - At step t, map alpha_t to the finite-sample (1 - alpha_t)-quantile of the
    matching causal qhat_0.95 regime's log-space calibration scores.
  - Update alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_{t-H}), alpha_min, alpha_max)
    strictly AFTER the H-minute target Y_{t-H} has resolved (no target inside (t-H, t]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from solhelm.conformal.mondrian import MondrianCalibrationResult, assign_regimes


@dataclass(frozen=True)
class ACIResult:
    """Per-storm causal Mondrian+ACI outputs and diagnostic traces."""

    u_hat: np.ndarray
    alpha_trace: np.ndarray
    regime_trace: np.ndarray
    err_trace: np.ndarray
    n_inf_steps: int
    n_updates: int


def quantile_from_sorted(sorted_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample upper quantile ceil((n+1)(1-alpha))/n from pre-sorted scores."""
    n = len(sorted_scores)
    if n == 0 or not (0.0 < alpha < 1.0):
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(sorted_scores[k - 1])


def run_mondrian_aci_storm(
    y: np.ndarray,
    q_hat: np.ndarray,
    q95_hat: np.ndarray,
    cal: MondrianCalibrationResult,
    horizon_min: int = 30,
    gamma: float = 0.02,
    alpha_min: float = 0.005,
    alpha_max: float = 0.30,
    timestamps: pd.DatetimeIndex | np.ndarray | None = None,
) -> ACIResult:
    """Run strictly causal Mondrian + Online ACI across a single storm sequence.

    When `timestamps` is provided, past step j only resolves at step t when
    (timestamps[t] - timestamps[j]) >= horizon_min minutes, preventing any leak
    across missing-minute gaps. When `timestamps` is None, assumes contiguous
    1-minute rows and uses exact index lag j = t - horizon_min.
    """
    if horizon_min < 1:
        raise ValueError(f"horizon_min must be >= 1, got {horizon_min}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if not (0.0 < alpha_min <= alpha_max < 1.0):
        raise ValueError(f"Invalid alpha clip bounds [{alpha_min}, {alpha_max}]")

    y_arr = np.asarray(y, dtype=np.float64)
    q_arr = np.asarray(q_hat, dtype=np.float64)
    q95_arr = np.asarray(q95_hat, dtype=np.float64)
    if not (y_arr.shape == q_arr.shape == q95_arr.shape) or y_arr.ndim != 1:
        raise ValueError("y, q_hat, and q95_hat must be 1D arrays of identical length")

    n = len(y_arr)
    regimes = assign_regimes(q95_arr, cutoffs=cal.cutoffs)
    u_hat = np.empty(n, dtype=np.float64)
    alpha_trace = np.empty(n, dtype=np.float64)
    err_trace = np.full(n, np.nan, dtype=np.float64)

    ts_ns: np.ndarray | None = None
    h_ns = int(horizon_min) * 60 * 1_000_000_000
    if timestamps is not None:
        ts_idx = pd.DatetimeIndex(timestamps)
        if len(ts_idx) != n:
            raise ValueError("timestamps length must match y length")
        if ts_idx.tz is None:
            ts_idx = ts_idx.tz_localize("UTC")
        ts_ns = ts_idx.asi8
        if n > 1 and np.any(np.diff(ts_ns) <= 0):
            raise ValueError("timestamps must be strictly increasing")

    nominal_alpha = float(cal.alpha)
    alpha_t = float(np.clip(nominal_alpha, alpha_min, alpha_max))
    sorted_pools = cal.sorted_scores_by_regime

    n_inf = 0
    n_updates = 0
    next_to_resolve = 0

    for t in range(n):
        alpha_trace[t] = alpha_t
        r_t = int(regimes[t])
        delta_t = quantile_from_sorted(sorted_pools[r_t], alpha_t)
        if not np.isfinite(delta_t):
            u_t = float("inf")
            n_inf += 1
        else:
            q_pos = max(float(q_arr[t]), 0.0)
            u_t = max((1.0 + q_pos) * float(np.exp(delta_t)) - 1.0, 0.0)
        u_hat[t] = u_t

        # Record whether Y_t breached U_t; this value is sealed until t + H (or ts[j] + H).
        if np.isfinite(y_arr[t]):
            err_trace[t] = 1.0 if y_arr[t] > u_t else 0.0

        # Apply updates ONLY for past steps whose H-minute target has resolved by time t.
        if ts_ns is None:
            j = t - horizon_min
            if j >= 0 and np.isfinite(err_trace[j]):
                alpha_t = float(np.clip(alpha_t + gamma * (nominal_alpha - err_trace[j]), alpha_min, alpha_max))
                n_updates += 1
        else:
            cutoff_ns = ts_ns[t] - h_ns
            while next_to_resolve <= t and ts_ns[next_to_resolve] <= cutoff_ns:
                e_j = err_trace[next_to_resolve]
                if np.isfinite(e_j):
                    alpha_t = float(np.clip(alpha_t + gamma * (nominal_alpha - e_j), alpha_min, alpha_max))
                    n_updates += 1
                next_to_resolve += 1

    return ACIResult(
        u_hat=u_hat,
        alpha_trace=alpha_trace,
        regime_trace=regimes,
        err_trace=err_trace,
        n_inf_steps=n_inf,
        n_updates=n_updates,
    )
