"""Storm-Regime (Mondrian) one-sided Log-Space Split CQR (STORM_PROTOCOL v1.1.3 §8.3).

Regimes are assigned strictly and causally from the frozen model's own monotonic
upper quantile forecast qhat_0.95(X_t) — never from observed targets Y_t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from solhelm.models.conformal import conformal_upper_quantile

REGIME_NAMES: tuple[str, str, str] = ("R0_Quiet", "R1_Elevated", "R2_Storm")
DEFAULT_REGIME_CUTOFFS: tuple[float, float] = (0.5, 1.5)


@dataclass(frozen=True)
class MondrianCalibrationResult:
    """Per-regime log-space nonconformity pools and fitted finite-sample offsets."""

    alpha: float
    stride: int
    cutoffs: tuple[float, float]
    n_per_regime: tuple[int, int, int]
    deltas_log: tuple[float, float, float]
    sorted_scores_by_regime: tuple[np.ndarray, np.ndarray, np.ndarray]


def assign_regimes(
    q95_hat: np.ndarray,
    cutoffs: tuple[float, float] = DEFAULT_REGIME_CUTOFFS,
) -> np.ndarray:
    """Assign causal regimes {0: Quiet, 1: Elevated, 2: Storm} strictly from qhat_0.95(X_t)."""
    c_low, c_high = float(cutoffs[0]), float(cutoffs[1])
    if not (0.0 <= c_low < c_high):
        raise ValueError(f"Expected 0 <= c_low < c_high, got {cutoffs}")
    q95 = np.asarray(q95_hat, dtype=np.float64)
    if np.any(~np.isfinite(q95)):
        raise ValueError("q95_hat must contain only finite values for regime assignment")

    regimes = np.zeros(q95.shape, dtype=np.int64)
    regimes[(q95 >= c_low) & (q95 < c_high)] = 1
    regimes[q95 >= c_high] = 2
    return regimes


def log_space_scores(y: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """Compute one-sided log-space nonconformity scores log(1+Y) - log(1+qhat)."""
    y_arr = np.asarray(y, dtype=np.float64)
    q_arr = np.asarray(q_hat, dtype=np.float64)
    if y_arr.shape != q_arr.shape:
        raise ValueError("y and q_hat must have the same shape")
    return np.log1p(np.maximum(y_arr, 0.0)) - np.log1p(np.maximum(q_arr, 0.0))


def apply_log_offset(q_hat: np.ndarray, delta_log: float | np.ndarray) -> np.ndarray:
    """Invert log-space offset delta_log to calibrated upper bound U_hat >= 0."""
    q_arr = np.asarray(q_hat, dtype=np.float64)
    d_arr = np.asarray(delta_log, dtype=np.float64)
    q_pos = np.maximum(q_arr, 0.0)
    out = np.empty_like(np.broadcast_arrays(q_pos, d_arr)[0], dtype=np.float64)
    fin = np.isfinite(d_arr)
    d_bc = np.broadcast_to(d_arr, out.shape)
    q_bc = np.broadcast_to(q_pos, out.shape)
    fin_bc = np.broadcast_to(fin, out.shape)
    out[fin_bc] = np.maximum((1.0 + q_bc[fin_bc]) * np.exp(d_bc[fin_bc]) - 1.0, 0.0)
    out[~fin_bc] = np.inf
    return out


def _per_group_stride_mask(
    n: int,
    stride: int,
    groups: Sequence[str] | np.ndarray | None = None,
) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if stride <= 1:
        mask[:] = True
        return mask
    if groups is None:
        mask[::stride] = True
        return mask
    g = np.asarray(groups)
    seen: list[object] = []
    seen_set: set[object] = set()
    for val in g:
        if val not in seen_set:
            seen_set.add(val)
            seen.append(val)
    for grp in seen:
        idxs = np.where(g == grp)[0]
        mask[idxs[::stride]] = True
    return mask


def fit_mondrian_log_cqr(
    y_cal: np.ndarray,
    q_hat_cal: np.ndarray,
    q95_cal: np.ndarray,
    alpha: float,
    stride: int = 1,
    groups: Sequence[str] | np.ndarray | None = None,
    cutoffs: tuple[float, float] = DEFAULT_REGIME_CUTOFFS,
) -> MondrianCalibrationResult:
    """Fit separate one-sided log-space Split CQR offsets per causal q95 regime."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y_arr = np.asarray(y_cal, dtype=np.float64)
    q_arr = np.asarray(q_hat_cal, dtype=np.float64)
    q95_arr = np.asarray(q95_cal, dtype=np.float64)
    if not (y_arr.shape == q_arr.shape == q95_arr.shape):
        raise ValueError("y_cal, q_hat_cal, and q95_cal must share identical shape")

    reg_all = assign_regimes(q95_arr, cutoffs=cutoffs)
    s_mask = _per_group_stride_mask(len(y_arr), stride=stride, groups=groups)
    scores_all = log_space_scores(y_arr[s_mask], q_arr[s_mask])
    reg_sub = reg_all[s_mask]

    n_list: list[int] = []
    d_list: list[float] = []
    s_list: list[np.ndarray] = []
    for r in (0, 1, 2):
        sr = scores_all[reg_sub == r]
        sr = sr[np.isfinite(sr)]
        sr_sorted = np.sort(sr)
        n_list.append(int(len(sr_sorted)))
        d_list.append(conformal_upper_quantile(sr_sorted, alpha=alpha))
        s_list.append(sr_sorted)

    return MondrianCalibrationResult(
        alpha=float(alpha),
        stride=int(stride),
        cutoffs=(float(cutoffs[0]), float(cutoffs[1])),
        n_per_regime=(n_list[0], n_list[1], n_list[2]),
        deltas_log=(d_list[0], d_list[1], d_list[2]),
        sorted_scores_by_regime=(s_list[0], s_list[1], s_list[2]),
    )


def apply_mondrian_log_cqr(
    q_hat: np.ndarray,
    q95_hat: np.ndarray,
    cal: MondrianCalibrationResult,
) -> np.ndarray:
    """Apply fitted Mondrian log-space offsets using causal qhat_0.95 regimes."""
    q_arr = np.asarray(q_hat, dtype=np.float64)
    q95_arr = np.asarray(q95_hat, dtype=np.float64)
    if q_arr.shape != q95_arr.shape:
        raise ValueError("q_hat and q95_hat must have the same shape")
    reg = assign_regimes(q95_arr, cutoffs=cal.cutoffs)
    delta_vec = np.asarray(cal.deltas_log, dtype=np.float64)[reg]
    return apply_log_offset(q_arr, delta_vec)
