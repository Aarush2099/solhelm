"""One-sided Split Conformalized Quantile Regression (Additive and Log-Space Multiplicative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np


@dataclass(frozen=True)
class ConformalCalibrationResult:
    """Fitted one-sided upper Split CQR offset and metadata."""

    mode: Literal["additive", "log_space"]
    alpha: float
    stride: int
    n_cal_points: int
    delta: float


def conformal_upper_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample upper conformal quantile ceil((n+1)(1-alpha))/n.

    Returns +inf when ceil((n+1)(1-alpha)) > n (per MATH_SPEC.md Section 5).
    """
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0 or not (0.0 < alpha < 1.0):
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    s_sorted = np.sort(s)
    return float(s_sorted[k - 1])


def _apply_stride_per_group(
    y: np.ndarray,
    q_hat: np.ndarray,
    stride: int,
    groups: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if stride <= 1:
        return y, q_hat
    if groups is None:
        return y[::stride], q_hat[::stride]
    g = np.asarray(groups)
    ys, qs = [], []
    # Preserve deterministic group order
    seen = []
    seen_set = set()
    for val in g:
        if val not in seen_set:
            seen_set.add(val)
            seen.append(val)
    for grp in seen:
        mask = g == grp
        ys.append(y[mask][::stride])
        qs.append(q_hat[mask][::stride])
    return np.concatenate(ys), np.concatenate(qs)


def fit_split_cqr(
    y_cal: np.ndarray,
    q_hat_cal: np.ndarray,
    alpha: float,
    mode: Literal["additive", "log_space"] = "log_space",
    stride: int = 1,
    groups: Sequence[str] | np.ndarray | None = None,
) -> ConformalCalibrationResult:
    """Fit one-sided upper Split CQR offset on Calibration residuals."""
    y_arr = np.asarray(y_cal, dtype=np.float64)
    q_arr = np.asarray(q_hat_cal, dtype=np.float64)
    if y_arr.shape != q_arr.shape:
        raise ValueError("y_cal and q_hat_cal must have the same shape")
    y_sub, q_sub = _apply_stride_per_group(y_arr, q_arr, stride=stride, groups=groups)

    if mode == "additive":
        scores = y_sub - q_sub
    elif mode == "log_space":
        scores = np.log1p(np.maximum(y_sub, 0.0)) - np.log1p(np.maximum(q_sub, 0.0))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    delta = conformal_upper_quantile(scores, alpha=alpha)
    return ConformalCalibrationResult(
        mode=mode,
        alpha=float(alpha),
        stride=int(stride),
        n_cal_points=int(len(scores)),
        delta=float(delta),
    )


def apply_split_cqr(
    q_hat: np.ndarray,
    cal: ConformalCalibrationResult,
) -> np.ndarray:
    """Apply a fitted Split CQR offset to produce calibrated upper bound U_hat_t(alpha) >= 0."""
    q_arr = np.asarray(q_hat, dtype=np.float64)
    if not np.isfinite(cal.delta):
        return np.full_like(q_arr, np.inf)
    if cal.mode == "additive":
        return np.maximum(q_arr + cal.delta, 0.0)
    if cal.mode == "log_space":
        return np.maximum((1.0 + np.maximum(q_arr, 0.0)) * np.exp(cal.delta) - 1.0, 0.0)
    raise ValueError(f"Unknown mode: {cal.mode}")
