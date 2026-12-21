"""Causal 1D layered/homogeneous earth surface impedance FIR operator."""

from __future__ import annotations

from typing import Any

import numpy as np


def build_causal_impedance_fir(cfg: dict[str, Any]) -> np.ndarray:
    """Build strictly causal FIR taps mapping dB/dt (T/s) -> E (V/m).

    For a homogeneous half-space with conductivity ``sigma`` and vacuum
    permeability ``mu_0``, the continuous-time causal surface impedance kernel
    from ``dB/dt`` to ``E`` is:

        h(u) = 1 / sqrt(pi * mu_0 * sigma * u)   for u > 0
        h(u) = 0                                 for u < 0

    Integrating h(u) over each causal bin [k*dt, (k+1)*dt] yields finite,
    positive, strictly causal discrete taps for k = 0, ..., num_taps - 1.
    """
    imp = cfg["impedance"]
    mu_0 = float(imp["mu_0_H_per_m"])
    sigma = float(imp["earth_conductivity_S_per_m"])
    dt = float(imp["dt_seconds"])
    num_taps = int(imp["fir_num_taps"])

    if num_taps <= 0:
        raise ValueError(f"fir_num_taps must be positive, got {num_taps}")
    if mu_0 <= 0.0 or sigma <= 0.0 or dt <= 0.0:
        raise ValueError("mu_0, earth_conductivity, and dt_seconds must be positive")

    k = np.arange(num_taps, dtype=np.float64)
    scale = (2.0 * np.sqrt(dt)) / np.sqrt(np.pi * mu_0 * sigma)
    taps = scale * (np.sqrt(k + 1.0) - np.sqrt(k))
    return taps


def impulse_response(
    cfg: dict[str, Any],
    negative_lags: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lags, h)`` including explicit zero-valued negative lags (t < 0)."""
    taps = build_causal_impedance_fir(cfg)
    n_neg = len(taps) if negative_lags is None else int(negative_lags)
    if n_neg < 0:
        raise ValueError(f"negative_lags must be non-negative, got {n_neg}")

    dt = float(cfg["impedance"]["dt_seconds"])
    lags = np.arange(-n_neg, len(taps), dtype=np.float64) * dt
    response = np.concatenate([np.zeros(n_neg, dtype=np.float64), taps])
    return lags, response


def _causal_backward_diff(series: np.ndarray, dt: float) -> np.ndarray:
    """Strictly causal backward finite difference with zero initial slope."""
    diff = np.zeros_like(series, dtype=np.float64)
    if series.size > 1:
        diff[1:] = (series[1:] - series[:-1]) / dt
    return diff


def b_to_e_causal(
    b_n_nt: np.ndarray,
    b_e_nt: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert horizontal magnetic field (nT) to geoelectric field (V/km).

    Uses strictly causal linear convolution (``np.convolve``) with h(t) = 0
    for t < 0. Circular FFT multiplication is not used.
    """
    b_n = np.asarray(b_n_nt, dtype=np.float64)
    b_e = np.asarray(b_e_nt, dtype=np.float64)
    if b_n.ndim != 1 or b_e.ndim != 1 or b_n.shape != b_e.shape:
        raise ValueError("b_n_nt and b_e_nt must be 1D arrays of equal length")

    imp = cfg["impedance"]
    dt = float(imp["dt_seconds"])
    nt_to_tesla = float(imp["nt_to_tesla"])
    v_per_m_to_v_per_km = float(imp["v_per_m_to_v_per_km"])

    taps = build_causal_impedance_fir(cfg)
    db_n_dt = _causal_backward_diff(b_n * nt_to_tesla, dt)
    db_e_dt = _causal_backward_diff(b_e * nt_to_tesla, dt)

    n = b_n.size
    e_n_vm = np.convolve(db_e_dt, taps, mode="full")[:n]
    e_e_vm = -np.convolve(db_n_dt, taps, mode="full")[:n]

    return e_n_vm * v_per_m_to_v_per_km, e_e_vm * v_per_m_to_v_per_km
