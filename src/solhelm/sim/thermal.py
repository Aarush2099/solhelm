"""Illustrative generic Large Power Transformer (LPT) hot-spot thermal & aging model.

IMPORTANT:
  - This is an ILLUSTRATIVE generic thermal ODE parameterized by an ASSUMED sensitivity
    sweep (slope in {0.45, 0.75, 1.05} degC/(A/phase), tau in {2.5, 5.0, 10.0} min,
    base hot-spot T_base in {80, 95, 110} degC).
  - The slope values 0.45 / 0.75 / 1.05 degC/(A/ph) are ASSUMPTIONS for sensitivity
    analysis, NOT proprietary OEM curves or claimed published table values.
  - Insulation aging acceleration uses the standard IEEE C57.91 Arrhenius equation
    with reference rated hot-spot temperature 110 degC (383 K, where F_AA = 1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_SLOPES_C_PER_A = (0.45, 0.75, 1.05)
DEFAULT_TAUS_MIN = (2.5, 5.0, 10.0)
DEFAULT_T_BASES_C = (80.0, 95.0, 110.0)


@dataclass(frozen=True)
class ThermalResult:
    """Per-minute hot-spot trajectory and IEEE C57.91 Arrhenius aging summary."""

    theta_h_c: np.ndarray
    delta_t_gic_c: np.ndarray
    f_aa: np.ndarray
    peak_theta_h_c: float
    min_ge_140c: int
    min_ge_180c: int
    min_ge_200c: int
    eq_loss_of_life_hr: float
    excess_loss_of_life_hr: float


def ieee_c5791_faa(theta_h_c: np.ndarray | float) -> np.ndarray | float:
    """IEEE C57.91 Arrhenius insulation aging acceleration factor (1.0 at 110 degC)."""
    return np.exp(15000.0 / 383.0 - 15000.0 / (np.asarray(theta_h_c, dtype=np.float64) + 273.0))


def simulate_hotspot_thermal(
    ieff_a_phase: np.ndarray,
    slope_c_per_a: float = 0.75,
    tau_min: float = 5.0,
    t_base_c: float = 95.0,
    dt_min: float = 1.0,
    delta_t_cap_c: float | None = None,
) -> ThermalResult:
    """Integrate causal first-order GIC hot-spot thermal ODE via exact exponential-Euler.

      tau * d(dT_gic)/dt + dT_gic(t) = dT_inf(|I_eff(t)|)
      Theta_H(t) = T_base + dT_gic(t)

    Exact over constant-input step dt_min:
      dT_gic[t] = dT_gic[t-1] * exp(-dt/tau) + dT_inf[t] * (1 - exp(-dt/tau))
    """
    if tau_min <= 0.0:
        raise ValueError(f"tau_min must be positive, got {tau_min}")
    if dt_min <= 0.0:
        raise ValueError(f"dt_min must be positive, got {dt_min}")
    if slope_c_per_a < 0.0:
        raise ValueError(f"slope_c_per_a must be non-negative, got {slope_c_per_a}")

    i_abs = np.abs(np.asarray(ieff_a_phase, dtype=np.float64))
    n = len(i_abs)
    dt_inf = slope_c_per_a * i_abs
    if delta_t_cap_c is not None:
        dt_inf = np.minimum(dt_inf, float(delta_t_cap_c))

    decay = float(np.exp(-dt_min / tau_min))
    one_minus_decay = 1.0 - decay

    d_t = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for t in range(n):
        val = dt_inf[t]
        if np.isfinite(val):
            cur = cur * decay + val * one_minus_decay
        else:
            # No new heating assumed on missing step; carry passive cooling forward
            cur = cur * decay
        d_t[t] = cur

    theta_h = float(t_base_c) + d_t
    f_aa = np.asarray(ieee_c5791_faa(theta_h), dtype=np.float64)
    f_aa_base = float(ieee_c5791_faa(float(t_base_c)))

    eq_lol_hr = float(np.sum(f_aa) * (dt_min / 60.0))
    excess_lol_hr = float(np.sum(f_aa - f_aa_base) * (dt_min / 60.0))

    return ThermalResult(
        theta_h_c=theta_h,
        delta_t_gic_c=d_t,
        f_aa=f_aa,
        peak_theta_h_c=float(np.max(theta_h)) if n else float(t_base_c),
        min_ge_140c=int(np.sum(theta_h >= 140.0)),
        min_ge_180c=int(np.sum(theta_h >= 180.0)),
        min_ge_200c=int(np.sum(theta_h >= 200.0)),
        eq_loss_of_life_hr=eq_lol_hr,
        excess_loss_of_life_hr=excess_lol_hr,
    )


def summarize_thermal_result(res: ThermalResult) -> dict[str, Any]:
    return {
        "peak_theta_h_c": round(res.peak_theta_h_c, 2),
        "min_ge_140c": int(res.min_ge_140c),
        "min_ge_180c": int(res.min_ge_180c),
        "min_ge_200c": int(res.min_ge_200c),
        "eq_loss_of_life_hr": round(res.eq_loss_of_life_hr, 4),
        "excess_loss_of_life_hr": round(res.excess_loss_of_life_hr, 4),
    }
