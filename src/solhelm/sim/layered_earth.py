"""Wait's exact recursive 1D layered-earth surface impedance & causal 1-min FIR operator.

Reference earth model:
  NERC TPL-007-4 Attachment 1, Table 4 — Reference Earth Model (Quebec):
    Layer 1:  15 km, 20,000 ohm-m
    Layer 2:  10 km,    200 ohm-m
    Layer 3: 125 km,  1,000 ohm-m
    Layer 4: 200 km,    100 ohm-m
    Layer 5:    inf,      3 ohm-m (basement half-space)

Note: Solhelm forecasts and thresholds are defined in uniform-earth |E| units (1e-4 S/m).
This module is strictly additive for physical ground-conductivity sensitivity checks
("same frozen switching schedule, different ground physics").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

MU_0_H_PER_M = 4.0e-7 * np.pi


@dataclass(frozen=True)
class EarthLayer:
    """Single horizontal homogeneous earth layer (thickness_m=None for basement half-space)."""

    thickness_m: float | None
    resistivity_ohm_m: float


QUEBEC_1D_LAYERS: tuple[EarthLayer, ...] = (
    EarthLayer(thickness_m=15_000.0, resistivity_ohm_m=20_000.0),
    EarthLayer(thickness_m=10_000.0, resistivity_ohm_m=200.0),
    EarthLayer(thickness_m=125_000.0, resistivity_ohm_m=1_000.0),
    EarthLayer(thickness_m=200_000.0, resistivity_ohm_m=100.0),
    EarthLayer(thickness_m=None, resistivity_ohm_m=3.0),
)


def uniform_halfspace_impedance(
    omega_rad_s: np.ndarray,
    conductivity_s_per_m: float,
    mu_0: float = MU_0_H_PER_M,
) -> np.ndarray:
    """Exact analytical uniform half-space surface impedance Z(omega) = sqrt(j * omega * mu_0 / sigma)."""
    w = np.asarray(omega_rad_s, dtype=np.float64)
    return np.sqrt(1j * w * mu_0 / float(conductivity_s_per_m))


def wait_surface_impedance(
    omega_rad_s: np.ndarray,
    layers: Sequence[EarthLayer] = QUEBEC_1D_LAYERS,
    mu_0: float = MU_0_H_PER_M,
) -> np.ndarray:
    """Wait's exact bottom-up recursive 1D layered-earth surface impedance Z_1D(omega) [ohm].

    Maps horizontal magnetic field H [A/m] to orthogonal horizontal electric field E [V/m].
    For the bottom half-space N:
      Z_N = sqrt(j * omega * mu_0 * rho_N)
    For each overlying layer m = N-1, ..., 1 with thickness d_m and resistivity rho_m:
      k_m = sqrt(j * omega * mu_0 / rho_m)
      Z_0m = sqrt(j * omega * mu_0 * rho_m)
      Z_m = Z_0m * (Z_{m+1} + Z_0m * tanh(k_m * d_m)) / (Z_0m + Z_{m+1} * tanh(k_m * d_m))
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    if layers[-1].thickness_m is not None:
        raise ValueError("Last (basement) layer must have thickness_m=None")

    w = np.asarray(omega_rad_s, dtype=np.float64)
    rho_n = float(layers[-1].resistivity_ohm_m)
    z = np.sqrt(1j * w * mu_0 * rho_n)

    # Zero-frequency limit stays exactly 0 (avoid 0/0 in tanh recursion)
    nz = w != 0.0
    if not np.any(nz):
        return z

    w_nz = w[nz]
    z_nz = z[nz]
    for layer in reversed(layers[:-1]):
        if layer.thickness_m is None or layer.thickness_m <= 0.0:
            raise ValueError(f"Overlying layer thickness_m must be positive, got {layer.thickness_m}")
        rho_m = float(layer.resistivity_ohm_m)
        d_m = float(layer.thickness_m)
        z0 = np.sqrt(1j * w_nz * mu_0 * rho_m)
        k_m = np.sqrt(1j * w_nz * mu_0 / rho_m)
        # Clamp real part of k_m * d_m indirectly via safe tanh (overflow-free for large arguments)
        arg = k_m * d_m
        th = np.tanh(arg)
        z_nz = z0 * (z_nz + z0 * th) / (z0 + z_nz * th)

    out = np.zeros_like(z, dtype=np.complex128)
    out[nz] = z_nz
    return out


def _uniform_causal_taps(num_taps: int, dt_s: float, sigma: float, mu_0: float = MU_0_H_PER_M) -> np.ndarray:
    k = np.arange(num_taps, dtype=np.float64)
    scale = (2.0 * np.sqrt(dt_s)) / np.sqrt(np.pi * mu_0 * sigma)
    return scale * (np.sqrt(k + 1.0) - np.sqrt(k))


def build_layered_earth_fir(
    layers: Sequence[EarthLayer] = QUEBEC_1D_LAYERS,
    dt_seconds: float = 60.0,
    num_taps: int = 120,
    n_fft: int = 32768,
    mu_0: float = MU_0_H_PER_M,
) -> np.ndarray:
    """Build strictly causal 1-min FIR taps mapping dB/dt (T/s) -> E (V/m) for a 1D layered earth.

    Uses basement half-space singularity subtraction:
      H_layered(omega) = H_basement(omega) + (Z_1D(omega) - Z_basement(omega)) / (j * omega * mu_0)
    where H_basement uses the exact analytical causal bin-integrated taps and the bounded,
    smooth residual is transformed via real IFFT keeping strictly causal taps k >= 0.
    """
    if num_taps <= 0:
        raise ValueError(f"num_taps must be positive, got {num_taps}")

    sigma_base = 1.0 / float(layers[-1].resistivity_ohm_m)
    base_taps = _uniform_causal_taps(num_taps, dt_seconds, sigma_base, mu_0=mu_0)

    # Check if all layers share the basement resistivity (exact analytical reduction!)
    if all(abs(float(L.resistivity_ohm_m) - float(layers[-1].resistivity_ohm_m)) < 1e-12 for L in layers):
        return base_taps

    freqs = np.fft.rfftfreq(n_fft, d=dt_seconds)
    omega = 2.0 * np.pi * freqs
    z_lay = wait_surface_impedance(omega, layers=layers, mu_0=mu_0)
    z_base = uniform_halfspace_impedance(omega, conductivity_s_per_m=sigma_base, mu_0=mu_0)

    dh = np.zeros_like(z_lay, dtype=np.complex128)
    nz = omega > 0.0
    # Wait's Z_1D maps H -> E with E = (Z_1D / (j*omega*mu_0)) * (dB/dt)
    dh[nz] = (z_lay[nz] - z_base[nz]) / (1j * omega[nz] * mu_0)
    dh[0] = 0.0

    # irfft yields impulse response in units of (V/m)/(T/s) per sample when divided by dt_seconds
    # (equivalent to continuous-time integral over one sample interval dt_seconds)
    res_h = np.fft.irfft(dh, n=n_fft)[:num_taps]
    return base_taps + res_h


def _causal_backward_diff(series: np.ndarray, dt: float) -> np.ndarray:
    diff = np.zeros_like(series, dtype=np.float64)
    if series.size > 1:
        diff[1:] = (series[1:] - series[:-1]) / dt
    return diff


def b_to_e_layered_causal(
    b_n_nt: np.ndarray,
    b_e_nt: np.ndarray,
    layers: Sequence[EarthLayer] = QUEBEC_1D_LAYERS,
    dt_seconds: float = 60.0,
    num_taps: int = 120,
    mu_0: float = MU_0_H_PER_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert horizontal B (nT) to E (V/km) via strictly causal linear FIR convolution."""
    b_n = np.asarray(b_n_nt, dtype=np.float64)
    b_e = np.asarray(b_e_nt, dtype=np.float64)
    if b_n.ndim != 1 or b_e.ndim != 1 or b_n.shape != b_e.shape:
        raise ValueError("b_n_nt and b_e_nt must be 1D arrays of equal length")

    taps = build_layered_earth_fir(layers=layers, dt_seconds=dt_seconds, num_taps=num_taps, mu_0=mu_0)
    db_n_dt = _causal_backward_diff(b_n * 1e-9, dt_seconds)
    db_e_dt = _causal_backward_diff(b_e * 1e-9, dt_seconds)

    n = b_n.size
    e_n_vm = np.convolve(db_e_dt, taps, mode="full")[:n]
    e_e_vm = -np.convolve(db_n_dt, taps, mode="full")[:n]
    return e_n_vm * 1e3, e_e_vm * 1e3


def b_to_e_layered_fft(
    b_n_nt: np.ndarray,
    b_e_nt: np.ndarray,
    layers: Sequence[EarthLayer] = QUEBEC_1D_LAYERS,
    dt_seconds: float = 60.0,
    mu_0: float = MU_0_H_PER_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-check: full-window zero-padded FFT convolution using Wait's Z_1D(omega)."""
    b_n = np.asarray(b_n_nt, dtype=np.float64)
    b_e = np.asarray(b_e_nt, dtype=np.float64)
    n = b_n.size
    # Replace NaNs locally with 0 for FFT diagnostic cross-check only
    bn_c = np.nan_to_num(b_n, nan=0.0) * 1e-9
    be_c = np.nan_to_num(b_e, nan=0.0) * 1e-9
    n_fft = int(2 ** np.ceil(np.log2(max(2 * n, 2048))))
    freqs = np.fft.rfftfreq(n_fft, d=dt_seconds)
    omega = 2.0 * np.pi * freqs
    z_lay = wait_surface_impedance(omega, layers=layers, mu_0=mu_0)

    # E(omega) = (Z_1D(omega) / mu_0) * B(omega) with orthogonal curl sign
    f_bn = np.fft.rfft(bn_c, n=n_fft)
    f_be = np.fft.rfft(be_c, n=n_fft)
    tf = z_lay / mu_0
    e_n_vm = np.fft.irfft(tf * f_be, n=n_fft)[:n]
    e_e_vm = -np.fft.irfft(tf * f_bn, n=n_fft)[:n]
    return e_n_vm * 1e3, e_e_vm * 1e3
