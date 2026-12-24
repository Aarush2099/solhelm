"""Tests for Phase 7B correctness invariants (no outcome assertions)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.sim.layered_earth import (
    QUEBEC_1D_LAYERS,
    EarthLayer,
    b_to_e_layered_causal,
    uniform_halfspace_impedance,
    wait_surface_impedance,
)
from solhelm.sim.thermal import ieee_c5791_faa, simulate_hotspot_thermal

LOCKED_HASH_PREFIXES = {
    "data/raw/test_frozen_eval.json": "e6089a47",
    "data/raw/test_counterfactuals_exact_gridenv.json": "76c1155a",
    "data/raw/phase3c_locked_offsets.json": "afd74296",
    "data/raw/test_spotlight_leadtime_v2.json": "98c9a7b5",
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_wait_uniform_reduction_matches_analytical_to_1e12() -> None:
    freqs = np.logspace(-5, -2, 200)
    omega = 2.0 * np.pi * freqs
    unif_5 = tuple(EarthLayer(L.thickness_m, 10_000.0) for L in QUEBEC_1D_LAYERS)
    z_rec = wait_surface_impedance(omega, layers=unif_5)
    z_ana = uniform_halfspace_impedance(omega, conductivity_s_per_m=1e-4)
    rel_err = np.max(np.abs(z_rec - z_ana) / np.abs(z_ana))
    assert rel_err < 1e-12


def test_layered_earth_fir_is_strictly_causal() -> None:
    n = 300
    t = np.arange(n, dtype=np.float64)
    bn = 50.0 * np.sin(2.0 * np.pi * t / 40.0)
    be = 30.0 * np.cos(2.0 * np.pi * t / 25.0)
    en1, ee1 = b_to_e_layered_causal(bn, be, layers=QUEBEC_1D_LAYERS, dt_seconds=60.0, num_taps=120)

    # Perturb strictly future magnetic field (s > cut)
    cut = 120
    bn2 = bn.copy()
    be2 = be.copy()
    bn2[cut + 1 :] += 1000.0
    be2[cut + 1 :] -= 2000.0
    en2, ee2 = b_to_e_layered_causal(bn2, be2, layers=QUEBEC_1D_LAYERS, dt_seconds=60.0, num_taps=120)
    assert np.max(np.abs(en1[: cut + 1] - en2[: cut + 1])) == 0.0
    assert np.max(np.abs(ee1[: cut + 1] - ee2[: cut + 1])) == 0.0


def test_thermal_ode_exact_step_response_and_faa_baseline() -> None:
    assert abs(float(ieee_c5791_faa(110.0)) - 1.0) < 1e-12

    n = 60
    i_step = np.full(n, 80.0, dtype=np.float64)
    slope = 0.75
    tau = 5.0
    t_base = 95.0
    res = simulate_hotspot_thermal(i_step, slope_c_per_a=slope, tau_min=tau, t_base_c=t_base, dt_min=1.0)
    # Discrete exact exponential-Euler after k steps (k=1..n) equals dt_inf * (1 - exp(-k*dt/tau))
    k = np.arange(1, n + 1, dtype=np.float64)
    exact = slope * 80.0 * (1.0 - np.exp(-k / tau))
    assert np.max(np.abs(res.delta_t_gic_c - exact)) < 1e-10


def test_locked_hashes_holdout_absent_and_report_matches_json() -> None:
    for rel, pfx in LOCKED_HASH_PREFIXES.items():
        p = REPO_ROOT / rel
        assert p.exists()
        assert _sha256(p).startswith(pfx)

    ncei_dir = REPO_ROOT / "data/raw/ncei"
    for p in ncei_dir.rglob("*"):
        if p.is_file():
            for tok in ("DST0445", "DST0446", "DST0447", "202601", "202603", "202607"):
                assert tok not in p.name

    ea = json.loads((REPO_ROOT / "data/raw/physics_realism_layered_earth_v2.json").read_text(encoding="utf-8"))
    th = json.loads((REPO_ROOT / "data/raw/physics_realism_thermal.json").read_text(encoding="utf-8"))
    dg = json.loads((REPO_ROOT / "data/raw/dst0432_tail_diagnostic.json").read_text(encoding="utf-8"))
    md = (REPO_ROOT / "docs/PHYSICS_REALISM.md").read_text(encoding="utf-8")

    # Report checks verbatim JSON numbers & required wording
    assert f"{ea['comparisons_converged_256taps']['DST0429']['quebec_1d_peak_e_vkm']:.3f}" in md
    assert f"{dg['horizons']['h30']['tail_coverage_pct']:.2f}%" in md
    assert f"{dg['horizons']['h60']['tail_coverage_pct']:.2f}%" in md
    assert "ASSUMED" in md or "assumed" in md
    assert "protects the grid" not in md.lower()
    assert "still protects" not in md.lower()
    assert "paradox" not in md.lower()
    assert f"{th['cases']['DST0429_T3_3.848']['central_by_t_base_c']['95C']['relative_solhelm_minus_do_nothing']['delta_peak_theta_h_c']:.2f}" in md
