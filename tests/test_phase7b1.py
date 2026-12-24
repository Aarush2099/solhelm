"""Tests for Phase 7B.1 FIR convergence and linear GIC scaling consistency."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.control.dispatcher import per_trafo_ieff_a_per_phase
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv


def test_quebec_fir_converges_at_256_taps() -> None:
    v2 = json.loads((REPO_ROOT / "data/raw/physics_realism_layered_earth_v2.json").read_text(encoding="utf-8"))
    for ev in ("DST0429", "DST0432", "DST0321"):
        sweep = {r["num_taps"]: r for r in v2["fir_convergence"]["quebec_1d"][ev]["sweep"]}
        assert sweep[256]["delta_peak_pct"] < 1.0
        assert sweep[256]["r_vs_fft_same_diff"] > 0.995


def test_linear_gic_scaling_quebec_vs_uniform_unblocked() -> None:
    v2 = json.loads((REPO_ROOT / "data/raw/physics_realism_layered_earth_v2.json").read_text(encoding="utf-8"))
    km = v2["gannon_key_minutes"]["uniform_solhelm_59_40_peak_minute"]
    assert km["solhelm_armed"] is False

    # Pure linear scaling check on exact unblocked GridEnv for unit E ratios
    cfg = load_config()
    env = GridEnv(cfg)
    e_u = (1.0, 0.5)
    scale = 0.19
    g_u = solve_gic(env.gic_network, e_u[0], e_u[1], cfg, blocked_mask=None)
    g_q = solve_gic(env.gic_network, scale * e_u[0], scale * e_u[1], cfg, blocked_mask=None)
    ie_u = per_trafo_ieff_a_per_phase(env, g_u.substation_gic_A, split_shared_hv_bus=False)
    ie_q = per_trafo_ieff_a_per_phase(env, g_q.substation_gic_A, split_shared_hv_bus=False)
    assert np.allclose(ie_q / ie_u, scale, rtol=1e-10)

    # Actual Gannon disarmed peak minute (2024-05-12T04:33Z): max |I_eff| ratio tracks |E| ratio
    e_ratio = km["quebec_e_mag_vkm"] / km["uniform_e_mag_vkm"]
    i_ratio = max(km["quebec_per_trafo_ieff_A_ph"]) / max(km["uniform_per_trafo_ieff_A_ph"])
    # Allow tolerance for slight orientation shift between uniform and Quebec 1D E vectors
    assert abs(i_ratio - e_ratio) < 0.08


def test_physics_realism_v2_report_wording_and_numbers() -> None:
    v2 = json.loads((REPO_ROOT / "data/raw/physics_realism_layered_earth_v2.json").read_text(encoding="utf-8"))
    geo = json.loads((REPO_ROOT / "data/raw/geology_threshold.json").read_text(encoding="utf-8"))
    md = (REPO_ROOT / "docs/PHYSICS_REALISM.md").read_text(encoding="utf-8")

    assert "does not reach danger thresholds" in md.lower()
    assert "conservative upper bound protects" not in md.lower()
    assert "control-architecture insight" not in md.lower()
    assert "lead_time_v2" in md and "missed" in md.lower()
    assert f"{geo['uniform_1e4_scale_vs_quebec_1d']:.3f}" in md
    assert f"{v2['selected_quebec_num_taps']} taps" in md
