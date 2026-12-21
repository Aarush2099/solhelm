"""Physics monotonicity tests for unblocked and blocked GIC sweeps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.config import load_config
from solhelm.sim.grid_env import GridEnv


def _assert_non_increasing_v_min(blocked: bool) -> None:
    cfg = load_config()
    smoke_cfg = cfg["smoke_test"]
    e_min = float(smoke_cfg["e_sweep_min_vkm"])
    e_max = float(smoke_cfg["e_sweep_max_vkm"])
    e_step = float(smoke_cfg["e_sweep_step_vkm"])
    n_steps = int(round((e_max - e_min) / e_step)) + 1
    e_values = np.linspace(e_min, e_max, n_steps)

    env = GridEnv(cfg)
    prev_v = np.inf
    seen_nonconvergence = False
    tol = 1e-6

    for e_val in e_values:
        _, pf_res = env.evaluate_uniform_e_field(float(e_val), blocked=blocked)
        if not pf_res.converged:
            seen_nonconvergence = True
            continue
        assert not seen_nonconvergence, (
            f"Unexpected re-convergence at E={e_val:.1f} V/km (blocked={blocked})"
        )
        assert pf_res.v_min_pu <= prev_v + tol, (
            f"V_min increased at E={e_val:.1f} V/km (blocked={blocked}): "
            f"{pf_res.v_min_pu:.8f} > {prev_v:.8f}"
        )
        prev_v = pf_res.v_min_pu


def test_v_min_non_increasing_unblocked() -> None:
    _assert_non_increasing_v_min(blocked=False)


def test_v_min_non_increasing_blocked() -> None:
    _assert_non_increasing_v_min(blocked=True)


def test_blocking_reduces_gic_magnitude() -> None:
    cfg = load_config()
    env = GridEnv(cfg)
    e_probe = float(cfg["smoke_test"]["e_report_vkm"])
    gic_unblocked, _ = env.evaluate_uniform_e_field(e_probe, blocked=False)
    gic_blocked, _ = env.evaluate_uniform_e_field(e_probe, blocked=True)
    assert np.sum(np.abs(gic_blocked.substation_gic_A)) < np.sum(
        np.abs(gic_unblocked.substation_gic_A)
    )
