"""Physics smoke test: sweep E-field on case24_ieee_rts (unblocked vs blocked)."""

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


def _find_first_crossing(
    e_values: np.ndarray,
    v_mins: np.ndarray,
    converged: np.ndarray,
    threshold_pu: float,
) -> tuple[float | None, bool | None, bool]:
    """Return ``(E_cross, prev_step_converged, after_nonconvergence)``."""
    seen_nonconv = False
    for idx, (e_val, v_min, ok) in enumerate(zip(e_values, v_mins, converged)):
        if (not ok) or (v_min < threshold_pu):
            prev_ok = True if idx == 0 else bool(converged[idx - 1])
            after_nc = seen_nonconv or (not ok)
            return float(e_val), prev_ok, after_nc
        if not ok:
            seen_nonconv = True
    return None, None, False


def _fmt_e(val: float | None) -> str:
    return "not reached" if val is None else f"{val:.1f}"


def _in_storm_range(val: float | None, low: float, high: float) -> str:
    if val is None:
        return "no"
    return "yes" if (low <= val <= high) else "no"


def main() -> None:
    cfg = load_config()
    grid_cfg = cfg["grid"]
    smoke_cfg = cfg["smoke_test"]

    e_min = float(smoke_cfg["e_sweep_min_vkm"])
    e_max = float(smoke_cfg["e_sweep_max_vkm"])
    e_step = float(smoke_cfg["e_sweep_step_vkm"])
    e_report = float(smoke_cfg["e_report_vkm"])

    storm_low, storm_high = (
        float(grid_cfg["storm_E_range_Vkm"][0]),
        float(grid_cfg["storm_E_range_Vkm"][1]),
    )
    thresholds = [
        ("v_warn_pu", float(grid_cfg["v_warn_pu"])),
        ("v_policy_pu", float(grid_cfg["v_policy_pu"])),
        ("v_crit_pu", float(grid_cfg["v_crit_pu"])),
    ]

    n_steps = int(round((e_max - e_min) / e_step)) + 1
    e_values = np.linspace(e_min, e_max, n_steps)

    env = GridEnv(cfg)
    print(
        f"Network: {grid_cfg['network_name']} | buses={env.gic_network.n_buses} | "
        f"lines={len(env.gic_network.from_bus)} | trafos={len(env.trafo_hv_bus_idx)}"
    )
    print(
        f"k_ref_500kv={grid_cfg['k_ref_500kv']} MVAR/A | "
        f"unique k_j={np.unique(np.round(env.k_per_trafo, 6)).tolist()} MVAR/A | "
        f"r_block_ohm={float(grid_cfg['r_block_ohm']):.3e} | "
        f"y_floor_S={float(grid_cfg['y_floor_S']):.3e}"
    )

    blocked_label = "DC-open (solver floor)"
    results: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for label, blocked in [("unblocked", False), (blocked_label, True)]:
        v_mins = np.empty(n_steps, dtype=np.float64)
        conv = np.empty(n_steps, dtype=bool)
        cond_num = 0.0
        for idx, e_val in enumerate(e_values):
            gic_res, pf_res = env.evaluate_uniform_e_field(
                float(e_val),
                blocked=blocked,
                print_cond=(idx == 0),
            )
            cond_num = gic_res.condition_number
            v_mins[idx] = pf_res.v_min_pu
            conv[idx] = pf_res.converged
        results[label] = (v_mins, conv, cond_num)

    unblk_v, unblk_ok, unblk_cond = results["unblocked"]
    blk_v, blk_ok, blk_cond = results[blocked_label]

    print(
        f"\nCondition numbers: unblocked={unblk_cond:.3e}, "
        f"{blocked_label}={blk_cond:.3e} "
        f"(limit={float(grid_cfg['cond_number_limit']):.3e})\n"
    )
    print(
        f"Converged steps: unblocked={int(np.sum(unblk_ok))}/{n_steps}, "
        f"{blocked_label}={int(np.sum(blk_ok))}/{n_steps}\n"
    )

    print(
        f"{'threshold':<16} {'E_unblocked':>14} {blocked_label:>24} "
        f"{'inside_storm_range':>20} {'prev_conv':>11} {'after_nc':>10}"
    )
    print("-" * 100)
    for name, thr in thresholds:
        e_u, prev_ok, after_nc = _find_first_crossing(e_values, unblk_v, unblk_ok, thr)
        e_b, _, _ = _find_first_crossing(e_values, blk_v, blk_ok, thr)
        inside = _in_storm_range(e_u, storm_low, storm_high)
        prev_str = "n/a" if prev_ok is None else ("yes" if prev_ok else "no")
        nc_str = "FLAG" if after_nc else "no"
        label_str = f"{thr:.2f} ({name})"
        print(
            f"{label_str:<16} {_fmt_e(e_u):>14} {_fmt_e(e_b):>24} "
            f"{inside:>20} {prev_str:>11} {nc_str:>10}"
        )

    report_idx = int(np.argmin(np.abs(e_values - e_report)))
    e_actual = float(e_values[report_idx])
    u_12 = "did not converge" if not unblk_ok[report_idx] else f"{unblk_v[report_idx]:.6f} p.u."
    b_12 = "did not converge" if not blk_ok[report_idx] else f"{blk_v[report_idx]:.6f} p.u."
    print(f"\nMinimum bus voltage at E = {e_actual:.1f} V/km:")
    print(f"  unblocked:              {u_12} (converged={bool(unblk_ok[report_idx])})")
    print(f"  {blocked_label}: {b_12} (converged={bool(blk_ok[report_idx])})")


if __name__ == "__main__":
    main()
