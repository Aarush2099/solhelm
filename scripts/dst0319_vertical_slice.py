
"""DST0319 first vertical slice: OTT B -> E (impedance) -> GIC -> V_min on case24_ieee_rts.

Unmitigated (unblocked) counterfactual. Uses sim/ modules as-is. pandapower is called
through a pass-through wrapper that only sets max_iteration=100 and warm-starts each
minute from the previous minute's converged voltages (MATH_SPEC consistent NR setting).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from solhelm.config import load_config
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv
from solhelm.sim.impedance import b_to_e_causal
import solhelm.sim.grid_env as grid_env_mod
from dst0319_ott_report import load_cached, load_event, window_grid

MAX_ITERATION = 100
COORD = "nez"  # SuperMAG local magnetic NEZ (default SuperMAG coordinates)


class WarmStartRunner:
    def __init__(self) -> None:
        self.orig = pp.runpp
        self.prev_vm = None
        self.prev_va = None
        self.warm_used = 0
        self.calls = 0

    def __call__(self, net, *args, **kwargs):
        self.calls += 1
        kwargs["max_iteration"] = MAX_ITERATION
        if self.prev_vm is not None and len(self.prev_vm) == len(net.bus):
            net.res_bus["vm_pu"] = self.prev_vm
            net.res_bus["va_degree"] = self.prev_va
            kwargs["init"] = "results"
            self.warm_used += 1
        out = self.orig(net, *args, **kwargs)
        if bool(net.converged):
            self.prev_vm = net.res_bus["vm_pu"].to_numpy(dtype=float).copy()
            self.prev_va = net.res_bus["va_degree"].to_numpy(dtype=float).copy()
        else:
            self.prev_vm = None
            self.prev_va = None
        return out


def dist(x: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(x)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }


def fmt(d: dict[str, float], unit: str) -> str:
    return " | ".join(f"{k}={v:.6g} {unit}" for k, v in d.items())


def main() -> None:
    cfg = load_config()
    ev = load_event()
    df, _ = load_cached()
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    sigma = float(cfg["impedance"]["earth_conductivity_S_per_m"])
    print(f"earth_conductivity_S_per_m (config) = {sigma:g} S/m | mu_0 = {cfg['impedance']['mu_0_H_per_m']} H/m | "
          f"dt = {cfg['impedance']['dt_seconds']} s | fir_num_taps = {cfg['impedance']['fir_num_taps']}")
    print(f"k_ref_500kv (config) = {cfg['grid']['k_ref_500kv']} | split_shared_hv_bus = True | "
          f"max_iteration = {MAX_ITERATION} | warm start = previous minute")

    bn = df[f"bn_{COORD}_nt"].to_numpy(dtype=float)
    be = df[f"be_{COORD}_nt"].to_numpy(dtype=float)
    e_n, e_e = b_to_e_causal(bn, be, cfg)
    e_mag = np.hypot(e_n, e_e)
    ts = pd.DatetimeIndex(df.timestamp_utc)
    lead_bins = int(cfg["impedance"]["fir_num_taps"])
    print(f"lead-in before window_start: {int((ts < pd.Timestamp(ev['window_start_utc'])).sum())} min "
          f"(FIR length {lead_bins} taps)")

    wstart = pd.Timestamp(ev["window_start_utc"])
    wend = pd.Timestamp(ev["window_end_utc"])
    onset = pd.Timestamp(ev["onset_utc"])
    windows = {
        "(a) full padded window": window_grid(wstart, wend),
        "(b) main phase [onset-6h, end+6h]": window_grid(onset - pd.Timedelta(hours=6), onset + pd.Timedelta(hours=6)),
        "[onset, window_end]": window_grid(onset, wend),
    }
    lo, hi = (float(v) for v in cfg["grid"]["storm_E_range_Vkm"])
    print(f"\n|E(t)| distribution (coordinates: SuperMAG {COORD.upper()}):")
    for name, grid in windows.items():
        sel = ts.isin(grid)
        em = e_mag[sel]
        frac = float(np.mean((em >= lo) & (em <= hi)))
        imax = int(np.argmax(em))
        print(f"  {name}: n={sel.sum()} | {fmt(dist(em), 'V/km')} | "
              f"fraction in [{lo:g},{hi:g}] V/km = {frac:.4f} ({int(((em >= lo) & (em <= hi)).sum())} min) | "
              f"max at {ts[sel][imax]}")
    geo_n, geo_e = b_to_e_causal(df["bn_geo_nt"].to_numpy(float), df["be_geo_nt"].to_numpy(float), cfg)
    sel = ts.isin(windows["(a) full padded window"])
    print(f"  sensitivity, geographic coords, padded window: {fmt(dist(np.hypot(geo_n, geo_e)[sel]), 'V/km')}")

    # V_min(t) over the padded window, unmitigated (unblocked)
    env = GridEnv(cfg)
    runner = WarmStartRunner()
    grid_env_mod.pp.runpp = runner
    grid = windows["(a) full padded window"]
    rows = []
    try:
        for t in grid:
            i = int(np.where(ts == t)[0][0])
            g = solve_gic(env.gic_network, float(e_n[i]), float(e_e[i]), cfg, blocked_mask=None)
            pf = env.run_power_flow_with_gic(g.substation_gic_A, split_shared_hv_bus=True)
            vm = pf.bus_vm_pu
            rows.append(
                {
                    "timestamp_utc": t,
                    "e_n_vkm": e_n[i],
                    "e_e_vkm": e_e[i],
                    "e_mag_vkm": e_mag[i],
                    "max_abs_substation_gic_A": float(np.max(np.abs(g.substation_gic_A))),
                    "converged": pf.converged,
                    "v_min_pu": pf.v_min_pu,
                    "v_min_bus": int(env.bus_ids[int(np.nanargmin(vm))]) if pf.converged else -1,
                    "buses_below_0.95": int(np.sum(vm < 0.95)) if pf.converged else -1,
                    "buses_below_0.92": int(np.sum(vm < 0.92)) if pf.converged else -1,
                    "buses_below_0.90": int(np.sum(vm < 0.90)) if pf.converged else -1,
                }
            )
    finally:
        grid_env_mod.pp.runpp = runner.orig

    out = pd.DataFrame(rows)
    base = env.run_power_flow_with_gic(np.zeros(env.gic_network.n_buses), split_shared_hv_bus=True)
    out_dir = REPO_ROOT / "data" / "raw" / "supermag"
    out_path = out_dir / "DST0319_OTT_vmin_unmitigated.csv"
    out.to_csv(out_path, index=False)

    print(f"\nV_min(t), unmitigated counterfactual, case24_ieee_rts, padded window, n={len(out)}")
    print(f"  baseline V_min at zero GIC: {base.v_min_pu:.6f} p.u.")
    print(f"  converged minutes: {int(out.converged.sum())}/{len(out)} | runpp calls={runner.calls} | warm-started={runner.warm_used}")
    k = int(out.v_min_pu.idxmin())
    r = out.loc[k]
    print(f"  minimum V_min = {r.v_min_pu:.6f} p.u. at {r.timestamp_utc} (bus {r.v_min_bus}, |E|={r.e_mag_vkm:.4f} V/km)")
    print(f"  V_min distribution: {fmt(dist(out.v_min_pu.to_numpy()), 'p.u.')}")
    for thr, key in ((0.95, "v_warn_pu"), (0.92, "v_policy_pu"), (0.90, "v_crit_pu")):
        mins = int((out.v_min_pu < thr).sum())
        print(f"  minutes with V_min < {thr:.2f} ({key}): {mins} | max buses below {thr:.2f} in any minute: {int(out[f'buses_below_{thr:.2f}'].max())}")
    print(f"  max |substation GIC| over window: {out.max_abs_substation_gic_A.max():.3f} A")
    for name in ("(b) main phase [onset-6h, end+6h]", "[onset, window_end]"):
        sub = out[out.timestamp_utc.isin(windows[name])]
        kk = sub.v_min_pu.idxmin()
        print(f"  {name}: min V_min = {sub.loc[kk].v_min_pu:.6f} p.u. at {sub.loc[kk].timestamp_utc}")
    print(f"  saved: {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
