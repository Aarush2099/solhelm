
"""DST0321 gate: OTT completeness + OTT -> |E(t)| -> GIC -> V_min(t) on case24_ieee_rts.

Event end is derived from the Dst catalog (last hour with Dst <= -100 nT inside the
event's padded window, using the <24 h merge rule). Unmitigated counterfactual.
sim/ modules are used as-is; pandapower is called through the same temporary
warm-start wrapper as the DST0319 slice (max_iteration=100), restored afterwards.
"""

from __future__ import annotations

import json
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
from dst0319_vertical_slice import WarmStartRunner, dist, fmt

EVENT_ID = sys.argv[1] if len(sys.argv) > 1 else "DST0321"
OTT_FILE = sys.argv[2] if len(sys.argv) > 2 else "OTT_19980503T0229_309660s.json"
SUPERMAG_MISSING = 99999.0


def event_times() -> dict[str, pd.Timestamp]:
    cat = pd.read_csv(REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv")
    row = cat[cat.event_id == EVENT_ID].iloc[0]
    onset = pd.Timestamp(row.onset_utc)
    wstart = pd.Timestamp(row.window_start_utc)
    wend = pd.Timestamp(row.window_end_utc)
    dst = pd.read_csv(REPO_ROOT / "data" / "catalog" / "dst_hourly_with_quality.csv")
    dst["t"] = pd.to_datetime(dst.timestamp_utc, utc=True)
    seg = dst[(dst.t >= onset) & (dst.t <= wend) & (dst.dst_nT <= -100)]
    # merged event: walk forward while gaps between storm hours are < 24 h
    end = onset
    for t in seg.t:
        if t - end < pd.Timedelta(hours=24):
            end = t
    return {"onset": onset, "end": end, "wstart": wstart, "wend": wend}


def load_ott() -> pd.DataFrame:
    recs = json.loads((REPO_ROOT / "data" / "raw" / "supermag" / OTT_FILE).read_text(encoding="utf-8"))
    return pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime([r["tval"] for r in recs], unit="s", utc=True),
            "bn_nez_nt": [r["N"]["nez"] for r in recs],
            "be_nez_nt": [r["E"]["nez"] for r in recs],
            "iaga": [r["iaga"] for r in recs],
        }
    ).sort_values("timestamp_utc").reset_index(drop=True)


def grid_between(a: pd.Timestamp, b: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(a.ceil("1min"), b.floor("1min"), freq="1min", tz="UTC")


def main() -> None:
    cfg = load_config()
    ev = event_times()
    df = load_ott()
    print(f"{EVENT_ID}: onset={ev['onset']} end={ev['end']} window=[{ev['wstart']}, {ev['wend']}]")
    steps = df.timestamp_utc.diff().dt.total_seconds().dropna().value_counts().to_dict()
    print(f"OTT records={len(df)} range {df.timestamp_utc.iloc[0]} .. {df.timestamp_utc.iloc[-1]} "
          f"stations={sorted(df.iaga.unique())} step_counts={steps}")

    windows = {
        "(a) full padded window": grid_between(ev["wstart"], ev["wend"]),
        "(b) main phase [onset-6h, end+6h]": grid_between(ev["onset"] - pd.Timedelta(hours=6), ev["end"] + pd.Timedelta(hours=6)),
        "[onset, window_end]": grid_between(ev["onset"], ev["wend"]),
        "protocol core [onset-6h, end]": grid_between(ev["onset"] - pd.Timedelta(hours=6), ev["end"]),
    }
    idx = df.set_index("timestamp_utc")
    print("\nOTT completeness:")
    for name, g in windows.items():
        p = idx.reindex(g)
        n = len(g)
        parts = []
        for c in ("bn_nez_nt", "be_nez_nt"):
            v = p[c]
            missing_row = ~g.isin(df.timestamp_utc)
            valid = v.notna() & (v.abs() < SUPERMAG_MISSING)
            parts.append(f"{c}: {int(valid.sum())}/{n} = {100*valid.mean():.2f}% "
                         f"(cadence_empty_bins={int(missing_row.sum())}, "
                         f"fill_induced_nan_bins={int(((~missing_row) & ~valid).sum())})")
        print(f"  {name} [{g[0]}, {g[-1]}] rows={n} | " + " | ".join(parts))

    sigma = float(cfg["impedance"]["earth_conductivity_S_per_m"])
    print(f"\nearth_conductivity_S_per_m (config) = {sigma:g} S/m | k_ref_500kv = {cfg['grid']['k_ref_500kv']} | split = True")
    ts = pd.DatetimeIndex(df.timestamp_utc)
    bn = df.bn_nez_nt.to_numpy(float)
    be = df.be_nez_nt.to_numpy(float)
    if np.isnan(bn).any() or np.isnan(be).any():
        print("WARNING: NaNs in OTT series; not interpolating")
    e_n, e_e = b_to_e_causal(bn, be, cfg)
    e_mag = np.hypot(e_n, e_e)
    print(f"lead-in before window_start: {int((ts < ev['wstart']).sum())} min")
    lo, hi = (float(v) for v in cfg["grid"]["storm_E_range_Vkm"])
    print("\n|E(t)| distribution (SuperMAG NEZ):")
    for name, g in windows.items():
        sel = ts.isin(g)
        em = e_mag[sel]
        inband = (em >= lo) & (em <= hi)
        imax = int(np.argmax(em))
        print(f"  {name}: n={int(sel.sum())} | {fmt(dist(em), 'V/km')} | in [{lo:g},{hi:g}] = {inband.mean():.4f} "
              f"({int(inband.sum())} min) | max at {ts[sel][imax]}")

    env = GridEnv(cfg)
    runner = WarmStartRunner()
    grid_env_mod.pp.runpp = runner
    rows = []
    try:
        pos = {t: i for i, t in enumerate(ts)}
        for t in windows["(a) full padded window"]:
            i = pos[t]
            g = solve_gic(env.gic_network, float(e_n[i]), float(e_e[i]), cfg, blocked_mask=None)
            pf = env.run_power_flow_with_gic(g.substation_gic_A, split_shared_hv_bus=True)
            vm = pf.bus_vm_pu
            rows.append({
                "timestamp_utc": t,
                "e_mag_vkm": e_mag[i],
                "max_abs_substation_gic_A": float(np.max(np.abs(g.substation_gic_A))),
                "converged": pf.converged,
                "v_min_pu": pf.v_min_pu,
                "v_min_bus": int(env.bus_ids[int(np.nanargmin(vm))]) if pf.converged else -1,
                "buses_below_0.95": int(np.sum(vm < 0.95)) if pf.converged else -1,
                "buses_below_0.92": int(np.sum(vm < 0.92)) if pf.converged else -1,
                "buses_below_0.90": int(np.sum(vm < 0.90)) if pf.converged else -1,
            })
    finally:
        grid_env_mod.pp.runpp = runner.orig
    out = pd.DataFrame(rows)
    out_path = REPO_ROOT / "data" / "raw" / "supermag" / f"{EVENT_ID}_OTT_vmin_unmitigated.csv"
    out.to_csv(out_path, index=False)
    base = env.run_power_flow_with_gic(np.zeros(env.gic_network.n_buses), split_shared_hv_bus=True)

    print(f"\nV_min(t), unmitigated, case24_ieee_rts, padded window n={len(out)}")
    print(f"  baseline V_min at zero GIC: {base.v_min_pu:.6f} p.u.")
    print(f"  converged: {int(out.converged.sum())}/{len(out)} | runpp calls={runner.calls} | warm-started={runner.warm_used}")
    for name in windows:
        sub = out[out.timestamp_utc.isin(windows[name])]
        k = sub.v_min_pu.idxmin()
        r = sub.loc[k]
        line = (f"  {name}: min V_min={r.v_min_pu:.6f} p.u. at {r.timestamp_utc} (bus {r.v_min_bus}, |E|={r.e_mag_vkm:.4f} V/km)")
        for thr in (0.95, 0.92, 0.90):
            line += f" | min<{thr:.2f}: {int((sub.v_min_pu < thr).sum())} min (max buses {int(sub[f'buses_below_{thr:.2f}'].max())})"
        line += f" | non-converged: {int((~sub.converged).sum())}"
        print(line)
    print(f"  max |substation GIC|: {out.max_abs_substation_gic_A.max():.3f} A")
    print(f"  saved: {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
