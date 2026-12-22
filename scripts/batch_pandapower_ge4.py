
"""Run unmitigated pandapower V_min sweep on a list of storm IDs (case24_ieee_rts, k_ref=0.92, split=True)."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from solhelm.config import load_config
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv
from solhelm.sim.impedance import b_to_e_causal
import solhelm.sim.grid_env as grid_env_mod
from dst0319_vertical_slice import WarmStartRunner

SUPERMAG_MISSING = 99999.0


def grid_between(a: pd.Timestamp, b: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(a.ceil("1min"), b.floor("1min"), freq="1min", tz="UTC")


def run_one(ev: str, cfg: dict, cat_row, ott_path: Path) -> dict:
    t0 = time.time()
    wstart = pd.Timestamp(cat_row.window_start_utc)
    wend = pd.Timestamp(cat_row.window_end_utc)
    full_grid = grid_between(wstart, wend)

    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    ott_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").set_index("timestamp_utc")

    e_grid = pd.date_range(min(ott_df.index.min(), full_grid[0]), max(ott_df.index.max(), full_grid[-1]), freq="1min", tz="UTC")
    p_ott = ott_df.reindex(e_grid)
    bn = p_ott["bn_nez_nt"].where(p_ott["bn_nez_nt"].abs() < SUPERMAG_MISSING, np.nan).to_numpy(dtype=float)
    be = p_ott["be_nez_nt"].where(p_ott["be_nez_nt"].abs() < SUPERMAG_MISSING, np.nan).to_numpy(dtype=float)
    e_n, e_e = b_to_e_causal(bn, be, cfg)
    e_mag = np.hypot(e_n, e_e)
    pos = {t: i for i, t in enumerate(e_grid)}

    env = GridEnv(cfg)
    runner = WarmStartRunner()
    grid_env_mod.pp.runpp = runner
    rows = []
    try:
        for t in full_grid:
            i = pos[t]
            if np.isnan(e_n[i]) or np.isnan(e_e[i]):
                rows.append({"timestamp_utc": t, "e_mag_vkm": np.nan, "converged": False, "v_min_pu": np.nan, "v_min_bus": -1})
                continue
            g = solve_gic(env.gic_network, float(e_n[i]), float(e_e[i]), cfg, blocked_mask=None)
            pf = env.run_power_flow_with_gic(g.substation_gic_A, split_shared_hv_bus=True)
            vm = pf.bus_vm_pu
            rows.append({
                "timestamp_utc": t,
                "e_mag_vkm": float(e_mag[i]),
                "max_abs_substation_gic_A": float(np.max(np.abs(g.substation_gic_A))),
                "converged": bool(pf.converged),
                "v_min_pu": float(pf.v_min_pu),
                "v_min_bus": int(env.bus_ids[int(np.nanargmin(vm))]) if pf.converged else -1,
                "buses_below_0.95": int(np.sum(vm < 0.95)) if pf.converged else -1,
                "buses_below_0.92": int(np.sum(vm < 0.92)) if pf.converged else -1,
                "buses_below_0.90": int(np.sum(vm < 0.90)) if pf.converged else -1,
            })
    finally:
        grid_env_mod.pp.runpp = runner.orig

    out = pd.DataFrame(rows)
    out_path = REPO_ROOT / "data" / "raw" / "supermag" / f"{ev}_OTT_vmin_unmitigated.csv"
    out.to_csv(out_path, index=False)

    k = int(out["v_min_pu"].idxmin())
    r = out.loc[k]
    summary = {
        "event_id": ev,
        "rows": len(out),
        "converged": int(out["converged"].sum()),
        "min_v_min_pu": float(r["v_min_pu"]),
        "min_v_min_time_utc": pd.Timestamp(r["timestamp_utc"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_v_min_bus": int(r["v_min_bus"]),
        "e_at_min_v_vkm": float(r["e_mag_vkm"]),
        "max_e_vkm": float(out["e_mag_vkm"].max()),
        "max_gic_A": float(out["max_abs_substation_gic_A"].max()),
        "min_lt_0.95": int((out["v_min_pu"] < 0.95).sum()),
        "min_lt_0.92": int((out["v_min_pu"] < 0.92).sum()),
        "min_lt_0.90": int((out["v_min_pu"] < 0.90).sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary), flush=True)
    return summary


def main() -> None:
    cfg = load_config()
    cat = pd.read_csv(REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv").set_index("event_id")
    manifest = json.loads((REPO_ROOT / "data" / "raw" / "MANIFEST.json").read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: REPO_ROOT / e["file_path"] for e in manifest["raw_files"] if e.get("station") == "OTT"}
    for ev in sys.argv[1:]:
        run_one(ev, cfg, cat.loc[ev], ott_map[ev])


if __name__ == "__main__":
    main()
