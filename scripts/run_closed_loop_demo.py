"""Phase 5A: Exact full-storm closed-loop replay & demo dataset export (STORM_PROTOCOL v1.1.5 §8.5).

Uses ONLY:
  - Frozen v1.1.4 H=30 replay alert series (data/raw/test_replays/*_h30_replay.csv)
  - Topology-only partial-blocker fleets K=2 (20, 15) and K=3 (20, 15, 17)
  - Exact GridEnv.run_power_flow_with_gic (NO pandapower recycle anywhere)
  - Parallelized across CPU cores for speed without any approximation.

Exports under data/raw/demo/ (gitignored; SHA-256 recorded in data/raw/MANIFEST.json):
  - 12 per-minute CSVs: {storm}_k{kref}_split{0/1}_K{2/3}.csv
  - DST0429 peak window (2024-05-11T01:30-03:00Z) long-format per-bus voltage &
    per-substation GIC CSVs for dashboard map
  - summary.json with bus coordinates/IDs, fleet metadata, and closed-loop cost
    ledgers (Tier 0 2.086 primary CSVs, plus Tier 1 3.848 and sensitivity 4.300).
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.control.dispatcher import (
    dispatch_partial_blockers,
    per_trafo_ieff_a_per_phase,
    select_topology_fleet,
)
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv, build_synthetic_bus_coords_km
from solhelm.sim.impedance import b_to_e_causal

DEMO_DIR = REPO / "data/raw/demo"
MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
STORMS = ("DST0429", "DST0423", "DST0422")
COMBOS = ((0.92, True), (1.18, False))
FLEETS = (2, 3)
PRIMARY_THR = 2.086
LEDGER_THRS = (2.086, 3.848, 4.300)
PEAK_WIN_START = "2024-05-11T01:30:00Z"
PEAK_WIN_END = "2024-05-11T03:00:00Z"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _solve_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Worker: run exact solve_gic + GridEnv.run_power_flow_with_gic (NO recycle)."""
    import warnings as _w
    _w.filterwarnings("ignore")
    # Suppress pandapower numba stdout spam inside worker
    import io, contextlib
    en_chunk, ee_chunk, k_ref, split_flag, blocked_mask = args
    cfg = load_config()
    c2 = copy.deepcopy(cfg)
    c2["grid"]["k_ref_500kv"] = float(k_ref)
    env = GridEnv(c2)

    n = len(en_chunk)
    v_min = np.full(n, np.nan, dtype=np.float64)
    max_ieff = np.full(n, np.nan, dtype=np.float64)
    conv = np.zeros(n, dtype=bool)
    max_cond = 0.0
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in range(n):
            if np.isnan(en_chunk[i]) or np.isnan(ee_chunk[i]):
                continue
            g = solve_gic(env.gic_network, float(en_chunk[i]), float(ee_chunk[i]), c2, blocked_mask=blocked_mask)
            if g.condition_number > max_cond:
                max_cond = float(g.condition_number)
            ie = per_trafo_ieff_a_per_phase(env, g.substation_gic_A, split_shared_hv_bus=split_flag)
            max_ieff[i] = float(np.max(ie))
            pf = env.run_power_flow_with_gic(g.substation_gic_A, split_shared_hv_bus=split_flag)
            conv[i] = bool(pf.converged)
            if pf.converged:
                v_min[i] = float(pf.v_min_pu)
    return v_min, max_ieff, conv, np.array([max_cond], dtype=np.float64)


def solve_series_parallel(
    en: np.ndarray,
    ee: np.ndarray,
    k_ref: float,
    split_flag: bool,
    blocked_mask: np.ndarray | None,
    n_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n = len(en)
    chunks = np.array_split(np.arange(n), n_workers)
    tasks = [
        (en[c], ee[c], k_ref, split_flag, blocked_mask)
        for c in chunks if len(c) > 0
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        outs = list(ex.map(_solve_chunk, tasks))
    v_min = np.concatenate([o[0] for o in outs])
    max_ieff = np.concatenate([o[1] for o in outs])
    conv = np.concatenate([o[2] for o in outs])
    max_cond = max(float(o[3][0]) for o in outs)
    return v_min, max_ieff, conv, max_cond


def compute_ledger_row(
    v_min: np.ndarray,
    max_ieff: np.ndarray,
    ledger,
) -> dict:
    return {
        "peak_ieff_a_phase": round(float(np.nanmax(max_ieff)), 2) if np.any(np.isfinite(max_ieff)) else None,
        "min_ge_75a": int(np.sum(max_ieff >= 75.0)),
        "min_ge_25a": int(np.sum(max_ieff >= 25.0)),
        "v_min_pu": round(float(np.nanmin(v_min)), 6) if np.any(np.isfinite(v_min)) else None,
        "min_lt_0.92": int(np.sum(v_min < 0.92)),
        "switches": int(ledger.rising_edge_engagements),
        "armed_minutes": int(ledger.total_armed_minutes),
        "armed_duty_pct": round(float(ledger.armed_duty_pct), 2),
        "fa_switches": int(ledger.false_alarm_engagements) if ledger.false_alarm_engagements is not None else 0,
    }


def main() -> None:
    t0 = time.time()
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    env0 = GridEnv(cfg)
    north_km, east_km = build_synthetic_bus_coords_km(env0.gic_network.n_buses, cfg)
    fleets = {k: select_topology_fleet(env0, cfg, k=k) for k in FLEETS}
    print(f"Fleets: K=2 {fleets[2].fleet_bus_ids} | K=3 {fleets[3].fleet_bus_ids}", flush=True)

    # Preload full-storm L1, OTT |E|, and frozen H=30 alerts per storm
    storm_data = {}
    for ev in STORMS:
        ws = pd.Timestamp(cat.loc[ev, "window_start_utc"]).ceil("1min")
        we = pd.Timestamp(cat.loc[ev, "window_end_utc"]).floor("1min")
        fg = pd.date_range(ws, we, freq="1min", tz="UTC")

        l1 = pd.read_csv(REPO / f"data/raw/test_1min/{ev}_l1_1min.csv", index_col="timestamp_utc", parse_dates=True)
        if l1.index.tz is None:
            l1.index = l1.index.tz_localize("UTC")
        l1 = l1.reindex(fg)
        if "p_dyn_npa" not in l1.columns or l1["p_dyn_npa"].isna().all():
            l1["p_dyn_npa"] = 1.6726e-6 * l1["np_cm3"] * (l1["v_sw_kms"] ** 2)

        recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
        ott_df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
            "bn_nez_nt": [x["N"]["nez"] for x in recs],
            "be_nez_nt": [x["E"]["nez"] for x in recs],
        }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")
        eg = pd.date_range(min(ott_df.index.min(), ws), max(ott_df.index.max(), we), freq="1min", tz="UTC")
        p_ott = ott_df.reindex(eg)
        bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))
        en, ee = b_to_e_causal(bn, be, cfg)
        edf = pd.DataFrame({"e_n": en, "e_e": ee, "e_mag": np.hypot(en, ee)}, index=eg).reindex(fg)

        rep = pd.read_csv(REPO / f"data/raw/test_replays/{ev}_h30_replay.csv", index_col="timestamp_utc", parse_dates=True)
        if rep.index.tz is None:
            rep.index = rep.index.tz_localize("UTC")
        rep = rep.reindex(fg)
        storm_data[ev] = {"grid": fg, "l1": l1, "edf": edf, "rep": rep}
        print(f"Loaded {ev}: {len(fg)} full-storm minutes, {int(rep['u_mond95'].notna().sum())} valid H=30 rows", flush=True)

    # Precompute exact GridEnv outputs for Unblocked, K=2, K=3 per (storm, config)
    cache = {}
    max_cond_all = 0.0
    total_nc = 0
    for ev in STORMS:
        en_a = storm_data[ev]["edf"]["e_n"].to_numpy(dtype=np.float64)
        ee_a = storm_data[ev]["edf"]["e_e"].to_numpy(dtype=np.float64)
        for k_ref, sp in COMBOS:
            for fl_key, bmask in (("unb", None), ("K2", fleets[2].blocked_mask), ("K3", fleets[3].blocked_mask)):
                ts = time.time()
                v_min, max_ieff, conv, mc = solve_series_parallel(en_a, ee_a, k_ref, sp, bmask, n_workers=8)
                n_nc = int(np.sum((~np.isnan(en_a)) & (~conv)))
                total_nc += n_nc
                max_cond_all = max(max_cond_all, mc)
                cache[(ev, k_ref, sp, fl_key)] = (v_min, max_ieff, conv)
                print(f"  SOLVED {ev} k={k_ref:.2f} s={int(sp)} {fl_key:<3}: {len(en_a)} min in {time.time()-ts:.1f}s | Vmin={np.nanmin(v_min):.6f} | peakI={np.nanmax(max_ieff):.2f} | cond={mc:.2e} | NC={n_nc}", flush=True)

    # Build 12 per-minute CSVs (PRIMARY_THR = 2.086 V/km) + cost ledgers across (2.086, 3.848, 4.300)
    demo_files = []
    ledgers: dict[str, dict] = {}
    for ev in STORMS:
        sd = storm_data[ev]
        fg = sd["grid"]
        l1 = sd["l1"]
        edf = sd["edf"]
        rep = sd["rep"]
        y_arr = rep["y_max_e_vkm"].to_numpy(dtype=np.float64)
        e_mag = edf["e_mag"].to_numpy(dtype=np.float64)
        q50 = rep["q50"].to_numpy(dtype=np.float64)
        q95_raw = rep["q95"].to_numpy(dtype=np.float64)
        u_marg = rep["u_marg95"].to_numpy(dtype=np.float64)
        u_mond = rep["u_mond95"].to_numpy(dtype=np.float64)
        regime = rep["regime"].to_numpy()
        valid_mask = np.isfinite(u_mond)

        for k_ref, sp in COMBOS:
            vu, iu, _ = cache[(ev, k_ref, sp, "unb")]
            for K in FLEETS:
                vb, ib, _ = cache[(ev, k_ref, sp, f"K{K}")]
                ckey = f"{ev}_k{k_ref:.2f}_split{int(sp)}_K{K}"
                ledgers[ckey] = {}
                for thr in LEDGER_THRS:
                    # Causal raw triggers (NaN rows treated as False — never act on missing telemetry)
                    al_n = np.where(valid_mask, e_mag >= 0.5 * thr, False)
                    al_m = np.where(valid_mask, u_marg >= thr, False)
                    al_s = np.where(valid_mask, u_mond >= thr, False)

                    d_n = dispatch_partial_blockers(al_n, d_min=15, y_target=y_arr, tier_threshold_vkm=thr)
                    d_m = dispatch_partial_blockers(al_m, d_min=15, y_target=y_arr, tier_threshold_vkm=thr)
                    d_s = dispatch_partial_blockers(al_s, d_min=15, y_target=y_arr, tier_threshold_vkm=thr)
                    d_0 = dispatch_partial_blockers(np.zeros(len(fg), dtype=bool), d_min=15, y_target=y_arr, tier_threshold_vkm=thr)

                    vn = np.where(d_n.blocker_state, vb, vu)
                    in_ = np.where(d_n.blocker_state, ib, iu)
                    vm = np.where(d_m.blocker_state, vb, vu)
                    im = np.where(d_m.blocker_state, ib, iu)
                    vs = np.where(d_s.blocker_state, vb, vu)
                    is_ = np.where(d_s.blocker_state, ib, iu)

                    ledgers[ckey][f"{thr:.3f}"] = {
                        "do_nothing": compute_ledger_row(vu, iu, d_0.ledger),
                        "naive_e_05x": compute_ledger_row(vn, in_, d_n.ledger),
                        "marginal_q95": compute_ledger_row(vm, im, d_m.ledger),
                        "solhelm_mond95": compute_ledger_row(vs, is_, d_s.ledger),
                    }

                    if abs(thr - PRIMARY_THR) < 1e-9:
                        df_out = pd.DataFrame({
                            "timestamp_utc": fg.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "bz_gsm": l1["bz_gsm"].to_numpy(dtype=np.float64),
                            "v_sw_kms": l1["v_sw_kms"].to_numpy(dtype=np.float64),
                            "p_dyn_npa": l1["p_dyn_npa"].to_numpy(dtype=np.float64),
                            "e_mag_vkm": e_mag,
                            "q50": q50,
                            "q95_raw": q95_raw,
                            "u95_marginal": u_marg,
                            "u95_mondrian": u_mond,
                            "regime": regime,
                            "alert_naive": al_n.astype(int),
                            "alert_marginal": al_m.astype(int),
                            "alert_solhelm": al_s.astype(int),
                            "blocker_state_solhelm": d_s.blocker_state.astype(int),
                            "v_min_unblocked": vu,
                            "v_min_naive": vn,
                            "v_min_marginal": vm,
                            "v_min_solhelm": vs,
                            "max_ieff_unblocked": iu,
                            "max_ieff_naive": in_,
                            "max_ieff_marginal": im,
                            "max_ieff_solhelm": is_,
                        })
                        out_csv = DEMO_DIR / f"{ckey}.csv"
                        df_out.to_csv(out_csv, index=False)
                        demo_files.append({"file_path": out_csv.relative_to(REPO).as_posix(), "sha256": sha256_file(out_csv), "bytes": out_csv.stat().st_size})

    # DST0429 peak window (2024-05-11T01:30-03:00Z): long-format per-bus voltage & per-substation GIC
    print("Exporting DST0429 peak window (01:30-03:00Z) per-bus & per-substation map CSVs...", flush=True)
    ev = "DST0429"
    sd = storm_data[ev]
    fg = sd["grid"]
    rep = sd["rep"]
    e_mag = sd["edf"]["e_mag"].to_numpy(dtype=np.float64)
    u_marg = rep["u_marg95"].to_numpy(dtype=np.float64)
    u_mond = rep["u_mond95"].to_numpy(dtype=np.float64)
    valid_m = np.isfinite(u_mond)
    pk_mask = (fg >= pd.Timestamp(PEAK_WIN_START)) & (fg <= pd.Timestamp(PEAK_WIN_END))
    pk_idx = np.where(pk_mask)[0]

    long_rows_v = []
    long_rows_g = []
    import io, contextlib
    for k_ref, sp in COMBOS:
        c2 = copy.deepcopy(cfg); c2["grid"]["k_ref_500kv"] = k_ref
        env = GridEnv(c2)
        for K in FLEETS:
            fl = fleets[K]
            states = {
                "do_nothing": np.zeros(len(fg), dtype=bool),
                "naive_e_05x": dispatch_partial_blockers(np.where(valid_m, e_mag >= 0.5 * PRIMARY_THR, False), 15).blocker_state,
                "marginal_q95": dispatch_partial_blockers(np.where(valid_m, u_marg >= PRIMARY_THR, False), 15).blocker_state,
                "solhelm_mond95": dispatch_partial_blockers(np.where(valid_m, u_mond >= PRIMARY_THR, False), 15).blocker_state,
            }
            with contextlib.redirect_stdout(io.StringIO()):
                for i in pk_idx:
                    ts_str = fg[i].strftime("%Y-%m-%dT%H:%M:%SZ")
                    en_i = float(sd["edf"]["e_n"].iloc[i])
                    ee_i = float(sd["edf"]["e_e"].iloc[i])
                    g_u = solve_gic(env.gic_network, en_i, ee_i, c2, blocked_mask=None)
                    pf_u = env.run_power_flow_with_gic(g_u.substation_gic_A, split_shared_hv_bus=sp)
                    g_b = solve_gic(env.gic_network, en_i, ee_i, c2, blocked_mask=fl.blocked_mask)
                    pf_b = env.run_power_flow_with_gic(g_b.substation_gic_A, split_shared_hv_bus=sp)
                    for pol_name, st_arr in states.items():
                        armed = bool(st_arr[i])
                        g_use = g_b if armed else g_u
                        pf_use = pf_b if armed else pf_u
                        for bi, bid in enumerate(env.bus_ids):
                            long_rows_v.append((ts_str, k_ref, int(sp), K, pol_name, int(armed), int(bid), round(float(pf_use.bus_vm_pu[bi]), 6)))
                            long_rows_g.append((ts_str, k_ref, int(sp), K, pol_name, int(armed), int(bid), round(float(g_use.substation_gic_A[bi]), 4)))

    v_map_p = DEMO_DIR / "DST0429_peak_bus_voltages_long.csv"
    g_map_p = DEMO_DIR / "DST0429_peak_substation_gic_long.csv"
    pd.DataFrame(long_rows_v, columns=["timestamp_utc", "k_ref", "split", "fleet_K", "policy", "armed", "bus_id", "vm_pu"]).to_csv(v_map_p, index=False)
    pd.DataFrame(long_rows_g, columns=["timestamp_utc", "k_ref", "split", "fleet_K", "policy", "armed", "bus_id", "gic_sub_A"]).to_csv(g_map_p, index=False)
    demo_files.append({"file_path": v_map_p.relative_to(REPO).as_posix(), "sha256": sha256_file(v_map_p), "bytes": v_map_p.stat().st_size})
    demo_files.append({"file_path": g_map_p.relative_to(REPO).as_posix(), "sha256": sha256_file(g_map_p), "bytes": g_map_p.stat().st_size})

    # Export summary.json
    bus_coords = [
        {"bus_idx": int(i), "bus_id": int(env0.bus_ids[i]), "north_km": round(float(north_km[i]), 3), "east_km": round(float(east_km[i]), 3), "vn_kv": float(env0.base_net.bus["vn_kv"].iloc[i]), "is_trafo_hv": int(env0.bus_ids[i]) in set(env0.trafo_hv_bus_id.tolist())}
        for i in range(env0.gic_network.n_buses)
    ]
    summary_payload = {
        "protocol_version": "v1.1.5",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_csv_arming_threshold_vkm": PRIMARY_THR,
        "ledger_thresholds_vkm": list(LEDGER_THRS),
        "p_dyn_formula": "p_dyn_npa = 1.6726e-6 * np_cm3 * v_sw_kms^2 (already precomputed in test_1min CSVs; fallback applied only if absent)",
        "fleets": {
            "K2": {"bus_ids": list(fleets[2].fleet_bus_ids), "bus_indices": list(fleets[2].fleet_bus_indices)},
            "K3": {"bus_ids": list(fleets[3].fleet_bus_ids), "bus_indices": list(fleets[3].fleet_bus_indices)},
            "full_ranking": fleets[3].ranking,
        },
        "bus_coords": bus_coords,
        "max_condition_number": round(max_cond_all, 4),
        "total_non_converged": total_nc,
        "ledgers": ledgers,
        "elapsed_s": round(time.time() - t0, 1),
    }
    sum_p = DEMO_DIR / "summary.json"
    sum_p.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    demo_files.append({"file_path": sum_p.relative_to(REPO).as_posix(), "sha256": sha256_file(sum_p), "bytes": sum_p.stat().st_size})

    # Update MANIFEST.json phase5a_artifacts
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = [f for f in man.get("phase5a_artifacts", {}).get("files", []) if not f["file_path"].startswith("data/raw/demo/")]
    man["phase5a_artifacts"] = {
        "protocol_version": "v1.1.5",
        "generated_at_utc": summary_payload["generated_at_utc"],
        "files": existing + demo_files,
    }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {summary_payload['elapsed_s']}s | max_cond={max_cond_all:.2e} | NC={total_nc} | {len(demo_files)} demo files saved & hashed in MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()
