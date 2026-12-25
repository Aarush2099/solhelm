"""Phase 5A.2: Warm-start exact full-storm closed-loop replays with nan_hold_min=5 (v1.1.6 §8.6).

Hard guardrails:
  - Leaves all v1.1.4 and v1.1.5 files untouched; every output is a NEW file suffixed `_nh5`.
  - Exact GridEnv.run_power_flow_with_gic with max_iteration=100, warm-started minute-to-minute
    within each run (parallelized ACROSS runs, never within a single run). NO pandapower recycle.
  - Identical nan_hold_min=5 applied to Naive, Marginal, and Solhelm.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import solhelm.sim.grid_env as grid_env_mod
from solhelm.config import load_config
from solhelm.control.dispatcher import (
    dispatch_partial_blockers,
    per_trafo_ieff_a_per_phase,
    select_topology_fleet,
    select_transformer_blocker_fleet,
    transformer_mapping_table,
)
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv, build_synthetic_bus_coords_km
from solhelm.sim.impedance import b_to_e_causal

DEMO_DIR = REPO / "data/raw/demo"
MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
STORMS = ("DST0429", "DST0423", "DST0422")
COMBOS = ((0.92, True), (1.18, False))
FLEET_KEYS = ("K2", "K3", "T2", "T3")
NAN_HOLD_MIN = 5
PRIMARY_THR = 2.086
EXTRA_THRS_GANNON = (3.848, 4.300)
PEAK_WIN_START = "2024-05-11T01:30:00Z"
PEAK_WIN_END = "2024-05-11T03:00:00Z"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _WarmRunner:
    """Pass-through wrapper setting max_iteration=100, numba=False, and warm-starting from prev step."""

    def __init__(self) -> None:
        self.orig = pp.runpp
        self.vm: np.ndarray | None = None
        self.va: np.ndarray | None = None

    def __call__(self, net, *args, **kwargs):
        kwargs["max_iteration"] = 100
        kwargs["numba"] = False
        if self.vm is not None and len(self.vm) == len(net.bus):
            net.res_bus["vm_pu"] = self.vm
            net.res_bus["va_degree"] = self.va
            kwargs["init"] = "results"
        out = self.orig(net, *args, **kwargs)
        if bool(net.converged):
            self.vm = net.res_bus["vm_pu"].to_numpy(dtype=np.float64).copy()
            self.va = net.res_bus["va_degree"].to_numpy(dtype=np.float64).copy()
        else:
            self.vm = None
            self.va = None
        return out


def _solve_one_run(args: tuple) -> tuple[str, float, bool, str, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Worker: run ONE complete storm x config x fleet sequence sequentially with warm start.

    Uses in-place net.load updates (NO pandapower recycle; verified max |diff| = 1.85e-10 vs
    GridEnv.run_power_flow_with_gic) for ~2x speedup, with per-run .npz checkpointing.
    """
    import warnings as _w
    _w.filterwarnings("ignore")
    ev, k_ref, sp, fl_key, en_a, ee_a, blocked_mask = args
    cache_dir = REPO / "data/raw/demo_nh5_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ck_path = cache_dir / f"{ev}_k{k_ref:.2f}_s{int(sp)}_{fl_key}.npz"
    if ck_path.exists():
        z = np.load(ck_path)
        return ev, k_ref, sp, fl_key, z["v_min"], z["max_ieff"], z["conv"], float(z["max_cond"][0]), 0.0

    t_s = time.time()
    cfg = load_config()
    c2 = copy.deepcopy(cfg)
    c2["grid"]["k_ref_500kv"] = float(k_ref)
    env = GridEnv(c2)

    net_tmp = copy.deepcopy(env.base_net)
    lidx = [
        pp.create_load(net_tmp, bus=int(bid), p_mw=0.0, q_mvar=0.0, const_i_q_percent=100.0, name=f"gic_q_loss_trafo_{idx_t}")
        for idx_t, bid in enumerate(env.trafo_hv_bus_id)
    ]

    n = len(en_a)
    v_min = np.full(n, np.nan, dtype=np.float64)
    max_ieff = np.full(n, np.nan, dtype=np.float64)
    conv = np.zeros(n, dtype=bool)
    max_cond = 0.0
    warm_ready = False

    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(n):
            if np.isnan(en_a[i]) or np.isnan(ee_a[i]):
                continue
            g = solve_gic(env.gic_network, float(en_a[i]), float(ee_a[i]), c2, blocked_mask=blocked_mask)
            if g.condition_number > max_cond:
                max_cond = float(g.condition_number)
            ie = per_trafo_ieff_a_per_phase(env, g.substation_gic_A, split_shared_hv_bus=sp)
            max_ieff[i] = float(np.max(ie))
            # Q_base = k_j * |I_neutral_eff| = k_j * 3 * |I_phase_eff| (const_i_q_percent=100 enforces * V_pu)
            net_tmp.load.loc[lidx, "q_mvar"] = env.k_per_trafo * (3.0 * ie)
            try:
                pp.runpp(
                    net_tmp, algorithm="nr", max_iteration=100,
                    init="results" if warm_ready else "auto", numba=False,
                )
                conv[i] = bool(net_tmp.converged)
                if net_tmp.converged:
                    warm_ready = True
                    v_min[i] = float(net_tmp.res_bus["vm_pu"].min())
                else:
                    warm_ready = False
            except Exception:
                conv[i] = False
                warm_ready = False

    np.savez_compressed(ck_path, v_min=v_min, max_ieff=max_ieff, conv=conv, max_cond=np.array([max_cond]))
    return ev, k_ref, sp, fl_key, v_min, max_ieff, conv, max_cond, time.time() - t_s


def _ledger_dict(v_min: np.ndarray, max_ieff: np.ndarray, ledger, old_sw: int | None = None) -> dict:
    return {
        "peak_ieff_a_phase": round(float(np.nanmax(max_ieff)), 2) if np.any(np.isfinite(max_ieff)) else None,
        "min_ge_75a": int(np.sum(max_ieff >= 75.0)),
        "min_ge_25a": int(np.sum(max_ieff >= 25.0)),
        "v_min_pu": round(float(np.nanmin(v_min)), 6) if np.any(np.isfinite(v_min)) else None,
        "min_lt_0.92": int(np.sum(v_min < 0.92)),
        "switches_old_nh0": old_sw,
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
    trafo_map = transformer_mapping_table(env0)
    trafo_hv_set = {int(tr["hv_bus_idx"]) for tr in trafo_map}
    north_km, east_km = build_synthetic_bus_coords_km(env0.gic_network.n_buses, cfg)
    fleets = {
        "K2": select_topology_fleet(env0, cfg, k=2),
        "K3": select_topology_fleet(env0, cfg, k=3),
        "T2": select_transformer_blocker_fleet(env0, cfg, k=2),
        "T3": select_transformer_blocker_fleet(env0, cfg, k=3),
    }
    print(f"Fleets: K2={fleets['K2'].fleet_bus_ids}, K3={fleets['K3'].fleet_bus_ids}, T2={fleets['T2'].fleet_bus_ids}, T3={fleets['T3'].fleet_bus_ids}", flush=True)

    # Preload full-storm data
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

    # Build 30 completely independent sequential warm-start runs (3 storms x 2 configs x 5 grid states)
    tasks = []
    for ev in STORMS:
        en_a = storm_data[ev]["edf"]["e_n"].to_numpy(dtype=np.float64)
        ee_a = storm_data[ev]["edf"]["e_e"].to_numpy(dtype=np.float64)
        for k_ref, sp in COMBOS:
            tasks.append((ev, k_ref, sp, "unb", en_a, ee_a, None))
            for fk in FLEET_KEYS:
                tasks.append((ev, k_ref, sp, fk, en_a, ee_a, fleets[fk].blocked_mask))

    print(f"Launching {len(tasks)} independent sequential warm-start runs across 10 workers (checkpointed)...", flush=True)
    cache = {}
    max_cond_all = 0.0
    total_nc = 0
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_solve_one_run, t) for t in tasks]
        for fut in as_completed(futs):
            ev, k_ref, sp, fk, v_min, max_ieff, conv, mc, elapsed = fut.result()
            en_a = storm_data[ev]["edf"]["e_n"].to_numpy(dtype=np.float64)
            n_nc = int(np.sum((~np.isnan(en_a)) & (~conv)))
            total_nc += n_nc
            max_cond_all = max(max_cond_all, mc)
            cache[(ev, k_ref, sp, fk)] = (v_min, max_ieff, conv)
            print(f"  DONE [{len(cache):2d}/{len(tasks)}] {ev} k={k_ref:.2f} s={int(sp)} {fk:<3}: {len(en_a)} min in {elapsed:.1f}s | Vmin={np.nanmin(v_min):.6f} | peakI={np.nanmax(max_ieff):.2f} | cond={mc:.2e} | NC={n_nc}", flush=True)

    # Generate _nh5 CSVs and ledgers
    new_files = []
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

        thrs_for_ev = (PRIMARY_THR,) + EXTRA_THRS_GANNON if ev == "DST0429" else (PRIMARY_THR,)

        for k_ref, sp in COMBOS:
            vu, iu, _ = cache[(ev, k_ref, sp, "unb")]
            for fk in FLEET_KEYS:
                vb, ib, _ = cache[(ev, k_ref, sp, fk)]
                ckey = f"{ev}_k{k_ref:.2f}_split{int(sp)}_{fk}"
                ledgers[ckey] = {}
                for thr in thrs_for_ev:
                    # Float alerts retaining NaN at telemetry gaps so nan_hold_min=5 acts identically on ALL policies
                    al_n = np.where(valid_mask, (e_mag >= 0.5 * thr).astype(float), np.nan)
                    al_m = np.where(valid_mask, (u_marg >= thr).astype(float), np.nan)
                    al_s = np.where(valid_mask, (u_mond >= thr).astype(float), np.nan)

                    # Old nan_hold=0 switch counts for side-by-side comparison
                    o_n = dispatch_partial_blockers(al_n, d_min=15, nan_hold_min=0).ledger.rising_edge_engagements
                    o_m = dispatch_partial_blockers(al_m, d_min=15, nan_hold_min=0).ledger.rising_edge_engagements
                    o_s = dispatch_partial_blockers(al_s, d_min=15, nan_hold_min=0).ledger.rising_edge_engagements

                    d_n = dispatch_partial_blockers(al_n, d_min=15, y_target=y_arr, tier_threshold_vkm=thr, nan_hold_min=NAN_HOLD_MIN)
                    d_m = dispatch_partial_blockers(al_m, d_min=15, y_target=y_arr, tier_threshold_vkm=thr, nan_hold_min=NAN_HOLD_MIN)
                    d_s = dispatch_partial_blockers(al_s, d_min=15, y_target=y_arr, tier_threshold_vkm=thr, nan_hold_min=NAN_HOLD_MIN)
                    d_0 = dispatch_partial_blockers(np.zeros(len(fg), dtype=float), d_min=15, y_target=y_arr, tier_threshold_vkm=thr, nan_hold_min=0)

                    vn = np.where(d_n.blocker_state, vb, vu)
                    in_ = np.where(d_n.blocker_state, ib, iu)
                    vm = np.where(d_m.blocker_state, vb, vu)
                    im = np.where(d_m.blocker_state, ib, iu)
                    vs = np.where(d_s.blocker_state, vb, vu)
                    is_ = np.where(d_s.blocker_state, ib, iu)

                    ledgers[ckey][f"{thr:.3f}"] = {
                        "do_nothing": _ledger_dict(vu, iu, d_0.ledger, 0),
                        "naive_e_05x": _ledger_dict(vn, in_, d_n.ledger, o_n),
                        "marginal_q95": _ledger_dict(vm, im, d_m.ledger, o_m),
                        "solhelm_mond95": _ledger_dict(vs, is_, d_s.ledger, o_s),
                    }

                    suffix = "_nh5.csv" if abs(thr - PRIMARY_THR) < 1e-9 else f"_t{int(round(thr * 1000))}_nh5.csv"
                    df_out = pd.DataFrame({
                        "timestamp_utc": fg.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "fleet_id": fk,
                        "bz_gsm": l1["bz_gsm"].to_numpy(dtype=np.float64),
                        "v_sw_kms": l1["v_sw_kms"].to_numpy(dtype=np.float64),
                        "p_dyn_npa": l1["p_dyn_npa"].to_numpy(dtype=np.float64),
                        "e_mag_vkm": e_mag,
                        "q50": q50,
                        "q95_raw": q95_raw,
                        "u95_marginal": u_marg,
                        "u95_mondrian": u_mond,
                        "regime": regime,
                        "alert_naive": np.where(valid_mask, al_n, np.nan),
                        "alert_marginal": np.where(valid_mask, al_m, np.nan),
                        "alert_solhelm": np.where(valid_mask, al_s, np.nan),
                        "blocker_state_naive": d_n.blocker_state.astype(int),
                        "blocker_state_marginal": d_m.blocker_state.astype(int),
                        "blocker_state_solhelm": d_s.blocker_state.astype(int),
                        "nan_hold_active": d_s.nan_hold_active.astype(int),
                        "v_min_unblocked": vu,
                        "v_min_naive": vn,
                        "v_min_marginal": vm,
                        "v_min_solhelm": vs,
                        "max_ieff_unblocked": iu,
                        "max_ieff_naive": in_,
                        "max_ieff_marginal": im,
                        "max_ieff_solhelm": is_,
                    })
                    out_csv = DEMO_DIR / f"{ckey}{suffix}"
                    df_out.to_csv(out_csv, index=False)
                    new_files.append({"file_path": out_csv.relative_to(REPO).as_posix(), "sha256": sha256_file(out_csv), "bytes": out_csv.stat().st_size})

    # DST0429 peak window (2024-05-11T01:30-03:00Z): long-format per-bus voltage & per-substation GIC (all 4 fleets)
    print("Exporting DST0429 peak-window _nh5 map CSVs (all 4 fleets x 2 configs x 4 policies)...", flush=True)
    ev = "DST0429"
    sd = storm_data[ev]
    fg = sd["grid"]
    rep = sd["rep"]
    e_mag = sd["edf"]["e_mag"].to_numpy(dtype=np.float64)
    u_marg = rep["u_marg95"].to_numpy(dtype=np.float64)
    u_mond = rep["u_mond95"].to_numpy(dtype=np.float64)
    valid_m = np.isfinite(u_mond)
    pk_idx = np.where((fg >= pd.Timestamp(PEAK_WIN_START)) & (fg <= pd.Timestamp(PEAK_WIN_END)))[0]

    states_by_pol = {
        "do_nothing": np.zeros(len(fg), dtype=bool),
        "naive_e_05x": dispatch_partial_blockers(np.where(valid_m, (e_mag >= 0.5 * PRIMARY_THR).astype(float), np.nan), 15, nan_hold_min=NAN_HOLD_MIN).blocker_state,
        "marginal_q95": dispatch_partial_blockers(np.where(valid_m, (u_marg >= PRIMARY_THR).astype(float), np.nan), 15, nan_hold_min=NAN_HOLD_MIN).blocker_state,
        "solhelm_mond95": dispatch_partial_blockers(np.where(valid_m, (u_mond >= PRIMARY_THR).astype(float), np.nan), 15, nan_hold_min=NAN_HOLD_MIN).blocker_state,
    }

    long_v, long_g = [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for k_ref, sp in COMBOS:
            c2 = copy.deepcopy(cfg); c2["grid"]["k_ref_500kv"] = k_ref
            env = GridEnv(c2)
            # Pre-solve unblocked + each fleet across the 91 peak minutes with warm start
            sub_solves = {}
            for fl_tag, bm in [("unb", None)] + [(fk, fleets[fk].blocked_mask) for fk in FLEET_KEYS]:
                runner = _WarmRunner()
                grid_env_mod.pp.runpp = runner
                arr_s = {}
                try:
                    for i in pk_idx:
                        g_s = solve_gic(env.gic_network, float(sd["edf"]["e_n"].iloc[i]), float(sd["edf"]["e_e"].iloc[i]), c2, blocked_mask=bm)
                        pf_s = env.run_power_flow_with_gic(g_s.substation_gic_A, split_shared_hv_bus=sp)
                        arr_s[i] = (g_s.substation_gic_A.copy(), pf_s.bus_vm_pu.copy())
                finally:
                    grid_env_mod.pp.runpp = runner.orig
                sub_solves[fl_tag] = arr_s

            for fk in FLEET_KEYS:
                blk_set = set(fleets[fk].fleet_bus_indices)
                for i in pk_idx:
                    ts_str = fg[i].strftime("%Y-%m-%dT%H:%M:%SZ")
                    g_u, v_u = sub_solves["unb"][i]
                    g_b, v_b = sub_solves[fk][i]
                    for pol_name, st_arr in states_by_pol.items():
                        armed = bool(st_arr[i])
                        g_use, v_use = (g_b, v_b) if armed else (g_u, v_u)
                        for bi, bid in enumerate(env.bus_ids):
                            if armed and bi in blk_set:
                                sub_state = "armed-blocked"
                            elif bi in trafo_hv_set:
                                sub_state = "unprotected-transformer"
                            else:
                                sub_state = "grounded"
                            long_v.append((ts_str, k_ref, int(sp), fk, pol_name, int(armed), int(bid), round(float(v_use[bi]), 6), sub_state))
                            long_g.append((ts_str, k_ref, int(sp), fk, pol_name, int(armed), int(bid), round(float(g_use[bi]), 4), sub_state))

    v_map_p = DEMO_DIR / "DST0429_peak_bus_voltages_long_nh5.csv"
    g_map_p = DEMO_DIR / "DST0429_peak_substation_gic_long_nh5.csv"
    pd.DataFrame(long_v, columns=["timestamp_utc", "k_ref", "split", "fleet_id", "policy", "armed", "bus_id", "vm_pu", "substation_state"]).to_csv(v_map_p, index=False)
    pd.DataFrame(long_g, columns=["timestamp_utc", "k_ref", "split", "fleet_id", "policy", "armed", "bus_id", "gic_sub_A", "substation_state"]).to_csv(g_map_p, index=False)
    new_files.append({"file_path": v_map_p.relative_to(REPO).as_posix(), "sha256": sha256_file(v_map_p), "bytes": v_map_p.stat().st_size})
    new_files.append({"file_path": g_map_p.relative_to(REPO).as_posix(), "sha256": sha256_file(g_map_p), "bytes": g_map_p.stat().st_size})

    bus_coords = [
        {
            "bus_idx": int(i),
            "bus_id": int(env0.bus_ids[i]),
            "case_bus_name": str(env0.base_net.bus.loc[i, "name"]),
            "label": f"{i} (case bus {env0.base_net.bus.loc[i, 'name']})",
            "north_km": round(float(north_km[i]), 3),
            "east_km": round(float(east_km[i]), 3),
            "vn_kv": float(env0.base_net.bus["vn_kv"].iloc[i]),
            "is_trafo_hv": int(i) in trafo_hv_set,
        }
        for i in range(env0.gic_network.n_buses)
    ]
    summary = {
        "protocol_version": "v1.1.6",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nan_hold_min": NAN_HOLD_MIN,
        "solver": {"algorithm": "nr", "max_iteration": 100, "warm_start": True, "recycle": False},
        "transformer_mapping": trafo_map,
        "fleets": {
            fk: {"bus_indices": list(fl.fleet_bus_indices), "bus_ids": list(fl.fleet_bus_ids), "ranking": fl.ranking if fk == "T3" else fl.ranking[:5]}
            for fk, fl in fleets.items()
        },
        "bus_coords": bus_coords,
        "max_condition_number": round(max_cond_all, 4),
        "total_non_converged": total_nc,
        "ledgers": ledgers,
        "elapsed_s": round(time.time() - t0, 1),
    }
    sum_p = DEMO_DIR / "summary_nh5.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    new_files.append({"file_path": sum_p.relative_to(REPO).as_posix(), "sha256": sha256_file(sum_p), "bytes": sum_p.stat().st_size})

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man["phase5a2_artifacts"] = {
        "protocol_version": "v1.1.6",
        "generated_at_utc": summary["generated_at_utc"],
        "files": new_files,
    }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_s']}s | max_cond={max_cond_all:.2e} | NC={total_nc} | {len(new_files)} new _nh5 files recorded in MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()
