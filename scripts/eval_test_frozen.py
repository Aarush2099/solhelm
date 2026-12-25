"""One-shot FROZEN Primary Test evaluation (STORM_PROTOCOL.md v1.1.4 §8.4).

Hard guardrails:
  - Uses ONLY the 8 frozen 48-storm LightGBM models and frozen full-40 Calibration
    stride=1 offsets/score pools (zero refitting, zero recalibration, zero tuning).
  - Strictly excludes Provisional Holdout (DST0445-DST0447, onset >= 2025-12-21T19:18:05Z).
  - Never prints SUPERMAG_USER_ID.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandapower as pp
from solhelm.config import load_config
from solhelm.conformal import (
    DEFAULT_REGIME_CUTOFFS,
    REGIME_NAMES,
    MondrianCalibrationResult,
    apply_log_offset,
    apply_mondrian_log_cqr,
    assign_regimes,
    run_mondrian_aci_storm,
)
from solhelm.control.alert_controller import _contiguous_runs, apply_hysteresis_dwell, evaluate_alert_policy
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.models.features import build_storm_feature_frame
from solhelm.models.forecaster import DEFAULT_QUANTILES, enforce_monotonic_quantiles
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv
from solhelm.sim.impedance import b_to_e_causal

MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
LOCKED_OFFSETS_PATH = REPO / "data/raw/phase3c_locked_offsets.json"
EXPECTED_LOCKED_SHA = "afd742961512f7fb2896a8f6045db7f0a8436b252f808fa880064dfaba28a9f5"
SUMMARY_PATH = REPO / "data/raw/test_28_summary.json"
REPLAY_DIR = REPO / "data/raw/test_replays"
OUT_JSON = REPO / "data/raw/test_frozen_eval.json"

TIER_LADDER = (2.086, 3.848, 4.300, 5.400, 6.258, 6.900, 8.800, 9.600, 11.100, 15.500)
E092_BY_COMBO = {
    (0.66, False): 6.5,   # computed dynamically below if needed; fallback
    (0.66, True): 9.6,
    (0.92, False): 5.4,
    (0.92, True): 6.9,
    (1.18, False): 4.3,
    (1.18, True): 5.6,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_inputs() -> tuple[dict, dict, dict]:
    fm = json.loads((REPO / "data/raw/models/frozen_models_manifest.json").read_text(encoding="utf-8"))
    for a in fm["artifacts"]:
        p = REPO / a["file_path"]
        assert p.exists(), f"Missing frozen model: {p}"
        assert sha256_file(p) == a["sha256"], f"Frozen model hash mismatch: {p}"

    actual_off = sha256_file(LOCKED_OFFSETS_PATH)
    assert actual_off == EXPECTED_LOCKED_SHA, f"Locked offsets hash mismatch: {actual_off}"
    locked = json.loads(LOCKED_OFFSETS_PATH.read_text(encoding="utf-8"))

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for f in man["phase3c_artifacts"]["files"]:
        p = REPO / f["file_path"]
        assert p.exists(), f"Missing phase3c artifact: {p}"
        assert sha256_file(p) == f["sha256"], f"Phase3C artifact hash mismatch: {p}"
    return fm, locked, man


def build_frozen_mondrian(locked_h: dict, npz_path: Path, qtag: str, alpha: float) -> MondrianCalibrationResult:
    key = f"mondrian_{qtag}_s1"
    meta = locked_h["locked_full40"][key]
    data = np.load(npz_path)
    pools = (
        np.asarray(data[f"{qtag}_r0"], dtype=np.float64),
        np.asarray(data[f"{qtag}_r1"], dtype=np.float64),
        np.asarray(data[f"{qtag}_r2"], dtype=np.float64),
    )
    n_tup = tuple(int(meta["n_per_regime"][rn]) for rn in REGIME_NAMES)
    d_tup = tuple(float(meta["deltas_log"][rn]) for rn in REGIME_NAMES)
    for r in range(3):
        assert len(pools[r]) == n_tup[r], f"Score pool length mismatch for {qtag} r={r}"
    return MondrianCalibrationResult(
        alpha=float(alpha),
        stride=1,
        cutoffs=tuple(float(x) for x in meta["cutoffs"]),
        n_per_regime=n_tup,  # type: ignore[arg-type]
        deltas_log=d_tup,    # type: ignore[arg-type]
        sorted_scores_by_regime=pools,
    )


def load_test_dataset(cfg: dict, man: dict, summary: dict, horizon_min: int) -> tuple[pd.DataFrame, list[str], dict[str, Path]]:
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")
    t_start = pd.Timestamp(cfg["splits"]["test_primary"]["onset_start"])
    t_end = pd.Timestamp(cfg["splits"]["test_primary"]["onset_before"])

    passing = [r for r in summary["rows"] if r["pass"]]
    frames = []
    storm_ids = []
    for r in passing:
        ev = r["event_id"]
        onset = pd.Timestamp(r["onset_utc"])
        assert t_start <= onset < t_end, f"Out-of-partition storm {ev} ({onset})"
        assert ev not in {"DST0445", "DST0446", "DST0447"}
        storm_ids.append(ev)
        l1_df = pd.read_csv(REPO / f"data/raw/test_1min/{ev}_l1_1min.csv", index_col="timestamp_utc", parse_dates=True)
        recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
        ott_df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
            "bn_nez_nt": [x["N"]["nez"] for x in recs],
            "be_nez_nt": [x["E"]["nez"] for x in recs],
        }).set_index("timestamp_utc")
        ws, we = pd.Timestamp(cat.loc[ev, "window_start_utc"]), pd.Timestamp(cat.loc[ev, "window_end_utc"])
        frames.append(
            build_storm_feature_frame(
                l1_df, ott_df, cfg=cfg, horizon_min=horizon_min,
                window_start_utc=ws, window_end_utc=we, event_id=ev,
            )
        )
    full_df = pd.concat(frames, axis=0)
    valid = full_df[full_df["is_valid_row"]].copy()
    return valid, storm_ids, ott_map


def predict_frozen(valid: pd.DataFrame, feat_cols: list[str], horizon_min: int) -> dict[str, np.ndarray]:
    X = valid[feat_cols].to_numpy(dtype=np.float64)
    boosters = {
        q: lgb.Booster(model_file=str(REPO / f"data/raw/models/lgbm_train48_h{horizon_min}_q{int(round(q*100)):02d}.txt"))
        for q in DEFAULT_QUANTILES
    }
    raw_cols = [np.maximum(np.expm1(boosters[q].predict(X)), 0.0) for q in DEFAULT_QUANTILES]
    pred_res = enforce_monotonic_quantiles(np.column_stack(raw_cols), quantiles=DEFAULT_QUANTILES)
    return {
        "q05": pred_res.preds[:, 0],
        "q50": pred_res.preds[:, 1],
        "q90": pred_res.preds[:, 2],
        "q95": pred_res.preds[:, 3],
    }


def coverage_breakdown(y: np.ndarray, u: np.ndarray, reg: np.ndarray) -> dict:
    tail = y >= 2.086
    out = {
        "marginal_pct": round(100.0 * float(np.mean(y <= u)), 2),
        "tail_ge_2086_pct": round(100.0 * float(np.mean(y[tail] <= u[tail])), 2) if np.any(tail) else None,
        "n_inf": int(np.sum(~np.isfinite(u))),
    }
    for r, rn in enumerate(REGIME_NAMES):
        mk = reg == r
        out[f"{rn}_pct"] = round(100.0 * float(np.mean(y[mk] <= u[mk])), 2) if np.any(mk) else None
    return out


def eval_horizon(cfg: dict, feat_cols: list[str], locked_h: dict, npz_path: Path, man: dict, summary: dict, horizon_min: int) -> tuple[dict, pd.DataFrame, dict[str, np.ndarray]]:
    valid, storm_ids, _ = load_test_dataset(cfg, man, summary, horizon_min=horizon_min)
    preds = predict_frozen(valid, feat_cols, horizon_min=horizon_min)
    y = valid["y_max_e_vkm"].to_numpy(dtype=np.float64)
    e_now = valid["e_mag_t"].to_numpy(dtype=np.float64)
    ev_arr = valid["event_id"].to_numpy()
    ts_all = pd.DatetimeIndex(valid.index)
    q50, q90, q95 = preds["q50"], preds["q90"], preds["q95"]
    reg_all = assign_regimes(q95, cutoffs=DEFAULT_REGIME_CUTOFFS)

    delta_marg95 = float(locked_h["locked_full40"]["marginal_q95_s1"]["delta_log"])
    mond90 = build_frozen_mondrian(locked_h, npz_path, "q90", 0.10)
    mond95 = build_frozen_mondrian(locked_h, npz_path, "q95", 0.05)

    u_marg95 = apply_log_offset(q95, delta_marg95)
    u_mond90 = apply_mondrian_log_cqr(q90, q95, mond90)
    u_mond95 = apply_mondrian_log_cqr(q95, q95, mond95)

    u_aci95 = np.full(len(valid), np.nan, dtype=np.float64)
    alpha_aci = np.full(len(valid), np.nan, dtype=np.float64)
    aci_inf = 0
    aci_updates = 0
    aci_amin, aci_amax = 1.0, 0.0
    for ev in storm_ids:
        emk = ev_arr == ev
        ares = run_mondrian_aci_storm(
            y=y[emk], q_hat=q95[emk], q95_hat=q95[emk], cal=mond95,
            horizon_min=horizon_min, gamma=0.02, alpha_min=0.005, alpha_max=0.30,
            timestamps=ts_all[emk],
        )
        u_aci95[emk] = ares.u_hat
        alpha_aci[emk] = ares.alpha_trace
        aci_inf += ares.n_inf_steps
        aci_updates += ares.n_updates
        aci_amin = min(aci_amin, float(np.min(ares.alpha_trace)))
        aci_amax = max(aci_amax, float(np.max(ares.alpha_trace)))

    n_per_regime = {rn: int(np.sum(reg_all == r)) for r, rn in enumerate(REGIME_NAMES)}
    tail_n = int(np.sum(y >= 2.086))
    tail_storms = int(valid.loc[y >= 2.086, "event_id"].nunique())

    cov = {
        "raw_q90": coverage_breakdown(y, q90, reg_all),
        "raw_q95": coverage_breakdown(y, q95, reg_all),
        "marginal_logcqr_q95": coverage_breakdown(y, u_marg95, reg_all),
        "mondrian_logcqr_q90": coverage_breakdown(y, u_mond90, reg_all),
        "mondrian_logcqr_q95_PRIMARY": coverage_breakdown(y, u_mond95, reg_all),
        "mondrian_aci_q95_g002": coverage_breakdown(y, u_aci95, reg_all),
    }

    print(f"\n==================== TEST H={horizon_min} ({len(storm_ids)} PASS storms, n_valid={len(valid)}, tail={tail_n} rows / {tail_storms} storms) ====================")
    print(f"Per-regime n: {n_per_regime}")
    print(f"Frozen s1 deltas (marg95={delta_marg95:+.6f} | mond90={mond90.deltas_log} | mond95={mond95.deltas_log})")
    for lbl, d in cov.items():
        r0s = f"{d['R0_Quiet_pct']:5.2f}%" if d["R0_Quiet_pct"] is not None else "  n/a"
        r1s = f"{d['R1_Elevated_pct']:5.2f}%" if d["R1_Elevated_pct"] is not None else "  n/a"
        r2s = f"{d['R2_Storm_pct']:5.2f}%" if d["R2_Storm_pct"] is not None else "  n/a"
        ts_s = f"{d['tail_ge_2086_pct']:5.2f}%" if d["tail_ge_2086_pct"] is not None else "  n/a"
        print(f"  {lbl:<28} | R0={r0s} | R1={r1s} | R2={r2s} | marg={d['marginal_pct']:5.2f}% | tail={ts_s} | n_inf={d['n_inf']}")
    print(f"  ACI diag (g=0.02): alpha=[{aci_amin:.4f}, {aci_amax:.4f}], updates={aci_updates}, n_inf={aci_inf}")

    def by_s(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[ev_arr == s] for s in storm_ids]

    y_s, e_s, q50_s, q90_s, q95_s = by_s(y), by_s(e_now), by_s(q50), by_s(q90), by_s(q95)
    um95_s, u90_s, u95_s, ua_s = by_s(u_marg95), by_s(u_mond90), by_s(u_mond95), by_s(u_aci95)

    scoreboard: dict[str, list[dict]] = {}
    if horizon_min == 30:
        print("\n--- TEST SCOREBOARD (H=30, D_min=15 min) ---")
    for thr in TIER_LADDER:
        tkey = f"{thr:.3f}"
        policies = [
            ("Do Nothing", e_s, float("inf")),
            ("Naive |E| >= 1.0x", e_s, thr),
            ("Naive |E| >= 0.5x*", e_s, 0.5 * thr),
            ("Naive |E| >= 0.25x", e_s, 0.25 * thr),
            ("Naive q50 >= 1.0x", q50_s, thr),
            ("Naive q50 >= 0.5x*", q50_s, 0.5 * thr),
            ("Naive q50 >= 0.35x", q50_s, 0.35 * thr),
            ("Raw LGB q90", q90_s, thr),
            ("Raw LGB q95", q95_s, thr),
            ("Marginal LogCQR q95", um95_s, thr),
            ("Mondrian LogCQR q90", u90_s, thr),
            ("Mondrian LogCQR q95 (PRIM)", u95_s, thr),
            ("Mondrian+ACI q95 (g=0.02)", ua_s, thr),
        ]
        rows_t = []
        if horizon_min == 30:
            print(f"\n  [thr = {thr:.3f} V/km]")
        for pname, sig, cut in policies:
            em = evaluate_alert_policy(sig, y_s, signal_cutoff=cut, tier_threshold_vkm=thr, d_min=15)
            rows_t.append({
                "policy": pname,
                "miss_ep": em.missed_crossing_episodes,
                "tot_cross_ep": em.total_crossing_episodes,
                "miss_min": em.missed_crossing_minutes,
                "tot_cross_min": em.total_crossing_minutes,
                "fa_ep": em.false_alarm_episodes,
                "tot_alert_ep": em.total_alert_episodes,
                "duty_pct": round(em.duty_cycle_pct, 2),
            })
            if horizon_min == 30:
                print(
                    f"    {pname:<26} | miss_ep={em.missed_crossing_episodes:>2}/{em.total_crossing_episodes:<2} | "
                    f"miss_min={em.missed_crossing_minutes:>4}/{em.total_crossing_minutes:<4} | "
                    f"FA_ep={em.false_alarm_episodes:>4}/{em.total_alert_episodes:<4} | duty={em.duty_cycle_pct:5.2f}%"
                )
        scoreboard[tkey] = rows_t

    signals = {
        "y": y, "e_now": e_now, "q50": q50, "q90": q90, "q95": q95,
        "regime": reg_all, "u_marg95": u_marg95, "u_mond90": u_mond90,
        "u_mond95": u_mond95, "u_aci95_g02": u_aci95, "alpha_aci_g02": alpha_aci,
    }
    res = {
        "horizon_min": horizon_min,
        "n_valid_rows": int(len(valid)),
        "n_storms": len(storm_ids),
        "n_per_regime": n_per_regime,
        "n_tail_ge_2086": tail_n,
        "n_tail_storms": tail_storms,
        "coverage": cov,
        "aci_diagnostics": {"alpha_min_obs": aci_amin, "alpha_max_obs": aci_amax, "n_updates": aci_updates, "n_inf_steps": aci_inf},
        "scoreboard": scoreboard,
    }
    return res, valid, signals


def run_pandapower_counterfactuals(cfg: dict, summary: dict, man: dict, valid_h30: pd.DataFrame, sig_h30: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    """Warm-start NR max_iteration=100 across all 6 (k_ref, split) combos for peak|E| >= 3.5 V/km storms."""
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    pass_rows = [r for r in summary["rows"] if r["pass"] and r["max_e_vkm"] is not None]
    pass_rows_sorted = sorted(pass_rows, key=lambda r: -r["max_e_vkm"])
    ge35 = [r for r in pass_rows_sorted if r["max_e_vkm"] >= 3.5]
    top3_ids = [r["event_id"] for r in pass_rows_sorted[:3]]
    top5_ids = [r["event_id"] for r in pass_rows_sorted[:5]]
    for must_id in ("DST0429", "DST0436"):
        if must_id in [r["event_id"] for r in pass_rows] and must_id not in top5_ids:
            top5_ids.append(must_id)

    print(f"\n==================== PANDAPOWER COUNTERFACTUALS ({len(ge35)} PASS storms with peak |E| >= 3.5 V/km) ====================")
    print(f"Top 3 (full-storm demo curves): {top3_ids} | Spotlight: {top5_ids}")

    # Precompute OTT E_N, E_E for each ge35 storm
    storm_e: dict[str, pd.DataFrame] = {}
    for r in ge35:
        ev = r["event_id"]
        recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
        ott_df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
            "bn_nez_nt": [x["N"]["nez"] for x in recs],
            "be_nez_nt": [x["E"]["nez"] for x in recs],
        }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")
        ws = pd.Timestamp(cat.loc[ev, "window_start_utc"]).ceil("1min")
        we = pd.Timestamp(cat.loc[ev, "window_end_utc"]).floor("1min")
        full_grid = pd.date_range(ws, we, freq="1min", tz="UTC")
        e_grid = pd.date_range(min(ott_df.index.min(), ws), max(ott_df.index.max(), we), freq="1min", tz="UTC")
        p_ott = ott_df.reindex(e_grid)
        bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))
        en, ee = b_to_e_causal(bn, be, cfg)
        edf = pd.DataFrame({"e_n": en, "e_e": ee, "e_mag": np.hypot(en, ee)}, index=e_grid).reindex(full_grid)
        storm_e[ev] = edf

    ev_arr = valid_h30["event_id"].to_numpy()
    ts_all = pd.DatetimeIndex(valid_h30.index)

    # Compute exact theoretical 0.92 p.u. crossing E for each (k_ref, split) via 1D sweep at azimuth 0
    combos = [(k, sp) for k in (0.66, 0.92, 1.18) for sp in (True, False)]
    env_by_combo = {}
    e092_map = {}
    for k_ref, split_flag in combos:
        c2 = copy.deepcopy(cfg)
        c2["grid"]["k_ref_500kv"] = k_ref
        env = GridEnv(c2)
        env_by_combo[(k_ref, split_flag)] = env
        # Quick 0.1 V/km warm-start sweep to confirm exact E_092 threshold
        last_v = None
        e_cross = None
        for e_val in np.arange(0.0, 15.1, 0.1):
            g = solve_gic(env.gic_network, float(e_val), 0.0, c2, blocked_mask=None)
            orig_runpp = pp.runpp
            kw = dict(algorithm="nr", max_iteration=100, tolerance_mva=1e-8)
            net_tmp = copy.deepcopy(env.base_net)
            i_sub = np.asarray(g.substation_gic_A, dtype=np.float64)
            i_eff = np.abs(i_sub[env.trafo_hv_bus_idx]) / (env.trafo_hv_bus_share if split_flag else 1.0)
            for idx_t, (bid, kj, ie) in enumerate(zip(env.trafo_hv_bus_id, env.k_per_trafo, i_eff)):
                q_mvar = float(kj * ie)
                if q_mvar > 0.0:
                    pp.create_load(net_tmp, bus=int(bid), p_mw=0.0, q_mvar=q_mvar, const_i_q_percent=100.0, name=f"gic_q_loss_trafo_{idx_t}")
            if last_v is not None:
                net_tmp.res_bus = last_v
                pp.runpp(net_tmp, init="results", **kw)
            else:
                pp.runpp(net_tmp, **kw)
            if net_tmp.converged:
                last_v = net_tmp.res_bus.copy()
                if float(net_tmp.res_bus.vm_pu.min()) < 0.92:
                    e_cross = round(float(e_val), 1)
                    break
        e092_map[(k_ref, split_flag)] = e_cross
    print("Exact 1D E_092 crossings (azimuth 0):", {f"k{k}_s{int(s)}": v for (k, s), v in e092_map.items()})

    # Helper to run exact NR via GridEnv (NO pandapower recycle — recycle skips const_i_q ZIP load updates!)
    def run_warm_series(env: GridEnv, c_cfg: dict, edf: pd.DataFrame, split_flag: bool) -> pd.DataFrame:
        n = len(edf)
        v_min = np.full(n, np.nan)
        conv = np.zeros(n, dtype=bool)
        max_gic = np.full(n, np.nan)
        en_a = edf["e_n"].to_numpy(dtype=np.float64)
        ee_a = edf["e_e"].to_numpy(dtype=np.float64)
        for i in range(n):
            if np.isnan(en_a[i]) or np.isnan(ee_a[i]):
                continue
            g = solve_gic(env.gic_network, float(en_a[i]), float(ee_a[i]), c_cfg, blocked_mask=None)
            i_sub = np.asarray(g.substation_gic_A, dtype=np.float64)
            max_gic[i] = float(np.max(np.abs(i_sub)))
            pf = env.run_power_flow_with_gic(i_sub, split_shared_hv_bus=split_flag)
            conv[i] = bool(pf.converged)
            if pf.converged:
                v_min[i] = float(pf.v_min_pu)
        return pd.DataFrame({"e_mag": edf["e_mag"].to_numpy(), "v_min_pu": v_min, "converged": conv, "max_gic_A": max_gic}, index=edf.index)

    cf_results = {}
    demo_curves: dict[str, dict] = {}
    for k_ref, split_flag in combos:
        c2 = copy.deepcopy(cfg)
        c2["grid"]["k_ref_500kv"] = k_ref
        env = env_by_combo[(k_ref, split_flag)]
        ckey = f"k{k_ref:.2f}_split{int(split_flag)}"
        thr = float(e092_map[(k_ref, split_flag)])

        tot_lt92 = tot_lt90 = tot_nc = tot_pts = 0
        min_v_all = 9.9
        storm_v_stats = {}
        y_volt_list, u_sol_list, u_ne_list, u_nq_list = [], [], [], []
        for r in ge35:
            ev = r["event_id"]
            edf_full = storm_e[ev]
            edf_hi = edf_full[edf_full["e_mag"] >= 3.5]
            res_df = run_warm_series(env, c2, edf_hi, split_flag)
            n_lt92 = int((res_df["v_min_pu"] < 0.92).sum())
            n_lt90 = int((res_df["v_min_pu"] < 0.90).sum())
            n_nc = int((~res_df["converged"]).sum())
            vmin_ev = float(res_df["v_min_pu"].min()) if res_df["v_min_pu"].notna().any() else None
            tot_lt92 += n_lt92
            tot_lt90 += n_lt90
            tot_nc += n_nc
            tot_pts += len(res_df)
            if vmin_ev is not None:
                min_v_all = min(min_v_all, vmin_ev)
            storm_v_stats[ev] = {
                "n_pts_ge35": len(res_df),
                "v_min_pu": round(vmin_ev, 6) if vmin_ev is not None else None,
                "min_lt_0.92": n_lt92,
                "min_lt_0.90": n_lt90,
                "non_converged": n_nc,
            }

            # Evaluate actual voltage-crossing alerts over valid H=30 rows of this storm
            emk = ev_arr == ev
            ts_ev = ts_all[emk]
            if len(ts_ev) > 0:
                lt92_full = pd.Series(False, index=edf_full.index)
                lt92_hi = (res_df["v_min_pu"] < 0.92) | (~res_df["converged"])
                lt92_full.loc[lt92_hi.index] = lt92_hi.to_numpy()
                # Strictly causal target Y_volt(t) = max_{tau in (t, t+30]} lt92(tau)
                arr_b = lt92_full.astype(np.float64)
                y_volt_full = arr_b.iloc[::-1].rolling(30, min_periods=1).max().iloc[::-1].shift(-1).fillna(0.0)
                y_v = y_volt_full.reindex(ts_ev, fill_value=0.0).to_numpy(dtype=np.float64)
                y_volt_list.append(y_v)
                u_sol_list.append(sig_h30["u_mond95"][emk])
                u_ne_list.append(sig_h30["e_now"][emk])
                u_nq_list.append(sig_h30["q50"][emk])

            # Full-storm demo curves for top 3 on primary grid (k_ref=0.92, split=True)
            if ev in top3_ids and k_ref == 0.92 and split_flag:
                t_d = time.time()
                full_res = run_warm_series(env, c2, edf_full, split_flag)
                demo_p = REPLAY_DIR / f"{ev}_demo_k092_split{int(split_flag)}.csv"
                full_res.to_csv(demo_p, index_label="timestamp_utc")
                demo_curves.setdefault(ev, {})[ckey] = {
                    "file": demo_p.relative_to(REPO).as_posix(),
                    "sha256": sha256_file(demo_p),
                    "v_min_pu": round(float(full_res["v_min_pu"].min()), 6),
                    "min_lt_0.92": int((full_res["v_min_pu"] < 0.92).sum()),
                    "min_lt_0.90": int((full_res["v_min_pu"] < 0.90).sum()),
                    "non_converged": int((~full_res["converged"]).sum()),
                }
                print(f"    [DEMO] {ev} {ckey}: {len(full_res)} min in {time.time()-t_d:.1f}s -> Vmin={demo_curves[ev][ckey]['v_min_pu']}", flush=True)

        em_sol = evaluate_alert_policy(u_sol_list, y_volt_list, thr, 0.5, d_min=15)
        em_ne = evaluate_alert_policy(u_ne_list, y_volt_list, 0.5 * thr, 0.5, d_min=15)
        em_nq = evaluate_alert_policy(u_nq_list, y_volt_list, 0.5 * thr, 0.5, d_min=15)
        cf_results[ckey] = {
            "k_ref": k_ref,
            "split": split_flag,
            "e_092_vkm": thr,
            "n_pts_ge35": tot_pts,
            "min_v_min_pu": round(min_v_all, 6) if min_v_all < 9.0 else None,
            "total_min_lt_0.92": tot_lt92,
            "total_min_lt_0.90": tot_lt90,
            "total_non_converged": tot_nc,
            "actual_v092_alerts": {
                "solhelm_mond95": {"miss_ep": em_sol.missed_crossing_episodes, "tot_ep": em_sol.total_crossing_episodes, "fa_ep": em_sol.false_alarm_episodes, "duty_pct": round(em_sol.duty_cycle_pct, 2)},
                "naive_e_05x": {"miss_ep": em_ne.missed_crossing_episodes, "tot_ep": em_ne.total_crossing_episodes, "fa_ep": em_ne.false_alarm_episodes, "duty_pct": round(em_ne.duty_cycle_pct, 2)},
                "naive_q50_05x": {"miss_ep": em_nq.missed_crossing_episodes, "tot_ep": em_nq.total_crossing_episodes, "fa_ep": em_nq.false_alarm_episodes, "duty_pct": round(em_nq.duty_cycle_pct, 2)},
            },
            "per_storm": storm_v_stats,
        }
        print(
            f"  {ckey} (E092={thr:.1f}): Vmin={cf_results[ckey]['min_v_min_pu']} | <0.92={tot_lt92}m | <0.90={tot_lt90}m | NC={tot_nc} | "
            f"Solhelm miss={em_sol.missed_crossing_episodes}/{em_sol.total_crossing_episodes} FA={em_sol.false_alarm_episodes} | "
            f"Naive|E|0.5x miss={em_ne.missed_crossing_episodes}/{em_ne.total_crossing_episodes} FA={em_ne.false_alarm_episodes} | "
            f"NaiveQ50_0.5x miss={em_nq.missed_crossing_episodes}/{em_nq.total_crossing_episodes} FA={em_nq.false_alarm_episodes}"
        )

    # Spotlight table for top 5 + explicitly DST0429 (Gannon) and DST0436 (Oct 2024)
    spotlight = []
    print("\n==================== SPOTLIGHT (Top 5 Test storms incl. May 2024 Gannon & Oct 2024) ====================")
    for ev in top5_ids:
        row_s = next(r for r in pass_rows if r["event_id"] == ev)
        emk = ev_arr == ev
        ts_ev = ts_all[emk]
        y_ev = sig_h30["y"][emk]
        u_sol_ev = sig_h30["u_mond95"][emk]
        e_ev = sig_h30["e_now"][emk]
        q50_ev = sig_h30["q50"][emk]

        tier_spot = {}
        for tname, thr in (("T1_sF_3.848", 3.848), ("T2_sF_5.400", 5.400), ("T1_sT_6.258", 6.258), ("T2_sT_6.900", 6.900)):
            cross_ev = y_ev >= thr
            # Use raw |E(t)| >= thr for true crossing timestamp lead-time (not Y_t which is already 30 min ahead!)
            raw_cross = e_ev >= thr
            sol_on = apply_hysteresis_dwell(u_sol_ev >= thr, d_min=15)
            ne_on = apply_hysteresis_dwell(e_ev >= 0.5 * thr, d_min=15)
            nq_on = apply_hysteresis_dwell(q50_ev >= 0.5 * thr, d_min=15)
            lead_min = None
            if np.any(raw_cross):
                t_first_cross = ts_ev[int(np.where(raw_cross)[0][0])]
                # First Solhelm alert ON within 6h prior to or during crossing
                win_on = np.where(sol_on & (ts_ev >= t_first_cross - pd.Timedelta(hours=6)))[0]
                if len(win_on) > 0:
                    lead_min = round((t_first_cross - ts_ev[int(win_on[0])]).total_seconds() / 60.0, 1)
            fa_sol = sum(1 for a, b in _contiguous_runs(sol_on) if not np.any(cross_ev[a:b]))
            fa_ne = sum(1 for a, b in _contiguous_runs(ne_on) if not np.any(cross_ev[a:b]))
            fa_nq = sum(1 for a, b in _contiguous_runs(nq_on) if not np.any(cross_ev[a:b]))
            tier_spot[tname] = {
                "crossed_raw_E": bool(np.any(raw_cross)),
                "solhelm_lead_min": lead_min,
                "fa_solhelm": fa_sol,
                "fa_naive_e_05x": fa_ne,
                "fa_naive_q50_05x": fa_nq,
            }
        vmin_sT = cf_results["k0.92_split1"]["per_storm"].get(ev, {}).get("v_min_pu")
        vmin_sF = cf_results["k0.92_split0"]["per_storm"].get(ev, {}).get("v_min_pu")
        sp_row = {
            "event_id": ev,
            "onset_utc": row_s["onset_utc"],
            "minimum_dst_nT": row_s["minimum_dst_nT"],
            "peak_e_vkm": row_s["max_e_vkm"],
            "v_min_k092_splitT": vmin_sT,
            "v_min_k092_splitF": vmin_sF,
            "tiers": tier_spot,
        }
        spotlight.append(sp_row)
        print(f"  {ev} (onset={row_s['onset_utc'][:10]}, Dst={row_s['minimum_dst_nT']}, peak|E|={row_s['max_e_vkm']} V/km, Vmin sT/sF={vmin_sT}/{vmin_sF}):")
        for tn, td in tier_spot.items():
            if td["crossed_raw_E"] or td["fa_solhelm"] or td["fa_naive_e_05x"]:
                print(f"    {tn}: crossed={td['crossed_raw_E']} | lead={td['solhelm_lead_min']}m | FA sol/ne/nq={td['fa_solhelm']}/{td['fa_naive_e_05x']}/{td['fa_naive_q50_05x']}")

    return {"e_092_map": {f"k{k:.2f}_split{int(s)}": v for (k, s), v in e092_map.items()}, "combos": cf_results, "demo_curves_top3": demo_curves}, spotlight


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    fm, locked, man = verify_frozen_inputs()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    feat_cols = fm["feature_columns"]
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)

    res_h30, valid_h30, sig_h30 = eval_horizon(
        cfg, feat_cols, locked["h30"], REPO / "data/raw/phase3c_cal_scores_h30.npz", man, summary, horizon_min=30
    )
    res_h60, _, _ = eval_horizon(
        cfg, feat_cols, locked["h60"], REPO / "data/raw/phase3c_cal_scores_h60.npz", man, summary, horizon_min=60
    )

    # Save per-storm H=30 replay CSVs
    replay_files = []
    ev_arr = valid_h30["event_id"].to_numpy()
    for ev in sorted(set(ev_arr.tolist())):
        mk = ev_arr == ev
        df_r = pd.DataFrame({
            "timestamp_utc": valid_h30.index[mk],
            "e_mag_t": sig_h30["e_now"][mk],
            "y_max_e_vkm": sig_h30["y"][mk],
            "q50": sig_h30["q50"][mk],
            "q90": sig_h30["q90"][mk],
            "q95": sig_h30["q95"][mk],
            "regime": sig_h30["regime"][mk],
            "u_marg95": sig_h30["u_marg95"][mk],
            "u_mond90": sig_h30["u_mond90"][mk],
            "u_mond95": sig_h30["u_mond95"][mk],
            "u_aci95_g02": sig_h30["u_aci95_g02"][mk],
            "alpha_aci_g02": sig_h30["alpha_aci_g02"][mk],
        })
        rp = REPLAY_DIR / f"{ev}_h30_replay.csv"
        df_r.to_csv(rp, index=False)
        replay_files.append({"file_path": rp.relative_to(REPO).as_posix(), "sha256": sha256_file(rp), "bytes": rp.stat().st_size})

    # pandapower counterfactuals + spotlight
    cf, spotlight = run_pandapower_counterfactuals(cfg, summary, man, valid_h30, sig_h30)

    payload = {
        "protocol_version": "v1.1.4",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "first_test_download_utc": summary["first_test_download_utc"],
        "n_test_events_total": summary["n_events"],
        "n_test_pass": summary["n_pass"],
        "n_test_fail": summary["n_fail"],
        "h30": res_h30,
        "h60": res_h60,
        "pandapower_counterfactuals": cf,
        "spotlight": spotlight,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Record SHA-256 hashes in MANIFEST.json
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man["test_eval_artifacts"] = {
        "protocol_version": "v1.1.4",
        "generated_at_utc": payload["generated_at_utc"],
        "test_frozen_eval_json": {"file_path": OUT_JSON.relative_to(REPO).as_posix(), "sha256": sha256_file(OUT_JSON), "bytes": OUT_JSON.stat().st_size},
        "test_28_summary_json": {"file_path": SUMMARY_PATH.relative_to(REPO).as_posix(), "sha256": sha256_file(SUMMARY_PATH), "bytes": SUMMARY_PATH.stat().st_size},
        "replay_csvs_h30": replay_files,
        "demo_curves_top3": cf["demo_curves_top3"],
    }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_s']}s. Saved {OUT_JSON} (SHA-256: {sha256_file(OUT_JSON)})")


if __name__ == "__main__":
    main()
