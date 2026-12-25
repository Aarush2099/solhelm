"""Phase 7B: Physics Realism Pack (1D Quebec Earth + Illustrative Thermal ODE + DST0432 Diagnostic).

Hard guardrails:
  - Strictly read-only / additive: NEVER modifies any v1.1.4 / v1.1.5 / v1.1.6 / v1.2.0 artifact.
  - Provisional Holdout DST0445-DST0447 stays SEALED (zero downloads, zero reads).
  - Solhelm forecasts/thresholds stay defined in uniform-earth |E| units; layered-earth check
    is strictly "same frozen switching schedule, different ground physics" at BOTH k_ref=1.0 and 1.18.
  - Thermal slopes {0.45, 0.75, 1.05} degC/(A/ph) are labeled explicitly as an ASSUMED parameter sweep.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pandapower as pp

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.conformal import (
    REGIME_NAMES,
    MondrianCalibrationResult,
    apply_log_offset,
    apply_mondrian_log_cqr,
)
from solhelm.control.alert_controller import apply_hysteresis_dwell
from solhelm.control.dispatcher import (
    compute_alert_lead_time_v2,
    dispatch_partial_blockers,
    per_trafo_ieff_a_per_phase,
    select_transformer_blocker_fleet,
)
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.models.features import build_storm_feature_frame
from solhelm.models.forecaster import DEFAULT_QUANTILES, enforce_monotonic_quantiles
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv
from solhelm.sim.impedance import b_to_e_causal
from solhelm.sim.layered_earth import (
    QUEBEC_1D_LAYERS,
    b_to_e_layered_causal,
    b_to_e_layered_fft,
    uniform_halfspace_impedance,
    wait_surface_impedance,
)
from solhelm.sim.thermal import (
    DEFAULT_SLOPES_C_PER_A,
    DEFAULT_T_BASES_C,
    DEFAULT_TAUS_MIN,
    simulate_hotspot_thermal,
    summarize_thermal_result,
)

MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
DEMO_DIR = REPO / "data/raw/demo"
LOCKED_OFFSETS_PATH = REPO / "data/raw/phase3c_locked_offsets.json"
OUT_EARTH = REPO / "data/raw/physics_realism_layered_earth.json"
OUT_THERM = REPO / "data/raw/physics_realism_thermal.json"
OUT_DIAG = REPO / "data/raw/dst0432_tail_diagnostic.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ott_df(ott_path: Path) -> pd.DataFrame:
    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    return pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")


def run_grid_seq(env: GridEnv, cfg: dict, en_a: np.ndarray, ee_a: np.ndarray, blocked_mask, split: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    net_tmp = copy.deepcopy(env.base_net)
    lidx = [
        pp.create_load(net_tmp, bus=int(bid), p_mw=0.0, q_mvar=0.0, const_i_q_percent=100.0, name=f"gic_q_loss_trafo_{i}")
        for i, bid in enumerate(env.trafo_hv_bus_id)
    ]
    n = len(en_a)
    v_min = np.full(n, np.nan, dtype=np.float64)
    max_ieff = np.full(n, np.nan, dtype=np.float64)
    n_nc = 0
    warm = False
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(n):
            if np.isnan(en_a[i]) or np.isnan(ee_a[i]):
                continue
            g = solve_gic(env.gic_network, float(en_a[i]), float(ee_a[i]), cfg, blocked_mask=blocked_mask)
            ie = per_trafo_ieff_a_per_phase(env, g.substation_gic_A, split_shared_hv_bus=split)
            max_ieff[i] = float(np.max(ie))
            net_tmp.load.loc[lidx, "q_mvar"] = env.k_per_trafo * (3.0 * ie)
            try:
                pp.runpp(net_tmp, algorithm="nr", max_iteration=100, init="results" if warm else "auto", numba=False)
                if bool(net_tmp.converged):
                    warm = True
                    v_min[i] = float(net_tmp.res_bus["vm_pu"].min())
                else:
                    warm = False
                    n_nc += 1
            except Exception:
                warm = False
                n_nc += 1
    return v_min, max_ieff, n_nc


def _build_dst0432_predictions(cfg: dict, ott_df: pd.DataFrame, row: pd.Series, horizon_min: int) -> pd.DataFrame:
    fm = json.loads((REPO / "data/raw/models/frozen_models_manifest.json").read_text(encoding="utf-8"))
    locked = json.loads(LOCKED_OFFSETS_PATH.read_text(encoding="utf-8"))
    l1_ncei = pd.read_csv(REPO / "data/raw/ncei/storm_1min/DST0432_ncei_1min.csv", index_col="timestamp_utc", parse_dates=True)
    if l1_ncei.index.tz is None:
        l1_ncei.index = l1_ncei.index.tz_localize("UTC")
    ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
    df = build_storm_feature_frame(l1_ncei, ott_df, cfg=cfg, horizon_min=horizon_min, window_start_utc=ws, window_end_utc=we, event_id="DST0432")
    valid = df[df["is_valid_row"]].copy()
    X = valid[fm["feature_columns"]].to_numpy(dtype=np.float64)
    boosters = {
        q: lgb.Booster(model_file=str(REPO / f"data/raw/models/lgbm_train48_h{horizon_min}_q{int(round(q*100)):02d}.txt"))
        for q in DEFAULT_QUANTILES
    }
    raw_cols = [np.maximum(np.expm1(boosters[q].predict(X)), 0.0) for q in DEFAULT_QUANTILES]
    preds = enforce_monotonic_quantiles(np.column_stack(raw_cols), quantiles=DEFAULT_QUANTILES).preds
    q50, q90, q95 = preds[:, 1], preds[:, 2], preds[:, 3]

    meta95 = locked[f"h{horizon_min}"]["locked_full40"]["mondrian_q95_s1"]
    d_marg95 = float(locked[f"h{horizon_min}"]["locked_full40"]["marginal_q95_s1"]["delta_log"])
    npz_data = np.load(REPO / f"data/raw/phase3c_cal_scores_h{horizon_min}.npz")
    pools = (np.asarray(npz_data["q95_r0"]), np.asarray(npz_data["q95_r1"]), np.asarray(npz_data["q95_r2"]))
    m95 = MondrianCalibrationResult(
        alpha=0.05, stride=1,
        cutoffs=tuple(float(x) for x in meta95["cutoffs"]),
        n_per_regime=tuple(int(meta95["n_per_regime"][rn]) for rn in REGIME_NAMES),  # type: ignore[arg-type]
        deltas_log=tuple(float(meta95["deltas_log"][rn]) for rn in REGIME_NAMES),    # type: ignore[arg-type]
        sorted_scores_by_regime=pools,
    )
    out = pd.DataFrame({
        "y_max_e_vkm": valid["y_max_e_vkm"].to_numpy(float),
        "e_mag_t": valid["e_mag_t"].to_numpy(float),
        "q50": q50,
        "q90_raw": q90,
        "q95_raw": q95,
        "u95_marginal": apply_log_offset(q95, d_marg95),
        "u95_mondrian": apply_mondrian_log_cqr(q95, q95, m95),
    }, index=valid.index)
    return out


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    # =========================================================================
    # STEP 1 — 1D Layered Quebec Earth Sensitivity
    # =========================================================================
    print("=== STEP 1: 1D Quebec Layered Earth Sensitivity ===", flush=True)
    # Analytical uniform reduction check
    freqs = np.logspace(-5, -2, 200)
    omega = 2.0 * np.pi * freqs
    unif_5 = tuple(type(L)(L.thickness_m, 10_000.0) for L in QUEBEC_1D_LAYERS)
    z_rec = wait_surface_impedance(omega, layers=unif_5)
    z_ana = uniform_halfspace_impedance(omega, conductivity_s_per_m=1e-4)
    max_rel_err = float(np.max(np.abs(z_rec - z_ana) / np.abs(z_ana)))
    print(f"  Uniform 10,000 ohm-m reduction max rel error = {max_rel_err:.3e}", flush=True)

    earth_comparisons: dict[str, Any] = {}
    storm_fields: dict[str, dict[str, Any]] = {}
    for ev in ("DST0429", "DST0432", "DST0321"):
        row = cat.loc[ev]
        ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
        ott_df = load_ott_df(ott_map[ev])
        eg = pd.date_range(min(ott_df.index.min(), ws), max(ott_df.index.max(), we), freq="1min", tz="UTC")
        fg = pd.date_range(ws.ceil("1min"), we.floor("1min"), freq="1min", tz="UTC")
        p_ott = ott_df.reindex(eg)
        bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))

        un_n, un_e = b_to_e_causal(bn, be, cfg)
        qc_n, qc_e = b_to_e_layered_causal(bn, be, layers=QUEBEC_1D_LAYERS, dt_seconds=60.0, num_taps=120)
        qf_n, qf_e = b_to_e_layered_fft(bn, be, layers=QUEBEC_1D_LAYERS, dt_seconds=60.0)

        df_e = pd.DataFrame({
            "un_n": un_n, "un_e": un_e, "un_mag": np.hypot(un_n, un_e),
            "qc_n": qc_n, "qc_e": qc_e, "qc_mag": np.hypot(qc_n, qc_e),
            "qf_mag": np.hypot(qf_n, qf_e),
        }, index=eg).reindex(fg)
        storm_fields[ev] = {"grid": fg, "df_e": df_e}

        valid = df_e[["un_mag", "qc_mag"]].dropna()
        pk_u_idx = df_e["un_mag"].idxmax()
        pk_q_idx = df_e["qc_mag"].idxmax()
        pk_u = float(df_e.loc[pk_u_idx, "un_mag"])
        pk_q = float(df_e.loc[pk_q_idx, "qc_mag"])
        r_mag = float(valid["un_mag"].corr(valid["qc_mag"]))
        r_n = float(df_e[["un_n", "qc_n"]].dropna().corr().iloc[0, 1])
        r_e = float(df_e[["un_e", "qc_e"]].dropna().corr().iloc[0, 1])
        r_fft = float(df_e[["qc_mag", "qf_mag"]].dropna().corr().iloc[0, 1])

        tier_counts = {}
        for thr in (2.086, 3.848, 5.400, 6.900):
            tier_counts[f"{thr:.3f}"] = {
                "uniform_min": int(np.sum(df_e["un_mag"] >= thr)),
                "quebec_1d_min": int(np.sum(df_e["qc_mag"] >= thr)),
            }

        earth_comparisons[ev] = {
            "minimum_dst_nT": int(row["minimum_dst_nT"]),
            "uniform_peak_e_vkm": round(pk_u, 3),
            "uniform_peak_utc": pk_u_idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "quebec_1d_peak_e_vkm": round(pk_q, 3),
            "quebec_1d_peak_utc": pk_q_idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "peak_ratio_quebec_over_uniform": round(pk_q / pk_u, 4) if pk_u > 0 else None,
            "pearson_r_mag": round(r_mag, 4),
            "pearson_r_en": round(r_n, 4),
            "pearson_r_ee": round(r_e, 4),
            "fir_vs_fft_pearson_r_mag": round(r_fft, 4),
            "tier_crossing_minutes": tier_counts,
        }
        print(
            f"  {ev}: Unif peak={pk_u:.3f} ({pk_u_idx.strftime('%m-%d %H:%MZ')}) | "
            f"Quebec1D peak={pk_q:.3f} ({pk_q_idx.strftime('%m-%d %H:%MZ')}) | "
            f"ratio={pk_q/pk_u:.3f} | r_mag={r_mag:.4f} | r_fir_fft={r_fft:.4f}",
            flush=True,
        )

    # Closed-loop check: SAME frozen switching schedule, DIFFERENT ground physics (Quebec 1D) at k=1.0 AND k=1.18
    print("  Running Quebec 1D closed-loop check (k=1.0 and k=1.18, split=F, T3 vs Do Nothing)...", flush=True)
    dst432_preds_h30 = _build_dst0432_predictions(cfg, load_ott_df(ott_map["DST0432"]), cat.loc["DST0432"], horizon_min=30)
    dst432_preds_h60 = _build_dst0432_predictions(cfg, load_ott_df(ott_map["DST0432"]), cat.loc["DST0432"], horizon_min=60)

    layered_cl: dict[str, Any] = {}
    for ev, win_slice in (
        ("DST0429", (pd.Timestamp("2024-05-11T01:30:00Z"), pd.Timestamp("2024-05-11T03:00:00Z"))),
        ("DST0432", (pd.Timestamp("2024-08-12T06:00:00Z"), pd.Timestamp("2024-08-12T18:00:00Z"))),
    ):
        df_e = storm_fields[ev]["df_e"]
        sub = df_e[(df_e.index >= win_slice[0]) & (df_e.index <= win_slice[1])]
        en_q = sub["qc_n"].to_numpy(float)
        ee_q = sub["qc_e"].to_numpy(float)

        # Frozen v1.1.4 / v1.2.0 Solhelm switching schedule (NEVER re-thresholded with Quebec 1D!)
        if ev == "DST0429":
            demo = pd.read_csv(DEMO_DIR / "DST0429_k1.18_split0_T3_t3848_nh5.csv", index_col="timestamp_utc", parse_dates=True)
            if demo.index.tz is None:
                demo.index = demo.index.tz_localize("UTC")
            armed_sol = demo["blocker_state_solhelm"].reindex(sub.index).fillna(0).to_numpy(int).astype(bool)
            sched_desc = "v1.1.4/v1.1.6 frozen DST0429 T3 3.848 V/km (uniform-earth) schedule"
        else:
            al_s = dst432_preds_h30["u95_mondrian"].reindex(storm_fields["DST0432"]["grid"])
            al_f = np.where(np.isfinite(al_s.to_numpy(float)), (al_s.to_numpy(float) >= 3.848).astype(float), np.nan)
            st_full = dispatch_partial_blockers(al_f, d_min=15, nan_hold_min=5).blocker_state
            armed_sol = pd.Series(st_full, index=storm_fields["DST0432"]["grid"]).reindex(sub.index).fillna(False).to_numpy(bool)
            sched_desc = "v1.2.0 frozen DST0432 T3 3.848 V/km (uniform-earth) schedule"

        layered_cl[ev] = {"window_utc": [win_slice[0].strftime("%Y-%m-%dT%H:%M:%SZ"), win_slice[1].strftime("%Y-%m-%dT%H:%M:%SZ")], "schedule": sched_desc, "by_k_ref": {}}
        for k_ref in (1.0, 1.18):
            ck = copy.deepcopy(cfg)
            ck["grid"]["k_ref_500kv"] = k_ref
            env_k = GridEnv(ck)
            t3_k = select_transformer_blocker_fleet(env_k, ck, k=3)
            vu, iu, ncu = run_grid_seq(env_k, ck, en_q, ee_q, None, split=False)
            vb, ib, ncb = run_grid_seq(env_k, ck, en_q, ee_q, t3_k.blocked_mask, split=False)
            vs = np.where(armed_sol, vb, vu)
            is_ = np.where(armed_sol, ib, iu)
            layered_cl[ev]["by_k_ref"][f"{k_ref:.2f}"] = {
                "do_nothing": {"peak_ieff_a_phase": round(float(np.nanmax(iu)), 2), "v_min_pu": round(float(np.nanmin(vu)), 6), "min_lt_0.92": int(np.sum(vu < 0.92)), "min_ge_75a": int(np.sum(iu >= 75.0))},
                "solhelm_same_schedule": {"peak_ieff_a_phase": round(float(np.nanmax(is_)), 2), "v_min_pu": round(float(np.nanmin(vs)), 6), "min_lt_0.92": int(np.sum(vs < 0.92)), "min_ge_75a": int(np.sum(is_ >= 75.0))},
                "n_non_converged": int(ncu + ncb),
            }
            print(
                f"    {ev} Quebec1D k={k_ref:.2f}: DN peak={np.nanmax(iu):.2f} A/ph Vmin={np.nanmin(vu):.6f} | "
                f"Solhelm(same sched) peak={np.nanmax(is_):.2f} A/ph Vmin={np.nanmin(vs):.6f}",
                flush=True,
            )

    earth_out = {
        "phase": "7B",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "earth_model": "NERC TPL-007-4 Attachment 1, Table 4 — Reference Earth Model (Quebec)",
        "layers": [{"thickness_m": L.thickness_m, "resistivity_ohm_m": L.resistivity_ohm_m} for L in QUEBEC_1D_LAYERS],
        "uniform_reduction_max_rel_error": max_rel_err,
        "comparisons": earth_comparisons,
        "closed_loop_same_schedule_quebec_1d": layered_cl,
    }
    OUT_EARTH.write_text(json.dumps(earth_out, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # STEP 2 — Illustrative IEEE C57.91 / C57.163 Thermal Model (Assumed Sweep)
    # =========================================================================
    print("\n=== STEP 2: Illustrative Thermal ODE (Assumed Parameter Sweep) ===", flush=True)
    # Pre-solve DST0432 full storm exact GridEnv (k=1.18, split=F, T3) for thermal comparison
    c_stress = copy.deepcopy(cfg)
    c_stress["grid"]["k_ref_500kv"] = 1.18
    env_s = GridEnv(c_stress)
    t3_s = select_transformer_blocker_fleet(env_s, c_stress, k=3)
    df_432_e = storm_fields["DST0432"]["df_e"]
    fg_432 = storm_fields["DST0432"]["grid"]
    _, iu_432, _ = run_grid_seq(env_s, c_stress, df_432_e["un_n"].to_numpy(float), df_432_e["un_e"].to_numpy(float), None, split=False)
    _, ib_432, _ = run_grid_seq(env_s, c_stress, df_432_e["un_n"].to_numpy(float), df_432_e["un_e"].to_numpy(float), t3_s.blocked_mask, split=False)
    m432_s = dst432_preds_h30["u95_marginal"].reindex(fg_432).to_numpy(float)
    s432_s = dst432_preds_h30["u95_mondrian"].reindex(fg_432).to_numpy(float)
    st_m432 = dispatch_partial_blockers(np.where(np.isfinite(m432_s), (m432_s >= 3.848).astype(float), np.nan), 15, nan_hold_min=5).blocker_state
    st_s432 = dispatch_partial_blockers(np.where(np.isfinite(s432_s), (s432_s >= 3.848).astype(float), np.nan), 15, nan_hold_min=5).blocker_state

    cases: list[tuple[str, dict[str, np.ndarray]]] = []
    for cname, csv_name in (
        ("DST0429_T3_3.848", "DST0429_k1.18_split0_T3_t3848_nh5.csv"),
        ("DST0429_T3_4.300", "DST0429_k1.18_split0_T3_t4300_nh5.csv"),
        ("DST0429_K3_2.086", "DST0429_k1.18_split0_K3_nh5.csv"),
    ):
        d = pd.read_csv(DEMO_DIR / csv_name)
        cases.append((cname, {
            "do_nothing": d["max_ieff_unblocked"].to_numpy(float),
            "naive_e_05x": d["max_ieff_naive"].to_numpy(float),
            "marginal_q95": d["max_ieff_marginal"].to_numpy(float),
            "solhelm_mond95": d["max_ieff_solhelm"].to_numpy(float),
        }))
    cases.append(("DST0432_T3_3.848", {
        "do_nothing": iu_432,
        "marginal_q95": np.where(st_m432, ib_432, iu_432),
        "solhelm_mond95": np.where(st_s432, ib_432, iu_432),
    }))

    thermal_cases: dict[str, Any] = {}
    for cname, p_ieff in cases:
        # Central sweep across T_base in {80, 95, 110} C (slope=0.75, tau=5.0)
        central_by_tbase = {}
        for tb in DEFAULT_T_BASES_C:
            pol_res = {}
            for pk, arr in p_ieff.items():
                pol_res[pk] = summarize_thermal_result(simulate_hotspot_thermal(arr, slope_c_per_a=0.75, tau_min=5.0, t_base_c=tb))
            dn_r = pol_res["do_nothing"]
            so_r = pol_res["solhelm_mond95"]
            central_by_tbase[f"{int(tb)}C"] = {
                "policies": pol_res,
                "relative_solhelm_minus_do_nothing": {
                    "delta_peak_theta_h_c": round(so_r["peak_theta_h_c"] - dn_r["peak_theta_h_c"], 2),
                    "saved_min_ge_140c": int(dn_r["min_ge_140c"] - so_r["min_ge_140c"]),
                    "saved_min_ge_180c": int(dn_r["min_ge_180c"] - so_r["min_ge_180c"]),
                    "saved_min_ge_200c": int(dn_r["min_ge_200c"] - so_r["min_ge_200c"]),
                    "delta_excess_lol_hr": round(so_r["excess_loss_of_life_hr"] - dn_r["excess_loss_of_life_hr"], 4),
                },
            }

        # Full 3x3 slope x tau sensitivity at T_base=95C (relative delta peak & saved min >= 180C)
        bracket = []
        for sl in DEFAULT_SLOPES_C_PER_A:
            for tau in DEFAULT_TAUS_MIN:
                r_dn = simulate_hotspot_thermal(p_ieff["do_nothing"], slope_c_per_a=sl, tau_min=tau, t_base_c=95.0)
                r_so = simulate_hotspot_thermal(p_ieff["solhelm_mond95"], slope_c_per_a=sl, tau_min=tau, t_base_c=95.0)
                bracket.append({
                    "slope_c_per_a": sl,
                    "tau_min": tau,
                    "do_nothing_peak_c": round(r_dn.peak_theta_h_c, 2),
                    "solhelm_peak_c": round(r_so.peak_theta_h_c, 2),
                    "delta_peak_c": round(r_so.peak_theta_h_c - r_dn.peak_theta_h_c, 2),
                    "dn_min_ge_180c": int(r_dn.min_ge_180c),
                    "so_min_ge_180c": int(r_so.min_ge_180c),
                    "dn_min_ge_200c": int(r_dn.min_ge_200c),
                    "so_min_ge_200c": int(r_so.min_ge_200c),
                })

        thermal_cases[cname] = {
            "central_by_t_base_c": central_by_tbase,
            "slope_tau_bracket_at_95c": bracket,
        }
        c95 = central_by_tbase["95C"]
        print(
            f"  {cname} (central s=0.75, tau=5m, T_base=95C): DN={c95['policies']['do_nothing']['peak_theta_h_c']:.2f}C | "
            f"Solhelm={c95['policies']['solhelm_mond95']['peak_theta_h_c']:.2f}C | Δ={c95['relative_solhelm_minus_do_nothing']['delta_peak_theta_h_c']:+.2f}C",
            flush=True,
        )

    therm_out = {
        "phase": "7B",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": (
            "Illustrative generic Large Power Transformer (LPT) thermal model using an ASSUMED "
            "parameter sweep (slopes 0.45/0.75/1.05 degC/(A/ph), tau 2.5/5.0/10.0 min, T_base 80/95/110 degC). "
            "Not OEM curves or site-specific utility warranties."
        ),
        "cases": thermal_cases,
    }
    OUT_THERM.write_text(json.dumps(therm_out, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # STEP 3 — Read-Only Diagnostic: DST0432 Tail Undercoverage (H=30 & H=60)
    # =========================================================================
    print("\n=== STEP 3: DST0432 Tail Undercoverage Diagnostic (H=30 & H=60) ===", flush=True)
    diag_out: dict[str, Any] = {
        "phase": "7B",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_id": "DST0432",
        "label": "tail undercoverage",
        "horizons": {},
    }
    pk_e_432 = float(df_432_e["un_mag"].max())
    pk_ts_432 = df_432_e["un_mag"].idxmax()
    diag_out["observed_peak_e_vkm"] = round(pk_e_432, 3)
    diag_out["observed_peak_utc"] = pk_ts_432.strftime("%Y-%m-%dT%H:%M:%SZ")

    for h, pdf in ((30, dst432_preds_h30), (60, dst432_preds_h60)):
        tail = pdf[pdf["y_max_e_vkm"] >= 2.086]
        cov_pct = 100.0 * float((tail["y_max_e_vkm"] <= tail["u95_mondrian"]).mean()) if len(tail) else None
        raw_cross = pdf["y_max_e_vkm"] >= 3.848
        al_sol_3848 = apply_hysteresis_dwell((pdf["u95_mondrian"] >= 3.848).to_numpy(), d_min=15)
        lt_3848 = compute_alert_lead_time_v2(pdf.index, al_sol_3848, raw_cross.to_numpy(), horizon_min=h)

        al_sol_2086 = apply_hysteresis_dwell((pdf["u95_mondrian"] >= 2.086).to_numpy(), d_min=15)
        lt_2086 = compute_alert_lead_time_v2(pdf.index, al_sol_2086, (pdf["y_max_e_vkm"] >= 2.086).to_numpy(), horizon_min=h)

        def _first_cross(col: str, thr: float) -> str | None:
            m = pdf[col] >= thr
            return m.idxmax().strftime("%Y-%m-%dT%H:%M:%SZ") if m.any() else None

        diag_out["horizons"][f"h{h}"] = {
            "n_tail_rows": int(len(tail)),
            "n_tail_covered": int((tail["y_max_e_vkm"] <= tail["u95_mondrian"]).sum()),
            "tail_coverage_pct": round(cov_pct, 2) if cov_pct is not None else None,
            "tail_window_start_utc": tail.index.min().strftime("%Y-%m-%dT%H:%M:%SZ") if len(tail) else None,
            "tail_window_end_utc": tail.index.max().strftime("%Y-%m-%dT%H:%M:%SZ") if len(tail) else None,
            "first_q95_raw_ge_1.5": _first_cross("q95_raw", 1.5),
            "first_u95_mondrian_ge_2.086": _first_cross("u95_mondrian", 2.086),
            "first_u95_mondrian_ge_3.848": _first_cross("u95_mondrian", 3.848),
            "lead_time_v2_at_2.086": lt_2086,
            "lead_time_v2_at_3.848": lt_3848,
        }
        print(
            f"  H={h}: tail={len(tail)} rows, covered={diag_out['horizons'][f'h{h}']['n_tail_covered']} ({cov_pct:.2f}%) | "
            f"lead_2.086={lt_2086['lead_min']}m | lead_3.848={lt_3848['lead_min']}m ({lt_3848['relation']})",
            flush=True,
        )

    OUT_DIAG.write_text(json.dumps(diag_out, indent=2) + "\n", encoding="utf-8")

    # Log SHA-256 hashes under phase7b_artifacts in MANIFEST.json
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man["phase7b_artifacts"] = {
        "phase": "7B",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": [
            {"file_path": p.relative_to(REPO).as_posix(), "sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
            for p in (OUT_EARTH, OUT_THERM, OUT_DIAG)
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s! Wrote 3 Phase 7B JSON artifacts & updated MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()
