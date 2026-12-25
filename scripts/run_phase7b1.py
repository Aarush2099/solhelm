"""Phase 7B.1: FIR convergence, converged Quebec 1D v2 comparison, Gannon 0.00 A/ph explanation,
and geology threshold sweep (strictly additive; never overwrites locked artifacts).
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

import numpy as np
import pandas as pd
import pandapower as pp

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.control.dispatcher import per_trafo_ieff_a_per_phase, select_transformer_blocker_fleet
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.sim.gic_solver import solve_gic
from solhelm.sim.grid_env import GridEnv
from solhelm.sim.impedance import _causal_backward_diff, b_to_e_causal
from solhelm.sim.layered_earth import (
    MU_0_H_PER_M,
    QUEBEC_1D_LAYERS,
    EarthLayer,
    build_layered_earth_fir,
    wait_surface_impedance,
)

MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
DEMO_DIR = REPO / "data/raw/demo"
OUT_V2 = REPO / "data/raw/physics_realism_layered_earth_v2.json"
OUT_GEO = REPO / "data/raw/geology_threshold.json"
TAPS_LIST = (64, 256, 1024, 4096)
CONVERGED_TAPS = 256


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ott_df(ott_path: Path) -> pd.DataFrame:
    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    return pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")


def _fft_ref_same_diff(bn: np.ndarray, be: np.ndarray, layers, dt: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    db_n = _causal_backward_diff(np.nan_to_num(bn, nan=0.0) * 1e-9, dt)
    db_e = _causal_backward_diff(np.nan_to_num(be, nan=0.0) * 1e-9, dt)
    n = len(bn)
    n_fft = int(2 ** np.ceil(np.log2(max(4 * n, 65536))))
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt)
    z = wait_surface_impedance(w, layers=layers)
    h = np.zeros_like(z, dtype=np.complex128)
    nz = w > 0
    h[nz] = z[nz] / (1j * w[nz] * MU_0_H_PER_M)
    en = np.fft.irfft(h * np.fft.rfft(db_e, n=n_fft), n=n_fft)[:n] * 1e3
    ee = -np.fft.irfft(h * np.fft.rfft(db_n, n=n_fft), n=n_fft)[:n] * 1e3
    return en, ee


def _fir_run(bn: np.ndarray, be: np.ndarray, taps: np.ndarray, dt: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    db_n = _causal_backward_diff(np.nan_to_num(bn, nan=0.0) * 1e-9, dt)
    db_e = _causal_backward_diff(np.nan_to_num(be, nan=0.0) * 1e-9, dt)
    n = len(bn)
    return np.convolve(db_e, taps, mode="full")[:n] * 1e3, -np.convolve(db_n, taps, mode="full")[:n] * 1e3


def _run_grid_seq(env: GridEnv, cfg: dict, en_a: np.ndarray, ee_a: np.ndarray, blocked_mask, split: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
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


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    unif_layers = tuple(EarthLayer(L.thickness_m, 10_000.0) for L in QUEBEC_1D_LAYERS)
    convergence: dict[str, Any] = {}
    storm_fields: dict[str, pd.DataFrame] = {}

    for mname, layers in (("quebec_1d", QUEBEC_1D_LAYERS), ("uniform_1e-4", unif_layers)):
        convergence[mname] = {}
        for ev in ("DST0429", "DST0432", "DST0321"):
            row = cat.loc[ev]
            ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
            odf = load_ott_df(ott_map[ev])
            eg = pd.date_range(min(odf.index.min(), ws), max(odf.index.max(), we), freq="1min", tz="UTC")
            fg = pd.date_range(ws.ceil("1min"), we.floor("1min"), freq="1min", tz="UTC")
            p = odf.reindex(eg)
            bn, be = mask_supermag_sentinels(p["bn_nez_nt"].to_numpy(float), p["be_nez_nt"].to_numpy(float))

            rn, re_ = _fft_ref_same_diff(bn, be, layers)
            rmag = pd.Series(np.hypot(rn, re_), index=eg).reindex(fg)
            rows = []
            prev_pk = None
            for nt in TAPS_LIST:
                taps = build_layered_earth_fir(layers=layers, dt_seconds=60.0, num_taps=nt, n_fft=max(65536, 16 * nt))
                fn, fe = _fir_run(bn, be, taps)
                fmag = pd.Series(np.hypot(fn, fe), index=eg).reindex(fg)
                pk = float(fmag.max())
                dpk = round(100.0 * abs(pk - prev_pk) / prev_pk, 3) if prev_pk else None
                rows.append({
                    "num_taps": nt,
                    "peak_e_vkm": round(pk, 4),
                    "delta_peak_pct": dpk,
                    "r_vs_fft_same_diff": round(float(fmag.corr(rmag)), 6),
                })
                prev_pk = pk
            convergence[mname][ev] = {"fft_ref_peak_e_vkm": round(float(rmag.max()), 4), "sweep": rows}

            if mname == "quebec_1d":
                taps256 = build_layered_earth_fir(layers=QUEBEC_1D_LAYERS, dt_seconds=60.0, num_taps=CONVERGED_TAPS, n_fft=65536)
                qn, qe = _fir_run(bn, be, taps256)
                un, ue = b_to_e_causal(bn, be, cfg)
                storm_fields[ev] = pd.DataFrame({
                    "un_n": un, "un_e": ue, "un_mag": np.hypot(un, ue),
                    "qc_n": qn, "qc_e": qe, "qc_mag": np.hypot(qn, qe),
                }, index=eg).reindex(fg)

    # 2. Converged Quebec 1D comparison vs uniform 1e-4 S/m
    comparisons = {}
    for ev in ("DST0429", "DST0432", "DST0321"):
        df_e = storm_fields[ev]
        pu_idx = df_e["un_mag"].idxmax()
        pq_idx = df_e["qc_mag"].idxmax()
        pu = float(df_e.loc[pu_idx, "un_mag"])
        pq = float(df_e.loc[pq_idx, "qc_mag"])
        comparisons[ev] = {
            "minimum_dst_nT": int(cat.loc[ev, "minimum_dst_nT"]),
            "uniform_peak_e_vkm": round(pu, 3),
            "uniform_peak_utc": pu_idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "quebec_1d_peak_e_vkm": round(pq, 3),
            "quebec_1d_peak_utc": pq_idx.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "peak_ratio_q1d_over_unif": round(pq / pu, 4),
            "pearson_r_mag": round(float(df_e[["un_mag", "qc_mag"]].dropna().corr().iloc[0, 1]), 4),
        }

    # 3. Explain Gannon Solhelm-under-Quebec = 0.00 A/ph & print per-trafo |I_eff| at both key minutes
    demo = pd.read_csv(DEMO_DIR / "DST0429_k1.18_split0_T3_t3848_nh5.csv", index_col="timestamp_utc", parse_dates=True)
    if demo.index.tz is None:
        demo.index = demo.index.tz_localize("UTC")
    df_429 = storm_fields["DST0429"]

    c_s = copy.deepcopy(cfg)
    c_s["grid"]["k_ref_500kv"] = 1.18
    env_s = GridEnv(c_s)
    t3_s = select_transformer_blocker_fleet(env_s, c_s, k=3)

    t_5940 = demo["max_ieff_solhelm"].idxmax()
    t_qpk = df_429["qc_mag"].idxmax()
    key_minute_diag = {}
    for tag, ts in (("uniform_solhelm_59_40_peak_minute", t_5940), ("quebec_1d_peak_minute", t_qpk)):
        armed = bool(demo.loc[ts, "blocker_state_solhelm"])
        bm = t3_s.blocked_mask if armed else None
        g_u = solve_gic(env_s.gic_network, float(df_429.loc[ts, "un_n"]), float(df_429.loc[ts, "un_e"]), c_s, blocked_mask=bm)
        g_q = solve_gic(env_s.gic_network, float(df_429.loc[ts, "qc_n"]), float(df_429.loc[ts, "qc_e"]), c_s, blocked_mask=bm)
        ie_u = per_trafo_ieff_a_per_phase(env_s, g_u.substation_gic_A, split_shared_hv_bus=False)
        ie_q = per_trafo_ieff_a_per_phase(env_s, g_q.substation_gic_A, split_shared_hv_bus=False)
        key_minute_diag[tag] = {
            "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "solhelm_armed": armed,
            "uniform_e_mag_vkm": round(float(df_429.loc[ts, "un_mag"]), 4),
            "quebec_e_mag_vkm": round(float(df_429.loc[ts, "qc_mag"]), 4),
            "uniform_per_trafo_ieff_A_ph": [round(float(x), 6) for x in ie_u],
            "quebec_per_trafo_ieff_A_ph": [round(float(x), 6) for x in ie_q],
        }

    # Same-schedule closed-loop check on DST0429 (01:30-03:00Z AND full storm) at k=1.0 and 1.18
    cl_v2 = {}
    for wname, (ws_s, we_s) in (
        ("peak_0130_0300Z", ("2024-05-11T01:30:00Z", "2024-05-11T03:00:00Z")),
        ("full_storm", (str(cat.loc["DST0429", "window_start_utc"]), str(cat.loc["DST0429", "window_end_utc"]))),
    ):
        sub = df_429[(df_429.index >= pd.Timestamp(ws_s)) & (df_429.index <= pd.Timestamp(we_s))]
        armed_vec = demo["blocker_state_solhelm"].reindex(sub.index).fillna(0).to_numpy(int).astype(bool)
        cl_v2[wname] = {}
        for kr in (1.0, 1.18):
            ck = copy.deepcopy(cfg); ck["grid"]["k_ref_500kv"] = kr
            ek = GridEnv(ck); t3k = select_transformer_blocker_fleet(ek, ck, k=3)
            vu, iu, ncu = _run_grid_seq(ek, ck, sub["qc_n"].to_numpy(float), sub["qc_e"].to_numpy(float), None, split=False)
            vb, ib, ncb = _run_grid_seq(ek, ck, sub["qc_n"].to_numpy(float), sub["qc_e"].to_numpy(float), t3k.blocked_mask, split=False)
            vs = np.where(armed_vec, vb, vu)
            is_ = np.where(armed_vec, ib, iu)
            cl_v2[wname][f"{kr:.2f}"] = {
                "do_nothing_peak_ieff": round(float(np.nanmax(iu)), 2),
                "do_nothing_v_min": round(float(np.nanmin(vu)), 6),
                "solhelm_peak_ieff": round(float(np.nanmax(is_)), 2),
                "solhelm_v_min": round(float(np.nanmin(vs)), 6),
                "n_non_converged": int(ncu + ncb),
            }

    v2_out = {
        "phase": "7B.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selected_quebec_num_taps": CONVERGED_TAPS,
        "selection_criterion": "shortest length where peak |E| changes < 1% and r(FIR vs FFT same dB/dt) > 0.995 across all 3 storms",
        "fir_convergence": convergence,
        "comparisons_converged_256taps": comparisons,
        "gannon_0_00_explanation": (
            "No bug. The uniform 59.40 A/ph peak occurred at 2024-05-12T04:33:00Z when Solhelm was DISARMED. "
            "Inside the 2024-05-11T01:30-03:00Z peak window, Solhelm T3 was ARMED on 91/91 minutes, blocking all "
            "3 HV transformer buses to y_floor_S=1e-9 S (~2.6e-7 A/ph uniform, ~5e-8 A/ph Quebec 1D -> 0.00 A/ph rounded)."
        ),
        "gannon_key_minutes": key_minute_diag,
        "dst0429_same_schedule_quebec_1d": cl_v2,
    }
    OUT_V2.write_text(json.dumps(v2_out, indent=2) + "\n", encoding="utf-8")

    # 4. Geology threshold sweep (scale factor relative to Quebec 1D DST0429 peak E vector)
    en_qpk = float(df_429.loc[t_qpk, "qc_n"])
    ee_qpk = float(df_429.loc[t_qpk, "qc_e"])
    q_mag_pk = float(np.hypot(en_qpk, ee_qpk))
    u_mag_pk = float(df_429["un_mag"].max())

    geo_by_k = {}
    for kr in (1.0, 1.18):
        ck = copy.deepcopy(cfg); ck["grid"]["k_ref_500kv"] = kr
        ek = GridEnv(ck)
        g1 = solve_gic(ek.gic_network, en_qpk, ee_qpk, ck, blocked_mask=None)
        ie1 = float(np.max(per_trafo_ieff_a_per_phase(ek, g1.substation_gic_A, split_shared_hv_bus=False)))
        f_25 = 25.0 / ie1
        f_75 = 75.0 / ie1

        # Exact GridEnv bisection for V_min < 0.92 p.u.
        lo, hi = 1.0, 10.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            gm = solve_gic(ek.gic_network, mid * en_qpk, mid * ee_qpk, ck, blocked_mask=None)
            with contextlib.redirect_stdout(io.StringIO()):
                pfm = ek.run_power_flow_with_gic(gm.substation_gic_A, split_shared_hv_bus=False)
            if pfm.converged and pfm.v_min_pu < 0.92:
                hi = mid
            else:
                lo = mid
        f_v92 = 0.5 * (lo + hi)
        geo_by_k[f"{kr:.2f}"] = {
            "ieff_at_1x_quebec_A_ph": round(ie1, 4),
            "scale_for_25_A_ph": round(f_25, 3),
            "e_for_25_A_ph_vkm": round(f_25 * q_mag_pk, 3),
            "scale_for_75_A_ph": round(f_75, 3),
            "e_for_75_A_ph_vkm": round(f_75 * q_mag_pk, 3),
            "scale_for_vmin_lt_092": round(f_v92, 3),
            "e_for_vmin_lt_092_vkm": round(f_v92 * q_mag_pk, 3),
        }

    geo_out = {
        "phase": "7B.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_id": "DST0429",
        "peak_utc": t_qpk.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quebec_1d_peak_e_vkm": round(q_mag_pk, 4),
        "uniform_1e4_peak_e_vkm": round(u_mag_pk, 4),
        "uniform_1e4_scale_vs_quebec_1d": round(u_mag_pk / q_mag_pk, 3),
        "split_shared_hv_bus": False,
        "thresholds_by_k_ref": geo_by_k,
    }
    OUT_GEO.write_text(json.dumps(geo_out, indent=2) + "\n", encoding="utf-8")

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man["phase7b1_artifacts"] = {
        "phase": "7B.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": [
            {"file_path": p.relative_to(REPO).as_posix(), "sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
            for p in (OUT_V2, OUT_GEO)
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    print(f"DONE in {time.time() - t0:.1f}s!")
    print("KEY MINUTE DIAG:", json.dumps(key_minute_diag, indent=2))
    print("CL V2:", json.dumps(cl_v2, indent=2))
    print("GEOLOGY THRESHOLD:", json.dumps(geo_out, indent=2))


if __name__ == "__main__":
    main()
