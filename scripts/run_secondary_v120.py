"""Phase 7A Steps 3 & 4: Bridge Check + Frozen Secondary Evaluation v1.2.0 (NCEI DSCOVR).

Hard guardrails:
  - Uses ONLY the 8 frozen 48-storm LightGBM models and phase3c_locked_offsets.json (afd74296...) verbatim.
  - NEVER modifies, overwrites, or merges into v1.1.4 Primary Test files.
  - Provisional Holdout DST0445-DST0447 stays SEALED (zero reads, zero downloads).
  - Exact GridEnv closed-loop counterfactuals (NO pandapower recycle; max_iteration=100 warm-start).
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
    assign_regimes,
)
from solhelm.control.alert_controller import evaluate_alert_policy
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

MANIFEST_PATH = REPO / "data/raw/MANIFEST.json"
MANIFEST_NCEI_PATH = REPO / "data/raw/ncei/MANIFEST_ncei.json"
LOCKED_OFFSETS_PATH = REPO / "data/raw/phase3c_locked_offsets.json"
EXPECTED_LOCKED_SHA = "afd742961512f7fb2896a8f6045db7f0a8436b252f808fa880064dfaba28a9f5"
NCEI_1MIN_DIR = REPO / "data/raw/ncei/storm_1min"
CDA_1MIN_DIR = REPO / "data/raw/test_1min"
V114_EVAL_PATH = REPO / "data/raw/test_frozen_eval.json"
V114_LEAD_PATH = REPO / "data/raw/test_spotlight_leadtime_v2.json"

OUT_BRIDGE = REPO / "data/raw/test_secondary_v120_bridge.json"
OUT_EVAL = REPO / "data/raw/test_secondary_v120_eval.json"
OUT_CF = REPO / "data/raw/test_secondary_v120_counterfactuals.json"

TIER_LADDER = (2.086, 3.848, 4.300, 5.400, 6.258, 6.900, 8.800, 9.600, 11.100, 15.500)
GROUP_A = tuple(f"DST0{i}" for i in range(417, 420))
GROUP_B = tuple(f"DST0{i}" for i in range(420, 431))
SECONDARY_IDS = tuple(f"DST0{i}" for i in range(431, 445))
SEALED_HOLDOUT = {"DST0445", "DST0446", "DST0447"}

# Pre-registered material-shift thresholds (PREREG_v1.2.0.md §5)
THR_MED_DV = 15.0
THR_MED_DBZ = 0.5
THR_DMARG_COV = 2.0
THR_DTAIL_COV = 5.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_locked_inputs() -> tuple[dict, dict, dict, dict]:
    fm = json.loads((REPO / "data/raw/models/frozen_models_manifest.json").read_text(encoding="utf-8"))
    for a in fm["artifacts"]:
        p = REPO / a["file_path"]
        assert p.exists() and sha256_file(p) == a["sha256"], f"Frozen model hash mismatch: {p}"
    assert sha256_file(LOCKED_OFFSETS_PATH) == EXPECTED_LOCKED_SHA
    locked = json.loads(LOCKED_OFFSETS_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    man_n = json.loads(MANIFEST_NCEI_PATH.read_text(encoding="utf-8"))
    for f in man["phase3c_artifacts"]["files"]:
        p = REPO / f["file_path"]
        assert p.exists() and sha256_file(p) == f["sha256"], f"Phase3C mismatch: {p}"
    return fm, locked, man, man_n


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
    return MondrianCalibrationResult(
        alpha=float(alpha),
        stride=1,
        cutoffs=tuple(float(x) for x in meta["cutoffs"]),
        n_per_regime=n_tup,  # type: ignore[arg-type]
        deltas_log=d_tup,    # type: ignore[arg-type]
        sorted_scores_by_regime=pools,
    )


def load_ott_df(ott_path: Path) -> pd.DataFrame:
    recs = json.loads(ott_path.read_text(encoding="utf-8"))
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).drop_duplicates("timestamp_utc").sort_values("timestamp_utc").set_index("timestamp_utc")
    return df


def compute_core_and_ott_completeness(
    ev: str,
    cat_row: pd.Series,
    l1_df: pd.DataFrame,
    ott_df: pd.DataFrame,
    cfg: dict,
) -> dict[str, Any]:
    onset = pd.Timestamp(cat_row["onset_utc"])
    ws = pd.Timestamp(cat_row["window_start_utc"])
    we = pd.Timestamp(cat_row["window_end_utc"])
    core_start = onset - pd.Timedelta(hours=6)
    core_end = we - pd.Timedelta(hours=24)

    core_grid = pd.date_range(core_start.ceil("1min"), core_end.floor("1min"), freq="1min", tz="UTC")
    full_grid = pd.date_range(ws.ceil("1min"), we.floor("1min"), freq="1min", tz="UTC")
    l1_c = l1_df.reindex(core_grid)
    bz_pct = 100.0 * float(l1_c["bz_gsm"].notna().mean()) if len(core_grid) else 0.0
    v_pct = 100.0 * float(l1_c["v_sw_kms"].notna().mean()) if len(core_grid) else 0.0
    np_pct = 100.0 * float(l1_c["np_cm3"].notna().mean()) if len(core_grid) else 0.0

    # OTT full-window completeness + causal E-field peak
    eg = pd.date_range(min(ott_df.index.min(), ws), max(ott_df.index.max(), we), freq="1min", tz="UTC")
    p_ott = ott_df.reindex(eg)
    bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))
    ott_full = pd.DataFrame({"bn": bn, "be": be}, index=eg).reindex(full_grid)
    ott_pct = 100.0 * float((ott_full["bn"].notna() & ott_full["be"].notna()).mean()) if len(full_grid) else 0.0

    en, ee = b_to_e_causal(bn, be, cfg)
    e_mag = pd.Series(np.hypot(en, ee), index=eg).reindex(full_grid)
    peak_e = float(np.nanmax(e_mag.to_numpy(float))) if e_mag.notna().any() else None

    reasons = []
    if bz_pct < 90.0:
        reasons.append(f"bz<{90.0:.0f}% ({bz_pct:.2f}%)")
    if v_pct < 85.0:
        reasons.append(f"v_sw<{85.0:.0f}% ({v_pct:.2f}%)")
    if ott_pct < 90.0:
        reasons.append(f"ott<{90.0:.0f}% ({ott_pct:.2f}%)")
    return {
        "event_id": ev,
        "onset_utc": str(cat_row["onset_utc"]),
        "minimum_dst_nT": int(cat_row["minimum_dst_nT"]),
        "core_rows": int(len(core_grid)),
        "full_rows": int(len(full_grid)),
        "bz_valid_pct": round(bz_pct, 2),
        "v_sw_valid_pct": round(v_pct, 2),
        "np_valid_pct": round(np_pct, 2),
        "ott_valid_pct": round(ott_pct, 2),
        "peak_e_vkm": round(peak_e, 3) if peak_e is not None else None,
        "pass": len(reasons) == 0,
        "fail_reason": "; ".join(reasons) if reasons else None,
    }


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


def score_frozen_suite(
    valid: pd.DataFrame,
    preds: dict[str, np.ndarray],
    locked_h: dict,
    npz_path: Path,
    horizon_min: int,
) -> dict[str, Any]:
    y = valid["y_max_e_vkm"].to_numpy(dtype=np.float64)
    e_t = valid["e_mag_t"].to_numpy(dtype=np.float64)
    q50 = preds["q50"]
    q90 = preds["q90"]
    q95 = preds["q95"]

    d_marg95 = float(locked_h["locked_full40"]["marginal_q95_s1"]["delta_log"])
    u_marg95 = apply_log_offset(q95, d_marg95)
    m90 = build_frozen_mondrian(locked_h, npz_path, "q90", 0.10)
    m95 = build_frozen_mondrian(locked_h, npz_path, "q95", 0.05)
    u_mond90 = apply_mondrian_log_cqr(q90, q95, m90)
    u_mond95 = apply_mondrian_log_cqr(q95, q95, m95)
    reg = assign_regimes(q95, m95.cutoffs)
    tail_mask = y >= 2.086

    def _cov(u: np.ndarray) -> dict[str, Any]:
        ok = y <= u
        return {
            "marginal_pct": round(100.0 * float(np.mean(ok)), 2),
            "tail_ge_2086_pct": round(100.0 * float(np.mean(ok[tail_mask])), 2) if np.any(tail_mask) else None,
            "n_inf": int(np.sum(~np.isfinite(u))),
            "R0_Quiet_pct": round(100.0 * float(np.mean(ok[reg == 0])), 2) if np.any(reg == 0) else None,
            "R1_Elevated_pct": round(100.0 * float(np.mean(ok[reg == 1])), 2) if np.any(reg == 1) else None,
            "R2_Storm_pct": round(100.0 * float(np.mean(ok[reg == 2])), 2) if np.any(reg == 2) else None,
        }

    coverage = {
        "raw_q90": _cov(q90),
        "raw_q95": _cov(q95),
        "marginal_logcqr_q95": _cov(u_marg95),
        "mondrian_logcqr_q90": _cov(u_mond90),
        "mondrian_logcqr_q95_PRIMARY": _cov(u_mond95),
    }

    # Build storm-grouped arrays for exact episode scoreboard
    evs = valid["event_id"].to_numpy()
    uniq_evs = sorted(set(evs.tolist()))
    y_by = [y[evs == ev] for ev in uniq_evs]

    pols = [
        ("Do Nothing", [np.full(int(np.sum(evs == ev)), -1.0) for ev in uniq_evs], 1e9),
        ("Naive |E| >= 0.5x", [e_t[evs == ev] for ev in uniq_evs], 0.5),
        ("Naive q50 >= 0.5x", [q50[evs == ev] for ev in uniq_evs], 0.5),
        ("Raw LGB q95", [q95[evs == ev] for ev in uniq_evs], 1.0),
        ("Marginal LogCQR q95", [u_marg95[evs == ev] for ev in uniq_evs], 1.0),
        ("Mondrian LogCQR q90", [u_mond90[evs == ev] for ev in uniq_evs], 1.0),
        ("Mondrian LogCQR q95 (PRIMARY)", [u_mond95[evs == ev] for ev in uniq_evs], 1.0),
    ]
    scoreboard: dict[str, list[dict[str, Any]]] = {}
    for thr in TIER_LADDER:
        rows = []
        for pname, sigs, mult in pols:
            cutoff = mult * thr if mult < 1e8 else 1e9
            em = evaluate_alert_policy(sigs, y_by, signal_cutoff=cutoff, tier_threshold_vkm=thr, d_min=15)
            rows.append({
                "policy": pname,
                "miss_ep": em.missed_crossing_episodes,
                "tot_cross_ep": em.total_crossing_episodes,
                "miss_min": em.missed_crossing_minutes,
                "tot_cross_min": em.total_crossing_minutes,
                "fa_ep": em.false_alarm_episodes,
                "tot_alert_ep": em.total_alert_episodes,
                "duty_pct": round(em.duty_cycle_pct, 2),
            })
        scoreboard[f"{thr:.3f}"] = rows

    return {
        "horizon_min": horizon_min,
        "n_valid_rows": int(len(valid)),
        "n_storms": int(len(uniq_evs)),
        "storm_ids": uniq_evs,
        "n_per_regime": {REGIME_NAMES[i]: int(np.sum(reg == i)) for i in range(3)},
        "n_tail_ge_2086": int(np.sum(tail_mask)),
        "n_tail_storms": int(len(set(evs[tail_mask].tolist()))) if np.any(tail_mask) else 0,
        "coverage": coverage,
        "scoreboard": scoreboard,
        "_arrays": {"u_marg95": u_marg95, "u_mond95": u_mond95, "reg": reg},
    }


def _matched_stats(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """Compute b - a (NCEI - v1.1.4) matched delta statistics."""
    j = pd.concat([a.rename("v114"), b.rename("ncei")], axis=1).dropna()
    if len(j) == 0:
        return {"n_matched": 0, "median": None, "iqr": None, "p95_abs": None}
    d = (j["ncei"] - j["v114"]).to_numpy(dtype=np.float64)
    q25, q50, q75 = np.percentile(d, [25, 50, 75])
    return {
        "n_matched": int(len(d)),
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "p95_abs": round(float(np.percentile(np.abs(d), 95)), 4),
    }


def run_exact_grid_sequence(env: GridEnv, cfg: dict, en_a: np.ndarray, ee_a: np.ndarray, blocked_mask, split: bool) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Exact GridEnv Newton-Raphson warm-start (NO recycle; max_iteration=100)."""
    net_tmp = copy.deepcopy(env.base_net)
    lidx = [
        pp.create_load(net_tmp, bus=int(bid), p_mw=0.0, q_mvar=0.0, const_i_q_percent=100.0, name=f"gic_q_loss_trafo_{i}")
        for i, bid in enumerate(env.trafo_hv_bus_id)
    ]
    n = len(en_a)
    v_min = np.full(n, np.nan, dtype=np.float64)
    max_ieff = np.full(n, np.nan, dtype=np.float64)
    max_cond = 0.0
    n_nc = 0
    warm = False
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(n):
            if np.isnan(en_a[i]) or np.isnan(ee_a[i]):
                continue
            g = solve_gic(env.gic_network, float(en_a[i]), float(ee_a[i]), cfg, blocked_mask=blocked_mask)
            max_cond = max(max_cond, float(g.condition_number))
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
    return v_min, max_ieff, max_cond, n_nc


def _cf_ledger(v_min: np.ndarray, max_ieff: np.ndarray, ledger) -> dict[str, Any]:
    return {
        "peak_ieff_a_phase": round(float(np.nanmax(max_ieff)), 2) if np.any(np.isfinite(max_ieff)) else None,
        "min_ge_75a": int(np.sum(max_ieff >= 75.0)),
        "min_ge_25a": int(np.sum(max_ieff >= 25.0)),
        "v_min_pu": round(float(np.nanmin(v_min)), 6) if np.any(np.isfinite(v_min)) else None,
        "min_lt_0.92": int(np.sum(v_min < 0.92)),
        "switches": int(ledger.rising_edge_engagements),
        "armed_minutes": int(ledger.total_armed_minutes),
        "armed_duty_pct": round(float(ledger.armed_duty_pct), 2),
        "fa_switches": int(ledger.false_alarm_engagements or 0),
    }


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    fm, locked, man, man_n = verify_locked_inputs()
    feat_cols = fm["feature_columns"]
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    # Verify OTT hashes for all Bridge + Secondary storms
    ott_map: dict[str, Path] = {}
    for entry in man["raw_files"]:
        if entry.get("station") == "OTT" and entry.get("event_id") not in SEALED_HOLDOUT:
            p = REPO / entry["file_path"]
            if p.exists() and entry["event_id"] in set(GROUP_A + GROUP_B + SECONDARY_IDS):
                assert sha256_file(p) == entry["sha256"], f"OTT hash mismatch: {p}"
                ott_map[entry["event_id"]] = p
    print(f"Verified OTT hashes for {len(ott_map)}/28 Bridge+Secondary storms.", flush=True)

    # ------------------------------------------------------------------
    # STEP 3 — BRIDGE CHECK (Group A: DST0417-0419; Group B: DST0420-0430)
    # ------------------------------------------------------------------
    print("\n=== STEP 3: BRIDGE CHECK (Group A & Group B) ===", flush=True)
    v114_eval = json.loads(V114_EVAL_PATH.read_text(encoding="utf-8"))
    v114_lead = json.loads(V114_LEAD_PATH.read_text(encoding="utf-8"))

    bridge_out: dict[str, Any] = {
        "protocol_version": "v1.2.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prereg_commit_sha": man_n["prereg_commit_sha"],
        "prereg_pushed_utc": man_n["prereg_pushed_utc"],
        "material_shift_thresholds": {
            "abs_median_dv_sw_kms": THR_MED_DV,
            "abs_median_dbz_nt": THR_MED_DBZ,
            "abs_dmarg_q95_cov_pp": THR_DMARG_COV,
            "abs_dtail_q95_cov_pp_group_b": THR_DTAIL_COV,
        },
        "groups": {},
    }

    for gname, gids in (("group_a", GROUP_A), ("group_b", GROUP_B)):
        deltas_raw = {k: ([], []) for k in ("v_sw_kms", "np_cm3", "p_dyn_npa", "bz_gsm", "b_mag")}
        comp_diff_v, comp_diff_bz = [], []
        frames_ncei = {30: [], 60: []}
        frames_v114 = {30: [], 60: []}
        per_storm_bridge = []

        for ev in gids:
            row = cat.loc[ev]
            ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
            l1_cda = pd.read_csv(CDA_1MIN_DIR / f"{ev}_l1_1min.csv", index_col="timestamp_utc", parse_dates=True)
            if l1_cda.index.tz is None:
                l1_cda.index = l1_cda.index.tz_localize("UTC")
            l1_ncei = pd.read_csv(NCEI_1MIN_DIR / f"{ev}_ncei_1min.csv", index_col="timestamp_utc", parse_dates=True)
            if l1_ncei.index.tz is None:
                l1_ncei.index = l1_ncei.index.tz_localize("UTC")
            if "p_dyn_npa" not in l1_cda.columns:
                l1_cda["p_dyn_npa"] = 1.6726e-6 * l1_cda["np_cm3"] * (l1_cda["v_sw_kms"] ** 2)

            for col in ("v_sw_kms", "np_cm3", "p_dyn_npa", "bz_gsm"):
                deltas_raw[col][0].append(l1_cda[col])
                deltas_raw[col][1].append(l1_ncei[col])
            bm_cda = np.sqrt(l1_cda["bx_gsm"] ** 2 + l1_cda["by_gsm"] ** 2 + l1_cda["bz_gsm"] ** 2)
            bm_ncei = np.sqrt(l1_ncei["bx_gsm"] ** 2 + l1_ncei["by_gsm"] ** 2 + l1_ncei["bz_gsm"] ** 2)
            deltas_raw["b_mag"][0].append(bm_cda)
            deltas_raw["b_mag"][1].append(bm_ncei)

            ott_df = load_ott_df(ott_map[ev])
            cn = compute_core_and_ott_completeness(ev, row, l1_ncei, ott_df, cfg)
            cc = compute_core_and_ott_completeness(ev, row, l1_cda, ott_df, cfg)
            comp_diff_v.append(cn["v_sw_valid_pct"] - cc["v_sw_valid_pct"])
            comp_diff_bz.append(cn["bz_valid_pct"] - cc["bz_valid_pct"])
            per_storm_bridge.append({"event_id": ev, "ncei_bz_pct": cn["bz_valid_pct"], "ncei_vsw_pct": cn["v_sw_valid_pct"], "v114_bz_pct": cc["bz_valid_pct"], "v114_vsw_pct": cc["v_sw_valid_pct"], "ncei_pass": cn["pass"]})

            for h in (30, 60):
                frames_ncei[h].append(build_storm_feature_frame(l1_ncei, ott_df, cfg=cfg, horizon_min=h, window_start_utc=ws, window_end_utc=we, event_id=ev))
                frames_v114[h].append(build_storm_feature_frame(l1_cda, ott_df, cfg=cfg, horizon_min=h, window_start_utc=ws, window_end_utc=we, event_id=ev))

        delta_summary = {
            k: _matched_stats(pd.concat(a_list), pd.concat(b_list))
            for k, (a_list, b_list) in deltas_raw.items()
        }
        delta_summary["completeness_diff_pp"] = {
            "v_sw_mean_diff_pp": round(float(np.mean(comp_diff_v)), 2),
            "bz_mean_diff_pp": round(float(np.mean(comp_diff_bz)), 2),
        }

        h_res = {}
        gannon_lead_delta = None
        for h in (30, 60):
            dn = pd.concat(frames_ncei[h], axis=0)
            dv = pd.concat(frames_v114[h], axis=0)
            vn = dn[dn["is_valid_row"]].copy()
            vv = dv[dv["is_valid_row"]].copy()
            npz_p = REPO / f"data/raw/phase3c_cal_scores_h{h}.npz"
            sn = score_frozen_suite(vn, predict_frozen(vn, feat_cols, h), locked[f"h{h}"], npz_p, h)
            sv = score_frozen_suite(vv, predict_frozen(vv, feat_cols, h), locked[f"h{h}"], npz_p, h)
            if gname == "group_b" and h == 30:
                m429 = vn["event_id"].to_numpy() == "DST0429"
                ts429 = vn.index[m429]
                y429 = vn["y_max_e_vkm"].to_numpy()[m429]
                u429 = sn["_arrays"]["u_mond95"][m429]
                gannon_lead_delta = {}
                for lkey, lv in v114_lead["lead_times"].items():
                    thr = float(lv["threshold_vkm"])
                    al = apply_hysteresis_dwell_fast(u429 >= thr, d_min=15)
                    lt_n = compute_alert_lead_time_v2(ts429, al, y429 >= thr, horizon_min=30)
                    gannon_lead_delta[lkey] = {
                        "threshold_vkm": thr,
                        "v114_lead_min": lv["new_v2"]["lead_min"],
                        "ncei_lead_min": lt_n["lead_min"],
                        "ncei_relation": lt_n["relation"],
                    }
            sn.pop("_arrays", None)
            sv.pop("_arrays", None)
            h_res[f"h{h}"] = {"ncei": sn, "v114_subset": sv}

        # Evaluate material-shift verdict on H=30 Primary Mondrian q95
        cov_n = h_res["h30"]["ncei"]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
        cov_v = h_res["h30"]["v114_subset"]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
        dmarg = round(cov_n["marginal_pct"] - cov_v["marginal_pct"], 2)
        dtail = round(cov_n["tail_ge_2086_pct"] - cov_v["tail_ge_2086_pct"], 2) if (cov_n["tail_ge_2086_pct"] is not None and cov_v["tail_ge_2086_pct"] is not None) else None

        flags = []
        if delta_summary["v_sw_kms"]["median"] is not None and abs(delta_summary["v_sw_kms"]["median"]) > THR_MED_DV:
            flags.append(f"|median Δv_sw|={abs(delta_summary['v_sw_kms']['median']):.2f} > {THR_MED_DV}")
        if delta_summary["bz_gsm"]["median"] is not None and abs(delta_summary["bz_gsm"]["median"]) > THR_MED_DBZ:
            flags.append(f"|median ΔBz|={abs(delta_summary['bz_gsm']['median']):.3f} > {THR_MED_DBZ}")
        if abs(dmarg) > THR_DMARG_COV:
            flags.append(f"|Δ marginal q95 cov|={abs(dmarg):.2f} pp > {THR_DMARG_COV} pp")
        if gname == "group_b" and dtail is not None and abs(dtail) > THR_DTAIL_COV:
            flags.append(f"|Δ tail cov|={abs(dtail):.2f} pp > {THR_DTAIL_COV} pp")

        bridge_out["groups"][gname] = {
            "storm_ids": list(gids),
            "per_storm_completeness": per_storm_bridge,
            "matched_deltas": delta_summary,
            "eval": h_res,
            "delta_marg_q95_cov_pp_h30": dmarg,
            "delta_tail_q95_cov_pp_h30": dtail,
            "material_shift_flags": flags,
            "material_shift": len(flags) > 0,
            "verdict": "MATERIAL SHIFT" if flags else "NO MATERIAL SHIFT",
        }
        if gannon_lead_delta is not None:
            bridge_out["groups"][gname]["dst0429_lead_time_v2_comparison"] = gannon_lead_delta
        print(
            f"  {gname.upper()}: verdict={bridge_out['groups'][gname]['verdict']} | "
            f"medΔv={delta_summary['v_sw_kms']['median']} km/s | medΔBz={delta_summary['bz_gsm']['median']} nT | "
            f"Δmarg={dmarg:+.2f} pp | Δtail={dtail} pp | flags={flags}",
            flush=True,
        )

    OUT_BRIDGE.write_text(json.dumps(bridge_out, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # STEP 4 — SECONDARY EVALUATION (DST0431-DST0444)
    # ------------------------------------------------------------------
    print("\n=== STEP 4: SECONDARY EVALUATION (DST0431-DST0444) ===", flush=True)
    comp_rows = []
    passing_ids = []
    storm_frames_h30 = {}
    storm_frames_h60 = {}
    storm_l1_ncei = {}
    storm_ott_df = {}

    for ev in SECONDARY_IDS:
        assert ev not in SEALED_HOLDOUT
        row = cat.loc[ev]
        l1_ncei = pd.read_csv(NCEI_1MIN_DIR / f"{ev}_ncei_1min.csv", index_col="timestamp_utc", parse_dates=True)
        if l1_ncei.index.tz is None:
            l1_ncei.index = l1_ncei.index.tz_localize("UTC")
        ott_df = load_ott_df(ott_map[ev])
        comp = compute_core_and_ott_completeness(ev, row, l1_ncei, ott_df, cfg)
        comp_rows.append(comp)
        storm_l1_ncei[ev] = l1_ncei
        storm_ott_df[ev] = ott_df
        status = "PASS" if comp["pass"] else f"FAIL ({comp['fail_reason']})"
        print(f"  {ev} (Dst={comp['minimum_dst_nT']:4d}, peak|E|={comp['peak_e_vkm']}): Bz={comp['bz_valid_pct']:5.1f}% Vsw={comp['v_sw_valid_pct']:5.1f}% OTT={comp['ott_valid_pct']:5.1f}% -> {status}", flush=True)
        if comp["pass"]:
            passing_ids.append(ev)
            ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
            storm_frames_h30[ev] = build_storm_feature_frame(l1_ncei, ott_df, cfg=cfg, horizon_min=30, window_start_utc=ws, window_end_utc=we, event_id=ev)
            storm_frames_h60[ev] = build_storm_feature_frame(l1_ncei, ott_df, cfg=cfg, horizon_min=60, window_start_utc=ws, window_end_utc=we, event_id=ev)

    eval_out: dict[str, Any] = {
        "protocol_version": "v1.2.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prereg_commit_sha": man_n["prereg_commit_sha"],
        "prereg_pushed_utc": man_n["prereg_pushed_utc"],
        "n_events_total": len(SECONDARY_IDS),
        "n_pass": len(passing_ids),
        "n_fail": len(SECONDARY_IDS) - len(passing_ids),
        "completeness_table": comp_rows,
        "v114_reference_h30": {
            "n_pass": v114_eval["n_test_pass"],
            "n_fail": v114_eval["n_test_fail"],
            "coverage": v114_eval["h30"]["coverage"],
            "n_tail_ge_2086": v114_eval["h30"]["n_tail_ge_2086"],
            "n_tail_storms": v114_eval["h30"]["n_tail_storms"],
        },
        "v114_reference_h60": {
            "coverage": v114_eval["h60"]["coverage"],
            "n_tail_ge_2086": v114_eval["h60"]["n_tail_ge_2086"],
            "n_tail_storms": v114_eval["h60"]["n_tail_storms"],
        },
    }

    per_storm_h30_arrays: dict[str, dict[str, Any]] = {}
    if passing_ids:
        for h, sf_dict in ((30, storm_frames_h30), (60, storm_frames_h60)):
            full = pd.concat([sf_dict[ev] for ev in passing_ids], axis=0)
            valid = full[full["is_valid_row"]].copy()
            npz_p = REPO / f"data/raw/phase3c_cal_scores_h{h}.npz"
            preds = predict_frozen(valid, feat_cols, h)
            res = score_frozen_suite(valid, preds, locked[f"h{h}"], npz_p, h)
            if h == 30:
                evs = valid["event_id"].to_numpy()
                for ev in passing_ids:
                    mk = evs == ev
                    per_storm_h30_arrays[ev] = {
                        "ts": valid.index[mk],
                        "y": valid["y_max_e_vkm"].to_numpy()[mk],
                        "e_t": valid["e_mag_t"].to_numpy()[mk],
                        "u_marg95": res["_arrays"]["u_marg95"][mk],
                        "u_mond95": res["_arrays"]["u_mond95"][mk],
                    }
            res.pop("_arrays", None)
            eval_out[f"h{h}"] = res
            c_prim = res["coverage"]["mondrian_logcqr_q95_PRIMARY"]
            print(f"  H={h} PRIMARY Mondrian q95: n={res['n_valid_rows']} ({res['n_storms']} storms) | marg={c_prim['marginal_pct']:.2f}% | R2={c_prim['R2_Storm_pct']}% | tail={c_prim['tail_ge_2086_pct']}% (n_tail={res['n_tail_ge_2086']}, {res['n_tail_storms']} storms)", flush=True)

        # Per-storm lead time v2 & miss check at H=30
        per_storm_diag = {}
        for ev in passing_ids:
            arr = per_storm_h30_arrays[ev]
            lt_map = {}
            for thr in TIER_LADDER:
                cr = arr["y"] >= thr
                if not np.any(cr):
                    continue
                al = apply_hysteresis_dwell_fast(arr["u_mond95"] >= thr, d_min=15)
                lt = compute_alert_lead_time_v2(arr["ts"], al, cr, horizon_min=30)
                lt_map[f"{thr:.3f}"] = lt
            per_storm_diag[ev] = {
                "n_valid_rows": int(len(arr["y"])),
                "peak_e_in_valid_y": round(float(np.nanmax(arr["y"])), 3) if len(arr["y"]) else None,
                "lead_times_v2": lt_map,
            }
        eval_out["per_storm_h30_diagnostics"] = per_storm_diag

    # Exact GridEnv closed-loop counterfactuals for every PASS storm crossing Tier 0 (|E| >= 2.086 V/km)
    print("\nRunning exact GridEnv closed-loop counterfactuals (k=1.18, split=F, T3, nan_hold=5)...", flush=True)
    c_stress = copy.deepcopy(cfg)
    c_stress["grid"]["k_ref_500kv"] = 1.18
    env = GridEnv(c_stress)
    t3 = select_transformer_blocker_fleet(env, c_stress, k=3)
    cf_out: dict[str, Any] = {
        "protocol_version": "v1.2.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {"k_ref": 1.18, "split": False, "fleet": "T3", "fleet_case_buses": [int(env.base_net.bus.loc[i, "name"]) for i in t3.fleet_bus_indices], "nan_hold_min": 5, "d_min": 15, "solver": "nr max_iteration=100 warm-start no recycle"},
        "storms": {},
    }

    tier0_storms = [r["event_id"] for r in comp_rows if r["pass"] and (r["peak_e_vkm"] or 0.0) >= 2.086]
    for ev in tier0_storms:
        row = cat.loc[ev]
        ws, we = pd.Timestamp(row["window_start_utc"]), pd.Timestamp(row["window_end_utc"])
        fg = pd.date_range(ws.ceil("1min"), we.floor("1min"), freq="1min", tz="UTC")
        ott_df = storm_ott_df[ev]
        eg = pd.date_range(min(ott_df.index.min(), ws), max(ott_df.index.max(), we), freq="1min", tz="UTC")
        p_ott = ott_df.reindex(eg)
        bn, be = mask_supermag_sentinels(p_ott["bn_nez_nt"].to_numpy(float), p_ott["be_nez_nt"].to_numpy(float))
        en, ee = b_to_e_causal(bn, be, cfg)
        edf = pd.DataFrame({"e_n": en, "e_e": ee, "e_mag": np.hypot(en, ee)}, index=eg).reindex(fg)
        en_a = edf["e_n"].to_numpy(float)
        ee_a = edf["e_e"].to_numpy(float)
        e_mag = edf["e_mag"].to_numpy(float)

        vu, iu, mc_u, nc_u = run_exact_grid_sequence(env, c_stress, en_a, ee_a, None, split=False)
        vb, ib, mc_b, nc_b = run_exact_grid_sequence(env, c_stress, en_a, ee_a, t3.blocked_mask, split=False)

        # Align H=30 scored predictions onto full storm grid (NaN where invalid -> nan_hold=5!)
        arr = per_storm_h30_arrays[ev]
        s_y = pd.Series(arr["y"], index=arr["ts"]).reindex(fg).to_numpy(float)
        s_marg = pd.Series(arr["u_marg95"], index=arr["ts"]).reindex(fg).to_numpy(float)
        s_mond = pd.Series(arr["u_mond95"], index=arr["ts"]).reindex(fg).to_numpy(float)
        vmask = np.isfinite(s_mond)

        storm_ledgers = {}
        for thr in (2.086, 3.848, 4.300):
            if np.nanmax(e_mag) < thr and thr != 2.086:
                continue
            al_n = np.where(vmask, (e_mag >= 0.5 * thr).astype(float), np.nan)
            al_m = np.where(vmask, (s_marg >= thr).astype(float), np.nan)
            al_s = np.where(vmask, (s_mond >= thr).astype(float), np.nan)
            d0 = dispatch_partial_blockers(np.zeros(len(fg), float), 15, s_y, thr, nan_hold_min=0)
            dn = dispatch_partial_blockers(al_n, 15, s_y, thr, nan_hold_min=5)
            dm = dispatch_partial_blockers(al_m, 15, s_y, thr, nan_hold_min=5)
            ds = dispatch_partial_blockers(al_s, 15, s_y, thr, nan_hold_min=5)
            storm_ledgers[f"{thr:.3f}"] = {
                "do_nothing": _cf_ledger(vu, iu, d0.ledger),
                "naive_e_05x": _cf_ledger(np.where(dn.blocker_state, vb, vu), np.where(dn.blocker_state, ib, iu), dn.ledger),
                "marginal_q95": _cf_ledger(np.where(dm.blocker_state, vb, vu), np.where(dm.blocker_state, ib, iu), dm.ledger),
                "solhelm_mond95": _cf_ledger(np.where(ds.blocker_state, vb, vu), np.where(ds.blocker_state, ib, iu), ds.ledger),
            }
        cf_out["storms"][ev] = {
            "max_cond": round(max(mc_u, mc_b), 4),
            "n_non_converged": int(nc_u + nc_b),
            "ledgers": storm_ledgers,
        }
        print(f"  CF {ev}: max_cond={max(mc_u, mc_b):.2f} NC={nc_u+nc_b} | T0 Solhelm peak={storm_ledgers['2.086']['solhelm_mond95']['peak_ieff_a_phase']} vs DN={storm_ledgers['2.086']['do_nothing']['peak_ieff_a_phase']}", flush=True)

    # Spotlight DST0436 dynamically from catalog + eval + counterfactuals
    r436 = next(r for r in comp_rows if r["event_id"] == "DST0436")
    eval_out["spotlight_dst0436"] = {
        "completeness": r436,
        "diagnostics_h30": eval_out.get("per_storm_h30_diagnostics", {}).get("DST0436"),
        "counterfactual_ledgers": cf_out["storms"].get("DST0436", {}).get("ledgers"),
    }

    OUT_EVAL.write_text(json.dumps(eval_out, indent=2) + "\n", encoding="utf-8")
    OUT_CF.write_text(json.dumps(cf_out, indent=2) + "\n", encoding="utf-8")

    # Record derived JSON SHA-256s in MANIFEST_ncei.json
    man_n["derived_artifacts"] = [
        {"file_path": p.relative_to(REPO).as_posix(), "sha256": sha256_file(p), "bytes": int(p.stat().st_size)}
        for p in (OUT_BRIDGE, OUT_EVAL, OUT_CF)
    ]
    MANIFEST_NCEI_PATH.write_text(json.dumps(man_n, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s! Wrote bridge, eval, counterfactuals, and updated MANIFEST_ncei.json", flush=True)


def apply_hysteresis_dwell_fast(raw_trigger: np.ndarray, d_min: int = 15) -> np.ndarray:
    from solhelm.control.alert_controller import apply_hysteresis_dwell
    return apply_hysteresis_dwell(raw_trigger, d_min=d_min)


if __name__ == "__main__":
    main()
