"""Phase 3C Calibration Evaluation: Mondrian Log-Space CQR & Online ACI (STORM_PROTOCOL v1.1.3).

Strictly operates on the 40 PASS Calibration storms (2003-2016) using the frozen
48-storm LightGBM quantile forecasters (no refitting, zero Test/Holdout reads).
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.config import load_config
from solhelm.conformal import (
    DEFAULT_REGIME_CUTOFFS,
    REGIME_NAMES,
    apply_mondrian_log_cqr,
    assign_regimes,
    fit_mondrian_log_cqr,
    run_mondrian_aci_storm,
)
from solhelm.control.alert_controller import evaluate_alert_policy
from solhelm.models.conformal import apply_split_cqr, fit_split_cqr
from solhelm.models.features import build_storm_feature_frame
from solhelm.models.forecaster import DEFAULT_QUANTILES, enforce_monotonic_quantiles


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_models(fm: dict) -> None:
    for a in fm["artifacts"]:
        p = REPO / a["file_path"]
        assert p.exists(), f"Missing frozen model: {p}"
        actual = sha256_file(p)
        assert actual == a["sha256"], f"Hash mismatch for {p}: {actual} != {a['sha256']}"


def load_cal_dataset(cfg: dict, feat_cols: list[str], horizon_min: int) -> tuple[pd.DataFrame, list[str]]:
    cal_sum = json.loads((REPO / "data/raw/cal_44_summary.json").read_text(encoding="utf-8"))
    man = json.loads((REPO / "data/raw/MANIFEST.json").read_text(encoding="utf-8"))
    ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")

    cal_start = pd.Timestamp(cfg["splits"]["calibration"]["onset_start"])
    cal_end = pd.Timestamp(cfg["splits"]["calibration"]["onset_before"])
    passing = [r for r in cal_sum["rows"] if r["pass"]]
    assert len(passing) == 40, f"Expected 40 PASS Calibration storms, got {len(passing)}"

    frames = []
    storm_ids = []
    for r in passing:
        ev = r["event_id"]
        onset = pd.Timestamp(r["onset_utc"])
        assert cal_start <= onset < cal_end, f"Out-of-partition storm {ev} ({onset})"
        storm_ids.append(ev)
        l1_df = pd.read_csv(REPO / f"data/raw/cal_1min/{ev}_l1_1min.csv", index_col="timestamp_utc", parse_dates=True)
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
    cal_df = pd.concat(frames, axis=0)
    valid = cal_df[cal_df["is_valid_row"]].copy()
    return valid, storm_ids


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


def coverage_breakdown(y: np.ndarray, u: np.ndarray, reg: np.ndarray) -> dict[str, float]:
    tail = y >= 2.086
    out = {
        "marginal_pct": round(100.0 * float(np.mean(y <= u)), 2),
        "tail_ge_2086_pct": round(100.0 * float(np.mean(y[tail] <= u[tail])), 2) if np.any(tail) else None,
        "n_inf": int(np.sum(~np.isfinite(u))),
    }
    for r, rname in enumerate(REGIME_NAMES):
        mk = reg == r
        out[f"{rname}_pct"] = round(100.0 * float(np.mean(y[mk] <= u[mk])), 2) if np.any(mk) else None
    return out


def make_folds(storm_ids: list[str], n_splits: int = 5, seed: int = 42) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(sorted(storm_ids)))
    assert len(perm) % n_splits == 0
    k = len(perm) // n_splits
    return [perm[i * k:(i + 1) * k] for i in range(n_splits)]


def evaluate_horizon(cfg: dict, feat_cols: list[str], horizon_min: int, seed: int = 42) -> dict:
    valid, storm_ids = load_cal_dataset(cfg, feat_cols, horizon_min=horizon_min)
    preds = predict_frozen(valid, feat_cols, horizon_min=horizon_min)
    y = valid["y_max_e_vkm"].to_numpy(dtype=np.float64)
    e_now = valid["e_mag_t"].to_numpy(dtype=np.float64)
    ev_arr = valid["event_id"].to_numpy()
    ts_all = pd.DatetimeIndex(valid.index)
    q50, q90, q95 = preds["q50"], preds["q90"], preds["q95"]
    reg_all = assign_regimes(q95, cutoffs=DEFAULT_REGIME_CUTOFFS)

    print(f"\n==================== H={horizon_min} CALIBRATION (40 PASS storms, n_valid={len(valid)}) ====================")
    tail_n = int(np.sum(y >= 2.086))
    print(f"Tail rows (Y >= 2.086 V/km): {tail_n} across {valid.loc[y >= 2.086, 'event_id'].nunique()} storms")

    # Full-40 locked offsets (stride=1 and diagnostic stride=H)
    locked: dict[str, dict] = {}
    score_arrays: dict[str, np.ndarray] = {}
    print(f"\n--- Full-40 Locked Offsets (H={horizon_min}, cutoffs={DEFAULT_REGIME_CUTOFFS}) ---")
    for alpha, q_head, qtag in ((0.10, q90, "q90"), (0.05, q95, "q95")):
        marg_s1 = fit_split_cqr(y, q_head, alpha=alpha, mode="log_space", stride=1, groups=ev_arr)
        marg_sH = fit_split_cqr(y, q_head, alpha=alpha, mode="log_space", stride=horizon_min, groups=ev_arr)
        locked[f"marginal_{qtag}_s1"] = {"alpha": alpha, "stride": 1, "n": marg_s1.n_cal_points, "delta_log": round(marg_s1.delta, 6)}
        locked[f"marginal_{qtag}_s{horizon_min}"] = {"alpha": alpha, "stride": horizon_min, "n": marg_sH.n_cal_points, "delta_log": round(marg_sH.delta, 6)}

        for stride in (1, horizon_min):
            mres = fit_mondrian_log_cqr(y, q_head, q95, alpha=alpha, stride=stride, groups=ev_arr, cutoffs=DEFAULT_REGIME_CUTOFFS)
            key = f"mondrian_{qtag}_s{stride}"
            locked[key] = {
                "alpha": alpha,
                "stride": stride,
                "cutoffs": list(mres.cutoffs),
                "n_per_regime": dict(zip(REGIME_NAMES, mres.n_per_regime)),
                "deltas_log": {
                    rn: (None if not np.isfinite(d) else round(d, 6))
                    for rn, d in zip(REGIME_NAMES, mres.deltas_log)
                },
                "is_inf": {rn: bool(~np.isfinite(d)) for rn, d in zip(REGIME_NAMES, mres.deltas_log)},
            }
            if stride == 1:
                for r, rn in enumerate(REGIME_NAMES):
                    score_arrays[f"{qtag}_r{r}"] = mres.sorted_scores_by_regime[r]
            print(
                f"  {key:<18}: "
                + " | ".join(
                    f"{rn} n={n} d={'+inf' if not np.isfinite(d) else f'{d:+.6f}'}"
                    for rn, n, d in zip(REGIME_NAMES, mres.n_per_regime, mres.deltas_log)
                )
            )

    # Save full-40 score pools for frozen Test use (gitignored)
    npz_path = REPO / f"data/raw/phase3c_cal_scores_h{horizon_min}.npz"
    np.savez_compressed(npz_path, **score_arrays)

    # 5-fold event-grouped cross-calibration (seed=42, 32 cal storms -> 8 held-out storms)
    folds = make_folds(storm_ids, n_splits=5, seed=seed)
    n = len(valid)
    u_oof = {
        "marginal_q95": np.full(n, np.nan, dtype=np.float64),
        "mondrian_q90": np.full(n, np.nan, dtype=np.float64),
        "mondrian_q95": np.full(n, np.nan, dtype=np.float64),
        "aci_q95_g001": np.full(n, np.nan, dtype=np.float64),
        "aci_q95_g002": np.full(n, np.nan, dtype=np.float64),
        "aci_q95_g005": np.full(n, np.nan, dtype=np.float64),
    }
    aci_stats = {
        gkey: {"alpha_min_obs": 1.0, "alpha_max_obs": 0.0, "n_inf_steps": 0, "n_updates": 0}
        for gkey in ("aci_q95_g001", "aci_q95_g002", "aci_q95_g005")
    }
    fold_records = []
    for fi, val_storms in enumerate(folds):
        val_set = set(val_storms)
        tr_storms = sorted(set(storm_ids) - val_set)
        assert len(tr_storms) == 32 and len(val_storms) == 8 and val_set.isdisjoint(tr_storms)
        tr_mk = np.isin(ev_arr, tr_storms)
        va_mk = np.isin(ev_arr, val_storms)

        # Fit on 32 storms only
        marg95 = fit_split_cqr(y[tr_mk], q95[tr_mk], alpha=0.05, mode="log_space", stride=1, groups=ev_arr[tr_mk])
        mond90 = fit_mondrian_log_cqr(y[tr_mk], q90[tr_mk], q95[tr_mk], alpha=0.10, stride=1, groups=ev_arr[tr_mk], cutoffs=DEFAULT_REGIME_CUTOFFS)
        mond95 = fit_mondrian_log_cqr(y[tr_mk], q95[tr_mk], q95[tr_mk], alpha=0.05, stride=1, groups=ev_arr[tr_mk], cutoffs=DEFAULT_REGIME_CUTOFFS)

        u_oof["marginal_q95"][va_mk] = apply_split_cqr(q95[va_mk], marg95)
        u_oof["mondrian_q90"][va_mk] = apply_mondrian_log_cqr(q90[va_mk], q95[va_mk], mond90)
        u_oof["mondrian_q95"][va_mk] = apply_mondrian_log_cqr(q95[va_mk], q95[va_mk], mond95)

        fold_records.append({
            "fold": fi,
            "val_storms": sorted(val_storms),
            "n_tr_storms": len(tr_storms),
            "n_val_storms": len(val_storms),
            "marg95_delta": round(marg95.delta, 6),
            "mond90_n": list(mond90.n_per_regime),
            "mond90_deltas": [round(d, 6) if np.isfinite(d) else None for d in mond90.deltas_log],
            "mond95_n": list(mond95.n_per_regime),
            "mond95_deltas": [round(d, 6) if np.isfinite(d) else None for d in mond95.deltas_log],
        })

        # Online ACI per held-out storm (alpha resets at each storm start, strict H-step timestamp delay)
        for ev in val_storms:
            emk = ev_arr == ev
            for gval, gkey in ((0.01, "aci_q95_g001"), (0.02, "aci_q95_g002"), (0.05, "aci_q95_g005")):
                ares = run_mondrian_aci_storm(
                    y=y[emk],
                    q_hat=q95[emk],
                    q95_hat=q95[emk],
                    cal=mond95,
                    horizon_min=horizon_min,
                    gamma=gval,
                    alpha_min=0.005,
                    alpha_max=0.30,
                    timestamps=ts_all[emk],
                )
                u_oof[gkey][emk] = ares.u_hat
                st = aci_stats[gkey]
                st["alpha_min_obs"] = min(st["alpha_min_obs"], float(np.min(ares.alpha_trace)))
                st["alpha_max_obs"] = max(st["alpha_max_obs"], float(np.max(ares.alpha_trace)))
                st["n_inf_steps"] += ares.n_inf_steps
                st["n_updates"] += ares.n_updates

    for k, arr in u_oof.items():
        assert not np.any(np.isnan(arr)), f"NaN in cross-cal OOF {k}"

    # Coverage summary table (cross-calibrated!)
    cov_summary = {
        "raw_q90": coverage_breakdown(y, q90, reg_all),
        "raw_q95": coverage_breakdown(y, q95, reg_all),
    }
    for k, arr in u_oof.items():
        cov_summary[f"xcal_{k}"] = coverage_breakdown(y, arr, reg_all)

    print(f"\n--- Cross-Calibrated Coverage (H={horizon_min}, 5-fold event-grouped, seed={seed}) ---")
    for label, d in cov_summary.items():
        print(
            f"  {label:<18} | R0={d['R0_Quiet_pct']:5.2f}% | R1={d['R1_Elevated_pct']:5.2f}% | "
            f"R2={d['R2_Storm_pct']:5.2f}% | marg={d['marginal_pct']:5.2f}% | "
            f"tail(>=2.086)={d['tail_ge_2086_pct']:5.2f}% | n_inf={d['n_inf']}"
        )
    print(f"  ACI diagnostics: {aci_stats}")

    # Cross-calibrated Scoreboard (D_min = 15 min dwell)
    def by_storm(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[ev_arr == s] for s in storm_ids]

    y_s = by_storm(y)
    e_s = by_storm(e_now)
    q50_s = by_storm(q50)
    q95_s = by_storm(q95)
    u_s = {k: by_storm(v) for k, v in u_oof.items()}

    tiers = [
        ("Tier0_splitT_2.086", 2.086),
        ("Tier1_splitF_3.848", 3.848),
        ("Tier2_sensLo_4.300", 4.300),
        ("Tier2_splitF_5.400", 5.400),
        ("Tier1_splitT_6.258", 6.258),
        ("Tier2_splitT_6.900", 6.900),
        ("Tier2_090_splitF_8.800", 8.800),
        ("Tier2_090_splitT_11.100", 11.100),
    ]
    scoreboard: dict[str, list[dict]] = {}
    if horizon_min == 30:
        print(f"\n--- Cross-Calibrated Calibration Scoreboard (H={horizon_min}, D_min=15 min) ---")
    for tname, thr in tiers:
        policies = [
            ("Do Nothing", e_s, float("inf")),
            (f"Naive |E| >= {thr:.3f}", e_s, thr),
            (f"Naive |E| >= {0.5*thr:.3f}", e_s, 0.5 * thr),
            (f"Naive |E| >= {0.25*thr:.3f}", e_s, 0.25 * thr),
            (f"Naive q50 >= {thr:.3f}", q50_s, thr),
            (f"Naive q50 >= {0.5*thr:.3f}", q50_s, 0.5 * thr),
            (f"Naive q50 >= {0.35*thr:.3f}", q50_s, 0.35 * thr),
            ("Raw LGB q95", q95_s, thr),
            ("Marginal LogCQR q95", u_s["marginal_q95"], thr),
            ("Mondrian LogCQR q90", u_s["mondrian_q90"], thr),
            ("Mondrian LogCQR q95", u_s["mondrian_q95"], thr),
            ("Mondrian+ACI q95 (g=0.02)", u_s["aci_q95_g002"], thr),
            ("Mondrian+ACI q95 (g=0.01)", u_s["aci_q95_g001"], thr),
            ("Mondrian+ACI q95 (g=0.05)", u_s["aci_q95_g005"], thr),
        ]
        rows_t = []
        if horizon_min == 30:
            print(f"\n  [{tname} | thr={thr:.3f} V/km]")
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
                    f"FA_ep={em.false_alarm_episodes:>4}/{em.total_alert_episodes:<4} | duty={em.duty_cycle_pct:5.2f}%"
                )
        scoreboard[tname] = rows_t

    return {
        "horizon_min": horizon_min,
        "n_valid_rows": int(len(valid)),
        "n_storms": len(storm_ids),
        "n_tail_ge_2086": tail_n,
        "cutoffs_vkm": list(DEFAULT_REGIME_CUTOFFS),
        "locked_full40": locked,
        "score_pool_npz": f"data/raw/phase3c_cal_scores_h{horizon_min}.npz",
        "score_pool_npz_sha256": sha256_file(npz_path),
        "xcal_seed": seed,
        "xcal_folds": fold_records,
        "coverage_xcal": cov_summary,
        "aci_diagnostics": aci_stats,
        "scoreboard": scoreboard,
    }


def main() -> None:
    cfg = load_config()
    fm = json.loads((REPO / "data/raw/models/frozen_models_manifest.json").read_text(encoding="utf-8"))
    verify_frozen_models(fm)
    feat_cols = fm["feature_columns"]

    res_h30 = evaluate_horizon(cfg, feat_cols, horizon_min=30, seed=42)
    res_h60 = evaluate_horizon(cfg, feat_cols, horizon_min=60, seed=42)

    out_path = REPO / "data/raw/phase3c_locked_offsets.json"
    payload = {
        "protocol_version": "v1.1.3",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration_storms_pass": 40,
        "calibration_range": "2003-2016",
        "h30": res_h30,
        "h60": res_h60,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_sha = sha256_file(out_path)

    # Record artifact SHA-256s in data/raw/MANIFEST.json (preserving all existing keys)
    man_path = REPO / "data/raw/MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["phase3c_artifacts"] = {
        "protocol_version": "v1.1.3",
        "generated_at_utc": payload["generated_at_utc"],
        "files": [
            {
                "file_path": "data/raw/phase3c_locked_offsets.json",
                "sha256": out_sha,
                "bytes": out_path.stat().st_size,
            },
            {
                "file_path": res_h30["score_pool_npz"],
                "sha256": res_h30["score_pool_npz_sha256"],
                "bytes": (REPO / res_h30["score_pool_npz"]).stat().st_size,
            },
            {
                "file_path": res_h60["score_pool_npz"],
                "sha256": res_h60["score_pool_npz_sha256"],
                "bytes": (REPO / res_h60["score_pool_npz"]).stat().st_size,
            },
        ],
    }
    man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved locked offsets: {out_path} (SHA-256: {out_sha})")
    print(f"Updated MANIFEST phase3c_artifacts.")


if __name__ == "__main__":
    main()
