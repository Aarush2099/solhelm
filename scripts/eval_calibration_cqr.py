
"""Phase 3B Calibration Evaluation: Split CQR offsets, coverage before/after, and Alert Scoreboard."""
from __future__ import annotations

import json, sys, warnings
from pathlib import Path
import lightgbm as lgb
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from solhelm.config import load_config
from solhelm.models.features import build_storm_feature_frame, get_feature_columns
from solhelm.models.forecaster import DEFAULT_QUANTILES, enforce_monotonic_quantiles
from solhelm.models.conformal import fit_split_cqr, apply_split_cqr
from solhelm.control.alert_controller import evaluate_alert_policy

cfg = load_config()
cal_sum = json.loads((REPO / "data/raw/cal_44_summary.json").read_text(encoding="utf-8"))
man = json.loads((REPO / "data/raw/MANIFEST.json").read_text(encoding="utf-8"))
ott_map = {e["event_id"]: REPO / e["file_path"] for e in man["raw_files"] if e.get("station") == "OTT"}
cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv").set_index("event_id")
fm = json.loads((REPO / "data/raw/models/frozen_models_manifest.json").read_text(encoding="utf-8"))
feat_cols = fm["feature_columns"]

# Strictly verify every storm is in Calibration [2003-01-01, 2017-01-01)
cal_start = pd.Timestamp(cfg["splits"]["calibration"]["onset_start"])
cal_end = pd.Timestamp(cfg["splits"]["calibration"]["onset_before"])
passing = [r for r in cal_sum["rows"] if r["pass"]]
assert len(passing) == 40, len(passing)

frames = []
for r in passing:
    ev = r["event_id"]
    onset = pd.Timestamp(r["onset_utc"])
    assert cal_start <= onset < cal_end, f"Out-of-partition storm {ev} ({onset})"
    l1_df = pd.read_csv(REPO / f"data/raw/cal_1min/{ev}_l1_1min.csv", index_col="timestamp_utc", parse_dates=True)
    recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
    ott_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
        "bn_nez_nt": [x["N"]["nez"] for x in recs],
        "be_nez_nt": [x["E"]["nez"] for x in recs],
    }).set_index("timestamp_utc")
    ws, we = pd.Timestamp(cat.loc[ev, "window_start_utc"]), pd.Timestamp(cat.loc[ev, "window_end_utc"])
    df_ev = build_storm_feature_frame(l1_df, ott_df, cfg=cfg, horizon_min=30, window_start_utc=ws, window_end_utc=we, event_id=ev)
    frames.append(df_ev)

cal_df = pd.concat(frames, axis=0)
valid = cal_df[cal_df["is_valid_row"]].copy()
X_cal = valid[feat_cols].to_numpy(dtype=np.float64)
y_cal = valid["y_max_e_vkm"].to_numpy(dtype=np.float64)
e_now = valid["e_mag_t"].to_numpy(dtype=np.float64)
ev_arr = valid["event_id"].to_numpy()
print(f"CAL_FEATURE_MATRIX (H=30, 40 PASS storms): total={len(cal_df)} | valid={len(valid)} | masked={len(cal_df)-len(valid)} ({100*(len(cal_df)-len(valid))/len(cal_df):.2f}%)")

# Load frozen H=30 LightGBM quantile heads
boosters = {}
for q in DEFAULT_QUANTILES:
    qtag = f"q{int(round(q*100)):02d}"
    boosters[q] = lgb.Booster(model_file=str(REPO / f"data/raw/models/lgbm_train48_h30_{qtag}.txt"))

raw_cols = [np.maximum(np.expm1(boosters[q].predict(X_cal)), 0.0) for q in DEFAULT_QUANTILES]
pred_res = enforce_monotonic_quantiles(np.column_stack(raw_cols), quantiles=DEFAULT_QUANTILES)
q50 = pred_res.preds[:, 1]
q90 = pred_res.preds[:, 2]
q95 = pred_res.preds[:, 3]
print(f"CAL raw crossings before sort: {pred_res.n_rows_crossed}/{pred_res.n_rows} ({pred_res.pct_rows_crossed:.2f}%) | {pred_res.pair_crossings}")

# 1. Split CQR offsets & coverage before/after
tail_mask = y_cal >= 2.086
print(f"CAL tail (Y>=2.086 V/km): {int(np.sum(tail_mask))} valid rows across {valid.loc[tail_mask, 'event_id'].nunique()} storms")

cqr_table = {}
print("\n=== SPLIT CQR OFFSETS & EMPIRICAL COVERAGE (CALIBRATION, H=30) ===")
for alpha, q_raw, qlabel in ((0.10, q90, "q90"), (0.05, q95, "q95")):
    raw_marg = 100.0 * float(np.mean(y_cal <= q_raw))
    raw_tail = 100.0 * float(np.mean(y_cal[tail_mask] <= q_raw[tail_mask]))
    print(f"  Uncalibrated {qlabel} (target {100*(1-alpha):.0f}%): marginal={raw_marg:.2f}% | tail(Y>=2.086)={raw_tail:.2f}%")
    for mode in ("additive", "log_space"):
        for stride in (1, 30):
            cal_res = fit_split_cqr(y_cal, q_raw, alpha=alpha, mode=mode, stride=stride, groups=ev_arr)
            u_hat = apply_split_cqr(q_raw, cal_res)
            marg = 100.0 * float(np.mean(y_cal <= u_hat))
            tail = 100.0 * float(np.mean(y_cal[tail_mask] <= u_hat[tail_mask]))
            key = f"{mode}_a{int(round(alpha*100)):02d}_s{stride}"
            cqr_table[key] = {
                "mode": mode, "alpha": alpha, "stride": stride, "n_cal": cal_res.n_cal_points,
                "delta": round(cal_res.delta, 6), "marginal_cov_pct": round(marg, 2), "tail_cov_pct": round(tail, 2),
                "raw_marginal_pct": round(raw_marg, 2), "raw_tail_pct": round(raw_tail, 2),
            }
            print(f"    {mode:<9} alpha={alpha:.2f} stride={stride:>2} (n={cal_res.n_cal_points:>6}): delta={cal_res.delta:+.6f} | marginal={marg:.2f}% | tail={tail:.2f}%")

# Group arrays by storm for causal dwell scoreboard (D_min = 15 min)
storm_ids = [r["event_id"] for r in passing]
def by_storm(arr):
    return [arr[ev_arr == s] for s in storm_ids]

y_s = by_storm(y_cal)
e_s = by_storm(e_now)
q50_s = by_storm(q50)
q90_s = by_storm(q90)
q95_s = by_storm(q95)

# Calibrated U_hat (stride=1 primary)
u_add_90 = by_storm(apply_split_cqr(q90, fit_split_cqr(y_cal, q90, 0.10, "additive", 1, ev_arr)))
u_add_95 = by_storm(apply_split_cqr(q95, fit_split_cqr(y_cal, q95, 0.05, "additive", 1, ev_arr)))
u_log_90 = by_storm(apply_split_cqr(q90, fit_split_cqr(y_cal, q90, 0.10, "log_space", 1, ev_arr)))
u_log_95 = by_storm(apply_split_cqr(q95, fit_split_cqr(y_cal, q95, 0.05, "log_space", 1, ev_arr)))

# Tiers to score (k_ref = 0.92 + sensitivity bracket [4.3, 9.6] V/km)
tiers = [
    ("Tier0_splitT_2.086", 2.086),
    ("Tier1_splitF_3.848", 3.848),
    ("Tier2_sensLo_4.300", 4.300),
    ("Tier2_splitF_5.400", 5.400),
    ("Tier1_splitT_6.258", 6.258),
    ("Tier2_splitT_6.900", 6.900),
]

scoreboard = {}
print("\n=== CALIBRATION SCOREBOARD (D_min=15 min dwell) ===")
for tname, thr in tiers:
    print(f"\n--- {tname} (threshold = {thr:.3f} V/km) ---")
    rows_t = []
    policies = [
        ("Do Nothing", e_s, float("inf")),
        (f"Naive |E(t)| >= {thr:.3f}", e_s, thr),
        (f"Naive |E(t)| >= {0.5*thr:.3f}", e_s, 0.5 * thr),
        (f"Naive |E(t)| >= {0.25*thr:.3f}", e_s, 0.25 * thr),
        (f"Naive q50 >= {thr:.3f}", q50_s, thr),
        (f"Naive q50 >= {0.5*thr:.3f}", q50_s, 0.5 * thr),
        (f"Naive q50 >= {0.35*thr:.3f}", q50_s, 0.35 * thr),
        ("Uncal LGB q90", q90_s, thr),
        ("Uncal LGB q95", q95_s, thr),
        ("Additive CQR q90 (a=0.10)", u_add_90, thr),
        ("Additive CQR q95 (a=0.05)", u_add_95, thr),
        ("LogSpace CQR q90 (a=0.10)", u_log_90, thr),
        ("LogSpace CQR q95 (a=0.05)", u_log_95, thr),
    ]
    for pname, sig, cut in policies:
        em = evaluate_alert_policy(sig, y_s, signal_cutoff=cut, tier_threshold_vkm=thr, d_min=15)
        rows_t.append({
            "policy": pname,
            "miss_ep": em.missed_crossing_episodes, "tot_cross_ep": em.total_crossing_episodes,
            "miss_min": em.missed_crossing_minutes, "tot_cross_min": em.total_crossing_minutes,
            "fa_ep": em.false_alarm_episodes, "tot_alert_ep": em.total_alert_episodes,
            "duty_pct": round(em.duty_cycle_pct, 2),
        })
        print(f"  {pname:<27} | miss_ep={em.missed_crossing_episodes:>2}/{em.total_crossing_episodes:<2} | miss_min={em.missed_crossing_minutes:>4}/{em.total_crossing_minutes:<4} | FA_ep={em.false_alarm_episodes:>4}/{em.total_alert_episodes:<4} | duty={em.duty_cycle_pct:5.2f}%")
    scoreboard[tname] = rows_t

(REPO / "data/raw/cal_cqr_scoreboard.json").write_text(json.dumps({
    "cqr": cqr_table,
    "scoreboard": scoreboard,
}, indent=2) + "\n", encoding="utf-8")
