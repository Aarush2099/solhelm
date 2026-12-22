
"""Master 54-storm ACE-era training completeness, causal resampling, and OTT -> |E(t)| analysis."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solhelm.config import load_config
from solhelm.data.supermag import mask_supermag_sentinels
from solhelm.sim.impedance import b_to_e_causal

FILL = -1.0e30
P_DYN_COEFF = 1.6726e-6


def grid_between(a: pd.Timestamp, b: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(a.ceil("1min"), b.floor("1min"), freq="1min", tz="UTC")


def resample_mfi_flagged(path: Path, grid: pd.DatetimeIndex):
    df = pd.read_csv(path, header=None, names=["ts", "bx", "by", "bz", "q"])
    df["t"] = pd.to_datetime(df["ts"], utc=True)
    lab = df["t"].dt.ceil("1min")  # right-closed (t-60s, t]
    present = pd.Series(1, index=lab).groupby(level=0).sum().reindex(grid, fill_value=0)

    q_bad = df["q"] != 0
    out_vals = {}
    out_flags = {}
    for col in ("bx", "by", "bz"):
        v = df[col]
        fill_bad = v <= FILL
        valid0 = ~fill_bad
        valid1 = valid0 & ~q_bad
        # mean of valid1 per bin
        clean = v.where(valid1, np.nan)
        mean_s = pd.Series(clean.values, index=lab).groupby(level=0).mean().reindex(grid)
        nv0 = pd.Series(valid0.astype(int).values, index=lab).groupby(level=0).sum().reindex(grid, fill_value=0)
        nv1 = pd.Series(valid1.astype(int).values, index=lab).groupby(level=0).sum().reindex(grid, fill_value=0)
        out_vals[col] = mean_s
        out_flags[col] = (present, nv0, nv1)
    return pd.DataFrame(out_vals, index=grid), out_flags


def resample_swe(path: Path, grid: pd.DatetimeIndex):
    df = pd.read_csv(path, header=None, names=["ts", "np", "vp"])
    df["t"] = pd.to_datetime(df["ts"], utc=True)
    lab = df["t"].dt.ceil("1min")  # right-closed (t-60s, t]
    present = pd.Series(1, index=lab).groupby(level=0).sum().reindex(grid, fill_value=0)

    out_vals = {}
    out_flags = {}
    for col in ("np", "vp"):
        v = df[col]
        bad = (v <= FILL) | (v <= 0.0)
        valid = ~bad
        clean = v.where(valid, np.nan)
        mean_s = pd.Series(clean.values, index=lab).groupby(level=0).mean().reindex(grid)
        nv = pd.Series(valid.astype(int).values, index=lab).groupby(level=0).sum().reindex(grid, fill_value=0)
        out_vals[col] = mean_s
        out_flags[col] = (present, nv, nv)
    return pd.DataFrame(out_vals, index=grid), out_flags


def bin_stats(present, nv0, nv1, sel):
    p = present[sel]
    n0 = nv0[sel]
    n1 = nv1[sel]
    n = int(sel.sum())
    masked0 = n0 == 0
    masked1 = n1 == 0
    valid = int((~masked1).sum())
    cad = int((masked1 & (p == 0)).sum())
    fill_ind = int((masked0 & (p > 0)).sum())
    flag_ind = int((masked1 & ~masked0).sum())
    return {
        "bins": n,
        "valid": valid,
        "valid_pct": 100.0 * valid / n if n else 0.0,
        "cadence_empty": cad,
        "fill_induced": fill_ind,
        "flag_induced": flag_ind,
    }


def main() -> None:
    cfg = load_config()
    sigma = float(cfg["impedance"]["earth_conductivity_S_per_m"])
    print(f"Config locked: grid={cfg['grid']['network_name']} | sigma={sigma:g} S/m | k_ref={cfg['grid']['k_ref_500kv']}")

    cat = pd.read_csv(REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv")
    o = pd.to_datetime(cat.onset_utc, utc=True)
    sub = cat[(o >= pd.Timestamp("1998-01-01", tz="UTC")) & (o < pd.Timestamp("2003-01-01", tz="UTC"))].copy()
    assert len(sub) == 54, f"Expected 54 storms, got {len(sub)}"

    dst = pd.read_csv(REPO_ROOT / "data" / "catalog" / "dst_hourly_with_quality.csv")
    dst["t"] = pd.to_datetime(dst.timestamp_utc, utc=True)

    manifest = json.loads((REPO_ROOT / "data" / "raw" / "MANIFEST.json").read_text(encoding="utf-8"))
    ott_map = {}
    swe_map = {}
    qflag_map = {}
    for e in manifest["raw_files"]:
        ev = e.get("event_id")
        if e.get("station") == "OTT":
            ott_map[ev] = REPO_ROOT / e["file_path"]
        elif e.get("dataset_id") == "AC_H0_SWE":
            swe_map[ev] = REPO_ROOT / e["file_path"]
        elif e.get("dataset_id") == "AC_H0_MFI" and "qflag" in e.get("file_path", ""):
            qflag_map[ev] = REPO_ROOT / e["file_path"]

    out_1min_dir = REPO_ROOT / "data" / "raw" / "ace_1min"
    out_1min_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in sub.itertuples(index=False):
        ev = r.event_id
        onset = pd.Timestamp(r.onset_utc)
        wstart = pd.Timestamp(r.window_start_utc)
        wend = pd.Timestamp(r.window_end_utc)
        seg = dst[(dst.t >= onset) & (dst.t <= wend) & (dst.dst_nT <= -100)]
        end = onset
        for t in seg.t:
            if t - end < pd.Timedelta(hours=24):
                end = t

        full_grid = grid_between(wstart, wend)
        core_grid = grid_between(onset - pd.Timedelta(hours=6), end)
        main_grid = grid_between(onset - pd.Timedelta(hours=6), end + pd.Timedelta(hours=6))

        mfi_df, mfi_flags = resample_mfi_flagged(qflag_map[ev], full_grid)
        swe_df, swe_flags = resample_swe(swe_map[ev], full_grid)
        ace_1m = pd.concat([mfi_df, swe_df], axis=1)
        ace_1m.columns = ["bx_gsm", "by_gsm", "bz_gsm", "np_cm3", "v_sw_kms"]
        ace_1m["p_dyn_npa"] = P_DYN_COEFF * ace_1m["np_cm3"] * (ace_1m["v_sw_kms"] ** 2)
        ace_1m.index.name = "timestamp_utc"
        ace_1m.to_csv(out_1min_dir / f"{ev}_ace_1min.csv")

        core_sel = full_grid.isin(core_grid)
        bz_st = bin_stats(*mfi_flags["bz"], core_sel)
        vp_st = bin_stats(*swe_flags["vp"], core_sel)
        np_st = bin_stats(*swe_flags["np"], core_sel)

        # OTT completeness
        recs = json.loads(ott_map[ev].read_text(encoding="utf-8"))
        ott_df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime([x["tval"] for x in recs], unit="s", utc=True),
            "bn_nez_nt": [x["N"]["nez"] for x in recs],
            "be_nez_nt": [x["E"]["nez"] for x in recs],
        }).drop_duplicates(subset=["timestamp_utc"]).sort_values("timestamp_utc").set_index("timestamp_utc")

        def ott_comp(g: pd.DatetimeIndex):
            p = ott_df.reindex(g)
            bn_m, be_m = mask_supermag_sentinels(
                p["bn_nez_nt"].to_numpy(dtype=float),
                p["be_nez_nt"].to_numpy(dtype=float),
            )
            valid = np.isfinite(bn_m) & np.isfinite(be_m)
            return 100.0 * float(valid.mean()), int(valid.sum()), len(g)

        ott_full_pct, ott_full_v, ott_full_n = ott_comp(full_grid)
        ott_main_pct, ott_main_v, ott_main_n = ott_comp(main_grid)

        reasons = []
        if bz_st["valid_pct"] < 90.0:
            reasons.append(f"B_z={bz_st['valid_pct']:.2f}%<90%")
        if vp_st["valid_pct"] < 85.0:
            reasons.append(f"v_sw={vp_st['valid_pct']:.2f}%<85%")
        if ott_full_pct < 90.0:
            reasons.append(f"OTT_full={ott_full_pct:.2f}%<90%")
        l1_pass = len(reasons) == 0

        # Compute |E(t)| for passing storms (using strict 1-min grid from pull_start to wend, no interpolation)
        e_stats = None
        if l1_pass:
            t0_pull = min(ott_df.index.min(), full_grid[0])
            t1_pull = max(ott_df.index.max(), full_grid[-1])
            e_grid = pd.date_range(t0_pull, t1_pull, freq="1min", tz="UTC")
            p_ott = ott_df.reindex(e_grid)
            bn, be = mask_supermag_sentinels(
                p_ott["bn_nez_nt"].to_numpy(dtype=float),
                p_ott["be_nez_nt"].to_numpy(dtype=float),
            )
            e_n, e_e = b_to_e_causal(bn, be, cfg)
            e_mag = np.hypot(e_n, e_e)
            sel_full = e_grid.isin(full_grid)
            em_full = e_mag[sel_full]
            ts_full = e_grid[sel_full]
            valid_e = ~np.isnan(em_full)
            em_v = em_full[valid_e]
            ts_v = ts_full[valid_e]
            imax = int(np.argmax(em_v)) if len(em_v) else -1
            e_stats = {
                "valid_e_bins": int(valid_e.sum()),
                "nan_e_bins": int((~valid_e).sum()),
                "min": float(np.min(em_v)) if len(em_v) else float("nan"),
                "p50": float(np.percentile(em_v, 50)) if len(em_v) else float("nan"),
                "p95": float(np.percentile(em_v, 95)) if len(em_v) else float("nan"),
                "p99": float(np.percentile(em_v, 99)) if len(em_v) else float("nan"),
                "max": float(np.max(em_v)) if len(em_v) else float("nan"),
                "max_time_utc": ts_v[imax].strftime("%Y-%m-%dT%H:%M:%SZ") if imax >= 0 else None,
                "min_ge_2_0": int(np.sum(em_v >= 2.0)),
                "min_ge_4_0": int(np.sum(em_v >= 4.0)),
                "min_ge_6_9": int(np.sum(em_v >= 6.9)),
                "min_ge_11_1": int(np.sum(em_v >= 11.1)),
            }

        rows.append({
            "event_id": ev,
            "onset_utc": r.onset_utc,
            "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "minimum_dst_nT": int(r.minimum_dst_nT),
            "core_bins": bz_st["bins"],
            "bz_pct": round(bz_st["valid_pct"], 2),
            "bz_cad": bz_st["cadence_empty"],
            "bz_fill": bz_st["fill_induced"],
            "bz_flag": bz_st["flag_induced"],
            "vsw_pct": round(vp_st["valid_pct"], 2),
            "vsw_cad": vp_st["cadence_empty"],
            "vsw_fill": vp_st["fill_induced"],
            "np_pct": round(np_st["valid_pct"], 2),
            "ott_full_pct": round(ott_full_pct, 2),
            "ott_main_pct": round(ott_main_pct, 2),
            "pass": l1_pass,
            "exclusion_reason": "; ".join(reasons) if reasons else "",
            "e_stats": e_stats,
        })

    out_path = REPO_ROOT / "data" / "raw" / "batch_54_summary.json"
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    passed = [x for x in rows if x["pass"]]
    failed = [x for x in rows if not x["pass"]]
    print(f"\nSUMMARY: total={len(rows)} | PASS={len(passed)} | FAIL={len(failed)}")
    print(f"Any flag_induced > 0 in core across all 54: {sum(x['bz_flag'] for x in rows)}")
    print(f"Any OTT < 100% among passing storms: {[(x['event_id'], x['ott_full_pct'], x['ott_main_pct']) for x in passed if x['ott_full_pct'] < 100.0 or x['ott_main_pct'] < 100.0]}")
    print(f"Any OTT < 100% among failed storms: {[(x['event_id'], x['ott_full_pct'], x['ott_main_pct']) for x in failed if x['ott_full_pct'] < 100.0 or x['ott_main_pct'] < 100.0]}")

    tot_69 = sum(x["e_stats"]["min_ge_6_9"] for x in passed)
    tot_111 = sum(x["e_stats"]["min_ge_11_1"] for x in passed)
    print(f"\nACROSS ALL {len(passed)} PASSING STORMS (padded windows):")
    print(f"  total minutes |E| >= 6.9 V/km (0.92 central): {tot_69}")
    print(f"  total minutes |E| >= 11.1 V/km (0.90 central): {tot_111}")

    top5 = sorted(passed, key=lambda x: x["e_stats"]["max"], reverse=True)[:5]
    print("\nTOP 5 PASSING STORMS BY PEAK |E|:")
    for x in top5:
        e = x["e_stats"]
        print(f"  {x['event_id']} | minDst={x['minimum_dst_nT']} nT | peak |E|={e['max']:.4f} V/km at {e['max_time_utc']} | >=6.9: {e['min_ge_6_9']}m | >=11.1: {e['min_ge_11_1']}m")

    ge4 = [x for x in passed if x["e_stats"]["max"] >= 4.0]
    lt4 = [x for x in passed if x["e_stats"]["max"] < 4.0]
    print(f"\nPANDAPOWER GATE (max |E| >= 4.0 V/km): {len(ge4)} storms to sweep, {len(lt4)} skipped-by-threshold")
    print("  TO SWEEP:", [(x["event_id"], round(x["e_stats"]["max"], 3)) for x in ge4])

    print("\nMASTER 54-STORM TABLE:")
    print(f"{'ID':<8} {'Onset':<20} {'Dst':>5} {'Core':>5} {'Bz%':>6} {'vsw%':>6} {'vCad':>5} {'vFil':>5} {'OTTf%':>6} {'OTTm%':>6} {'Pass':<4} {'Max|E|':>7} {'Reason'}")
    for x in rows:
        mx = f"{x['e_stats']['max']:.3f}" if x["e_stats"] else "-"
        print(f"{x['event_id']:<8} {x['onset_utc']:<20} {x['minimum_dst_nT']:>5} {x['core_bins']:>5} {x['bz_pct']:>6.2f} {x['vsw_pct']:>6.2f} {x['vsw_cad']:>5} {x['vsw_fill']:>5} {x['ott_full_pct']:>6.2f} {x['ott_main_pct']:>6.2f} {'PASS' if x['pass'] else 'FAIL':<4} {mx:>7} {x['exclusion_reason']}")


if __name__ == "__main__":
    main()
