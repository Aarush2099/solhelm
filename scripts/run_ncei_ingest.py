"""Phase 7A Step 2: Ingest NCEI DSCOVR f1m/m1m for Bridge (DST0417-0430) & Secondary (DST0431-0444).

Also runs metadata-ONLY existence check for Holdout DST0445-DST0447 (zero file contents downloaded).
Asserts programmatically that EVERY Bridge and Secondary download UTC timestamp is strictly
greater than PREREG_v1.2.0.md's GitHub push UTC timestamp.
"""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solhelm.ingest_ncei import (
    FC_1M_PREFIX,
    MAG_1M_PREFIX,
    NCEI_BASE_URL,
    USER_AGENT,
    check_holdout_existence,
    dates_for_window,
    merge_ncei_storm_1min,
    parse_ncei_f1m,
    parse_ncei_m1m,
    s3_list_keys,
    sha256_bytes,
)

MANIFEST_NCEI = REPO / "data/raw/ncei/MANIFEST_ncei.json"
RAW_NCEI_DIR = REPO / "data/raw/ncei/daily"
OUT_1MIN_DIR = REPO / "data/raw/ncei/storm_1min"
PREREG_COMMIT = "c8612db7769320b5092c0580b488ff510b5266ef"
PREREG_PUSHED_UTC = "2026-12-23T21:33:23Z"
SEALED_HOLDOUT = {"DST0445", "DST0446", "DST0447"}


def _download_one(kind: str, key: str, out_dir: Path) -> dict:
    assert not any(h in key for h in ("202601", "202603", "202607")), f"Refusing holdout key: {key}"
    fname = key.split("/")[-1]
    url = f"{NCEI_BASE_URL}/{key}"
    out_gz = out_dir / fname
    if out_gz.exists():
        raw = out_gz.read_bytes()
        dl_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        out_gz.write_bytes(raw)
        dl_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "kind": kind,
        "key": key,
        "file_path": out_gz.relative_to(REPO).as_posix(),
        "file_name": fname,
        "url": url,
        "downloaded_at_utc": dl_utc,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }


def main() -> None:
    RAW_NCEI_DIR.mkdir(parents=True, exist_ok=True)
    OUT_1MIN_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST_NCEI.read_text(encoding="utf-8"))
    man["prereg_commit_sha"] = PREREG_COMMIT
    man["prereg_pushed_utc"] = PREREG_PUSHED_UTC
    prereg_ts = pd.Timestamp(PREREG_PUSHED_UTC)

    cat = pd.read_csv(REPO / "data/catalog/events_dst_le_m100.csv")
    bridge_df = cat[(cat.event_id >= "DST0417") & (cat.event_id <= "DST0430")].sort_values("event_id")
    sec_df = cat[(cat.event_id >= "DST0431") & (cat.event_id <= "DST0444")].sort_values("event_id")
    hold_df = cat[cat.event_id.isin(SEALED_HOLDOUT)].sort_values("event_id")

    # Collect unique (kind, ymd) needed for Bridge + Secondary
    day_to_events: dict[str, list[tuple[str, str]]] = {}
    months_needed: set[tuple[str, str]] = set()
    for part, df_p in (("bridge", bridge_df), ("secondary", sec_df)):
        for _, r in df_p.iterrows():
            ev = str(r["event_id"])
            assert ev not in SEALED_HOLDOUT
            for ymd in dates_for_window(r["window_start_utc"], r["window_end_utc"]):
                day_to_events.setdefault(ymd, []).append((part, ev))
                months_needed.add((ymd[:4], ymd[4:6]))

    # List S3 month directories once
    print(f"Listing {len(months_needed)} YYYY/MM directories on NCEI...", flush=True)
    f1m_by_day: dict[str, str] = {}
    m1m_by_day: dict[str, str] = {}
    for yyyy, mm in sorted(months_needed):
        for kind, prefix, target in (("f1m", FC_1M_PREFIX, f1m_by_day), ("m1m", MAG_1M_PREFIX, m1m_by_day)):
            _, keys = s3_list_keys(f"{prefix}{yyyy}/{mm}/", delimiter="")
            for k in sorted(keys):
                if not k.endswith(".nc.gz"):
                    continue
                fname = k.split("/")[-1]
                # pattern: oe_{f1m|m1m}_dscovr_sYYYYMMDD...
                if f"_{kind}_dscovr_s" in fname:
                    ymd = fname.split(f"_{kind}_dscovr_s")[1][:8]
                    target[ymd] = k  # lexicographically latest p* revision wins

    # Download unique daily files in parallel
    tasks = []
    missing_days = []
    for ymd in sorted(day_to_events):
        if ymd in f1m_by_day:
            tasks.append(("f1m", ymd, f1m_by_day[ymd]))
        else:
            missing_days.append(("f1m", ymd))
        if ymd in m1m_by_day:
            tasks.append(("m1m", ymd, m1m_by_day[ymd]))
        else:
            missing_days.append(("m1m", ymd))

    print(f"Downloading {len(tasks)} daily NCEI files ({len(missing_days)} missing day-product entries)...", flush=True)
    downloaded_by_kind_day: dict[tuple[str, str], dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_download_one, kind, key, RAW_NCEI_DIR): (kind, ymd) for kind, ymd, key in tasks}
        for fut in as_completed(futs):
            kind, ymd = futs[fut]
            rec = fut.result()
            dl_ts = pd.Timestamp(rec["downloaded_at_utc"])
            assert dl_ts > prereg_ts, f"ORDERING VIOLATION: {rec['file_name']} downloaded at {dl_ts} <= prereg {prereg_ts}"
            rec["ymd"] = ymd
            rec["events"] = [ev for _, ev in day_to_events[ymd]]
            downloaded_by_kind_day[(kind, ymd)] = rec

    bridge_files = []
    secondary_files = []
    for (kind, ymd), rec in sorted(downloaded_by_kind_day.items()):
        parts = {p for p, _ in day_to_events[ymd]}
        if "bridge" in parts:
            bridge_files.append(rec)
        if "secondary" in parts:
            secondary_files.append(rec)

    # Merge each storm onto its exact 1-min UTC grid (with +1 min causal shift!)
    print("Building causally shifted (+1 min) 1-min storm CSVs...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for part, df_p in (("bridge", bridge_df), ("secondary", sec_df)):
            for _, r in df_p.iterrows():
                ev = str(r["event_id"])
                days = dates_for_window(r["window_start_utc"], r["window_end_utc"])
                m_dfs, f_dfs = [], []
                for ymd in days:
                    if ("m1m", ymd) in downloaded_by_kind_day:
                        gz_p = REPO / downloaded_by_kind_day[("m1m", ymd)]["file_path"]
                        nc_p = td_p / gz_p.name[:-3]
                        nc_p.write_bytes(gzip.decompress(gz_p.read_bytes()))
                        m_dfs.append(parse_ncei_m1m(nc_p, apply_causal_shift=True))
                        nc_p.unlink()
                    if ("f1m", ymd) in downloaded_by_kind_day:
                        gz_p = REPO / downloaded_by_kind_day[("f1m", ymd)]["file_path"]
                        nc_p = td_p / gz_p.name[:-3]
                        nc_p.write_bytes(gzip.decompress(gz_p.read_bytes()))
                        f_dfs.append(parse_ncei_f1m(nc_p, apply_causal_shift=True))
                        nc_p.unlink()
                merged = merge_ncei_storm_1min(m_dfs, f_dfs, pd.Timestamp(r["window_start_utc"]), pd.Timestamp(r["window_end_utc"]))
                out_csv = OUT_1MIN_DIR / f"{ev}_ncei_1min.csv"
                merged.to_csv(out_csv)

                # Print quick completeness summary for Secondary storms
                ws_t = pd.Timestamp(r["onset_utc"]) - pd.Timedelta(hours=6)
                we_t = pd.Timestamp(r["window_end_utc"]) - pd.Timedelta(hours=24)
                core = merged[(merged.index >= ws_t) & (merged.index <= we_t)]
                bz_pct = 100.0 * core["bz_gsm"].notna().mean() if len(core) else 0.0
                v_pct = 100.0 * core["v_sw_kms"].notna().mean() if len(core) else 0.0
                np_pct = 100.0 * core["np_cm3"].notna().mean() if len(core) else 0.0
                print(f"  [{part:9s}] {ev} (Dst={int(r['minimum_dst_nT']):4d}): core n={len(core):4d} | Bz={bz_pct:5.1f}% | Vsw={v_pct:5.1f}% | Np={np_pct:5.1f}%", flush=True)

    if missing_days:
        print("\nMISSING NCEI DAILY FILES:", missing_days, flush=True)

    # Holdout existence check ONLY (zero file contents downloaded!)
    print("\nRunning metadata-ONLY existence check for Holdout DST0445-DST0447...", flush=True)
    hold_rows = hold_df[["event_id", "window_start_utc", "window_end_utc"]].to_dict(orient="records")
    hold_res = check_holdout_existence(hold_rows)
    for ev, info in hold_res["events"].items():
        print(
            f"  HOLDOUT {ev}: DSCOVR f1m={info['dscovr_f1m_days_present']}/{info['dscovr_days_total']} "
            f"m1m={info['dscovr_m1m_days_present']}/{info['dscovr_days_total']} | "
            f"SOLAR-1 SWIPS={info['solar1_swips_days_present']}/{info['dscovr_days_total']} "
            f"MAG={info['solar1_mag_days_present']}/{info['dscovr_days_total']}",
            flush=True,
        )

    man["bridge_files"] = bridge_files
    man["secondary_files"] = secondary_files
    man["missing_daily_products"] = [{"kind": k, "ymd": d} for k, d in missing_days]
    man["holdout_existence_check"] = hold_res
    MANIFEST_NCEI.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved {len(bridge_files)} bridge + {len(secondary_files)} secondary file records to {MANIFEST_NCEI}", flush=True)


if __name__ == "__main__":
    main()
