
"""DST0319 SuperMAG OTT completeness report, manifest provenance, and first physics slice.

Reads cached raw OTT JSON (pull with --pull), reports completeness for the padded,
main-phase, and post-onset windows, then runs OTT -> impedance -> GIC -> grid_env
for the unmitigated counterfactual. Does not modify sim/ source modules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solhelm.config import load_config
from solhelm.data import supermag as smg

EVENT_ID = "DST0319"
STATION = "OTT"
PULL_START = "1998-02-16T22:29"  # 2 h lead-in before window_start for the 64-tap FIR
PULL_EXTENT_S = 187260  # through 1998-02-19T02:29Z
FLAGS = "all"
FILL_THRESHOLD = -1.0e30  # not used by SuperMAG JSON, kept for rule symmetry
SUPERMAG_MISSING = 99999.0  # SuperMAG missing-data marker


def load_event() -> dict[str, str]:
    cat = pd.read_csv(REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv")
    row = cat[cat.event_id == EVENT_ID].iloc[0]
    return row.to_dict()


def load_cached() -> tuple[pd.DataFrame, Path]:
    stamp = PULL_START.replace(":", "").replace("-", "")
    path = smg.RAW_DIR / f"{STATION}_{stamp}_{PULL_EXTENT_S}s.json"
    recs = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime([r["tval"] for r in recs], unit="s", utc=True),
            "bn_nez_nt": [r["N"]["nez"] for r in recs],
            "be_nez_nt": [r["E"]["nez"] for r in recs],
            "bn_geo_nt": [r["N"]["geo"] for r in recs],
            "be_geo_nt": [r["E"]["geo"] for r in recs],
        }
    )
    return df, path


def window_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """1-minute labels t with start <= t <= end (SuperMAG samples are minute-stamped)."""
    first = start.ceil("1min")
    last = end.floor("1min")
    return pd.date_range(first, last, freq="1min", tz="UTC")


def completeness(df: pd.DataFrame, grid: pd.DatetimeIndex, cols: tuple[str, str]) -> dict:
    present = df.set_index("timestamp_utc").reindex(grid)
    row_present = present[cols[0]].notna() | present[cols[1]].notna() | df.set_index(
        "timestamp_utc"
    ).index.isin(grid).any() & present.index.isin(df.timestamp_utc)
    out = {"rows": len(grid)}
    for c in cols:
        v = present[c]
        invalid_fill = v.notna() & ((v.abs() >= SUPERMAG_MISSING) | (v <= FILL_THRESHOLD))
        valid = v.notna() & ~invalid_fill
        missing_row = ~present.index.isin(df.timestamp_utc)
        cadence_empty = missing_row
        fill_induced = (~missing_row) & ~valid
        out[c] = {
            "valid": int(valid.sum()),
            "valid_pct": 100.0 * float(valid.mean()),
            "cadence_empty_bins": int(cadence_empty.sum()),
            "fill_induced_nan_bins": int(fill_induced.sum()),
        }
    both = present[list(cols)].notna().all(axis=1) & (
        present[list(cols)].abs() < SUPERMAG_MISSING
    ).all(axis=1)
    out["both_valid"] = int(both.sum())
    out["both_valid_pct"] = 100.0 * float(both.mean())
    return out


def run_completeness(df: pd.DataFrame, ev: dict) -> dict:
    onset = pd.Timestamp(ev["onset_utc"])
    wstart = pd.Timestamp(ev["window_start_utc"])
    wend = pd.Timestamp(ev["window_end_utc"])
    # DST0319: Dst <= -100 nT only in the onset hour, so end_utc == onset_utc.
    end = onset
    windows = {
        "(a) full padded window [window_start, window_end]": (wstart, wend),
        "(b) main phase [onset-6h, end+6h], end==onset": (
            onset - pd.Timedelta(hours=6),
            end + pd.Timedelta(hours=6),
        ),
        "[onset, window_end]": (onset, wend),
    }
    results = {}
    for name, (a, b) in windows.items():
        grid = window_grid(a, b)
        res = completeness(df, grid, ("bn_nez_nt", "be_nez_nt"))
        results[name] = {"start": a.isoformat(), "end": b.isoformat(), **res}
        print(f"--- {name}: [{a}, {b}] rows={res['rows']}")
        for c in ("bn_nez_nt", "be_nez_nt"):
            d = res[c]
            print(
                f"  {c}: valid {d['valid']}/{res['rows']} = {d['valid_pct']:.2f}% | "
                f"cadence_empty_bins={d['cadence_empty_bins']} | "
                f"fill_induced_nan_bins={d['fill_induced_nan_bins']}"
            )
        print(f"  B_N and B_E both valid: {res['both_valid']}/{res['rows']} = {res['both_valid_pct']:.2f}%")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true", help="pull from SuperMAG before reporting")
    args = ap.parse_args()

    if args.pull:
        _, prov = smg.pull_station(STATION, PULL_START, PULL_EXTENT_S, FLAGS)
        prov = {"event_id": EVENT_ID, **prov}
        smg.append_manifest([prov])
        print("pulled:", json.dumps(prov))

    ev = load_event()
    df, path = load_cached()
    print(f"cached file: {path.relative_to(REPO_ROOT).as_posix()} sha256={smg.sha256_file(path)}")
    print(f"records={len(df)} range {df.timestamp_utc.iloc[0]} .. {df.timestamp_utc.iloc[-1]}")
    print(f"event {EVENT_ID}: onset={ev['onset_utc']} min_dst_time={ev['minimum_dst_utc']} "
          f"window=[{ev['window_start_utc']}, {ev['window_end_utc']}]")
    run_completeness(df, ev)


if __name__ == "__main__":
    main()
