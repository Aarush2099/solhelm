"""Reproducibly build events_dst_le_m100.csv and build_manifest.json from hourly Dst."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "catalog" / "dst_hourly_with_quality.csv"
DEFAULT_EVENTS_OUT = REPO_ROOT / "data" / "catalog" / "events_dst_le_m100.csv"
DEFAULT_MANIFEST_OUT = REPO_ROOT / "data" / "catalog" / "build_manifest.json"

DST_THRESHOLD_NT = -100
MERGE_GAP_HOURS = 24
PAD_HOURS = 24
PROVISIONAL_MONTHS = 12


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _fmt_iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_events(dst_df: pd.DataFrame, retrieval_ts: pd.Timestamp) -> pd.DataFrame:
    """Apply docs/STORM_PROTOCOL.md §2 exactly to an hourly Dst DataFrame."""
    ts = pd.to_datetime(dst_df["timestamp_utc"], utc=True)
    dst = dst_df["dst_nT"].to_numpy()

    # Contiguous periods where Dst <= -100 nT
    mask = dst <= DST_THRESHOLD_NT
    periods: list[tuple[int, int]] = []
    in_period = False
    start_idx = 0
    for idx, is_storm in enumerate(mask):
        if is_storm and not in_period:
            in_period = True
            start_idx = idx
        elif (not is_storm) and in_period:
            in_period = False
            periods.append((start_idx, idx - 1))
    if in_period:
        periods.append((start_idx, len(mask) - 1))

    if not periods:
        return pd.DataFrame(
            columns=[
                "event_id",
                "onset_utc",
                "minimum_dst_utc",
                "minimum_dst_nT",
                "window_start_utc",
                "window_end_utc",
                "provisional",
            ]
        )

    # Merge periods separated by strictly less than 24 h
    merge_gap = pd.Timedelta(hours=MERGE_GAP_HOURS)
    groups: list[list[tuple[int, int]]] = [[periods[0]]]
    for period in periods[1:]:
        prev_end_ts = ts.iloc[groups[-1][-1][1]]
        next_start_ts = ts.iloc[period[0]]
        if (next_start_ts - prev_end_ts) < merge_gap:
            groups[-1].append(period)
        else:
            groups.append([period])

    # Build padded windows (±24 h)
    pad = pd.Timedelta(hours=PAD_HOURS)
    win_starts = [ts.iloc[g[0][0]] - pad for g in groups]
    win_ends = [ts.iloc[g[-1][1]] + pad for g in groups]

    # Exact midpoint rule for overlapping adjacent padded windows;
    # for odd-minute overlaps, floor down to the earlier minute.
    for i in range(len(groups) - 1):
        if win_ends[i] > win_starts[i + 1]:
            overlap_minutes = int((win_ends[i] - win_starts[i + 1]).total_seconds() // 60)
            mid = win_starts[i + 1] + pd.Timedelta(minutes=overlap_minutes // 2)
            event_end_i = ts.iloc[groups[i][-1][1]]
            event_onset_next = ts.iloc[groups[i + 1][0][0]]
            if mid < event_end_i or mid > event_onset_next:
                raise RuntimeError(
                    f"Midpoint boundary {mid} violates core event period between "
                    f"DST{i + 1:04d} and DST{i + 2:04d}"
                )
            win_ends[i] = mid
            win_starts[i + 1] = mid

    # Single holdout / provisional rule: onset >= retrieval_ts - 12 months
    provisional_cutoff = retrieval_ts - pd.DateOffset(months=PROVISIONAL_MONTHS)

    rows: list[dict[str, object]] = []
    for i, group in enumerate(groups):
        s_idx = group[0][0]
        e_idx = group[-1][1]
        sub_dst = dst[s_idx : e_idx + 1]
        min_idx = s_idx + int(sub_dst.argmin())
        onset_ts = ts.iloc[s_idx]
        rows.append(
            {
                "event_id": f"DST{i + 1:04d}",
                "onset_utc": _fmt_iso(onset_ts),
                "minimum_dst_utc": _fmt_iso(ts.iloc[min_idx]),
                "minimum_dst_nT": int(dst[min_idx]),
                "window_start_utc": _fmt_iso(win_starts[i]),
                "window_end_utc": _fmt_iso(win_ends[i]),
                "provisional": "yes" if onset_ts >= provisional_cutoff else "no",
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Solhelm Dst storm catalog CSV and manifest.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input hourly Dst CSV path.")
    parser.add_argument(
        "--retrieval-timestamp",
        required=True,
        help="ISO-8601 UTC retrieval timestamp (e.g. 2026-12-21T19:18:05Z).",
    )
    parser.add_argument("--events-out", type=Path, default=DEFAULT_EVENTS_OUT, help="Output events CSV path.")
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT, help="Output manifest JSON path.")
    args = parser.parse_args()

    retrieval_ts = pd.Timestamp(args.retrieval_timestamp)
    if retrieval_ts.tzinfo is None:
        retrieval_ts = retrieval_ts.tz_localize("UTC")
    else:
        retrieval_ts = retrieval_ts.tz_convert("UTC")

    input_path = args.input.resolve()
    dst_df = pd.read_csv(input_path)
    events_df = build_events(dst_df, retrieval_ts)

    args.events_out.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_csv(args.events_out, index=False, lineterminator="\n")

    manifest = {
        "input_path": str(args.input),
        "input_sha256": _sha256_file(input_path),
        "retrieval_timestamp_utc": retrieval_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provisional_cutoff_utc": (retrieval_ts - pd.DateOffset(months=PROVISIONAL_MONTHS)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "script_git_commit": _git_commit_hash(),
        "event_count": int(len(events_df)),
        "output_path": str(args.events_out),
        "output_sha256": _sha256_file(args.events_out.resolve()),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
