"""Read-only audit of historical folds. Exit 1 for any gap below 72 hours."""

import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
sys.path.insert(0, str(ROOT / "src"))

from solhelm.models.forecaster import group_kfold_splits


def audit(label, windows, assignments):
    ids = sorted(assignments, key=lambda sid: windows[sid][0])
    gaps = [(windows[b][0] - windows[a][1], a, b)
            for i, a in enumerate(ids) for b in ids[i + 1:]
            if assignments[a] != assignments[b]]
    violations = 0
    for gap, a, b in gaps:
        if gap < timedelta(hours=72):
            print(f"  {a} / {b}: {gap.total_seconds()/3600:g} h")
            violations += 1
    print(f"{label}: {violations} short gaps, minimum {min(gaps)[0]}")
    return violations


def main():
    windows = {}
    partition = {}
    with (ROOT / "data/catalog/events_dst_le_m100.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["event_id"]
            if "DST0319" <= sid <= "DST0444":
                windows[sid] = tuple(datetime.fromisoformat(row[k]) for k in
                                     ("window_start_utc", "window_end_utc"))
                year = datetime.fromisoformat(row["onset_utc"]).year
                partition[sid] = "train" if year < 2003 else "cal" if year < 2017 else "test"
    if len(windows) != 126:
        raise ValueError("Incomplete historical event catalog")
    failures = audit("Chronological partitions", windows, partition)
    cal = json.loads((RAW / "phase3c_locked_offsets.json").read_text(encoding="utf-8"))
    for horizon in ("h30", "h60"):
        with (RAW / f"train48_oof_{horizon}_q95.csv").open(encoding="utf-8") as f:
            ids = [row["event_id"] for row in csv.DictReader(f)]
        splits = group_kfold_splits(ids, n_splits=5)
        training = {ids[i]: fold for fold, (_, val) in enumerate(splits) for i in val}
        calibration = {sid: fold["fold"] for fold in cal[horizon]["xcal_folds"]
                       for sid in fold["val_storms"]}
        for label, mapping, count in (("train", training, 48), ("cal", calibration, 40)):
            if len(mapping) != count or any(partition[sid] != label for sid in mapping):
                raise ValueError(f"Unexpected {label} population")
            failures += audit(f"{horizon} {label}", windows, mapping)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
