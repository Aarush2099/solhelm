"""Build a self-contained Hugging Face Spaces bundle in a fresh sibling directory.

Strictly excludes:
  - Raw SuperMAG magnetic records (B_N / B_E)
  - Raw L1 solar-wind files (CDAWeb / NCEI)
  - Full train/cal/test directories & frozen model binaries
  - Provisional Holdout events (DST0445-DST0447)
  - .env or any personal secrets/paths

Does NOT push to Hugging Face Spaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = Path(__file__).resolve().parents[2] / "solhelm_hf_space"
RAW_SRC = REPO_ROOT / "data" / "raw"
DEMO_SRC = RAW_SRC / "demo"
DEMO_STORMS = ("DST0422", "DST0423", "DST0429")
SEALED_HOLDOUT = ("DST0445", "DST0446", "DST0447")

HF_README = """---
title: Solhelm — Storm Replay Dashboard
emoji: ⚡
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Solhelm — Read-Only Storm Replay Dashboard

> **Research Prototype — Not for Operational Grid Control.**
> This interactive demo replays locked counterfactuals on a **synthetic test network**
> (`case24_ieee_rts`) with **zero model inference** and **zero power-flow re-solving**.
> The bundle contains derived replay CSVs and evaluation summaries. No raw SuperMAG or L1 telemetry is redistributed.
> Provisional Holdout events (`DST0445`–`DST0447`) remain sealed and are not included.

We thank SuperMAG (Gjerloev, 2012), NRCan (OTT), NASA CDAWeb, WDC Kyoto
(doi:10.17593/14515-74000) and the Hermanus, Kakioka, Honolulu and San Juan observatories.
The MIT license applies to code. Source data retain their own terms.

Source repository: [https://github.com/Aarush2099/solhelm](https://github.com/Aarush2099/solhelm)
"""

APP_LAUNCHER = """\"\"\"Hugging Face Spaces entry point launching app/dashboard.py.\"\"\"

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

runpy.run_path(str(ROOT / "app" / "dashboard.py"), run_name="__main__")
"""

SLIM_REQUIREMENTS = """numpy==2.5.5
scipy==1.16.3
pandas==2.3.3
pandapower==3.3.3
pyyaml==6.0.5
streamlit==1.69.0
plotly==7.2.0
pyarrow==26.0.1
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_bundle() -> dict:
    if BUNDLE_DIR.exists():
        raise FileExistsError(f"Preserving existing bundle at {BUNDLE_DIR}. Rename it before building.")
    BUNDLE_DIR.mkdir(parents=True)

    # 1. Core app, config, src package
    (BUNDLE_DIR / "README.md").write_text(HF_README, encoding="utf-8")
    (BUNDLE_DIR / "app.py").write_text(APP_LAUNCHER, encoding="utf-8")
    (BUNDLE_DIR / "requirements.txt").write_text(SLIM_REQUIREMENTS, encoding="utf-8")
    _copy_file(REPO_ROOT / "scripts" / "Dockerfile.space", BUNDLE_DIR / "Dockerfile")
    _copy_file(REPO_ROOT / "LICENSE", BUNDLE_DIR / "LICENSE")
    _copy_file(REPO_ROOT / "scripts" / "space.gitattributes", BUNDLE_DIR / ".gitattributes")
    _copy_file(REPO_ROOT / "app" / "dashboard.py", BUNDLE_DIR / "app" / "dashboard.py")
    _copy_file(REPO_ROOT / "configs" / "default.yaml", BUNDLE_DIR / "configs" / "default.yaml")
    config = (REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    (BUNDLE_DIR / ".streamlit").mkdir()
    (BUNDLE_DIR / ".streamlit" / "config.toml").write_text(
        config.replace('address = "127.0.0.1"', 'address = "0.0.0.0"'), encoding="utf-8"
    )

    for module in ("__init__", "app_data", "config", "control/__init__",
                   "control/alert_controller", "control/dispatcher",
                   "sim/gic_solver", "sim/grid_env"):
        rel = Path("src/solhelm") / f"{module}.py"
        _copy_file(REPO_ROOT / rel, BUNDLE_DIR / rel)

    # 2. Derived non-raw demo data ONLY
    bundled_entries: list[dict] = []

    def _add_and_record(src: Path, rel_dst: str, group: str) -> None:
        dst = BUNDLE_DIR / rel_dst
        _copy_file(src, dst)
        bundled_entries.append({
            "group": group,
            "file_path": rel_dst.replace("\\", "/"),
            "bytes": int(dst.stat().st_size),
            "sha256": _sha256(dst),
        })

    # Top-level locked JSONs needed by dashboard provenance drawer
    for fname in (
        "test_frozen_eval.json",
        "test_counterfactuals_exact_gridenv.json",
        "test_spotlight_leadtime_v2.json",
    ):
        _add_and_record(RAW_SRC / fname, f"data/raw/{fname}", "locked_json")

    # Demo _nh5 CSVs + summary_nh5.json ONLY (skip older v1.1.5 non-_nh5 files)
    for src_p in sorted(DEMO_SRC.glob("*_nh5.csv")):
        if not src_p.name.startswith(tuple(f"{sid}_" for sid in DEMO_STORMS)):
            raise ValueError(f"Unexpected demo storm file: {src_p.name}")
        _add_and_record(src_p, f"data/raw/demo/{src_p.name}", "v1.1.6_phase5a2")
    _add_and_record(DEMO_SRC / "summary_nh5.json", "data/raw/demo/summary_nh5.json", "v1.1.6_phase5a2")

    # Trimmed replay CSVs: ONLY timestamp_utc + y_max_e_vkm
    for sid in DEMO_STORMS:
        src_r = RAW_SRC / "test_replays" / f"{sid}_h30_replay.csv"
        df_r = pd.read_csv(src_r, usecols=["timestamp_utc", "y_max_e_vkm"])
        rel_r = f"data/raw/test_replays/{sid}_h30_replay.csv"
        dst_r = BUNDLE_DIR / rel_r
        dst_r.parent.mkdir(parents=True, exist_ok=True)
        df_r.to_csv(dst_r, index=False)
        bundled_entries.append({
            "group": "trimmed_replay_y_only",
            "file_path": rel_r,
            "bytes": int(dst_r.stat().st_size),
            "sha256": _sha256(dst_r),
        })

    # 3. Trimmed MANIFEST.json containing ONLY bundled artifacts
    manifest_out = {
        "schema_version": "1.0.0",
        "bundle_mode": "hf_space",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Trimmed SHA-256 manifest for standalone Hugging Face Spaces demo bundle. Zero raw telemetry included.",
        "bundled_artifacts": bundled_entries,
    }
    man_dst = BUNDLE_DIR / "data" / "raw" / "MANIFEST.json"
    man_dst.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    # 4. Safety check: zero raw SuperMAG / L1 / Holdout files in bundle
    all_files = [p for p in BUNDLE_DIR.rglob("*") if p.is_file()]
    for p in all_files:
        low = p.relative_to(BUNDLE_DIR).as_posix().lower()
        for forbidden in ("supermag/ott", "ncei", "test_1min", "test_l1", "cal_1min", "cal_l1", "ace_", "dst0445", "dst0446", "dst0447", ".env"):
            if forbidden in low:
                raise RuntimeError(f"Forbidden file in HF Space bundle: {p}")

    total_bytes = sum(p.stat().st_size for p in all_files)
    summary = {
        "bundle_dir": str(BUNDLE_DIR),
        "file_count": len(all_files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "bundled_manifest_entries": len(bundled_entries),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BUNDLE_DIR, help="New directory only")
    BUNDLE_DIR = parser.parse_args().output.resolve()
    build_bundle()
