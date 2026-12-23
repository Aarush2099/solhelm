"""Tests for Phase 7A Secondary Evaluation v1.2.0 invariants, causality, and locked hashes."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solhelm.ingest_ncei import parse_ncei_f1m, parse_ncei_m1m

LOCKED_HASH_PREFIXES = {
    "data/raw/test_frozen_eval.json": "e6089a47",
    "data/raw/test_counterfactuals_exact_gridenv.json": "76c1155a",
    "data/raw/phase3c_locked_offsets.json": "afd74296",
    "data/raw/test_spotlight_leadtime_v2.json": "98c9a7b5",
}
EXPECTED_SCHEMA_EXCLUDES = {
    "oe_f1m_dscovr_s20161013000000_e20161013235959_p20161014022622_pub.nc.gz",
    "oe_m1m_dscovr_s20161013000000_e20161013235959_p20161014022316_pub.nc.gz",
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_prereg_timestamp_strictly_precedes_all_post_prereg_ncei_downloads() -> None:
    man_p = REPO_ROOT / "data/raw/ncei/MANIFEST_ncei.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    prereg_ts = pd.Timestamp(man["prereg_pushed_utc"])

    # Schema-check files excluded strictly by explicit filename
    for sc in man["schema_check_files"]:
        assert sc["pre_prereg_calibration_only"] is True
        assert sc["file_name"] in EXPECTED_SCHEMA_EXCLUDES

    post_files = man["bridge_files"] + man["secondary_files"]
    assert len(post_files) > 0
    for entry in post_files:
        assert entry["file_name"] not in EXPECTED_SCHEMA_EXCLUDES
        dl_ts = pd.Timestamp(entry["downloaded_at_utc"])
        assert dl_ts > prereg_ts, f"{entry['file_name']} downloaded {dl_ts} <= prereg {prereg_ts}"


def test_ncei_bin_edge_causal_shift_and_flag_masking() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        m_nc = td_p / "syn_m1m.nc"
        t0_ms = int(pd.Timestamp("2024-05-10T00:00:00Z").value // 10**6)
        with nc.Dataset(str(m_nc), "w") as ds:
            ds.createDimension("time", 4)
            tv = ds.createVariable("time", "f8", ("time",))
            tv[:] = [t0_ms + i * 60000 for i in range(4)]
            for vn in ("bx_gsm", "by_gsm", "bz_gsm"):
                v = ds.createVariable(vn, "f4", ("time",))
                v[:] = [1.0, -5.0, -99999.0, 2.0]
            for qn in ("fill_flag", "overall_quality", "calibration_mode_flag", "maneuver_flag", "possible_saturation_flag"):
                v = ds.createVariable(qn, "i1", ("time",))
                v[:] = [0, 0, 0, 2 if qn == "overall_quality" else 0]
        df_m = parse_ncei_m1m(m_nc, apply_causal_shift=True)
        # First raw timestamp 00:00:00Z must shift strictly to 00:01:00Z (no future leak!)
        assert df_m.index[0] == pd.Timestamp("2024-05-10T00:01:00Z")
        assert np.isclose(df_m["bz_gsm"].iloc[0], 1.0)
        assert np.isclose(df_m["bz_gsm"].iloc[1], -5.0)
        assert np.isnan(df_m["bz_gsm"].iloc[2])  # fill masked
        assert np.isnan(df_m["bz_gsm"].iloc[3])  # overall_quality==2 masked

        f_nc = td_p / "syn_f1m.nc"
        with nc.Dataset(str(f_nc), "w") as ds:
            ds.createDimension("time", 3)
            ds.createVariable("time", "f8", ("time",))[:] = [t0_ms + i * 60000 for i in range(3)]
            ds.createVariable("proton_speed", "f4", ("time",))[:] = [450.0, 0.0, 500.0]
            ds.createVariable("proton_density", "f4", ("time",))[:] = [5.0, 4.0, -99999.0]
            ds.createVariable("bad_proton_speed_flag", "i1", ("time",))[:] = [0, 0, 1]
            ds.createVariable("bad_proton_density_flag", "i1", ("time",))[:] = [0, 0, 0]
            ds.createVariable("overall_quality", "i1", ("time",))[:] = [0, 0, 0]
        df_f = parse_ncei_f1m(f_nc, apply_causal_shift=True)
        assert df_f.index[0] == pd.Timestamp("2024-05-10T00:01:00Z")
        assert np.isclose(df_f["v_sw_kms"].iloc[0], 450.0)
        assert np.isnan(df_f["v_sw_kms"].iloc[1])  # <=0 masked
        assert np.isnan(df_f["v_sw_kms"].iloc[2])  # bad_proton_speed_flag==1 masked
        assert np.isnan(df_f["np_cm3"].iloc[2])    # fill masked


def test_locked_v114_artifact_hashes_unchanged() -> None:
    for rel, pfx in LOCKED_HASH_PREFIXES.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing locked artifact: {rel}"
        assert _sha256(p).startswith(pfx), f"Locked hash changed: {rel}"


def test_zero_holdout_content_files_on_disk() -> None:
    ncei_dir = REPO_ROOT / "data/raw/ncei"
    for p in ncei_dir.rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        for tok in ("DST0445", "DST0446", "DST0447", "202601", "202603", "202607"):
            assert tok not in name, f"Holdout content file found on disk: {p}"


def test_secondary_report_matches_json_verbatim() -> None:
    ev = json.loads((REPO_ROOT / "data/raw/test_secondary_v120_eval.json").read_text(encoding="utf-8"))
    br = json.loads((REPO_ROOT / "data/raw/test_secondary_v120_bridge.json").read_text(encoding="utf-8"))
    md = (REPO_ROOT / "docs/SECONDARY_EVAL_v1.2.0.md").read_text(encoding="utf-8")

    assert ev["prereg_commit_sha"] in md
    assert ev["prereg_pushed_utc"] in md
    assert f"{ev['n_pass']} PASS" in md
    assert f"{ev['n_fail']} FAIL" in md
    assert br["groups"]["group_a"]["verdict"] in md
    assert br["groups"]["group_b"]["verdict"] in md
    for h in (30, 60):
        hk = f"h{h}"
        if hk in ev:
            prim = ev[hk]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
            assert f"{prim['marginal_pct']:.2f}%" in md
            if prim["tail_ge_2086_pct"] is not None:
                assert f"{prim['tail_ge_2086_pct']:.2f}%" in md
    sp = ev["spotlight_dst0436"]["completeness"]
    assert f"{sp['minimum_dst_nT']} nT" in md
