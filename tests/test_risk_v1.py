"""Validate the generated offline bundle against the locked research sources."""

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.reproduce import verify_all_manifests
from solhelm.app_data import PRESETS, SEALED_HOLDOUT_IDS, get_summary_ledger_slice
from solhelm.config import REPO_ROOT
from solhelm.risk.exposure import NOTICE
from solhelm.risk.report import render
from solhelm.risk.tail_scenarios import catalog

RAW = REPO_ROOT / "data/raw"
WEB = REPO_ROOT / "dist/web-v1-data"
DOC = REPO_ROOT / "docs/UNDERWRITING_RISK_v1.md"


def read(p):
    return json.loads(p.read_bytes())


@pytest.fixture(scope="module")
def dossier():
    return read(WEB / "underwriting_dossier.json")


def test_catalog_and_tail(dossier):
    df = catalog()
    assert SEALED_HOLDOUT_IDS.isdisjoint(df.event_id)
    assert (
        df.provisional.eq("no").all() and (df.onset_utc < "2025-12-21T19:18:05Z").all()
    )
    e = dossier["evt"]
    assert e["events"] == len(df)
    assert e["exceedances"] == sum(df.minimum_dst_nT.abs() > e["threshold_nt"])
    assert e["rate_per_year"] == e["exceedances"] / e["years"]
    assert e["resamples"] == 1000
    assert [x["years"] for x in e["levels"]] == [10, 25, 50, 100]
    prev = 0
    for x in e["levels"]:
        assert x["lo_nt"] <= x["estimate_nt"] <= x["hi_nt"]
        assert x["estimate_nt"] > prev
        prev = x["estimate_nt"]


def test_clean_exports(dossier):
    for path in [DOC, *(RAW / "risk_v1").glob("*"), *WEB.rglob("*")]:
        if path.is_dir():
            continue
        text = path.read_text(encoding="utf8")
        assert NOTICE in text
        assert not any(k in text + path.name for k in SEALED_HOLDOUT_IDS)
        assert not re.search(
            r"\b(?:B_N|B_E|bz_gsm|v_sw_kms|p_dyn_npa|supermag|L1)\b|protects\s+the\s+grid|prevents\s+blackouts",
            text,
            re.IGNORECASE,
        )
    assert DOC.read_text(encoding="utf8") == render(dossier)
    for kind, n in [("exposure", 29 * 8), ("hazard_footprint", 48 * 24)]:
        frame = pd.read_csv(WEB / f"exports/oasis_style_{kind}.csv")
        assert len(frame) == n and frame.disclaimer.eq(NOTICE).all()
        assert frame.schema.eq("Oasis LMF-inspired illustrative schema").all()


def test_sweep_and_accumulation(dossier):
    p = dossier["parameters"]
    rows = dossier["polar"]
    assert (
        len(rows)
        == len({(r["fleet"], r["e_vkm"], r["azimuth_deg"]) for r in rows})
        == 72 * 4 * 2
    )
    assert len(dossier["scorecard"]) == 29 * 8
    for c in dossier["scorecard"]:
        assert 0 <= c["score"] <= 100
        assert c["ratio"] == c["max_a_ph"] / max(c["min_a_ph"], p["current_floor_a"])
    for r in rows:
        assert r["status"] == "converged"
        assert r["transformers_ge75"] == sum(
            r["bus_a_ph"][i - 1] >= p["screening_a"]
            for i in dossier["transformer_case_buses"]
        )
        assert r["buses_lt092"] == sum(v < p["v_policy_pu"] for v in r["bus_pu"])
    stress = dossier["stress"]["rows"]
    assert len(stress) == 48
    for r in stress:
        if r["status"] == "non_converged":
            assert r["v_min_pu"] is None and r["bus_pu"] is None
        else:
            assert r["e_vkm"] == r["target_vkm"] and r["v_min_pu"] == min(r["bus_pu"])


def test_replays_and_mitigation(dossier):
    summary = read(RAW / "demo/summary_nh5.json")
    replay = read(WEB / "storm_replays.json")
    for p, r in zip(PRESETS, replay["presets"], strict=True):
        assert r["id"] == p.preset_id
        assert r["ledger"] == get_summary_ledger_slice(
            summary, p.storm_id, p.k_ref, p.split, p.fleet_id, p.threshold_vkm
        )
        df = pd.DataFrame(r["minutes"], columns=replay["columns"])
        for col, policy in zip(
            ["unblocked", "naive", "marginal", "solhelm"], r["ledger"], strict=True
        ):
            assert (
                round(df["max_ieff_" + col].max(), 2)
                == r["ledger"][policy]["peak_ieff_a_phase"]
            )
    assert len(replay["maps"]) == 91 * 4 * 2
    assert all(len(row[-1]) == 24 for row in replay["maps"])
    thermal = read(RAW / "physics_realism_thermal.json")["cases"]
    rows = dossier["basis"]["mitigation"]
    for row in rows:
        fleet = row["fleet"]
        p = PRESETS[2] if fleet == "Naive_K3" else PRESETS[0]
        policy = "do_nothing" if fleet == "Unblocked" else "solhelm_mond95"
        key = "T2" if fleet == "T2" else p.fleet_id
        ledger = get_summary_ledger_slice(
            summary, p.storm_id, p.k_ref, p.split, key, p.threshold_vkm
        )
        assert row["gannon_peak_a_ph"] == ledger[policy]["peak_ieff_a_phase"]
        assert row["delta_gannon_peak_a_ph"] == pytest.approx(
            row["gannon_peak_a_ph"] - rows[0]["gannon_peak_a_ph"]
        )
        if fleet == "T2":
            assert row["peak_c"] is None
        else:
            case = thermal[f"{p.storm_id}_{key}_{p.threshold_vkm:.3f}"]
            assert (
                row["peak_c"]
                == case["central_by_t_base_c"]["95C"]["policies"][policy][
                    "peak_theta_h_c"
                ]
            )
            assert row["delta_peak_c"] == pytest.approx(
                row["peak_c"] - rows[0]["peak_c"]
            )
    assert (
        round(
            max(
                dossier["basis"]["gannon"]["case_bus_a_ph"][str(i)]
                for i in dossier["transformer_case_buses"]
            ),
            2,
        )
        == rows[0]["gannon_peak_a_ph"]
    )


def test_manifest_integrity():
    assert verify_all_manifests() == (99, 99, [])
    entries = read(RAW / "MANIFEST.json")["phase8a_artifacts"]
    assert len(entries) == 4
    for entry in entries:
        path = REPO_ROOT / entry["file_path"]
        assert path.parent == RAW / "risk_v1"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
