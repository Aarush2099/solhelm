"""Integrity and numerical boundary checks for the additive European comparison."""

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.generate_insurer_brief import EU, WEB, outputs
from scripts.reproduce import SEALED_HOLDOUT, verify_all_manifests
from solhelm.config import load_config
from solhelm.risk.eu_transferability import field
from solhelm.risk.provenance import read, sha
from solhelm.sim.impedance import build_causal_impedance_fir
from solhelm.sim.layered_earth import EarthLayer, build_layered_earth_fir


def test_profile_causality_and_uniform_reduction():
    cfg = load_config()
    imp = cfg["impedance"]
    taps = read("data/raw/physics_realism_layered_earth_v2.json")[
        "selected_quebec_num_taps"
    ]
    imp["fir_num_taps"] = taps
    n, e = np.random.default_rng(0).normal(size=(2, taps * 3))
    for profile in cfg["eu_transfer"]["profiles"].values():
        layers = [EarthLayer(k * 1000 if k else None, r) for k, r in profile["layers"]]
        first = field(n, e, layers, taps, cfg)
        n2 = n.copy()
        e2 = e.copy()
        n2[taps:] += 100
        e2[taps:] -= 100
        second = field(n2, e2, layers, taps, cfg)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a[:taps], b[:taps])
            assert not np.array_equal(a, b)
        uniform = [
            EarthLayer(x.thickness_m, 1 / imp["earth_conductivity_S_per_m"])
            for x in layers
        ]
        np.testing.assert_array_equal(
            build_layered_earth_fir(
                uniform, imp["dt_seconds"], taps, mu_0=imp["mu_0_H_per_m"]
            ),
            build_causal_impedance_fir(cfg),
        )


def test_manifest_and_provenance():
    assert verify_all_manifests() == (99, 99, [])
    m = read("data/raw/MANIFEST.json")
    assert len(m["phase8a_artifacts"]) == 4 and len(m["phase8c_artifacts"]) == 1
    c = read(WEB / "provenance_metrics.json")
    for group in c["groups"].values():
        for item in group:
            assert not any(x in item["file"] for x in SEALED_HOLDOUT)
            assert sha(item["file"]) == item["sha256"]
    for field_name, groups in c["field_sources"].items():
        assert c[field_name] and all(c["groups"][g] for g in groups)
    assert c["groups"]["Europe"][0]["sha256"] == sha(EU)
    assert not any(
        any(x in p.name for x in SEALED_HOLDOUT) for p in (ROOT / "data/raw").rglob("*")
    )


def test_generated_pages_are_current():
    for p, body in outputs().items():
        assert p.read_bytes().replace(b"\r\n", b"\n") == body
        assert not any(x.encode() in body for x in SEALED_HOLDOUT)
        assert not re.search(
            rb"protects\s+the\s+grid|prevents\s+blackouts|full\s+protection|imm[u]ne|voltage\s+collapse",
            body,
            re.IGNORECASE,
        )


def test_europe_table():
    eu = read(EU)
    assert (
        eu["conductivity"] == load_config()["impedance"]["earth_conductivity_S_per_m"]
    )
    for x in eu["profiles"]:
        assert (
            x["layers"] == load_config()["eu_transfer"]["profiles"][x["name"]]["layers"]
        )
        assert x["minutes"] == len(
            read(WEB / "storm_replays.json")["presets"][0]["minutes"]
        )
        assert x["unblocked"]["nc"] == x["scheduled"]["nc"] == 0
        for ref in ("uniform", "quebec"):
            assert -1 <= x[ref]["pearson"] <= 1


def test_regional_context():
    d = read(WEB / "underwriting_dossier.json")
    r = read(WEB / "regional_benchmarks.json")
    rows = r["comparison"]
    assert rows[1][1] == format(d["basis"]["geology"]["uniform_vkm"], ".2f")
    assert rows[2][2] == format(
        d["basis"]["geology"]["quebec_full"]["do_nothing_peak_ieff"], ".2f"
    )
    for row, x in zip(rows[3:], read(EU)["profiles"], strict=True):
        assert row[1:] == [
            format(v, ".2f")
            for v in (
                x["peak_vkm"],
                x["unblocked"]["peak_a_ph"],
                x["scheduled"]["peak_a_ph"],
            )
        ]
    doc = (ROOT / "docs/EUROPE_TRANSFERABILITY_v1.md").read_text("utf8")
    for _, _, value, source, url in r["references"]:
        assert value in doc and source in doc and url in doc
        assert url.startswith("https://doi.org/") and (
            "p. " in source or "Table " in source
        )
    assert read(WEB / "provenance_metrics.json")["pages"][0][0][2] == rows
