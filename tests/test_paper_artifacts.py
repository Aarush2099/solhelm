"""Verification tests for Phase 6A publication artifacts, tables, and locked hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
FIG_DIR = REPO / "docs" / "figures"
ASSET_DIR = REPO / "docs" / "assets"
TEX_DIR = REPO / "docs" / "tables"
RESULTS_MD = REPO / "docs" / "RESULTS_TABLES.md"

EXPECTED_FIGURES = [
    "fig1_quiet_minute_trap",
    "fig2_test_pareto_frontier",
    "fig3_gannon_closed_loop",
    "fig4_kcl_placement_trap",
    "fig5_l1_telemetry_and_v120",
    "fig6_physics_realism",
]

EXPECTED_ASSETS = [
    "01_gannon_hero_0206Z_solhelm.png",
    "02_gannon_hero_0206Z_donothing.png",
    "04_naive_kcl_trap.png",
]

EXPECTED_TEX = [
    "table1_training_cv.tex",
    "table2_calibration_xcal.tex",
    "table3_primary_test_v114.tex",
    "table4_closed_loop_nh5.tex",
    "table5_secondary_v120.tex",
    "table6_physics_realism_7b1.tex",
]

LOCKED_SHA_PREFIXES = {
    "test_frozen_eval.json": "e6089a47",
    "test_counterfactuals_exact_gridenv.json": "76c1155a",
    "phase3c_locked_offsets.json": "afd74296",
    "test_spotlight_leadtime_v2.json": "98c9a7b5",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_six_figures_exist_non_empty_png_and_svg() -> None:
    for stem in EXPECTED_FIGURES:
        for ext in (".png", ".svg"):
            p = FIG_DIR / f"{stem}{ext}"
            assert p.exists(), f"Missing figure file: {p}"
            assert p.stat().st_size > 1024, f"Figure file too small / empty: {p}"


def test_all_three_curated_assets_exist_under_docs_assets() -> None:
    for name in EXPECTED_ASSETS:
        p = ASSET_DIR / name
        assert p.exists(), f"Missing curated asset: {p}"
        assert p.stat().st_size > 10_000, f"Curated asset too small: {p}"


def test_results_tables_and_tex_match_locked_jsons() -> None:
    assert RESULTS_MD.exists(), "Missing docs/RESULTS_TABLES.md"
    md = RESULTS_MD.read_text(encoding="utf-8")

    for name in EXPECTED_TEX:
        p = TEX_DIR / name
        assert p.exists() and p.stat().st_size > 100, f"Missing/empty LaTeX table: {p}"

    fe = json.loads((RAW / "test_frozen_eval.json").read_text(encoding="utf-8"))
    v120 = json.loads((RAW / "test_secondary_v120_eval.json").read_text(encoding="utf-8"))
    v2 = json.loads((RAW / "physics_realism_layered_earth_v2.json").read_text(encoding="utf-8"))
    geo = json.loads((RAW / "geology_threshold.json").read_text(encoding="utf-8"))
    th = json.loads((RAW / "physics_realism_thermal.json").read_text(encoding="utf-8"))
    p3c = json.loads((RAW / "phase3c_locked_offsets.json").read_text(encoding="utf-8"))

    # Headline numbers checked verbatim in RESULTS_TABLES.md
    m30 = fe["h30"]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
    t30 = v120["h30"]["coverage"]["mondrian_logcqr_q95_PRIMARY"]
    c429 = v2["comparisons_converged_256taps"]["DST0429"]
    g118 = geo["thresholds_by_k_ref"]["1.18"]
    dth = th["cases"]["DST0429_T3_3.848"]["central_by_t_base_c"]["95C"]["relative_solhelm_minus_do_nothing"]["delta_peak_theta_h_c"]
    off30 = p3c["h30"]["locked_full40"]["mondrian_q95_s1"]["deltas_log"]

    expected_tokens = [
        f"{m30['marginal_pct']:.2f}%",
        f"{m30['tail_ge_2086_pct']:.2f}%",
        f"{t30['marginal_pct']:.2f}%",
        f"{t30['tail_ge_2086_pct']:.2f}%",
        f"{c429['quebec_1d_peak_e_vkm']:.3f}",
        f"{c429['uniform_peak_e_vkm']:.3f}",
        f"{c429['peak_ratio_q1d_over_unif']:.4f}",
        f"{geo['uniform_1e4_scale_vs_quebec_1d']:.3f}",
        f"{g118['scale_for_75_A_ph']:.3f}",
        f"{dth:+.2f}",
        f"+{off30['R2_Storm']:.6f}",
    ]
    for tok in expected_tokens:
        assert tok in md, f"Token {tok!r} missing from docs/RESULTS_TABLES.md"

    # Cross-check LaTeX fragments contain matching headline tokens
    t3_tex = (TEX_DIR / "table3_primary_test_v114.tex").read_text(encoding="utf-8")
    assert f"{m30['marginal_pct']:.2f}" in t3_tex
    assert f"{m30['tail_ge_2086_pct']:.2f}" in t3_tex

    t5_tex = (TEX_DIR / "table5_secondary_v120.tex").read_text(encoding="utf-8")
    assert f"{t30['marginal_pct']:.2f}" in t5_tex
    assert f"{t30['tail_ge_2086_pct']:.2f}" in t5_tex

    t6_tex = (TEX_DIR / "table6_physics_realism_7b1.tex").read_text(encoding="utf-8")
    assert f"{c429['quebec_1d_peak_e_vkm']:.3f}" in t6_tex
    assert f"{c429['peak_ratio_q1d_over_unif']:.4f}" in t6_tex


def test_locked_hashes_untouched_and_zero_holdout_files() -> None:
    for fname, prefix in LOCKED_SHA_PREFIXES.items():
        p = RAW / fname
        assert p.exists(), f"Missing locked artifact: {p}"
        actual = _sha256(p)
        assert actual.startswith(prefix), f"Locked hash changed for {fname}: {actual}"

    # Phase 7B.1 artifacts match MANIFEST.json
    man = json.loads((RAW / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in man.get("phase7b1_artifacts", {}).get("files", []):
        p = REPO / entry["file_path"]
        assert p.exists() and _sha256(p) == entry["sha256"], f"Phase 7B.1 hash mismatch: {p}"

    # Provisional Holdout DST0445-DST0447 stays strictly sealed
    sealed = ("DST0445", "DST0446", "DST0447")
    for p in RAW.rglob("*"):
        if p.is_file():
            assert not any(s in p.name.upper() for s in sealed), f"Holdout file found: {p}"
