"""Phase 6B release-readiness verification tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
README = REPO / "README.md"
CITATION = REPO / "CITATION.cff"
HF_BUNDLE = Path(__file__).resolve().parents[2] / "solhelm_hf_space"

LOCKED_SHA_PREFIXES = {
    "test_frozen_eval.json": "e6089a47",
    "test_counterfactuals_exact_gridenv.json": "76c1155a",
    "phase3c_locked_offsets.json": "afd74296",
    "test_spotlight_leadtime_v2.json": "98c9a7b5",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_citation_cff_valid_and_complete() -> None:
    assert CITATION.exists(), "Missing CITATION.cff"
    data = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    assert data["cff-version"] == "1.2.0"
    assert data["license"] == "MIT"
    assert str(data["version"]) == "1.2.0"
    assert data["repository-code"] == "https://github.com/Aarush2099/solhelm"
    assert len(data["authors"]) >= 1
    assert data["authors"][0]["given-names"] == "Aarush"
    assert data["authors"][0]["family-names"] == "Mahajan"


def test_readme_coverage_matches_independent_evaluations():
    rows = README.read_text(encoding="utf-8").splitlines()
    for column, filename in enumerate(("test_frozen_eval.json", "test_secondary_v120_eval.json"), 2):
        result = json.loads((RAW / filename).read_text(encoding="utf-8"))
        for label, metric in (("Marginal Coverage", "marginal_pct"),
                              ("`R2` Storm Coverage", "R2_Storm_pct"),
                              ("Tail Coverage", "tail_ge_2086_pct"),
                              ("Tail Coverage (ablation", "tail_ge_2086_pct")):
            policy = "marginal_logcqr_q95" if "ablation" in label else "mondrian_logcqr_q95_PRIMARY"
            row = next(line for line in rows if line.startswith("| ") and label in line
                       and ("ablation" in line) == ("ablation" in label))
            expected = [f"{result[h]['coverage'][policy][metric]:.2f}%" for h in ("h30", "h60")]
            assert re.findall(r"\d+\.\d+%", row.split("|")[column]) == expected


def test_report_tables_keep_columns_aligned():
    for name in ("RESULTS_TABLES.md", "PHYSICS_REALISM.md", "SECONDARY_EVAL_v1.2.0.md"):
        columns = None
        for line in (REPO / "docs" / name).read_text(encoding="utf-8").splitlines():
            if not line.startswith("|"):
                columns = None
                continue
            width = line.replace(r"\|", "").count("|")
            if columns is None:
                columns = width
            assert width == columns, (name, line)


def test_readme_embeds_existing_images_and_required_disclosures() -> None:
    assert README.exists(), "Missing README.md"
    txt = README.read_text(encoding="utf-8")

    # Every embedded docs/assets/ or docs/figures/ image path must exist
    img_paths = re.findall(r"!\[[^\]]*\]\((docs/(?:assets|figures)/[^)]+)\)", txt)
    assert len(img_paths) >= 5, f"Expected >=5 embedded images in README, got {len(img_paths)}"
    for rel in img_paths:
        p = REPO / rel
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty README image: {rel}"

    # Required disclosures & acknowledgments
    for token in (
        "Research Prototype — Not for Operational Grid Control",
        "SuperMAG",
        "Gjerloev",
        "Kyoto",
        "10.17593/14515-74000",
        "non-commercial",
        "NERC TPL-007-4",
    ):
        assert token in txt, f"Missing required README disclosure: {token!r}"


def test_hf_space_bundle_contains_zero_raw_supermag_l1_or_holdout() -> None:
    if not HF_BUNDLE.exists():
        pytest.skip("Optional sibling Space bundle absent")
    data_dir = HF_BUNDLE / "data"
    assert data_dir.exists(), "Missing data/ in HF Space bundle"
    for p in data_dir.rglob("*"):
        if not p.is_file():
            continue
        low = p.relative_to(HF_BUNDLE).as_posix().lower()
        for forbidden in (
            "supermag",
            "ott_",
            "ncei",
            "test_1min",
            "test_l1",
            "cal_1min",
            "cal_l1",
            "ace_",
            "dst0445",
            "dst0446",
            "dst0447",
            ".env",
        ):
            assert forbidden not in low, f"Forbidden raw/holdout file in HF bundle: {p}"

    manifest = data_dir / "raw" / "MANIFEST.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["bundled_artifacts"]
    actual = {p.relative_to(HF_BUNDLE).as_posix() for p in data_dir.rglob("*")
              if p.is_file() and p != manifest}
    assert actual == {item["file_path"] for item in entries}
    for item in entries:
        assert _sha256(HF_BUNDLE / item["file_path"]) == item["sha256"]

    # Verify trimmed replay CSVs contain ONLY timestamp_utc + y_max_e_vkm
    for sid in ("DST0422", "DST0423", "DST0429"):
        rp = HF_BUNDLE / "data" / "raw" / "test_replays" / f"{sid}_h30_replay.csv"
        assert rp.exists(), f"Missing trimmed replay: {rp}"
        header = rp.read_text(encoding="utf-8").splitlines()[0].strip()
        assert header == "timestamp_utc,y_max_e_vkm", f"Unexpected columns in {rp}: {header}"


def test_locked_hashes_unchanged_after_phase6b() -> None:
    for fname, prefix in LOCKED_SHA_PREFIXES.items():
        p = RAW / fname
        assert p.exists()
        assert _sha256(p).startswith(prefix), f"Locked hash changed: {fname}"
    man = json.loads((RAW / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in man.get("phase7b1_artifacts", {}).get("files", []):
        p = REPO / entry["file_path"]
        assert p.exists() and _sha256(p) == entry["sha256"], f"Phase 7B.1 hash mismatch: {p}"
