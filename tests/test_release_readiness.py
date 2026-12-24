"""Phase 6B release-readiness verification tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
README = REPO / "README.md"
CITATION = REPO / "CITATION.cff"
HF_BUNDLE = Path(r"C:\dev\solhelm_hf_space")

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
        return
    data_dir = HF_BUNDLE / "data"
    assert data_dir.exists(), "Missing data/ in HF Space bundle"
    for p in data_dir.rglob("*"):
        if not p.is_file():
            continue
        low = p.as_posix().lower()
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
