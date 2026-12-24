"""One-command read-only reproducibility entry point for Solhelm Phase 6A.

Steps:
  1. Verify SHA-256 hashes of locked manifest artifacts:
     - data/raw/MANIFEST.json (frozen_models, phase3c_artifacts, test_eval_artifacts,
       phase5a_artifacts, phase5a2_artifacts, phase7b_artifacts, phase7b1_artifacts)
     - data/raw/ncei/MANIFEST_ncei.json (derived_artifacts)
     - data/raw/models/frozen_models_manifest.json (artifacts)
  2. Regenerate all 6 publication figures under docs/figures/ (PNG + SVG).
  3. Regenerate docs/RESULTS_TABLES.md, docs/tables/*.tex,
     docs/SECONDARY_EVAL_v1.2.0.md, and docs/PHYSICS_REALISM.md (strictly v2!).
  4. Print a concise verification summary and exit 0 iff zero errors.

Does NOT touch any locked JSON/CSV artifact or sealed Provisional Holdout (DST0445-DST0447).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(r"C:\dev\solhelm")
MANIFEST_PATH = REPO / "data" / "raw" / "MANIFEST.json"
MANIFEST_NCEI_PATH = REPO / "data" / "raw" / "ncei" / "MANIFEST_ncei.json"
FROZEN_MANIFEST_PATH = REPO / "data" / "raw" / "models" / "frozen_models_manifest.json"
SEALED_HOLDOUT = ("DST0445", "DST0446", "DST0447")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_entries(obj, out: list[tuple[str, str, str]], source: str) -> None:
    """Recursively collect (file_path, sha256, source) dicts from a manifest section."""
    if isinstance(obj, dict):
        fp = obj.get("file_path") or obj.get("path")
        sha = obj.get("sha256")
        if isinstance(fp, str) and isinstance(sha, str) and len(sha) == 64:
            out.append((fp, sha.lower(), source))
        else:
            for v in obj.values():
                _collect_entries(v, out, source)
    elif isinstance(obj, list):
        for item in obj:
            _collect_entries(item, out, source)


def verify_all_manifests() -> tuple[int, int, list[str]]:
    entries: list[tuple[str, str, str]] = []

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for section in (
        "frozen_models",
        "phase3c_artifacts",
        "test_eval_artifacts",
        "phase5a_artifacts",
        "phase5a2_artifacts",
        "phase7b_artifacts",
        "phase7b1_artifacts",
    ):
        if section in man:
            _collect_entries(man[section], entries, f"MANIFEST.json:{section}")

    man_n = json.loads(MANIFEST_NCEI_PATH.read_text(encoding="utf-8"))
    if "derived_artifacts" in man_n:
        _collect_entries(man_n["derived_artifacts"], entries, "MANIFEST_ncei.json:derived_artifacts")

    fm = json.loads(FROZEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    _collect_entries(fm.get("artifacts", []), entries, "frozen_models_manifest.json")

    # Deduplicate by (resolved_path, expected_sha)
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str, str]] = []
    for fp, sha, src in entries:
        k = (fp.replace("\\", "/"), sha)
        if k not in seen:
            seen.add(k)
            uniq.append((fp, sha, src))

    ok = 0
    errors: list[str] = []
    for fp, expected_sha, src in uniq:
        p = REPO / fp
        if not p.exists():
            errors.append(f"MISSING [{src}]: {fp}")
            continue
        actual_sha = _sha256(p).lower()
        if actual_sha != expected_sha:
            errors.append(f"SHA MISMATCH [{src}]: {fp} (expected {expected_sha[:12]}, got {actual_sha[:12]})")
            continue
        ok += 1

    # Confirm zero Holdout content files on disk
    for root in (REPO / "data" / "raw",):
        for p in root.rglob("*"):
            if p.is_file() and any(hid in p.name.upper() for hid in SEALED_HOLDOUT):
                errors.append(f"SEALED HOLDOUT FILE DETECTED: {p}")

    return ok, len(uniq), errors


def run_step(label: str, script_rel: str) -> None:
    script = REPO / script_rel
    if not script.exists():
        raise FileNotFoundError(f"Missing script: {script}")
    print(f"--> [{label}] {script_rel}")
    res = subprocess.run([sys.executable, str(script)], cwd=str(REPO), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {script_rel}")


def main() -> int:
    print("=== Solhelm One-Command Reproducibility (Phase 6A, Read-Only) ===")
    ok, total, errors = verify_all_manifests()
    print(f"[1/4] Manifest SHA-256 verification: {ok}/{total} verified, {len(errors)} errors.")
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    run_step("2/4 Figures", "scripts/generate_paper_figures.py")
    run_step("3/4 Master Tables", "scripts/generate_results_tables.py")
    run_step("4a/4 Secondary Report v1.2.0", "scripts/generate_secondary_report.py")
    run_step("4b/4 Physics Realism Report v2", "scripts/generate_physics_realism_report_v2.py")

    print("=== Summary ===")
    print(f"SHA-256 verified : {ok}/{total} locked artifacts (0 errors)")
    print(f"Figures          : {len(list((REPO / 'docs' / 'figures').glob('fig*.png')))} PNG + {len(list((REPO / 'docs' / 'figures').glob('fig*.svg')))} SVG")
    print(f"LaTeX tables     : {len(list((REPO / 'docs' / 'tables').glob('*.tex')))} .tex fragments")
    print(f"Reports          : docs/RESULTS_TABLES.md, docs/SECONDARY_EVAL_v1.2.0.md, docs/PHYSICS_REALISM.md")
    print("Holdout status   : DST0445-DST0447 sealed (0 content files on disk)")
    print("Status           : PASS (0 errors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
