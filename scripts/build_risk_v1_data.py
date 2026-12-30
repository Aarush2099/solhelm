"""Build offline research exports from verified inputs with Python 3.12."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.reproduce import verify_all_manifests
from solhelm.risk.basis_risk import audit
from solhelm.risk.exposure import NOTICE, Engine
from solhelm.risk.replays import replays
from solhelm.risk.report import render
from solhelm.risk.tail_scenarios import evt, scenarios

RAW = ROOT / "data/raw"
OUT = RAW / "risk_v1"
WEB = ROOT / "dist/web-v1-data"
MAN = RAW / "MANIFEST.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf8",
        newline="\n",
    )


def export_csv(name, rows):
    df = pd.DataFrame(rows)
    df["schema"] = "Oasis LMF-inspired illustrative schema"
    df["disclaimer"] = NOTICE
    df.to_csv(
        WEB / "exports" / f"oasis_style_{name}.csv", index=False, lineterminator="\n"
    )


def register(files, key="phase8a_artifacts"):
    entries = [
        {
            "file_path": p.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in files
    ]
    # Preserve the locked prefix and its line endings, including on Windows.
    raw = MAN.read_bytes()
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    before = read(MAN)
    if key in before:
        if before[key] != entries:
            raise ValueError(f"Refusing to replace {key}")
        return
    before[key] = entries
    prefix = raw.rstrip()[:-1].rstrip()
    section = json.dumps({key: entries}, indent=2).encode().replace(b"\n", nl)
    updated = prefix + b"," + section[1:] + nl
    if json.loads(updated) != before:
        raise ValueError("Manifest prefix changed")
    MAN.write_bytes(updated)


def build():
    if verify_all_manifests() != (99, 99, []):
        raise ValueError("Locked input verification failed")
    OUT.mkdir(exist_ok=True)
    summary = read(RAW / "demo/summary_nh5.json")
    geo = read(RAW / "geology_threshold.json")
    engine = Engine(summary)
    exposure = engine.sweep()
    write(OUT / "exposure.json", exposure)
    write(OUT / "scenarios.json", scenarios(engine, exposure, geo))
    write(OUT / "evt.json", evt(engine.r))
    publish()


def publish():
    (WEB / "exports").mkdir(parents=True, exist_ok=True)
    summary = read(RAW / "demo/summary_nh5.json")
    geo = read(RAW / "geology_threshold.json")
    layers = read(RAW / "physics_realism_layered_earth_v2.json")
    exposure = read(OUT / "exposure.json")
    stress = read(OUT / "scenarios.json")
    replay, peak = replays(summary, geo)
    basis = audit(
        exposure, summary, read(RAW / "physics_realism_thermal.json"), layers, geo, peak
    )
    write(OUT / "basis_risk.json", basis)
    primary = read(RAW / "test_frozen_eval.json")
    secondary = read(RAW / "test_secondary_v120_eval.json")
    provenance = {
        "doi": "10.5281/zenodo.25638769",
        "primary": primary["protocol_version"],
        "primary_pass": primary["n_test_pass"],
        "primary_total": primary["n_test_events_total"],
        "secondary": secondary["protocol_version"],
        "secondary_pass": secondary["n_pass"],
        "secondary_total": secondary["n_events_total"],
        "physics": layers["phase"],
        "replay": summary["protocol_version"],
        "forecast": "operational 30-min forecast uncertainty",
        "evt": "long-term catalog return-period uncertainty",
        "ablation": "Marginal LogCQR is an ablation only.",
    }
    dossier = dict(
        **exposure,
        provenance=provenance,
        evt=read(OUT / "evt.json"),
        stress=stress,
        basis=basis,
    )
    write(WEB / "underwriting_dossier.json", dossier)
    write(WEB / "storm_replays.json", replay)
    export_csv("exposure", exposure["scorecard"])
    footprint = []
    for row in stress["rows"]:
        for i, current in enumerate(row["bus_a_ph"]):
            footprint.append(
                {
                    **{k: v for k, v in row.items() if not k.startswith("bus_")},
                    "case_bus": i + 1,
                    "bus_a_ph": current,
                    "bus_pu": row["bus_pu"][i] if row["bus_pu"] else None,
                }
            )
    export_csv("hazard_footprint", footprint)
    write_report()
    register(
        [OUT / f"{k}.json" for k in ["exposure", "scenarios", "evt", "basis_risk"]]
    )
    print(
        "Eligible storms",
        dossier["evt"]["events"],
        dossier["evt"]["first_year"],
        dossier["evt"]["last_year"],
    )
    print("Web bytes", sum(p.stat().st_size for p in WEB.rglob("*") if p.is_file()))


def write_report():
    """Include the Synthetic-Grid Modeling Artifact (T3 Static Sweep) note without rebuilding numeric artifacts."""
    (ROOT / "docs/UNDERWRITING_RISK_v1.md").write_text(
        render(read(WEB / "underwriting_dossier.json")), encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--simulate-europe"]:
        from solhelm.risk.eu_transferability import run

        run()
    elif sys.argv[1:] == ["--phase8d"]:
        from scripts.generate_insurer_brief import generate

        generate()
    elif sys.argv[1:] == ["--phase8c"]:
        from scripts.generate_insurer_brief import EU, generate

        register([ROOT / EU], "phase8c_artifacts")
        generate()
    elif sys.argv[1:] == ["--docs-only"]:
        write_report()
    elif len(sys.argv) == 1:
        build()
    else:
        raise SystemExit(
            "Usage: build_risk_v1_data.py [--docs-only | --simulate-europe | --phase8c | --phase8d]"
        )
