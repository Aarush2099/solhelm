"""Build published metrics from checked sources, independent of rendered reports."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from scripts.reproduce import SEALED_HOLDOUT, _collect_entries, verify_all_manifests
from solhelm.config import REPO_ROOT as ROOT
from solhelm.risk.exposure import NOTICE


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def sources():
    if verify_all_manifests() != (99, 99, []):
        raise ValueError("Locked release integrity failure")
    m = read("data/raw/MANIFEST.json")
    hashes = read("configs/phase8c_inputs.json")
    entries = []
    for key in (
        "phase3c_artifacts",
        "test_eval_artifacts",
        "phase5a_artifacts",
        "phase5a2_artifacts",
        "phase7b_artifacts",
        "phase7b1_artifacts",
        "phase8a_artifacts",
        "phase8c_artifacts",
    ):
        _collect_entries(m.get(key), entries, key)
    _collect_entries(
        read("data/raw/ncei/MANIFEST_ncei.json")["derived_artifacts"],
        entries,
        "secondary",
    )
    for path, digest, _ in entries:
        if hashes.setdefault(path, digest) != digest:
            raise ValueError("Conflicting hash " + path)
    names = {}
    for path, h in hashes.items():
        if any(s in path.upper() for s in SEALED_HOLDOUT):
            raise ValueError("Sealed path")
        if sha(path) != h:
            raise ValueError("Source mismatch " + path)
        names[Path(path).name] = {"file": path, "sha256": h}
    return names


def metrics():
    db = sources()
    groups = {
        "primary": ["test_frozen_eval.json", "test_counterfactuals_exact_gridenv.json"],
        "secondary": [
            "test_secondary_v120_eval.json",
            "test_secondary_v120_counterfactuals.json",
        ],
        "lead": ["test_spotlight_leadtime_v2.json", "test_secondary_v120_bridge.json"],
        "late": ["dst0432_tail_diagnostic.json"],
        "timestamp": [
            "PREREG_v1.2.0.md.ots",
            "MANIFEST_ncei.json",
            "evidence_sources.json",
        ],
        "model": ["phase3c_locked_offsets.json", "frozen_models_manifest.json"],
        "geology": ["physics_realism_layered_earth_v2.json", "geology_threshold.json"],
        "mitigation": ["summary_nh5.json", "physics_realism_thermal.json"],
        "dossier": [
            "underwriting_dossier.json",
            "storm_replays.json",
            "oasis_style_exposure.csv",
            "oasis_style_hazard_footprint.csv",
            "basis_risk.json",
            "evt.json",
            "scenarios.json",
            "exposure.json",
        ],
    }
    groups["Europe"] = ["eu_conductivity_transferability.json"]

    def get(group, i=0):
        return read(db[groups[group][i]]["file"])

    primary, secondary = get("primary"), get("secondary")
    bridge = get("lead", 1)["groups"]
    diag = get("late")
    excluded = next(
        x for x in secondary["completeness_table"] if x["event_id"] == "DST0436"
    )
    assert not excluded["pass"]
    coverage = []
    late = []
    for h in ("h30", "h60"):
        for label, key in (("Marginal", "marginal_pct"), ("Tail", "tail_ge_2086_pct")):
            coverage.append(
                [
                    str(primary[h]["horizon_min"]),
                    label,
                    *[
                        format(
                            x[h]["coverage"]["mondrian_logcqr_q95_PRIMARY"][key], ".2f"
                        )
                        for x in (secondary, primary)
                    ],
                ]
            )
        lag = datetime.fromisoformat(
            diag["observed_peak_utc"]
        ) - datetime.fromisoformat(diag["horizons"][h]["first_u95_mondrian_ge_3.848"])
        late.append(str(int(lag.total_seconds() / 60)))
    lead = []

    def minutes(n):
        return str(n) if n is not None else "n/a"

    for k, row in get("lead")["lead_times"].items():
        other = bridge["group_b"]["dst0429_lead_time_v2_comparison"][k]
        val = row["new_v2"]["lead_min"]
        assert val == other["v114_lead_min"]
        lead.append(
            [
                format(row["threshold_vkm"], ".3f"),
                minutes(val),
                minutes(other["ncei_lead_min"]),
            ]
        )
    ncei = get("timestamp", 1)
    first = min(
        datetime.fromisoformat(x["downloaded_at_utc"])
        for key in ("bridge_files", "secondary_files")
        for x in ncei[key]
    )
    ext = get("timestamp", 2)
    block = ext["block"]
    # Bitcoin attestation tag, followed by length and unsigned base-128 height.
    receipt = (ROOT / db[groups["timestamp"][0]]["file"]).read_bytes()
    heights = [
        sum((byte & 127) << (7 * i) for i, byte in enumerate(part[1 : 1 + part[0]]))
        for part in receipt.split(bytes.fromhex("0588960d73d71901"))[1:]
    ]
    if min(heights) != block["height"]:
        raise ValueError("Receipt height differs")
    ots = [
        str(block["height"]),
        *map(str, divmod(int(block["timestamp"] - first.timestamp()), 60)),
    ]
    counts = {
        "primary": primary["protocol_version"],
        "secondary": secondary["protocol_version"],
        "primary_pass": primary["n_test_pass"],
        "primary_total": primary["n_test_events_total"],
        "secondary_pass": secondary["n_pass"],
        "secondary_total": secondary["n_events_total"],
    }
    d = get("dossier")
    summary = get("mitigation")
    for preset in get("dossier", 1)["presets"]:
        key = f"{preset['storm']}_k{preset['k_ref']:.2f}_split{preset['split']}_{preset['fleet']}"
        if (
            summary["ledgers"][key][format(preset["threshold_vkm"], ".3f")]
            != preset["ledger"]
        ):
            raise ValueError(key)
    assert all(d["provenance"][k] == v for k, v in counts.items())
    return {
        "disclaimer": NOTICE,
        "coverage": coverage,
        "lead": lead,
        "late": late,
        "event": diag["event_id"],
        "excluded": [excluded["event_id"], format(excluded["v_sw_valid_pct"], ".2f")],
        "ots": ots,
        "bridge": [x["verdict"] for x in bridge.values()],
        "counts": counts,
        "reference": ext,
        "groups": {k: [db[x] for x in v] for k, v in groups.items()},
        "field_sources": {
            "coverage": ["primary", "secondary"],
            "counts": ["primary", "secondary"],
            "excluded": ["secondary"],
            "bridge": ["lead"],
            "lead": ["lead"],
            "event": ["late"],
            "late": ["late"],
            "ots": ["timestamp"],
        },
        "ledger_sha256": {
            p["id"]: hashlib.sha256(
                json.dumps(
                    {
                        k: {
                            a: int(v) if isinstance(v, float) and v.is_integer() else v
                            for a, v in row.items()
                        }
                        for k, row in p["ledger"].items()
                    },
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            for p in get("dossier", 1)["presets"]
        },
    }
