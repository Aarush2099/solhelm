"""Render both research notes and the printable web pages from verified JSON."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from solhelm.risk.regional import regional
from solhelm.risk.exposure import NOTICE
from solhelm.risk.provenance import metrics, read

WEB = ROOT / "dist/web-v1-data"
EU = "data/raw/risk_v1/eu_conductivity_transferability.json"


def europe(e):
    rows = []
    for x in e["profiles"]:
        rows.append(
            [
                x["name"],
                str(x["cell"]),
                str(x["peak_vkm"]),
                str(x["unblocked"]["peak_a_ph"]),
                str(x["scheduled"]["peak_a_ph"]),
                str(x["unblocked"]["min_pu"]),
                str(x["scheduled"]["min_pu"]),
            ]
        )
    return [
        ["Profile", "Cell", "Peak V/km", "Base A/ph", "T3 A/ph", "Base pu", "T3 pu"],
        *rows,
    ]


def table(rows):
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [rows[0], ["---"] * len(rows[0]), *rows[1:]]
    )


def eu_doc(e, r):
    parts = [
        "# European geology sensitivity",
        NOTICE,
        e["method"],
        f"{e['taps']} taps · k = {e['k']} · primary conductivity {e['conductivity']} S/m. Base is unblocked and T3 follows the locked Gannon schedule.",
        table(europe(e)),
    ]
    for x in e["profiles"]:
        parts.extend(
            [
                f"## {x['region']} · cell {x['cell']} · PDF page {x['page']}",
                f"Peak {x['peak_vkm']} V/km at {x['utc']} across {x['minutes']} minutes. Non-converged minutes, unblocked / scheduled: {x['unblocked']['nc']} / {x['scheduled']['nc']}.",
                table(
                    [["Reference", "Peak ratio", "Pearson r"]]
                    + [
                        [k, str(x[k]["ratio"]), str(x[k]["pearson"])]
                        for k in ("uniform", "quebec")
                    ]
                ),
            ]
        )
        top = 0
        layers = [["Top km", "Thickness km", "Resistivity Ω m"]]
        for km, rho in x["layers"]:
            layers.append([str(top), str(km or "Half-space"), str(rho)])
            top += km or 0
        parts.append(table(layers))
    parts.extend(
        [
            "## European grid transferability",
            table(
                [["Reusable approach", "Local inputs required"]]
                + [list(row) for row in zip(e["transfer"], e["required"], strict=True)]
            ),
            "The comparison changes geology under the same Canadian forcing. It cannot estimate European site losses or validate local alert coverage.",
            f"[{e['source']}]({e['url']}) · [Paper](https://doi.org/{e['doi']})",
            f"Source PDF SHA-256 `{e['pdf_sha256']}`",
        ]
    )
    parts.extend(
        [
            "## " + r["title"],
            r["baseline"],
            table(r["comparison"]),
            " ".join(r["lines"]),
            "## Regional century estimates and observed context",
            r["mapping"],
            r["evt"],
            table(
                [["Region", "Basis", "Evidence", "Primary source"]]
                + [
                    [a, b, c, f"[{name}]({url})"]
                    for a, b, c, name, url in r["references"]
                ]
            ),
            "## Reproduction",
            "From the verified local research checkout, run `python scripts/build_risk_v1_data.py --simulate-europe` for the full solve, then `python scripts/build_risk_v1_data.py --phase8c` for the exports. Use `python scripts/reproduce.py` to check locked hashes and regenerate the documents in memory for comparison without repeating the grid solves.",
        ]
    )
    return "\n\n".join(parts) + "\n"


def pages(d, e, c, r):
    p = d["parameters"]
    a = d["stress"]["worst_deg"]
    z = next(
        x
        for x in d["polar"]
        if x["fleet"] == "Unblocked"
        and x["azimuth_deg"] == a
        and x["e_vkm"] == p["benchmark_vkm"]
    )
    b = d["basis"]
    card = max(b["directional"], key=lambda x: x["max_a_ph"])
    _, k, _, t = b["mitigation"]
    stress = d["stress"]["rows"]
    extreme = next(
        x for x in stress if x["fleet"] == "T3" and x["target_vkm"] == p["extreme_vkm"]
    )
    failure = next(x for x in stress if x["status"] == "non_converged")
    v = d["evt"]
    ref = c["reference"]
    n = ref["nema"]

    def delta(x):
        return f"{x['fleet']} {x['delta_gannon_peak_a_ph']:+.2f} A/ph and {x['delta_peak_c']:+.2f} °C"

    validation = [
        ["Evaluation", "Pass / fail"] + [f"{x[0]} min {x[1]} %" for x in c["coverage"]]
    ]
    for i, key in enumerate(("primary", "secondary")):
        y = c["counts"]
        validation.append(
            [
                y[key],
                f"{y[key + '_pass']} / {y[key + '_total'] - y[key + '_pass']}",
                *[r[3 - i] for r in c["coverage"]],
            ]
        )
    return [
        [
            [
                r["title"],
                r["baseline"],
                r["comparison"],
            ],
            [r["asset"], "\n".join(r["lines"])],
            [
                "Interruption exposure",
                f"Can affected sites share a spare? NEMA reported {n['months'][0]}–{n['months'][1]} months for large transformer production in {n['year']}. This historical range cannot predict outage duration. [NEMA submission]({n['url']})",
            ],
            [
                "A scalar trigger misses direction",
                f"At {z['e_vkm']} V/km and {a}°, {z['transformers_ge75']}/{len(d['transformer_case_buses'])} HV transformers simultaneously reached at least {p['screening_a']} A/ph. Bus {card['case_bus']} had a {card['ratio']:.2f}× directional spread at fixed field magnitude. These are synthetic stress indicators, not damage probabilities.",
            ],
            [
                "Placement changes peak stress",
                f"Gannon changes relative to unblocked operation were {delta(k)} versus {delta(t)}. Thermal deltas are illustrative. Static T3 removes every modeled HV neutral path, producing approximately {extreme['peak_a_ph']:.2f} A/ph and {extreme['v_min_pu']:.5f} pu through {extreme['target_vkm']} V/km. This synthetic artifact does not carry over to switching. T3 reached {t['gannon_peak_a_ph']:.2f} A/ph while disarmed.",
            ],
            [
                "Regional century scenarios",
                r["mapping"]
                + " "
                + " · ".join(
                    f"[{row[3]}]({row[4]})" for row in r["references"][::2][:2]
                ),
            ],
            [
                "Catalog extremes",
                f"{v['events']} eligible storms span {v['years']} calendar years. The {v['levels'][-1]['years']}-year estimate extrapolates beyond that record. Global Dst cannot specify a regional field. Bootstrap intervals differ from forecast intervals.",
                [["Years", "Absolute Dst (nT)", "90% lower", "90% upper"]]
                + [
                    [
                        str(x["years"]),
                        *[
                            format(x[k], ".2f")
                            for k in ("estimate_nt", "lo_nt", "hi_nt")
                        ],
                    ]
                    for x in v["levels"]
                ],
            ],
        ],
        [
            [
                "Geology sensitivity",
                e["method"]
                + f" Base means unblocked. T3 follows the locked schedule. [{e['source']}]({e['url']})",
                europe(e),
            ],
            [
                "Separate validation cohorts",
                f"Primary CDAWeb and pre-registered secondary NCEI rows show input quality and Mondrian upper coverage. Marginal LogCQR remains an ablation. The timestamp receipt followed the first evaluation download by {c['ots'][1]}m {c['ots'][2]}s and cannot prove pre-download timing.",
                validation,
            ],
            [
                "Interpretation limits",
                f"{failure['fleet']} at {failure['target_vkm']} V/km and {failure['azimuth_deg']}° did not converge in Newton–Raphson. Pandapower has no CPF module. This numerical result cannot identify a physical failure. The provisional holdout remains sealed.",
            ],
            [
                "Next validation",
                "Request "
                + ", ".join(e["required"])
                + ". Match measured neutral currents to outage logs, spare availability, policy terms and interruption claims before estimating loss.",
            ],
            [
                "Research record",
                f"[Zenodo {ref['doi']}](https://doi.org/{ref['doi']}) · [Web platform]({ref['web']}) · [Python companion]({ref['companion']})",
            ],
        ],
    ]


def outputs():
    c = metrics()
    e = read(EU)
    d = read(WEB / "underwriting_dossier.json")
    r = regional(d, e)
    path = WEB / "regional_benchmarks.json"
    data = (json.dumps(r, ensure_ascii=False, indent=2) + "\n").encode()
    c["groups"]["regional"] = [
        {
            "file": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]
    c["pages"] = pages(d, e, c, r)
    md = []
    for page in c["pages"]:
        parts = ["# Solhelm · " + page[0][0], NOTICE]
        for i, row in enumerate(page):
            if i:
                parts.append("## " + row[0])
            parts.append(row[1])
            if len(row) > 2:
                parts.append(table(row[2]))
        md.append("\n\n".join(parts))
    return {
        path: data,
        ROOT / "docs/EUROPE_TRANSFERABILITY_v1.md": eu_doc(e, r).encode(),
        ROOT / f"docs/INSURER_BRIEF_{c['counts']['secondary']}.md": (
            '\n\n<div style="break-after:page"></div>\n\n'.join(md) + "\n"
        ).encode(),
        WEB / "provenance_metrics.json": (
            json.dumps(c, ensure_ascii=False, indent=2) + "\n"
        ).encode(),
        WEB / "eu_transferability.json": (ROOT / EU).read_bytes(),
    }


def generate(check=False):
    for path, data in outputs().items():
        if check:
            if path.read_bytes().replace(b"\r\n", b"\n") != data:
                raise ValueError(f"Stale {path.name}")
        elif not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    print("Phase 8C provenance, transferability and brief verified")


if __name__ == "__main__":
    generate("--check" in sys.argv)
