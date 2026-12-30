"""Published scenarios and measurements for context only. No hazard fitting."""

REFERENCES = [
    [
        "High latitudes",
        "100-year maximum · 10 s",
        "20 V/km on poorly conducting ground, 5 V/km on conductive ground",
        "Pulkkinen et al. (2012), S04003 p. 1, abstract",
        "https://doi.org/10.1029/2011SW000750",
    ],
    [
        "UK",
        "100-year thin-sheet scenario",
        "1,350 nT electrojet input at a two-minute period. No field peak assigned here.",
        "Beggan et al. (2013), Table 2 and Fig. 6",
        "https://doi.org/10.1002/swe.20065",
    ],
    [
        "Sweden",
        "100-year scaled storm · Case 1",
        "About 2 V/km in the north. At 55–58° MLAT, about 6–10 V/km with local peaks of 12–15 V/km near sharp conductivity changes.",
        "Lanabere et al. (2026), p. 250, Table 2 and Fig. 6",
        "https://doi.org/10.5194/angeo-44-245-2026",
    ],
    [
        "US Mid-Atlantic",
        "100-year estimates · minute magnetic input",
        "Site estimates range from 0.04 V/km in southern Pennsylvania to 24.29 V/km in central Virginia.",
        "Love et al. (2018), p. 5, abstract",
        "https://doi.org/10.1002/2017GL076042",
    ],
    [
        "Eskdalemuir, UK",
        "Observation only · October 2024",
        "Measured peak of 1.56 V/km",
        "Lyon et al. (2025), p. 300, Fig. 5",
        "https://doi.org/10.5194/gi-14-295-2025",
    ],
]


def regional(d, e):
    g = d["basis"]["geology"]
    base, _, _, t = d["basis"]["mitigation"]
    sigma = e["conductivity"]
    label = f"Uniform {sigma:.0e} S/m".replace("e-0", "e-")
    title = label + " High-Resistivity Stress Baseline"
    rows = [
        ["Ottawa forcing", "Peak V/km", "Unblocked A/ph", "T3 A/ph"],
        [
            label,
            f"{g['uniform_vkm']:.2f}",
            f"{base['gannon_peak_a_ph']:.2f}",
            f"{t['gannon_peak_a_ph']:.2f}",
        ],
        [
            "Quebec 1D",
            f"{g['quebec_vkm']:.2f}",
            f"{g['quebec_full']['do_nothing_peak_ieff']:.2f}",
            f"{g['quebec_full']['solhelm_peak_ieff']:.2f}",
        ],
    ]
    ratios = []
    for x in e["profiles"]:
        ratios.append(x["uniform"]["ratio"] * 100)
        rows.append(
            [
                f"EURHOM Model {x['cell']} · {x['name']}",
                f"{x['peak_vkm']:.2f}",
                f"{x['unblocked']['peak_a_ph']:.2f}",
                f"{x['scheduled']['peak_a_ph']:.2f}",
            ]
        )
    v = d["evt"]
    q = v["levels"][-1]
    storm, benchmark, high, upper = sorted(
        {x["target_vkm"] for x in d["stress"]["rows"]}
    )
    return {
        "disclaimer": d["disclaimer"],
        "title": title,
        "badge": f"{title} — EURHOM 1D EU profiles scale Gannon to {min(ratios):.1f}%–{max(ratios):.1f}% (see European Asset Framing below)",
        "baseline": f"The {1 / sigma:,.0f} Ω·m half-space is a conservative stress case for this comparison. Gannon reached {storm:.4f} V/km and {base['gannon_peak_a_ph']:.2f} A/ph unblocked. The {benchmark:.2f} V/km sweep peaked at {base['static_peak_a_ph']:.2f} A/ph at {d['stress']['worst_deg']}°.",
        "comparison": rows,
        "asset": "What These Numbers Mean for a European Asset",
        "lines": [
            f"Under identical Ottawa forcing, Shield and Basin peak fields reach {ratios[0]:.2f}% and {ratios[1]:.2f}% of uniform.",
            "Layered 1D profiles miss lateral contrasts that can amplify fields in 3D, as in Sweden.",
            "Check local conductivity and network data before applying these results to an asset.",
        ],
        "mapping": f"The {storm:.2f} V/km Gannon replay and {benchmark:.2f} V/km benchmark overlap the Swedish scenario range. The {high:.2f} V/km tier reaches local gradient peaks. The {upper:.2f} V/km tier matches the high-latitude resistive 10-second estimate. These magnitudes are stress tests, neither typical 1D sedimentary basin fields nor local return periods.",
        "evt": f"The {q['years']}-year global |Dst| estimate of {q['estimate_nt']:.2f} nT (90% CI {q['lo_nt']:.2f}–{q['hi_nt']:.2f}) extrapolates beyond {v['years']} years ({v['first_year']}–{v['last_year']}). There is no single conversion to regional V/km. Magnetic latitude, local substorm dB/dt, sampling interval and lateral geology all matter.",
        "references": REFERENCES,
    }
