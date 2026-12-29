"""Public replay allowlist. No input instrument channels are serialized."""

import json

import pandas as pd

from solhelm import app_data as app

from .exposure import NOTICE


def replays(summary, geo):
    available = app.build_availability_matrix()
    columns = [
        "e_mag_vkm",
        "u95_mondrian",
        "u95_marginal",
        "q50",
        "regime",
        "nan_hold_active",
    ]
    for suffix in ["unblocked", "naive", "marginal", "solhelm"]:
        columns.extend(["max_ieff_" + suffix, "v_min_" + suffix])
        if suffix != "unblocked":
            columns.append("blocker_state_" + suffix)
    presets = []
    for p in app.PRESETS:
        match = available[
            (available.storm_id == p.storm_id)
            & (available.k_ref == p.k_ref)
            & (available.split == p.split)
            & (available.fleet_id == p.fleet_id)
            & (available.threshold_vkm == p.threshold_vkm)
        ]
        df = app.load_replay_df(match.file_path.item())
        if not df.ts.diff().dropna().eq(pd.Timedelta(minutes=1)).all():
            raise ValueError("Replay time gap")
        ref = app.get_summary_ledger_slice(
            summary, p.storm_id, p.k_ref, p.split, p.fleet_id, p.threshold_vkm
        )
        calc = app.compute_ledger_from_df(
            df, app.load_target_y(p.storm_id, df.ts), p.threshold_vkm
        )
        for policy, values in calc.items():
            if any(ref[policy][k] != v for k, v in values.items()):
                raise ValueError((p.preset_id, policy))
        presets.append(
            {
                "id": p.preset_id,
                "label": p.label,
                "storm": p.storm_id,
                "threshold_vkm": p.threshold_vkm,
                "fleet": p.fleet_id,
                "k_ref": p.k_ref,
                "split": p.split,
                "ledger": ref,
                "start_utc": df.timestamp_utc.iloc[0],
                "minutes": json.loads(
                    df[columns].to_json(orient="values", double_precision=6)
                ),
            }
        )
    v, g = app.load_peak_bus_maps()
    hero = app.PRESETS[0]
    keys = [
        "timestamp_utc",
        "fleet_id",
        "policy",
        "armed",
        "bus_id",
        "substation_state",
    ]

    def select(df):
        return df[
            (df.k_ref == hero.k_ref)
            & (df.split == hero.split)
            & df.fleet_id.isin([hero.fleet_id, app.PRESETS[2].fleet_id])
        ]

    maps = (
        select(v)
        .merge(select(g), on=keys + ["k_ref", "split"], validate="one_to_one")
        .sort_values("bus_id")
    )
    instant = maps[
        (maps.timestamp_utc == geo["peak_utc"])
        & (maps.fleet_id == hero.fleet_id)
        & (maps.policy == "do_nothing")
    ]
    peak = {
        "source": "DST0429_peak_substation_gic_long_nh5.csv, do_nothing, absolute neutral / three",
        "utc": geo["peak_utc"],
        "case_bus_a_ph": {
            str(i + 1): abs(x) / 3 for i, x in zip(instant.bus_id, instant.gic_sub_A)
        },
    }
    states = []
    for (fleet, policy, ts), group in maps.groupby(
        ["fleet_id", "policy", "timestamp_utc"]
    ):
        if group.bus_id.tolist() != list(range(len(summary["bus_coords"]))):
            raise ValueError("Incomplete bus map")
        states.append(
            [
                fleet,
                policy,
                ts,
                int(group.armed.iloc[0]),
                group.vm_pu.tolist(),
                group.gic_sub_A.tolist(),
                group.substation_state.tolist(),
            ]
        )
    return {
        "disclaimer": NOTICE,
        "columns": columns,
        "presets": presets,
        "topology": app.get_case24_topology(),
        "map_note": "Locked primary threshold maps only, independent of alternative preset schedules. Bus arrays ordered by ascending case number.",
        "map_threshold_vkm": min(x.threshold_vkm for x in app.PRESETS),
        "map_k_ref": hero.k_ref,
        "map_split": hero.split,
        "map_columns": [
            "fleet",
            "policy",
            "utc",
            "armed",
            "bus_pu",
            "neutral_a",
            "states",
        ],
        "maps": states,
    }, peak
