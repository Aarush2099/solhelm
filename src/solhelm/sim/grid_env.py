"""pandapower case24_ieee_rts grid environment coupled to DC GIC reactive losses."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandapower as pp
import pandapower.networks as pn

from solhelm.sim.gic_solver import GICNetwork, GICSolveResult, solve_gic


@dataclass(frozen=True)
class PowerFlowResult:
    """AC power flow outcome for a given GIC injection vector."""

    converged: bool
    bus_vm_pu: np.ndarray
    v_min_pu: float
    q_loss_mvar_per_trafo: np.ndarray
    total_q_loss_mvar: float


def _load_case24_network(cfg: dict[str, Any]) -> pp.pandapowerNet:
    network_name = cfg["grid"]["network_name"]
    if network_name != "case24_ieee_rts":
        raise ValueError(f"Unsupported network_name in config: {network_name}")
    return pn.case24_ieee_rts()


def compute_bus_k_coefficients(net: pp.pandapowerNet, cfg: dict[str, Any]) -> np.ndarray:
    """Compute voltage-scaled ``k_j = k_ref_500kv * (V_nom_j / v_ref_kv)`` per bus."""
    grid_cfg = cfg["grid"]
    k_ref = float(grid_cfg["k_ref_500kv"])
    v_ref_kv = float(grid_cfg["v_ref_kv"])
    vn_kv = net.bus["vn_kv"].to_numpy(dtype=np.float64)
    return k_ref * (vn_kv / v_ref_kv)


def build_synthetic_bus_coords_km(
    n_buses: int,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic synthetic (north_km, east_km) bus coordinates."""
    layout = cfg["grid"]["geo_layout"]
    span_n = float(layout["span_north_km"])
    span_e = float(layout["span_east_km"])
    seed = int(layout["layout_seed"])
    rng = np.random.default_rng(seed)
    north_km = rng.uniform(0.0, span_n, size=n_buses)
    east_km = rng.uniform(0.0, span_e, size=n_buses)
    return north_km, east_km


def build_gic_network_from_pandapower(
    net: pp.pandapowerNet,
    cfg: dict[str, Any],
) -> GICNetwork:
    """Construct DC nodal network corresponding to the pandapower AC topology."""
    grid_cfg = cfg["grid"]
    r_ground = float(grid_cfg["r_ground_ohm"])
    line_r_per_km = float(grid_cfg["line_r_ohm_per_km"])

    bus_ids = net.bus.index.to_numpy()
    bus_pos = {int(bid): idx for idx, bid in enumerate(bus_ids)}
    n_buses = len(bus_ids)

    north_km, east_km = build_synthetic_bus_coords_km(n_buses, cfg)

    from_bus_list: list[int] = []
    to_bus_list: list[int] = []
    r_ohm_list: list[float] = []
    dn_list: list[float] = []
    de_list: list[float] = []

    for _, row in net.line.iterrows():
        u = bus_pos[int(row["from_bus"])]
        v = bus_pos[int(row["to_bus"])]
        if u == v:
            continue
        dn = float(north_km[v] - north_km[u])
        de = float(east_km[v] - east_km[u])
        dist_km = float(np.hypot(dn, de))
        r_ohm = max(line_r_per_km * dist_km, line_r_per_km)
        from_bus_list.append(u)
        to_bus_list.append(v)
        r_ohm_list.append(r_ohm)
        dn_list.append(dn)
        de_list.append(de)

    y_ground_base = np.full(n_buses, 1.0 / r_ground, dtype=np.float64)

    return GICNetwork(
        n_buses=n_buses,
        from_bus=np.asarray(from_bus_list, dtype=np.int64),
        to_bus=np.asarray(to_bus_list, dtype=np.int64),
        line_resistance_ohm=np.asarray(r_ohm_list, dtype=np.float64),
        delta_north_km=np.asarray(dn_list, dtype=np.float64),
        delta_east_km=np.asarray(de_list, dtype=np.float64),
        y_ground_base_S=y_ground_base,
    )


class GridEnv:
    """Wrapper coupling a DC GIC solver to pandapower AC power flow on case24_ieee_rts."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.base_net = _load_case24_network(cfg)
        self.bus_ids = self.base_net.bus.index.to_numpy()
        self.bus_pos = {int(bid): idx for idx, bid in enumerate(self.bus_ids)}
        self.k_per_bus = compute_bus_k_coefficients(self.base_net, cfg)
        self.trafo_hv_bus_idx = np.asarray(
            [self.bus_pos[int(b)] for b in self.base_net.trafo["hv_bus"].to_numpy()],
            dtype=np.int64,
        )
        self.trafo_hv_bus_id = self.base_net.trafo["hv_bus"].to_numpy(dtype=np.int64)
        self.k_per_trafo = self.k_per_bus[self.trafo_hv_bus_idx]
        # Count transformers sharing each HV bus so substation neutral current splits
        # equally (KCL) when a bus-length GIC vector is supplied.
        unique_hv, counts_hv = np.unique(self.trafo_hv_bus_idx, return_counts=True)
        hv_count_map = dict(zip(unique_hv.tolist(), counts_hv.tolist()))
        self.trafo_hv_bus_share = np.asarray(
            [float(hv_count_map[int(idx)]) for idx in self.trafo_hv_bus_idx],
            dtype=np.float64,
        )
        self.gic_network = build_gic_network_from_pandapower(self.base_net, cfg)

    def run_power_flow_with_gic(
        self,
        gic_vector_a: np.ndarray,
        split_shared_hv_bus: bool = True,
        init: str = "auto",
    ) -> PowerFlowResult:
        """Apply ``Q_loss_j = k_j * V_pu_j * |I_eff_j|`` per transformer and run ``pp.runpp``.

        Uses ``const_i_q_percent=100.0`` so pandapower enforces the linear
        voltage dependence ``Q_loss_j = k_j * V_pu_j * |I_eff_j|`` directly
        inside the Newton-Raphson AC power flow. When a bus-length substation
        GIC vector is passed and ``split_shared_hv_bus=True``, each substation's
        neutral current is split equally across all transformers sharing that
        HV bus (KCL).

        Parameters
        ----------
        gic_vector_a:
            Array of length ``n_buses`` (substation GICs in A) or length
            ``n_trafos`` (per-transformer effective GICs in A).
        split_shared_hv_bus:
            If ``True`` (default), divide bus-level ``I_sub`` by the number of
            transformers sharing that HV bus. If ``False``, assign the full
            substation current to each transformer on that HV bus.
        """
        gic = np.asarray(gic_vector_a, dtype=np.float64)
        if gic.shape == (self.gic_network.n_buses,):
            if split_shared_hv_bus:
                i_trafo = gic[self.trafo_hv_bus_idx] / self.trafo_hv_bus_share
            else:
                i_trafo = gic[self.trafo_hv_bus_idx]
        elif gic.shape == (len(self.trafo_hv_bus_idx),):
            i_trafo = gic
        else:
            raise ValueError(
                f"gic_vector_a must have length {self.gic_network.n_buses} (buses) "
                f"or {len(self.trafo_hv_bus_idx)} (trafos), got shape {gic.shape}"
            )

        q_base_trafo = self.k_per_trafo * np.abs(i_trafo)

        net = copy.deepcopy(self.base_net)
        for idx, (bus_id, q_mvar) in enumerate(zip(self.trafo_hv_bus_id, q_base_trafo)):
            if q_mvar > 0.0:
                pp.create_load(
                    net,
                    bus=int(bus_id),
                    p_mw=0.0,
                    q_mvar=float(q_mvar),
                    const_i_q_percent=100.0,
                    name=f"gic_q_loss_trafo_{idx}",
                )

        try:
            pp.runpp(net, init=init)
            converged = bool(net.converged)
        except Exception:
            converged = False

        if not converged or len(net.res_bus) == 0:
            nan_vm = np.full(self.gic_network.n_buses, np.nan, dtype=np.float64)
            return PowerFlowResult(
                converged=False,
                bus_vm_pu=nan_vm,
                v_min_pu=float("nan"),
                q_loss_mvar_per_trafo=np.full_like(q_base_trafo, np.nan),
                total_q_loss_mvar=float("nan"),
            )

        vm_pu = net.res_bus["vm_pu"].to_numpy(dtype=np.float64)
        q_loss_trafo = q_base_trafo * vm_pu[self.trafo_hv_bus_idx]
        total_q_loss = float(np.sum(q_loss_trafo))
        return PowerFlowResult(
            converged=True,
            bus_vm_pu=vm_pu,
            v_min_pu=float(np.min(vm_pu)),
            q_loss_mvar_per_trafo=q_loss_trafo,
            total_q_loss_mvar=total_q_loss,
        )

    def evaluate_uniform_e_field(
        self,
        e_mag_vkm: float,
        blocked: bool = False,
        azimuth_deg: float | None = None,
        print_cond: bool = False,
        split_shared_hv_bus: bool = True,
    ) -> tuple[GICSolveResult, PowerFlowResult]:
        """Solve GIC and AC power flow for a uniform horizontal E-field (V/km)."""
        angle_deg = (
            float(self.cfg["grid"]["sweep_field_azimuth_deg"])
            if azimuth_deg is None
            else float(azimuth_deg)
        )
        angle_rad = np.deg2rad(angle_deg)
        e_north = float(e_mag_vkm) * float(np.cos(angle_rad))
        e_east = float(e_mag_vkm) * float(np.sin(angle_rad))

        blocked_mask = (
            np.ones(self.gic_network.n_buses, dtype=bool)
            if blocked
            else np.zeros(self.gic_network.n_buses, dtype=bool)
        )
        gic_result = solve_gic(
            self.gic_network,
            e_north_vkm=e_north,
            e_east_vkm=e_east,
            cfg=self.cfg,
            blocked_mask=blocked_mask,
            print_cond=print_cond,
        )
        pf_result = self.run_power_flow_with_gic(
            gic_result.substation_gic_A,
            split_shared_hv_bus=split_shared_hv_bus,
        )
        return gic_result, pf_result
