"""Pure-NumPy Lehtinen–Pirjola DC nodal GIC solver (admittance form)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GICNetwork:
    """DC representation of a transmission network for Lehtinen–Pirjola solves."""

    n_buses: int
    from_bus: np.ndarray
    to_bus: np.ndarray
    line_resistance_ohm: np.ndarray
    delta_north_km: np.ndarray
    delta_east_km: np.ndarray
    y_ground_base_S: np.ndarray

    @property
    def line_conductance_S(self) -> np.ndarray:
        return 1.0 / self.line_resistance_ohm


@dataclass(frozen=True)
class GICSolveResult:
    """Outputs and diagnostics from a single DC nodal solve."""

    node_voltage_V: np.ndarray
    substation_gic_A: np.ndarray
    line_gic_A: np.ndarray
    condition_number: float


def build_network_admittance(network: GICNetwork) -> np.ndarray:
    """Assemble symmetric DC nodal admittance matrix Y_net (S)."""
    n = network.n_buses
    y_net = np.zeros((n, n), dtype=np.float64)
    g_line = network.line_conductance_S
    for u, v, g in zip(network.from_bus, network.to_bus, g_line):
        if u == v:
            continue
        y_net[u, u] += g
        y_net[v, v] += g
        y_net[u, v] -= g
        y_net[v, u] -= g
    return y_net


def build_equivalent_current(
    network: GICNetwork,
    e_north_vkm: float,
    e_east_vkm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute induced line DC voltages (V) and Norton nodal injections J_eq (A)."""
    v_line = e_north_vkm * network.delta_north_km + e_east_vkm * network.delta_east_km
    g_line = network.line_conductance_S
    j_eq = np.zeros(network.n_buses, dtype=np.float64)
    for u, v, g, v_uv in zip(network.from_bus, network.to_bus, g_line, v_line):
        if u == v:
            continue
        i_src = g * v_uv
        j_eq[u] -= i_src
        j_eq[v] += i_src
    return v_line, j_eq


def solve_gic(
    network: GICNetwork,
    e_north_vkm: float,
    e_east_vkm: float,
    cfg: dict[str, Any],
    blocked_mask: np.ndarray | None = None,
    print_cond: bool = False,
) -> GICSolveResult:
    """Solve ``(Y_g + Y_net) V = J_eq`` and ``I_sub = Y_g V`` via NumPy.

    DC physics and solver regularization are kept separate in ``cfg["grid"]``:
    - ``r_block_ohm`` is the physical blocking resistance (ohm).
    - ``y_floor_S`` is the solver-only numerical admittance floor (S) used for
      a DC open-neutral blocked substation.

    By default, blocked substations receive ``Y_g[i] = y_floor_S`` (DC open).
    Pass ``print_cond=True`` to log both config values and the condition number.
    Checks the condition number of ``Y_g + Y_net`` before solving and raises
    ``ValueError`` loudly if it exceeds ``cond_number_limit`` from ``cfg``.
    """
    grid_cfg = cfg["grid"]
    r_block_ohm = float(grid_cfg["r_block_ohm"])
    y_floor_S = float(grid_cfg["y_floor_S"])
    cond_limit = float(grid_cfg["cond_number_limit"])

    y_g_diag = np.array(network.y_ground_base_S, dtype=np.float64, copy=True)
    if y_g_diag.shape != (network.n_buses,):
        raise ValueError(
            f"y_ground_base_S must have shape ({network.n_buses},), got {y_g_diag.shape}"
        )

    if blocked_mask is not None:
        mask = np.asarray(blocked_mask, dtype=bool)
        if mask.shape != (network.n_buses,):
            raise ValueError(
                f"blocked_mask must have shape ({network.n_buses},), got {mask.shape}"
            )
        y_g_diag[mask] = y_floor_S

    y_g = np.diag(y_g_diag)
    y_net = build_network_admittance(network)
    system_matrix = y_g + y_net

    cond_num = float(np.linalg.cond(system_matrix))
    if print_cond:
        print(
            f"cond(Y_g + Y_net) = {cond_num:.3e} (limit = {cond_limit:.3e}) | "
            f"r_block_ohm={r_block_ohm:.3e} | y_floor_S={y_floor_S:.3e}"
        )
    if not np.isfinite(cond_num) or cond_num > cond_limit:
        raise ValueError(
            f"Condition number of (Y_g + Y_net) is {cond_num:.3e}, "
            f"exceeding limit {cond_limit:.3e}"
        )

    v_line, j_eq = build_equivalent_current(network, float(e_north_vkm), float(e_east_vkm))
    node_voltage = np.linalg.solve(system_matrix, j_eq)
    substation_gic = y_g_diag * node_voltage

    g_line = network.line_conductance_S
    line_gic = g_line * (
        node_voltage[network.from_bus] - node_voltage[network.to_bus] + v_line
    )

    return GICSolveResult(
        node_voltage_V=node_voltage,
        substation_gic_A=substation_gic,
        line_gic_A=line_gic,
        condition_number=cond_num,
    )
