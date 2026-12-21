# Solhelm — Agent Engineering Rules (Antigravity)

Authoritative specification: [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

## Non-Negotiable Invariants

1. **Strict Causality:** Features at time $t$ may only depend on timestamps $s \le t$. Targets depend strictly on $\tau \in (t, t+H]$. Never use circular FFT multiplication for surface impedance convolution; always use causal linear FIR convolution with $h(t) = 0$ for $t < 0$.
2. **Zero-Leakage Storm Splits:** Partition datasets strictly by distinct storm event with ≥ 72-hour buffers; never perform random row-level splits.
3. **Config-Driven Constants:** Every physical constant (`k_ref_500kv`, `v_ref_kv`, `r_block_ohm`, `y_floor_S`, `v_warn_pu`, `v_policy_pu`, `v_crit_pu`, `mu_0_H_per_m`, `earth_conductivity_S_per_m`, etc.) lives in `configs/default.yaml`. Never hardcode physical constants in source modules.
4. **Numerical Conditioning:** Solve Lehtinen–Pirjola in admittance form `(Y_g + Y_net) V = J_eq`, `I_sub = Y_g V` using `numpy.linalg.solve`. Check the condition number before solving and fail loudly if it exceeds `cond_number_limit` (`1e12`).
5. **Blocked Substations:** Keep DC physics (`r_block_ohm: 1.0e6`) separate from the solver-only open-neutral floor (`y_floor_S: 1.0e-9`). Always read both from config; never hardcode `0`.
6. **Python Environment:** Use Python 3.12 in `.venv` (do not use Python 3.14 or 3.15).
7. **Verification:** Run `pytest -v` after modifying physics, causality, or conformal logic.
