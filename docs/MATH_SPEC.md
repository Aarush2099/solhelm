# Solhelm — Technical & Mathematical Specification (v1.0)

## 1. Time Indexing, Forecast Horizon & Anti-Leakage Contract

A common trap in space-weather ML is feeding NASA OMNI 1-minute data directly into a forecaster while claiming 30–60 minutes of advance warning. Because OMNI 1-min is **already time-shifted to Earth's bow-shock nose**, using it naively leaks future solar wind arrivals.

* **Base sampling cadence:** $\Delta t = 1\text{ minute}$.
* **Decision / forecast horizon:** $H = 30\text{ minutes}$ (configurable to $H \in \{15, 30, 60\}$ min).
* **Input telemetry:** Prefer **unshifted L1 spacecraft telemetry** (DSCOVR / ACE at the L1 Lagrange point, ~1.5 million km sunward). Note DSCOVR operational telemetry begins mid-2016; pre-2016 storms (e.g., 2003, 2015) require ACE or causally shifted OMNI.
* **Strict Causal Invariant (Unit-Test Enforced):**

$$\text{Features } \mathbf{X}_t \text{ may ONLY depend on timestamps } s \le t, \quad \text{Target } Y_t \text{ depends strictly on } \tau \in (t, t + H].$$

---

## 2. Dataset & Zero-Leakage Storm Split Protocol

**Rule:** Never perform random row-level train/val/test splits on geomagnetic time series. Every split must be partitioned **by distinct storm event**, with at least a 72-hour buffer around each storm window.

### Benchmark SuperMAG Ground Stations

* **Primary pilot station:** `OTT` (Ottawa, Canada)
* **Expansion stations (Phase 2/4):** `MEA` (Meanook), `STJ` (St. John's), `YKC` (Yellowknife), `BFE` (Brorfelde)

### Historical example only (superseded by the locked storm protocol)

The illustrative dates below do not define the released evaluation. The [storm protocol](STORM_PROTOCOL.md) uses 1998–2002 for training, 2003–2016 for calibration and 2017 onward for the locked test through DST0444. See the [internal fold limitation](RELEASE_READINESS.md). DST0445–DST0447 remain sealed.

| Split | Role | Historical Storm Events (UTC Windows) | Storm Class |
| --- | --- | --- | --- |
| **Train ($\mathcal{D}_{\text{train}}$)** | Fit ML quantile forecaster $f_\theta$ | Oct 28 – Nov 2, 2003; Nov 19 – 22, 2003; Mar 16 – 19, 2015; Jun 21 – 25, 2015; Sep 6 – 10, 2017; Aug 24 – 28, 2018; Mar 22 – 26, 2023 | G3 – G5 |
| **Calibration ($\mathcal{D}_{\text{cal}}$)** | Compute Split Conformal quantile $\hat{q}$ | Apr 22 – 26, 2023; Nov 4 – 7, 2023; Dec 1 – 3, 2023; Mar 23 – 26, 2024 | G3 – G4 |
| **Test ($\mathcal{D}_{\text{test}}$)** | Frozen unseen evaluation & demo | May 10 – 14, 2024 (Gannon Storm); Oct 9 – 12, 2024 (Severe G4 Storm) | G4 – G5 |

---

## 3. Feature Set & Target Variable Definition

### Input Feature Vector $\mathbf{X}_t$

Lookback windows $w \in \{5, 15, 30, 60, 180\}\text{ min}$ ending at time $t$:

1. Raw L1 Solar Wind & IMF (GSM): $B_x, B_y, B_z$ (nT), $v_{\text{sw}}$ (km/s), $n_p$ ($\text{cm}^{-3}$), $P_{\text{dyn}} = 1.6726 \times 10^{-6} \, n_p \, v_{\text{sw}}^2$ (nPa).
2. Newell coupling function: $\frac{d\Phi_{\text{MP}}}{dt} = v_{\text{sw}}^{4/3} B_T^{2/3} \sin^{8/3}(\theta_c/2)$, where $B_T = \sqrt{B_y^2 + B_z^2}$, $\theta_c = \operatorname{atan2}(|B_y|, B_z)$.
3. Half-wave rectifier electric field: $E_y = -v_{\text{sw}} \min(B_z, 0)$.
4. Rolling statistics, finite-difference ramps, current ground state $\|d\mathbf{B}/dt\|_t$, cyclical MLT and Day-of-Year encodings.

### Target Variable $Y_t$

$$g_t = \sqrt{\left(\frac{B_{N,t} - B_{N,t-1}}{\Delta t}\right)^2 + \left(\frac{B_{E,t} - B_{E,t-1}}{\Delta t}\right)^2} \quad [\text{nT/min}]$$

$$Y_t = \max_{\tau \in \{t+1, \dots, t+H\}} g_\tau$$

---

## 4. Grid Physics Coupling Pipeline (`sim/`)

### Step 4.1 — Magnetic Field $\to$ Surface Geoelectric Field $\mathbf{E}(t)$

Causal linear FIR convolution with $h(t) = 0$ for $t < 0$ (no circular FFT multiplication). For a homogeneous 1D half-space with conductivity $\sigma$ and permeability $\mu_0$:

$$E(t) = \frac{1}{\sqrt{\pi \mu_0 \sigma}} \int_0^\infty \frac{1}{\sqrt{u}} \frac{\partial B}{\partial t}(t - u) \, du$$

### Step 4.2 — Geoelectric Field $\to$ Substation Neutral GICs (Lehtinen–Pirjola Admittance Form)

$$V_{ij}(t) = E_N(t)\Delta L_{ij}^N + E_E(t)\Delta L_{ij}^E$$

$$(\mathbf{Y}_g + \mathbf{Y}_{\text{net}})\mathbf{V} = \mathbf{J}_{\text{eq}}, \qquad \mathbf{I}_{\text{sub}} = \mathbf{Y}_g \mathbf{V}$$

Blocking substation $i$ is parameterized separately into DC physics (`r_block_ohm = 1.0e6` ohm in `configs/default.yaml`) and a solver-only numerical open-neutral floor (`y_floor_S = 1.0e-9` S). In the DC-open blocked solve, $Y_{g,i} = y_{\text{floor}}$. Check the condition number of $(\mathbf{Y}_g + \mathbf{Y}_{\text{net}})$ before solving and fail loudly above `1e12`.

### Step 4.3 — Transformer GIC $\to$ Reactive Power Loss ($Q_{\text{loss}}$)

$$Q_{\text{loss}, j}(t) = k_j \cdot V_{\text{pu}, j} \cdot \left\vert{}I_{\text{eff}, j}(t)\right\vert{} \quad \text{[MVAR]}$$

Reference range at 500 kV: $k_{\text{ref},500\text{kV}} \in [0.66, 1.18]\text{ MVAR/A}$ (default midpoint `0.92`). Scaled per bus nominal voltage:

$$k_j = k_{\text{ref},500\text{kV}} \cdot \frac{V_{\text{nom},j}}{500\text{ kV}}$$

**Shared HV-bus neutral-current split (KCL):** When $m_b$ transformers share HV bus $b$, substation neutral current splits equally across those transformers:

$$I_{\text{eff}, j}(t) = \frac{I_{\text{sub}, b}(t)}{m_b}$$

*(Assumes equal DC winding resistance across transformers sharing an HV bus; `case24_ieee_rts` has identical 400 MVA, 230/138 kV ratings, `vkr_percent = 0.92%`, and `tap_pos = 1.0` on all 5 units, with $m_{23}=1$, $m_{10}=2$, $m_{11}=2$. However, trafos 1 & 2 connect to `lv_bus = 8` with `tap_step_percent = 3.0%` (`tap_ratio = 1.03`), while trafos 3 & 4 connect to `lv_bus = 9` with `tap_step_percent = 2.0%` (`tap_ratio = 1.02`), so the pairs are **not strictly electrically matched** — equal `1/m_b` splitting is a KCL-conserving approximation pending a full multi-voltage DC winding model. On `E = 12.0 V/km` unblocked, splitting eliminates double-counting at buses 10 and 11, reducing `sum(|I_eff|)` from `2586.99 A` to `1509.21 A` and `total_Q_loss` from `978.48 MVAR` to `596.36 MVAR`.)*

### Step 4.4 — AC Power Flow & Voltage Thresholds

- `v_warn_pu = 0.95`
- `v_policy_pu = 0.92`
- `v_crit_pu = 0.90`

$$\text{Collapse}_t = \mathbb{I}\!\left[\neg\text{converged}(t) \lor \min_{b \in \mathcal{B}} V_{b,t} < V_{\text{crit}}\right]$$

---

## 5. Conformal Prediction Mathematics (`models/` & `control/`)

### Stage A — One-Sided Split CQR

$$s_i = Y_i - \hat{q}_{1-\alpha}(\mathbf{X}_i), \qquad \hat{\delta}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_1, \dots, s_n\},\; \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}\right)$$

If $\lceil (n + 1)(1 - \alpha) \rceil > n$, return $+\infty$. At test time: $\hat{U}_t(\alpha) = \hat{q}_{1-\alpha}(\mathbf{X}_t) + \hat{\delta}_{1-\alpha}$.

### Stage B — Adaptive Conformal Inference (ACI)

$$\text{err}_{t-H} = \mathbb{I}[Y_{t-H} > \hat{U}_{t-H}(\alpha_{t-H})], \qquad \alpha_{t+1} = \operatorname{clip}\!\left(\alpha_t + \gamma(\alpha - \text{err}_{t-H}),\; \alpha_{\min},\; \alpha_{\max}\right)$$

---

## 6. Switching Policy & Explicit Cost Accounting

Minimum dwell time $D_{\min} = 15\text{ min}$ once engaged.

$$J(\pi) = \sum_{t=1}^{T} \left(C_{\text{switch}} \cdot \mathbb{I}[u_t = 1 \land u_{t-1} = 0] + C_{\text{hold}} \cdot u_t + C_{\text{collapse}} \cdot \text{Collapse}_t(u_t)\right)$$

Default weights: $C_{\text{switch}} = 10$, $C_{\text{hold}} = 0.2/\text{min}$, $C_{\text{collapse}} = 5000/\text{event-min}$.

---

## 7. Verification Invariants

1. `test_causality`: No nonzero impulse response taps for $t < 0$; causal convolution output at $t$ does not depend on inputs at $s > t$.
2. `test_physics_monotonicity`: $V_{\min}$ is non-increasing as $E$ increases in both unblocked and blocked runs; blocking reduces $|I_{\text{GIC}}|$.
3. `test_conformal_edge_cases`: Verify exact finite vs. $+\infty$ finite-sample quantile thresholds in code.

---

## 8. Sensitivity of storm-range voltage crossings

The coefficient $k_{\text{ref}} \in \{0.66, 0.92, 1.18\}\text{ MVAR/A}$ and the shared-HV-bus split (on/off) were run across six combinations using a consistent Newton–Raphson setting (`max_iteration = 100`, warm start from the previous $E$-step, tolerance `1e-8` MVA), on `case24_ieee_rts`, sweeping $E$ from `0` to `15 V/km` in `0.1 V/km` steps.

- The `0.92 p.u.` crossing lies in `[4.3, 9.6] V/km` across all six combinations and inside the `2–12 V/km` storm range in every case.
- The `0.90 p.u.` crossing lies in `[6.9, 15.5] V/km`. For `k_ref = 0.66` with the split on, no crossing occurs within the `0–15 V/km` sweep; an extended run places it between `15.4` and `15.5 V/km` (`V_min = 0.900232` at `15.4 V/km`, `0.899895` at `15.5 V/km`) — **outside the sweep**. For `k_ref = 0.66` with the split off, the crossing is at `12.3 V/km`, also outside the storm range.
- All `906` solves in the consistent sweep converged. Earlier non-convergence at `9.5`, `12.1`, and `13.9 V/km` occurred under `pandapower`'s default `max_iteration = 10` and is not a physical limit.
- `pandapower 3.3.3` has no continuation power flow module. The warm-start procedure follows the operating branch and does not locate the voltage-collapse point. The reported crossings are the first thresholds reached on that branch.

The primary result is the 0.92 p.u. crossing; the 0.90 p.u. crossing is reported as a sensitivity range.

### 8.1 Negative Finding: ACTIVSg200 (Illinois 200-Bus) Real-WGS84 GIC Sweep

We evaluated `case_illinois200` (Texas A&M ACTIVSg200) as a candidate bulk-grid benchmark alongside `case24_ieee_rts`. An initial comparison using `case24`'s synthetic `400 × 400 km` layout (`layout_seed = 42`, `34,595 km` total line length, median `186.6 km`) produced an apparent `0.92 p.u.` crossing at `4.0 V/km` (`k_ref = 0.92`, `split = True`).

Replacing those synthetic coordinates with the official Texas A&M ACTIVSg200 WGS84 substation coordinates (111 substations mapped to all 200 buses; 156 inter-substation DC branches; total line length `2,560 km`, median `13.4 km`, ~`13.5×` shorter; `r_ground_ohm = 0.2 ohm`) makes ACTIVSg200 **stiffer** than `case24_ieee_rts`:

| `k_ref` (MVAR/A) | `split` | `V_min` @ `E = 0` | `0.95 p.u.` (V/km) | `0.92 p.u.` (V/km) | `0.90 p.u.` (V/km) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.66 | True | 0.985523 | 9.1 | 14.8 | > 15.0 |
| 0.66 | False | 0.985523 | 5.2 | 9.5 | 12.1 |
| 0.92 | True | 0.985523 | 6.5 | **10.6** | 12.9 |
| 0.92 | False | 0.985523 | 3.7 | 6.8 | 8.7 |
| 1.18 | True | 0.985523 | 5.1 | 8.3 | 10.1 |
| 1.18 | False | 0.985523 | 2.9 | 5.3 | 6.8 |

At `k_ref = 0.92`, `split = True`, the `0.92 p.u.` crossing is **`10.6 V/km`** (vs. `6.9 V/km` on `case24_ieee_rts`). **Conclusion:** ACTIVSg200 is dropped as a benchmark; `case24_ieee_rts` remains the locked benchmark grid.

*Provenance (Texas A&M ACTIVSg200 mirror via ARPA-E DR POWER / `egriddata.org`; no public `.gic` file available):*
- PowerWorld AUX (111 substations, 200 buses): `https://egriddata.org/sites/default/files/ACTIVSg200_0` — SHA-256 `f4c73106e7d7c058ddb9e7f3b7e89f861ddd941218d5eae7b306a54a56fda128`
- MATPOWER case: `https://egriddata.org/sites/default/files/case_ACTIVSg200` — SHA-256 `4297298382b735157b8789cb4ae464cf97e97d799e963d8cf7fb3b358161db54`
