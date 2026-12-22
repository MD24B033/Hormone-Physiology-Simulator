# Hormone Physiology Analyser — design specification

This document records the original model design. See the [README](../README.md)
for the current implementation and [section 9](#9-what-changed-during-implementation)
for changes made during testing.

Educational model. Not for clinical use.

---

## 1. Folder structure

```
hormone-physiology-analyser/
├── pyproject.toml              # build config, ruff + black + pytest settings
├── requirements.txt            # pinned runtime deps (mirrors pyproject)
├── Makefile                    # run / test / lint / format / all
├── README.md
├── .gitignore
├── app/                                  # Streamlit UI (thin: calls src/hpa only)
│   ├── Home.py                           # entry: landing + nav
│   ├── pages/
│   │   ├── 1_Overview.py                 # endocrine graph, click node -> LaTeX equations
│   │   ├── 2_Simulator.py                # axis picker, sliders, time courses, steady state
│   │   ├── 3_Propagation.py              # perturbation -> ranked %change + path highlight
│   │   ├── 4_Receptor_Lab.py             # occupancy/response, spare receptors, desensitisation
│   │   ├── 5_Sensitivity.py              # tornado charts, Sobol indices
│   │   └── 6_Scenarios.py                # clinical presets vs healthy baseline
│   └── components/
│       ├── controls.py                   # parameter sliders generated from the schema
│       ├── figures.py                    # Plotly factories (time course, heatmap, tornado, bar)
│       ├── graph_view.py                 # networkx -> Plotly network diagram
│       └── downloads.py                  # CSV + PNG/HTML download buttons
├── src/hpa/
│   ├── __init__.py
│   ├── core/
│   │   ├── units.py            # unit registry, unit-annotated quantities, conversions
│   │   ├── schemas.py          # pydantic v2 base models: Parameter, ParamSet, StateSpec
│   │   ├── model.py            # ODEModel ABC: state_names, rhs(), defaults, jacobian hook
│   │   ├── solve.py            # solve_ivp wrapper (LSODA/BDF), non-negativity guard
│   │   ├── steady_state.py     # root-find + long-integration fallback
│   │   └── registry.py         # YAML -> model/hormone/receptor objects (no engine edits)
│   ├── models/
│   │   ├── kinetics.py          # M1 one-compartment PK + protein binding
│   │   ├── binding.py           # M2 mass action, Hill, operational model
│   │   ├── receptor_dynamics.py # M3 synthesis/degradation, internalisation, desensitisation
│   │   ├── effects.py           # M5 phenomenological receptor activation -> tissue output
│   │   └── axes/
│   │       ├── __init__.py
│   │       ├── thyroid.py      # M4a HPT  (TRH -> TSH -> T4/T3)
│   │       ├── adrenal.py      # M4b HPA  (CRH -> ACTH -> cortisol, circadian)
│   │       └── glucose.py      # M4c glucose-insulin-glucagon (Bergman-style)
│   ├── graph/
│   │   ├── build.py            # build networkx DiGraph from config
│   │   └── propagate.py        # M6 perturbation propagation + ranking
│   ├── analysis/
│   │   ├── compare.py           # baseline vs perturbed runs
│   │   ├── local_sensitivity.py # normalised derivatives (elasticities)
│   │   ├── sobol.py             # SALib global sensitivity
│   │   ├── sweeps.py            # 1D curves, 2D heatmaps
│   │   ├── dose_response.py     # curve generator for any hormone-receptor pair
│   │   └── scenarios.py         # clinical presets loader + explanations
│   ├── io/
│   │   └── export.py           # tidy DataFrame -> CSV bytes, figure -> PNG/HTML
│   └── config/
│       ├── hormones.yaml       # per-hormone kinetics + units + sources
│       ├── receptors.yaml      # per-receptor binding + dynamics + units
│       ├── axes/
│       │   ├── thyroid.yaml
│       │   ├── adrenal.yaml
│       │   └── glucose.yaml
│       ├── effects.yaml        # phenomenological tissue mappings
│       ├── graph.yaml          # nodes + signed edges of the endocrine graph
│       └── scenarios.yaml      # clinical presets as parameter overrides + prose
├── tests/
│   ├── test_units.py
│   ├── test_kinetics.py         # analytic: half-life decay
│   ├── test_binding.py          # analytic: L/(L+Kd), Hill at EC50, operational EC50
│   ├── test_receptor_dynamics.py
│   ├── test_axes_thyroid.py     # steady state, feedback restoration
│   ├── test_axes_adrenal.py     # steady state, circadian peak timing
│   ├── test_axes_glucose.py     # IVGTT return to basal, S_I effect direction
│   ├── test_steady_state.py     # root-find agrees with long integration
│   ├── test_propagation.py      # null perturbation -> 0% change; sign of known paths
│   ├── test_analysis.py         # sweeps, local sensitivity, Sobol smoke test
│   ├── test_scenarios.py        # each preset solves, non-negative, right direction
│   └── test_configs.py          # every YAML validates against its schema
└── docs/
    ├── design.md               # this file
    ├── equations.md            # LaTeX reference used by the UI
```

Note on the package name: `hpa` is also the usual abbreviation for the
hypothalamic–pituitary–adrenal axis. To avoid confusion the adrenal axis module is called
`axes/adrenal.py`, never `hpa.py`.

---

## 2. Core abstractions

**`ODEModel` (ABC)** — every model implements:

| member | meaning |
| --- | --- |
| `state_names: tuple[str, ...]` | explicit state vector order |
| `state_units: tuple[str, ...]` | unit per state |
| `time_unit: str` | `"h"` for the thyroid/adrenal axes, `"min"` for glucose |
| `params: ParamSet` | pydantic object; every field carries value + unit + source |
| `rhs(t, y, p) -> np.ndarray` | the derivative |
| `initial_state() -> np.ndarray` | literature-plausible baseline |
| `outputs(t, y, p) -> dict` | derived observables (free fractions, occupancy, effects) |
| `latex() -> list[str]` | equations for the Overview page |

Models declare their own time unit; the engine converts when coupling models in the graph.

**Parameters.** pydantic v2. Each parameter is `Parameter(value, unit, bounds, source,
description)`. Bounds drive the UI slider ranges *and* the SALib problem definition, so
sliders and sensitivity analysis never need separately maintained range tables.

**Solvers.** `solve_ivp` with `method="LSODA"` by default and `"BDF"` as the stiff fallback,
`rtol=1e-8`, `atol=1e-10`. Negative states are a modelling error, not something to clip
silently: `solve.py` checks `y >= -atol` and raises `NonNegativityError` naming the offending
state. Where a rate must not go negative the equation itself uses `max(0, ·)` inside the RHS,
and the docstring says so.

**Steady state.** `scipy.optimize.root(fun, x0, method="hybr")` from the baseline state.
Accept only if `||f(x*)||_inf < tol` and `x* >= 0`. Otherwise fall back to integrating for
200× the slowest time constant and re-checking `||f||`. If both fail, raise with diagnostics
rather than return a wrong fixed point.

---

## 3. Module equations

### M1 — Hormone kinetics (`models/kinetics.py`)

One compartment, first-order elimination, optional single-protein binding.
State: `C_tot` (total plasma concentration).

$$\frac{dC_{tot}}{dt} \;=\; \frac{S(t)}{V_d} \;-\; k_{el}\,C_{free},
\qquad k_{el}=\frac{\ln 2}{t_{1/2}},\qquad CL = k_{el}V_d$$

Clearance acts on free hormone (free hormone hypothesis). With a single binding protein of
capacity $B_{max}$ and dissociation constant $K_{bp}$, conservation
$C_{tot}=C_f+\dfrac{B_{max}C_f}{K_{bp}+C_f}$ gives the closed form

$$C_f=\tfrac{1}{2}\Big[(C_{tot}-B_{max}-K_{bp})+\sqrt{(C_{tot}-B_{max}-K_{bp})^2+4K_{bp}C_{tot}}\Big]$$

which reduces to $C_f=C_{tot}$ when $B_{max}=0$. Free fraction $f_u=C_f/C_{tot}$.

Analytic check: $S=0$, $B_{max}=0$ gives $C(t)=C_0e^{-k_{el}t}$ and $C(t_{1/2})=C_0/2$.

Defaults (sources cited in docstrings): T4 $t_{1/2}=7$ d, $f_u\approx0.0003$ (TBG/TTR/albumin);
T3 $t_{1/2}=1$ d, $f_u\approx0.003$; cortisol $t_{1/2}=70$ min, $f_u\approx0.05$ (CBG);
ACTH $t_{1/2}=10$ min; TSH $t_{1/2}=60$ min; insulin $t_{1/2}=5$ min; glucagon $t_{1/2}=6$ min.

### M2 — Receptor binding (`models/binding.py`)

Mass action, state `LR`:

$$\frac{d[LR]}{dt}=k_{on}[L_f][R_{free}]-k_{off}[LR],\qquad
[R_{free}]=R_{tot}-[LR],\qquad K_d=\frac{k_{off}}{k_{on}}$$

Equilibrium occupancy with ligand in excess:

$$\rho=\frac{[LR]}{R_{tot}}=\frac{[L]}{[L]+K_d}$$

With depletion ($R_{tot}$ not negligible) the equilibrium is the physical root of
$[LR]^2-(L_{tot}+R_{tot}+K_d)[LR]+L_{tot}R_{tot}=0$:

$$[LR]=\tfrac{1}{2}\Big[(L_{tot}+R_{tot}+K_d)-\sqrt{(L_{tot}+R_{tot}+K_d)^2-4L_{tot}R_{tot}}\Big]$$

Empirical Hill response:

$$E=E_{max}\frac{[L]^n}{EC_{50}^n+[L]^n}\quad\Rightarrow\quad E(EC_{50})=\tfrac{1}{2}E_{max}$$

Operational (Black–Leff) model, with transducer ratio $\tau=R_{tot}/K_E$:

$$E=E_{max}\frac{\tau^n[L]^n}{\big([L]+K_A\big)^n+\tau^n[L]^n}
\qquad\xrightarrow{\;n=1\;}\qquad
E=E_{max}\frac{\tau[L]}{(1+\tau)[L]+K_A}$$

For $n=1$ the system maximum is $E_{max}\tau/(1+\tau)$ and

$$EC_{50}=\frac{K_A}{1+\tau}$$

**Spare receptors fall out of this.** When $\tau>1$, $EC_{50}<K_A$: a maximal response at
sub-maximal occupancy. Because $\tau\propto R_{tot}$, reducing receptor density first shifts
$EC_{50}$ rightwards with little loss of maximum (the spare-receptor reserve), and only
depresses the maximum once $\tau\lesssim1$. That is the Receptor Lab demo, with no
special-casing anywhere in the code.

### M3 — Receptor dynamics (`models/receptor_dynamics.py`)

States: surface receptors $R_s$, internalised pool $R_i$, slow synthesis modulator $u$,
desensitisation gain $\sigma$. Occupancy $\rho=\rho(L_f,R_s)$ from M2.

$$\frac{dR_s}{dt}=k_{syn}u-\big(k_{deg}+k_{int}\rho\big)R_s+k_{rec}R_i$$

$$\frac{dR_i}{dt}=k_{int}\rho R_s-\big(k_{rec}+k_{deg,i}\big)R_i$$

Slow ligand-dependent up/down-regulation of synthesis (timescale $\tau_{up}$, hours–days):

$$\frac{du}{dt}=\frac{u_\infty(\rho)-u}{\tau_{up}},\qquad
u_\infty(\rho)=\frac{K_{up}+\rho_{ref}}{K_{up}+\rho}$$

so $u_\infty=1$ at the reference occupancy, $>1$ when chronically under-stimulated
(up-regulation) and $<1$ when chronically over-stimulated (down-regulation).

Faster desensitisation of coupling efficiency (timescale $\tau_{des}$, minutes–hours):

$$\frac{d\sigma}{dt}=\frac{\sigma_\infty(\rho)-\sigma}{\tau_{des}},\qquad
\sigma_\infty(\rho)=1-d_{max}\frac{\rho^{h}}{K_{des}^{h}+\rho^{h}}$$

The effective response couples back into M2 through the transducer ratio:

$$\tau_{\text{eff}}=s\,\sigma\,\frac{R_s}{K_E}$$

where $s$ is the user-facing **receptor sensitivity** multiplier (1 = normal). This single
parameter is what the receptor-resistance scenario and the sensitivity sliders change.

Unstimulated steady state (test target): $\rho=0\Rightarrow R_s^*=k_{syn}/k_{deg}$, $R_i^*=0$,
$u^*=u_\infty(0)$, $\sigma^*=1$.

### M4a — Hypothalamic–pituitary–thyroid axis (`models/axes/thyroid.py`)

Time unit: hours. States: $H$ (TRH), $T$ (TSH), $A$ (T4), $C$ (T3).

$$\frac{dH}{dt}=S_H d(t)-k_H H$$

$$\frac{dT}{dt}=S_T\underbrace{\frac{H}{H+K_H}}_{\text{TRH drive}}\cdot
\underbrace{\frac{1}{1+\left(F/K_F\right)^{n_F}}}_{\text{T3 negative feedback}}-k_T T$$

$$\frac{dA}{dt}=S_A\,G_{thy}\left(\frac{T^{m}}{T^{m}+K_T^{m}}+a_{TRAb}\right)-k_A A$$

$$\frac{dC}{dt}=\beta_{dio}\,k_{dio}A_f+\gamma_{thy}S_A G_{thy}\frac{T^{m}}{T^{m}+K_T^{m}}-k_C C$$

Feedback signal $F=w_3C_f+w_4A_f$ — free T3 plus the pituitary's locally deiodinated T4
contribution, lumped into one term. $G_{thy}$ is thyroid gland capacity (1 = normal; primary
hypothyroidism lowers it). $a_{TRAb}$ is a TSH-independent stimulating-antibody term
(Graves). Free fractions come from M1.

Baselines: TSH 1.5 mU/L, total T4 100 nmol/L, total T3 1.8 nmol/L.

### M4b — Hypothalamic–pituitary–adrenal axis (`models/axes/adrenal.py`)

Time unit: hours. States: $H$ (CRH), $A$ (ACTH), $F$ (cortisol).

$$\frac{dH}{dt}=S_H\,c(t)\,\frac{1}{1+\left(F_f/K_{H}\right)^{n_H}}-k_H H$$

$$\frac{dA}{dt}=S_A\frac{H}{H+K_{CRH}}\cdot\frac{1}{1+\left(F_f/K_{A}\right)^{n_A}}-k_A A$$

$$\frac{dF}{dt}=S_F\,G_{adr}\frac{A^{m}}{A^{m}+K_{ACTH}^{m}}-k_F F$$

Optional circadian drive, peak near 08:00:

$$c(t)=\max\!\Big(0,\;1+a\cos\frac{2\pi(t-t_{peak})}{24}\Big)$$

Negative feedback acts at both hypothalamus and pituitary. $G_{adr}$ is adrenal capacity
(Addison lowers it); a cortisol-secreting adenoma is an added ACTH-independent secretion
term. Delay-driven ultradian pulsatility is **not** modelled — listed as a limitation.

### M4c — Glucose–insulin–glucagon (`models/axes/glucose.py`)

Time unit: minutes. Bergman minimal model extended with glucagon and a cortisol input.
States: $G$ (glucose), $X$ (remote insulin action), $I$ (insulin), $N$ (glucagon).

$$\frac{dG}{dt}=-\big(p_1+X\big)G+\frac{EGP(N,F,X)+R_a(t)}{V_G}$$

$$\frac{dX}{dt}=p_2\big(S_I\,E_{IR}(I_f)-X\big)$$

$$\frac{dI}{dt}=\frac{\sigma_\beta}{V_I}\frac{G^{n_\beta}}{K_\beta^{n_\beta}+G^{n_\beta}}-k_I I$$

$$\frac{dN}{dt}=\frac{S_N}{V_N}\frac{K_G^{n_N}}{K_G^{n_N}+G^{n_N}}-k_N N$$

Hepatic glucose output, phenomenological:

$$EGP=EGP_b\,\frac{\big(1+a_N(N/N_b-1)\big)\big(1+a_F(F/F_b-1)\big)}{1+a_XX}$$

$E_{IR}$ is the insulin-receptor response from M2/M3, so insulin receptor density and the
sensitivity multiplier $s$ propagate into glucose disposal, while $S_I$ remains an explicit
whole-body insulin sensitivity parameter. $R_a(t)$ is exogenous glucose appearance (IVGTT
bolus or meal). $F$ is cortisol from M4b — that is how the adrenal axis couples in.

Defaults: $p_1=0.028\ \mathrm{min^{-1}}$, $p_2=0.025\ \mathrm{min^{-1}}$,
$S_I\approx5\times10^{-4}\ \mathrm{min^{-1}}/(\mu\mathrm{U/mL})$, $G_b=5$ mmol/L,
$I_b=10\ \mu\mathrm{U/mL}$ (Bergman 1979/1981).

### M5 — Downstream effects (`models/effects.py`)

Phenomenological, clearly labelled as such. Driven by receptor activation $E_x$ normalised
to its baseline $E_{x,b}$.

$$\mathrm{RMR}=\mathrm{RMR}_0\Big(1+g_B\big(E_{TR}/E_{TR,b}-1\big)\Big)$$

$$\mathrm{HR}=\mathrm{HR}_0+\Delta \mathrm{HR}_{max}\frac{E_{TR}^{h}}{K_{HR}^{h}+E_{TR}^{h}}-\mathrm{offset}_b$$

$$\text{EGP multiplier}=1+a_F\big(E_{GR}/E_{GR,b}-1\big)$$

$$\text{glucose uptake}=\big(p_1+X\big)G,\quad X \text{ driven by } E_{IR}$$

Every mapping lives in `config/effects.yaml` as a named formula plus parameters, with a
`phenomenological: true` flag that the UI renders as a caption.

### M6 — Propagation engine (`graph/`)

A `networkx.DiGraph` built from `config/graph.yaml`. Nodes are hormones, receptors and
effect outputs; edges carry a sign (+/−) and the parameter that mediates them.

A perturbation is a set of parameter overrides (multiplier or absolute). The engine:

1. solves the baseline steady state $x^*$;
2. applies the overrides and solves the perturbed steady state $x'^*$;
3. reports $\%\Delta_i=100\,(x'^*_i-x^*_i)/x^*_i$ per node, guarding $x^*_i\approx0$;
4. integrates from $x^*$ under the perturbed parameters for the time course, and reports
   settling time as the first $t$ after which the trajectory stays within 5% of $x'^*$;
5. ranks nodes by $|\%\Delta|$ and returns the simple paths from the perturbed node to each
   affected node, for highlighting on the graph.

Worked example the UI must reproduce: halving thyroid-receptor density $R_{tot}$ lowers
$E_{TR}$, which lowers RMR and heart rate, while the pituitary feedback path and the
tissue-level effect are reported as separate nodes.

---

## 4. Configuration-driven design

Adding a hormone or a receptor means adding a YAML entry, not editing engine code.
`registry.py` validates each YAML against its pydantic schema at import and raises with the
file and field path on error. `tests/test_configs.py` asserts every shipped config validates
and that every graph edge references a declared node.

---

## 5. Clinical scenarios (`config/scenarios.yaml`)

| Scenario | Encoded as | Expected direction |
| --- | --- | --- |
| Primary hypothyroidism | $G_{thy}\downarrow$ | T4, T3 down; TSH up |
| Graves' disease | $a_{TRAb}>0$ | T4, T3 up; TSH suppressed |
| Cushing's syndrome | ACTH-independent cortisol term | cortisol up; ACTH, CRH down; glucose up |
| Addison's disease | $G_{adr}\downarrow$ | cortisol down; ACTH, CRH up; glucose down |
| Insulin resistance / T2D | $S_I\downarrow$ | glucose up; insulin up |
| Receptor resistance | $s\downarrow$ at one receptor | hormone normal or high; tissue effect down |

Each carries a short prose explanation rendered on the Scenarios page.

---

## 6. Test targets (analytic where possible)

1. $C(t_{1/2})=C_0/2$ for free first-order decay, and $CL=k_{el}V_d$.
2. The protein-binding closed form matches a numerical solve of the conservation equation.
3. Mass-action ODE equilibrium occupancy equals $L/(L+K_d)$ to `1e-8`.
4. Depletion-corrected equilibrium matches the quadratic root.
5. Hill: $E(EC_{50})=E_{max}/2$ for several $n$.
6. Operational model: $EC_{50}=K_A/(1+\tau)$; spare-receptor reserve appears for $\tau>1$.
7. Receptor dynamics: unstimulated $R_s^*=k_{syn}/k_{deg}$.
8. Each axis: root-find steady state agrees with long integration to `1e-6` relative.
9. Each axis: a 5% perturbation of one state returns to the same steady state.
10. Adrenal: cortisol peak within tolerance of the configured peak hour.
11. Glucose: IVGTT returns to $G_b$; halving $S_I$ raises both fasting $G$ and $I$.
12. Non-negativity across every model and every shipped scenario.
13. Propagation: a null perturbation gives 0% change everywhere.
14. All configs validate; all graph edges resolve.

---

## 7. Build phases

1. Scaffold, units, schemas, registry, M1 kinetics, M2 binding + tests.
2. M3 receptor dynamics, M4a/b/c axes + tests.
3. M6 propagation engine, analysis module (compare, local/global sensitivity, sweeps,
   dose–response) + tests.
4. Streamlit app, seven pages, CSV, plots and replayable calibration archives.
5. Scenarios, README with every equation in LaTeX, assumptions and limitations, cleanup.

Tests are run and green before each phase is called done.

---

## 8. Environment decisions

- Python **3.12** via `py -3.12 -m venv .venv` (3.10 is first on PATH on this machine, below
  the 3.11+ requirement; 3.13 is only the Windows Store alias).
- `pyproject.toml` is the single source of truth; `requirements.txt` is the pinned mirror.
- `Makefile` targets: `venv`, `install`, `run`, `test`, `lint`, `format`, `all`.

---

## 9. What changed during implementation

### Clearance and the observed half-life (§3 M1)

The design applied `k = ln2 / t_half` directly to the free concentration. But quoted
half-lives describe *total* hormone and already include carrier-protein buffering, so
this overstated T4 clearance roughly five-thousandfold and implied a nonsensical
secretion rate. The implementation derives an intrinsic rate constant from the observed
half-life through the free fraction at a reference concentration.

A second, subtler version of the same error survived into the first working build: the
free fraction was recomputed from the current binding parameters, so doubling TBG
multiplied intrinsic clearance by 2.5. Clearance belongs to the metabolising tissues, not
to the carrier. It is now a pinned calibration constant, which is what makes euthyroid
hyperthyroxinaemia — total T4 doubled, free T4 and TSH unchanged — representable at all.

### Feedback reserve (§3 M4a, M4b)

The design put baseline at half-maximal feedback inhibition. That caps TSH at twice
baseline, where real primary hypothyroidism reaches thirty times it. Both neuroendocrine
axes now sit far down their inhibition curves, which fixes the ceiling and the
sensitivity together: the TSH elasticity is −6.8 against a measured value near −7.

### Receptor reserve on nuclear receptors (§3 M2, M3)

The design gave every receptor a reserve and generic turnover parameters. Applied to
nuclear receptors this inverted the physiology: compensation was strong enough that
hypothyroidism *raised* tissue thyroid action. Nuclear receptors have little reserve —
transcriptional output tracks occupancy — and regulate their number only modestly. TR and
GR now use τ = 1 with weak regulation; the insulin receptor keeps τ = 10 as the textbook
spare-receptor system.

### The circadian drive (§3 M4b)

A drive on CRH alone is largely cancelled by the loop, giving a 1.2-fold cortisol rhythm
against a measured 4–6. The adrenal's own clock gates ACTH sensitivity by a route the
feedback cannot cancel; with both, the rhythm is realistic.

### Composition (§3 M6)

The design described a graph of components with sequential solving. The implementation
makes the composed system *itself* an `ODEModel`, so the existing steady-state solver,
integrator, export and sensitivity code work on the whole system unchanged. Wiring is
split by whether a wire reads a state or a derived output; only the latter imposes an
ordering, which is what allows the genuine insulin ↔ receptor feedback loop while still
rejecting algebraic loops.

### Smaller corrections

- The finite-difference Jacobian returned half the true derivative at the zero boundary,
  where right-hand sides clamp; it now switches to a forward difference there.
- Settling detection reported unaffected nodes as never settling, because solver noise
  between two steady-state solves became the entire excursion; the tolerance band now has
  an absolute floor.
- `docs/equations.md` was dropped. The interface renders equations from each model's own
  `latex()` method, so a separate file would have been a second source of truth.
- The network diagram uses three colour groups, not one per axis: only three slots of the
  palette clear the all-pairs colour-vision gate that a scatter-like form demands.
