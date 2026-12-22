# Hormone Physiology Analyser

An interactive simulation of endocrine physiology. It models hormone kinetics, receptor
binding and receptor turnover, three feedback axes, and how parameter changes
propagate through selected endocrine pathways.

> [!WARNING]
> **Educational model. Not for clinical use.** The equations are deliberately
> simplified, the tissue-level effects are phenomenological curve fits rather than
> mechanisms, and nothing here is validated against patient data. It is a tool for
> building intuition about feedback loops, not for making decisions about people.

---

## Why

Endocrine systems are hard to reason about because almost everything is a loop. Lower
the thyroid gland's output and thyroid hormone falls — but the pituitary notices and
pushes back, so what you finally measure is the whole loop settling, not the first step
alone. Change a receptor rather than a hormone and the blood test can come back entirely
normal while the tissue is starved. Add a binding protein and total hormone doubles while
nothing physiological changes at all.

Each of those is a case where the intuitive answer and the actual answer differ, and each
one falls out of this model rather than being special-cased into it.

## Fit a measured response curve

Open **Calibration** to try a synthetic example or load a CSV of increasing,
baseline-corrected responses. Fix or estimate Emax, EC50 and the Hill coefficient,
inspect residuals, and export a replayable experiment with held-out error metrics.

[Study guide](docs/calibration.md) · [Example CSV](examples/hill_example.csv) ·
[Replay script](examples/replay.py)

The fitted coefficients belong to the response curve. They do not automatically
change the feedback model. Independent experimental validation remains outstanding.

## Quick start

Requires **Python 3.11+**.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
.venv/Scripts/python.exe -m pip install -e .
.venv/Scripts/python.exe -m streamlit run app/Home.py
```

On macOS or Linux use `.venv/bin/python` throughout, or `make install && make run`.
The app opens at <http://localhost:8501>.

Use the library without the interface:

```python
from hpa.graph import build_system, Perturbation, propagate

system = build_system()
result = propagate(system, Perturbation("tr", "k_syn", multiplier=0.5))
print(result.to_frame(min_percent=1.0))
```

---

## The model

Six layers, each usable on its own and each with its own tests.

### 1. Hormone kinetics

One compartment, first-order elimination, optional carrier-protein binding.

$$\frac{dC_{tot}}{dt} = \frac{S(t)}{V_d} - k_{int}\,C_f$$

Clearance acts on **free** hormone, following the free hormone hypothesis. With a single
lumped carrier of capacity $B_{max}$ and dissociation constant $K_{bp}$, conservation
gives a quadratic whose physical root is

$$C_f = \tfrac{1}{2}\left[(C_{tot}-B_{max}-K_{bp}) + \sqrt{(C_{tot}-B_{max}-K_{bp})^2 + 4K_{bp}C_{tot}}\right]$$

**Half-lives are observed half-lives.** The figures in textbooks — 7 days for T4, 70
minutes for cortisol — describe the decay of *total* hormone and already include the
buffering effect of the carrier. Applying $k=\ln 2/t_{1/2}$ directly to the free
concentration would overstate T4 clearance five-thousandfold. The intrinsic rate constant
is therefore recovered from the observed half-life at a reference concentration:

$$k_{int} = \frac{\ln 2}{t_{1/2}\,f_u(C_{ref})}$$

so total hormone decays at exactly the quoted rate at baseline, while the nonlinearity
survives: as the carrier saturates, $f_u$ rises and clearance accelerates.

$f_u(C_{ref})$ is a pinned calibration constant, not recomputed from the current binding
parameters. Clearance is a property of the metabolising tissues, so changing the carrier
protein must change the free fraction and the total concentration while leaving intrinsic
clearance alone. Getting this wrong makes a doubling of TBG look like thyroid disease.

### 2. Receptor binding and response

Mass action:

$$\frac{d[LR]}{dt} = k_{on}[L][R_{free}] - k_{off}[LR], \qquad [R_{free}] = R_{tot} - [LR], \qquad K_d = \frac{k_{off}}{k_{on}}$$

Equilibrium occupancy with ligand in excess is the Langmuir isotherm $\rho = [L]/([L]+K_d)$.
With depletion it is the physical root of the binding quadratic.

Two response models. The empirical Hill curve, half-maximal at the EC50 by construction:

$$E = E_{max}\frac{[L]^n}{EC_{50}^n + [L]^n}$$

and the **operational model** (Black & Leff 1983), which is what the package uses, because
receptor density enters it explicitly through the transducer ratio $\tau = R_{tot}/K_E$:

$$E = E_{max}\frac{\tau^n [L]^n}{\big([L]+K_A\big)^n + \tau^n [L]^n}$$

Two consequences follow analytically and are verified in the tests:

$$E_{max}^{sys} = E_{max}\frac{\tau^n}{1+\tau^n}, \qquad EC_{50} = \frac{K_A}{(2+\tau^n)^{1/n} - 1}, \qquad \rho_{50} = \frac{EC_{50}}{EC_{50}+K_A}$$

**Spare receptors are exactly this.** With $\tau = 10$ the half-maximal response needs
only 8% occupancy, so receptor number can fall a long way before the maximum does — the
EC50 moves first. Nothing in the code special-cases it.

### 3. Receptor dynamics

Receptor number is not a constant. Four states on three timescales:

$$\frac{dR_s}{dt} = k_{syn}u + k_{rec}R_i - \left(k_{deg} + k_{int}\rho\right)R_s$$

$$\frac{dR_i}{dt} = k_{int}\rho R_s - \left(k_{rec} + k_{deg,i}\right)R_i$$

$$\frac{du}{dt} = \frac{u_\infty(\rho) - u}{\tau_{up}}, \qquad u_\infty(\rho) = \frac{K_{up} + \rho_{ref}}{K_{up} + \rho}$$

$$\frac{d\sigma}{dt} = \frac{\sigma_\infty(\rho) - \sigma}{\tau_{des}}, \qquad \sigma_\infty(\rho) = 1 - d_{max}\frac{\rho^{h}}{K_{des}^{h}+\rho^{h}}$$

$R_s$ is the surface pool and $R_i$ the internalised one, either recycled or degraded.
$u$ is slow regulation of synthesis, normalised to 1 at the reference occupancy; $\sigma$
is faster loss of coupling efficiency, which changes no receptor numbers at all. Both feed
the response through

$$\tau_{\mathrm{eff}} = s\,\sigma\,\frac{R_s}{K_E}$$

where $s$ is the user-facing **receptor sensitivity** multiplier. The steady state is
closed form and is what the numerical solver is tested against:

$$R_s^* = \frac{k_{syn}u_\infty(\rho)}{k_{deg} + k_{int}\rho\,\dfrac{k_{deg,i}}{k_{rec}+k_{deg,i}}}, \qquad R_i^* = \frac{k_{int}\rho R_s^*}{k_{rec}+k_{deg,i}}$$

Only the degraded fraction of the internalised pool is a net loss, which is why
recycling-dominated receptors tolerate heavy internalisation.

### 4a. Hypothalamic–pituitary–thyroid axis

States: $H$ = TRH, $T$ = TSH, $A$ = total T4, $C$ = total T3. Time in hours.

$$\frac{dH}{dt} = S_H - k_H H$$

$$\frac{dT}{dt} = S_T\,\frac{H}{H+K_H}\,\frac{1}{1+\left(F/K_F\right)^{n_F}} - k_T T$$

$$\frac{dA}{dt} = S_A\,G_{thy}\left[\frac{T^{m}}{T^{m}+K_T^{m}} + a_{TRAb}\right] - k_{A}^{int} A_f$$

$$\frac{dC}{dt} = k_{deio}A_f + \gamma_{thy}S_A G_{thy}\frac{T^{m}}{T^{m}+K_T^{m}} - k_{C}^{int} C_f$$

$$F = w_3 C_f + w_4 A_f$$

The feedback signal lumps free T3 with the free T4 the thyrotroph deiodinates locally,
avoiding an unidentifiable intrapituitary compartment. $G_{thy}$ is gland capacity and
$a_{TRAb}$ a TSH-independent stimulus, which are the handles for hypothyroidism and
Graves' disease.

$n_F$ is calibrated against the measured log-linear TSH/free-T4 relationship: near
baseline the feedback term gives $d\ln T/d\ln F = -n_F r/(1+r)$ with $r=(F/K_F)^{n_F}$,
which at the shipped values is $-6.8$ against a measured value near $-7$. Baseline also
sits far down the inhibition curve — secretion is 3% of maximum — which is what leaves
TSH a 33-fold reserve to rise into. Without that reserve the model caps out around twice
baseline, where real primary hypothyroidism reaches thirty times it.

### 4b. Hypothalamic–pituitary–adrenal axis

States: $H$ = CRH, $A$ = ACTH, $F$ = total cortisol. Time in hours.

$$\frac{dH}{dt} = S_H\,c(t)\,\frac{1}{1+\left(F_e/K_H\right)^{n_H}} - k_H H$$

$$\frac{dA}{dt} = S_A\,\frac{H}{H+K_{CRH}}\,\frac{1}{1+\left(F_e/K_A\right)^{n_A}} - k_A A$$

$$\frac{dF}{dt} = S_F G_{adr}\,g(t)\,\frac{A^{m}}{A^{m}+K_{ACTH}^{m}} + S_F^{ind} - k_{F}^{int} F_f$$

$$F_e = F_f + D, \qquad c(t) = \max\left(0,\,1 + a\cos\frac{2\pi(t-t_{peak})}{P}\right), \qquad g(t) = 1 + w\left[c(t)-1\right]$$

Feedback acts on free cortisol plus any exogenous glucocorticoid $D$, which is what makes
the dexamethasone suppression test representable: synthetic steroid suppresses the axis
without appearing in a cortisol assay.

The circadian drive reaches cortisol by two routes. Applied to CRH alone it is largely
cancelled — the loop responds to the resulting rise by suppressing CRH and ACTH, and the
modelled rhythm comes out at 1.2-fold against a measured 4–6. The adrenal also has its own
clock gating its sensitivity to ACTH, and that route the feedback loop cannot cancel. With
both, amplitude 1.0 gives a profile running 80 → 335 nmol/L and peaking at 08:20.

### 4c. Glucose–insulin–glucagon

States: $G$ = glucose, $X$ = remote insulin action, $I$ = insulin, $N$ = glucagon.
Time in **minutes**; the composite system runs in hours and rescales.

$$\frac{dG}{dt} = -(p_1 + X)G + \frac{EGP(N,F,X) + R_a(t)}{V_G}$$

$$\frac{dX}{dt} = p_2\left(S_I E_{IR}(I) - X\right), \qquad E_{IR}(I) = \frac{\tau I}{(1+\tau)I + K_A}$$

$$\frac{dI}{dt} = \sigma_\beta\frac{G^{n_\beta}}{G^{n_\beta}+K_\beta^{n_\beta}} - k_I I$$

$$\frac{dN}{dt} = S_N\frac{K_G^{n_N}}{K_G^{n_N}+G^{n_N}} - k_N N$$

$$EGP = EGP_b\,\frac{\left[1+a_N\left(\frac{N}{N_b}-1\right)\right]\left[1+a_F\left(\frac{F}{F_b}-1\right)\right]}{1+a_X\left(\frac{X}{X_b}-1\right)}$$

Insulin acts through the **receptor**, not through plasma insulin directly, so receptor
density and sensitivity propagate into glucose disposal while $S_I$ stays an explicit
whole-body parameter. Cortisol $F$ enters through hepatic glucose output, which is how the
adrenal axis raises blood glucose. Each EGP factor equals 1 at baseline so every
coefficient reads as an elasticity.

### 5. Tissue effects

Phenomenological maps from receptor activation $a$ to a readout, each constructed to pass
through its baseline:

$$y = y_0\left[1 + g\left(\frac{a}{a_0} - 1\right)\right] \qquad\text{or}\qquad y = y_0 + \Delta_{max}\left[\frac{a^{n}}{a^{n}+k^{n}} - \frac{a_0^{n}}{a_0^{n}+k^{n}}\right]$$

Shipped: resting metabolic rate and heart rate from thyroid receptor activation, and a
protein catabolism index from glucocorticoid receptor activation. **These are curve fits
with the right sign and roughly the right magnitude, not mechanisms**, and each carries a
`phenomenological` flag the interface renders as a caption.

### 6. Propagation engine

The components are composed into one `EndocrineSystem` which is itself an `ODEModel`: its
state vector is the concatenation of its components' (23 states), so the same steady-state
solver, integrator, CSV export and sensitivity machinery work on the whole system
unchanged. A perturbation is then:

1. solve the baseline steady state;
2. apply parameter overrides and solve the perturbed steady state;
3. report $\%\Delta_i = 100\,(x'^*_i - x^*_i)/x^*_i$ for every node;
4. integrate from the baseline state under the perturbed parameters, and report settling
   time as the first $t$ after which a node stays within 5% of its final excursion;
5. rank by $|\%\Delta|$ and find the graph paths from the perturbed component to each
   affected node.

Wires reading a **state** need no ordering; wires reading a derived **output** are
topologically sorted at construction. An algebraic loop among them is rejected with a
message saying to break it with a state variable. A loop through states is fine and
expected — plasma insulin drives the insulin receptor whose transducer ratio feeds back
into glucose disposal.

---

## Calibration

Every default is literature-sourced in the docstring or YAML comment beside it, and the
test suite checks that the configuration is internally consistent: each hormone's
secretion rate must reproduce its own reference concentration, and each receptor's
baseline ligand must match the free steady state of the hormone it binds.

| Hormone | Observed $t_{1/2}$ | Free fraction | Baseline | Implied production |
|---|---|---|---|---|
| Thyroxine (T4) | 7 d | 2.0 × 10⁻⁴ | 100 nmol/L | 77 µg/day |
| Triiodothyronine (T3) | 24 h | 3.0 × 10⁻³ | 1.8 nmol/L | 31 µg/day |
| TSH | 60 min | 1 | 1.5 mU/L | — |
| Cortisol | 70 min | 0.05 | 275 nmol/L | 20 mg/day |
| ACTH | 10 min | 1 | 5 pmol/L | — |
| Insulin | 5 min | 1 | 60 pmol/L | ~16 U/day post-hepatic |
| Glucagon | 6 min | 1 | 20 pmol/L | — |

The production figures are outputs of the calibration, not inputs, and they land on the
measured values — which is the check that the kinetic parameterisation is coherent.

## Scenarios

Nine presets, each a set of parameter overrides plus an explanation. Each declares in YAML
which direction named nodes should move, and the test suite verifies the model against
that claim, so the prose cannot drift from the behaviour.

| Scenario | TSH | T4 | T3 | ACTH | Cortisol | Glucose | Insulin | RMR | HR | Catab |
|---|---|---|---|---|---|---|---|---|---|---|
| **Healthy baseline** | 1.5 | 100 | 1.8 | 5 | 275 | 5 | 60 | 1600 | 70 | 1 |
| Primary hypothyroidism | 30.2 | 66.7 | 1.03 | 5 | 275 | 5 | 60 | 1400 | 58.6 | 1 |
| Subclinical hypothyroidism | 1.95 | 97.4 | 1.73 | 5 | 275 | 5 | 60 | 1590 | 69.1 | 1 |
| Graves' disease | 0.078 | 138 | 2.48 | 5 | 275 | 5 | 60 | 1700 | 78.1 | 1 |
| Cushing's syndrome | 1.5 | 100 | 1.8 | 0.074 | 532 | 5.79 | 72.1 | 1600 | 70 | 1.19 |
| Addison's disease | 1.5 | 100 | 1.8 | 36.3 | 68.7 | 4.31 | 48.8 | 1600 | 70 | 0.48 |
| Insulin resistance | 1.5 | 100 | 1.8 | 5 | 275 | 7.68 | 97.0 | 1600 | 70 | 1 |
| Type 2 diabetes | 1.5 | 100 | 1.8 | 5 | 275 | 8.41 | 36.7 | 1600 | 70 | 1 |
| Receptor resistance | 1.5 | 100 | 1.8 | 5 | 275 | 5 | 60 | 782 | 49.0 | 1 |
| Dexamethasone suppression | 1.5 | 100 | 1.8 | 0.076 | 12.7 | 4.11 | 45.5 | 1600 | 70 | 0.12 |

Units: TSH mU/L, T4/T3 nmol/L, ACTH pmol/L, cortisol nmol/L, glucose mmol/L, insulin
pmol/L, RMR kcal/day, HR bpm, catabolism index dimensionless.

Three rows are worth dwelling on. **Insulin resistance** raises insulin by 62% and glucose
by only 54% — compensation; **type 2 diabetes** adds beta-cell failure and glucose climbs
further while insulin *falls*, which is the transition that defines decompensation.
**Receptor resistance** leaves every hormone measurement untouched and halves the
metabolic rate: normal bloods, sick tissue.

## What the tests check

The suite includes checks against analytic results rather than
against previous output:

- free first-order decay reproduces $C_0e^{-kt}$, and $C(t_{1/2}) = C_0/2$;
- the protein-binding closed form matches a numerical solve of the conservation equation;
- mass-action equilibrium occupancy equals $L/(L+K_d)$ to 1e-8, and the depletion-corrected
  case matches the quadratic root;
- the Hill curve is half-maximal at its EC50, for several $n$;
- the operational model's response at $EC_{50} = K_A/((2+\tau^n)^{1/n}-1)$ is exactly half
  the achievable maximum, across $\tau$ from 0.1 to 100;
- receptor dynamics reach their closed-form steady state;
- each axis returns to the same steady state after a perturbation, and the root-find agrees
  with long integration;
- every configured hormone's secretion reproduces its reference concentration within 1%;
- a null perturbation produces zero change at every node;
- every scenario moves the nodes in the directions its configuration declares;
- every page of the interface loads, and its widgets are wired to parameters that exist.

```bash
.venv/Scripts/python.exe -m pytest
```

---

## Assumptions and limitations

Beyond the headline disclaimer, the specific things this model does **not** do:

**Tissue effects are fitted, not derived.** Metabolic rate, heart rate and protein
catabolism are curve shapes chosen to hit clinical endpoints. The heart-rate curve in
particular operates in the convex foot of a Hill function with a half-constant well above
the range in use — that shape reproduces 50 bpm in severe hypothyroidism and 108 bpm in
marked thyrotoxicosis, but the large `delta_max` is an artefact of working in the foot of
the curve, not a claim that heart rate could approach it.

**The metabolic-rate range is compressed at the top.** The model gives about −38% in
severe hypothyroidism against a measured −25 to −40%, but only +21% in marked
thyrotoxicosis against a measured +25 to +60%. The operational model caps response at
$E_{max}\tau^n/(1+\tau^n)$, which is half of $E_{max}$ at the thyroid receptor's $\tau=1$.

**T3 is not preferentially preserved in hypothyroidism.** Clinically T3 falls
proportionally less than T4 as the gland fails, because TSH stimulation raises the
thyroidal T3:T4 secretion ratio and type 2 deiodinase is up-regulated. This model has a
fixed thyroidal T3 fraction and a non-adapting deiodination constant, so T3 falls slightly
*more*. A test pins the behaviour so that adding either mechanism shows up.

**No delays, so no pulsatility.** Feedback is instantaneous everywhere. The real HPA axis
has transport and transcriptional delays of 15–60 minutes, and their interaction with the
feedback loop generates the ultradian pulsatility seen in frequently sampled data. This
model produces smooth trajectories; reproducing pulsatility needs a delay differential
equation. TSH pulsatility is likewise absent.

**Effects are algebraic, not dynamic.** A readout is computed from receptor activation at
whatever instant is being examined. A real change in metabolic rate lags a change in
thyroid hormone by weeks.

**Receptor affinities are referenced to plasma free hormone.** For intracellular receptors
the shipped $K_A$ lumps membrane transport and nuclear concentration into one constant, so
it is not the same number as a $K_d$ measured on isolated nuclei — the thyroid receptor's
value is about twentyfold lower for that reason.

**One carrier protein per hormone.** Thyroxine is really carried by TBG, transthyretin and
albumin with different affinities, and cortisol by CBG and albumin. One site reproduces the
key behaviour — a small, buffered free fraction that rises disproportionately once the
carrier saturates — without three sets of poorly identifiable constants.

**In receptor resistance, the pituitary receptor is not the tissue receptor.** So TSH does
not rise as it does in true resistance-to-thyroid-hormone syndrome, where one receptor
defect affects both. That is a limitation of the model, not a claim about the disease.

**No pharmacology, no pregnancy, no ageing, no sex differences, no inter-individual
variability.** One idealised adult.

**The mineralocorticoid receptor is not modelled**, nor are the gonadal, growth-hormone or
calcium axes.

---

## Project structure

| Path | Contents |
| --- | --- |
| `app/` | Streamlit pages and shared controls |
| `src/hpa/core/` | Numerical integration, steady states, units and schemas |
| `src/hpa/models/` | Hormonal axes, receptor dynamics and tissue responses |
| `src/hpa/config/` | YAML parameters, connections and scenarios |
| `src/hpa/graph/` | Model composition and perturbation propagation |
| `src/hpa/analysis/` | Calibration, sensitivity, sweeps and comparisons |
| `src/hpa/io/` | Data and chart exports |
| `examples/` | Synthetic measurements and experiment replay |
| `tests/` | Numerical, configuration and application checks |
| `docs/` | [Model design](docs/design.md) and [calibration guide](docs/calibration.md) |

## Development

| Task | Command |
|---|---|
| Tests | `.venv/Scripts/python.exe -m pytest` |
| Lint | `.venv/Scripts/python.exe -m ruff check src tests app` |
| Format | `.venv/Scripts/python.exe -m black src tests app` |
| Run | `.venv/Scripts/python.exe -m streamlit run app/Home.py` |

A `Makefile` wraps these as `make test`, `make lint`, `make format` and `make run` on any
machine with `make` installed.

**Adding a hormone or receptor** needs no code change: add an entry to
`src/hpa/config/hormones.yaml` or `receptors.yaml`. It is validated against its schema at
load time, and the consistency tests apply to it automatically. Adding an axis needs a
model class plus a file in `config/axes/`; adding a tissue effect needs only a YAML entry.

## References

Model structure and parameters are drawn from:

- Bergman RN et al. Quantitative estimation of insulin sensitivity. *Am J Physiol* 1979.
- Black JW, Leff P. Operational models of pharmacological agonism. *Proc R Soc Lond B* 1983.
- Dietrich JW et al. Thyroid allostasis. *J Clin Endocrinol Metab* 2012.
- Esteban NV et al. Daily cortisol production rate. *J Clin Endocrinol Metab* 1991.
- Ferrannini E, Cobelli C. The kinetics of insulin in man. *Diabetes Metab Rev* 1987.
- Mendel CM. The free hormone hypothesis. *Endocr Rev* 1989.
- Oster H et al. The circadian rhythm of glucocorticoids. *Cell Metab* 2006.
- Walker JJ et al. Origin of ultradian pulsatility in the HPA axis. *Proc R Soc B* 2010.

Per-parameter citations live beside each value, in the `source` field of its declaration
or the comment beside its YAML entry.

## Licence

MIT.
