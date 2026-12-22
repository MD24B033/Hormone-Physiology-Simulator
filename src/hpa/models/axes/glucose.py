r"""Glucose-insulin-glucagon axis.

An extension of the Bergman minimal model (Bergman et al., *Am J Physiol* 1979; *J Clin
Invest* 1981) with a glucose-sensitive beta cell, a counter-regulatory alpha cell and a
cortisol input, so that the axis can be driven by the adrenal axis in the propagation
graph.

.. math::

    \frac{dG}{dt} &= -\left(p_1 + X\right)G + \frac{EGP(N,F,X) + R_a(t)}{V_G} \\
    \frac{dX}{dt} &= p_2\left(S_I E_{IR}(I) - X\right) \\
    \frac{dI}{dt} &= \sigma_\beta\,\mathrm{act}(G;K_\beta,n_\beta) - k_I I \\
    \frac{dN}{dt} &= S_N\,\mathrm{inh}(G;K_G,n_N) - k_N N

:math:`G` is plasma glucose, :math:`X` is insulin action in the remote compartment,
:math:`I` is plasma insulin and :math:`N` is glucagon. Time is in **minutes**, unlike the
two neuroendocrine axes, which run in hours; the propagation engine converts.

Insulin action enters through the insulin receptor rather than through plasma insulin
directly:

.. math::

    E_{IR}(I) = \frac{\tau I}{(1+\tau)I + K_A}

so receptor density and the receptor sensitivity multiplier propagate into glucose
disposal, while :math:`S_I` remains an explicit whole-body insulin sensitivity parameter.
The insulin receptor has a large reserve (:math:`\tau = 10`), which is why basal insulin
already produces most of its effect. Note that :math:`S_I` here has units of 1/min and is
not numerically the same quantity as Bergman's :math:`S_I`, which is expressed per
microunit per millilitre of insulin.

Endogenous glucose production is phenomenological, written so that every factor is 1 at
baseline and each coefficient is an elasticity:

.. math::

    EGP = EGP_b\,\frac{\left[1 + a_N\left(N/N_b - 1\right)\right]
                        \left[1 + a_F\left(F/F_b - 1\right)\right]}
                       {1 + a_X\left(X/X_b - 1\right)}

Glucagon and cortisol raise hepatic output, insulin action suppresses it. The factors are
floored above zero so that a strong suppression cannot drive production negative.

Scenario handles are :math:`S_I`, reduced in insulin resistance and type 2 diabetes, the
beta-cell capacity :math:`\sigma_\beta`, reduced in beta-cell failure, and the cortisol
level :math:`F`, raised in Cushing's syndrome.

Defaults
--------
Basal state is 5.0 mmol/L glucose, 60 pmol/L insulin and 20 pmol/L glucagon, with an
endogenous glucose production of 0.777 mmol/min (about 2 mg/kg/min for 70 kg). Roughly
75% of basal disposal is insulin-independent, which is the brain and red cell fraction.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param
from hpa.core.units import half_life_to_rate
from hpa.models.functions import activation, inhibition, relative_factor

__all__ = ["GlucoseAxis", "GlucoseAxisParams"]

Array = npt.NDArray[np.float64]


class GlucoseAxisParams(ParamSet):
    """Parameters of the glucose-insulin-glucagon axis. Time unit is minutes."""

    # --- glucose ---------------------------------------------------------
    p1: float = param(
        0.0095,
        unit="1/min",
        bounds=(0.0, 0.05),
        ge=0.0,
        description="Insulin-independent glucose disposal rate constant.",
        source="Set so that 75% of basal disposal is insulin-independent, the brain and "
        "red cell fraction; Bergman et al. 1979.",
    )
    p2: float = param(
        0.025,
        unit="1/min",
        bounds=(0.001, 0.2),
        gt=0.0,
        log_scale=True,
        description="Rate constant of insulin action in the remote compartment.",
        source="Bergman minimal model, typical value 0.02-0.03 /min.",
    )
    insulin_sensitivity: float = param(
        0.00552,
        unit="1/min",
        bounds=(0.0003, 0.02),
        gt=0.0,
        log_scale=True,
        description="Whole-body insulin sensitivity: the insulin-dependent disposal rate "
        "constant at maximal receptor response. Reduced in insulin resistance.",
        source="Set so that basal insulin action accounts for 25% of basal disposal.",
    )
    glucose_volume: float = param(
        12.0,
        unit="L",
        bounds=(5.0, 25.0),
        gt=0.0,
        description="Glucose distribution volume.",
        source="0.16-0.25 L/kg; about 12 L for 70 kg.",
    )
    glucose_basal: float = param(
        5.0,
        unit="mmol/L",
        bounds=(2.0, 30.0),
        gt=0.0,
        description="Reference fasting plasma glucose.",
        source="90 mg/dL.",
    )

    # --- insulin ---------------------------------------------------------
    insulin_secretion_max: float = param(
        24.62,
        unit="pmol/(L*min)",
        bounds=(0.0, 200.0),
        ge=0.0,
        description="Maximal beta-cell insulin secretion rate. Reduced in beta-cell " "failure.",
        source="Set so that basal insulin is 60 pmol/L at a fasting glucose of " "5 mmol/L.",
    )
    k_beta: float = param(
        7.0,
        unit="mmol/L",
        bounds=(3.0, 20.0),
        gt=0.0,
        description="Glucose concentration giving half-maximal insulin secretion.",
        source="Beta-cell secretion is steeply glucose-dependent above 5 mmol/L.",
    )
    n_beta: float = param(
        2.0,
        unit="dimensionless",
        bounds=(1.0, 6.0),
        gt=0.0,
        description="Hill coefficient of glucose-stimulated insulin secretion.",
        source="Sigmoidal glucose dependence; phenomenological.",
    )
    insulin_half_life: float = param(
        5.0,
        unit="min",
        bounds=(1.0, 30.0),
        gt=0.0,
        description="Plasma insulin half-life.",
        source="Ferrannini & Cobelli, Diabetes Metab Rev 1987.",
    )
    insulin_basal: float = param(
        60.0,
        unit="pmol/L",
        bounds=(5.0, 1000.0),
        gt=0.0,
        description="Reference fasting insulin.",
        source="About 10 microunits per mL.",
    )

    # --- insulin receptor -------------------------------------------------
    receptor_ka: float = param(
        300.0,
        unit="pmol/L",
        bounds=(10.0, 5000.0),
        gt=0.0,
        log_scale=True,
        description="Insulin receptor dissociation constant, in plasma insulin terms.",
        source="0.3 nmol/L; see config/receptors.yaml.",
    )
    receptor_tau: float = param(
        10.0,
        unit="dimensionless",
        bounds=(0.1, 100.0),
        gt=0.0,
        log_scale=True,
        description="Insulin receptor transducer ratio. Large because the insulin "
        "receptor has a substantial reserve; falls with receptor downregulation.",
        source="Maximal glucose transport is reached at low fractional occupancy.",
    )

    # --- glucagon ---------------------------------------------------------
    glucagon_secretion_max: float = param(
        4.621,
        unit="pmol/(L*min)",
        bounds=(0.0, 50.0),
        ge=0.0,
        description="Maximal alpha-cell glucagon secretion rate.",
        source="Set so that basal glucagon is 20 pmol/L at 5 mmol/L glucose.",
    )
    k_glucagon: float = param(
        5.0,
        unit="mmol/L",
        bounds=(2.0, 15.0),
        gt=0.0,
        description="Glucose concentration giving half-maximal suppression of glucagon.",
        source="Glucagon secretion is suppressed as glucose rises above fasting.",
    )
    n_glucagon: float = param(
        2.0,
        unit="dimensionless",
        bounds=(1.0, 6.0),
        gt=0.0,
        description="Hill coefficient of glucose suppression of glucagon.",
        source="Phenomenological.",
    )
    glucagon_half_life: float = param(
        6.0,
        unit="min",
        bounds=(1.0, 30.0),
        gt=0.0,
        description="Plasma glucagon half-life.",
        source="Alford et al., J Clin Endocrinol Metab 1976.",
    )
    glucagon_basal: float = param(
        20.0,
        unit="pmol/L",
        bounds=(2.0, 200.0),
        gt=0.0,
        description="Reference fasting glucagon.",
        source="15-25 pmol/L.",
    )

    # --- hepatic glucose production ---------------------------------------
    egp_basal: float = param(
        0.777,
        unit="mmol/min",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Endogenous glucose production at baseline.",
        source="2 mg/kg/min for 70 kg.",
    )
    egp_glucagon_elasticity: float = param(
        0.5,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Fractional rise in hepatic glucose output per fractional rise in " "glucagon.",
        source="Phenomenological.",
    )
    egp_cortisol_elasticity: float = param(
        0.3,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Fractional rise in hepatic glucose output per fractional rise in "
        "cortisol. This is how the adrenal axis raises blood glucose.",
        source="Phenomenological; glucocorticoids promote gluconeogenesis.",
    )
    egp_insulin_elasticity: float = param(
        0.6,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Fractional suppression of hepatic glucose output per fractional "
        "rise in insulin action.",
        source="Phenomenological; insulin suppresses hepatic glucose output.",
    )
    x_basal: float = param(
        0.00345,
        unit="1/min",
        bounds=(1e-5, 0.1),
        gt=0.0,
        log_scale=True,
        description="Reference insulin action, the value of X at baseline.",
        source="Set so that insulin-dependent disposal is 25% of the basal total.",
    )

    # --- cortisol input ----------------------------------------------------
    cortisol: float = param(
        275.0,
        unit="nmol/L",
        bounds=(0.0, 3000.0),
        ge=0.0,
        description="Total plasma cortisol. Driven by the adrenal axis when the two are "
        "coupled; a constant otherwise.",
        source="Mean daily total cortisol.",
    )
    cortisol_basal: float = param(
        275.0,
        unit="nmol/L",
        bounds=(10.0, 2000.0),
        gt=0.0,
        description="Reference cortisol at which hepatic output is unmodified.",
        source="Mean daily total cortisol.",
    )


class GlucoseAxis(ODEModel):
    """Glucose, insulin, glucagon and insulin action, in minutes.

    Parameters
    ----------
    params : GlucoseAxisParams, optional
        Model parameters.
    initial : dict of str to float, optional
        Overrides for the initial state, keyed by state name.
    glucose_appearance_fn : callable, optional
        ``R_a(t)`` in mmol/min, for a meal or an infusion. An intravenous glucose
        tolerance test is better represented by raising the initial glucose instead.
    """

    name = "glucose"
    time_unit = "min"
    PARAMS = GlucoseAxisParams
    description = "Glucose-insulin-glucagon axis in the style of the Bergman minimal model."

    #: Baseline values, used as the initial state.
    BASELINE = {"glucose": 5.0, "insulin_action": 0.00345, "insulin": 60.0, "glucagon": 20.0}

    def __init__(
        self,
        params: GlucoseAxisParams | None = None,
        *,
        initial: dict[str, float] | None = None,
        glucose_appearance_fn: Callable[[float], float] | None = None,
    ) -> None:
        self.params = params or GlucoseAxisParams()
        self._initial = {**self.BASELINE, **(initial or {})}
        self.glucose_appearance_fn = glucose_appearance_fn

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the four-state specification.

        Returns
        -------
        tuple of StateSpec
            Glucose, remote insulin action, insulin and glucagon.
        """
        return (
            StateSpec(
                name="glucose",
                unit="mmol/L",
                initial=self._initial["glucose"],
                description="Plasma glucose concentration.",
                latex=r"G",
            ),
            StateSpec(
                name="insulin_action",
                unit="1/min",
                initial=self._initial["insulin_action"],
                description="Insulin action in the remote compartment.",
                latex=r"X",
            ),
            StateSpec(
                name="insulin",
                unit="pmol/L",
                initial=self._initial["insulin"],
                description="Plasma insulin concentration.",
                latex=r"I",
            ),
            StateSpec(
                name="glucagon",
                unit="pmol/L",
                initial=self._initial["glucagon"],
                description="Plasma glucagon concentration.",
                latex=r"N",
            ),
        )

    # ------------------------------------------------------------------ algebra

    @property
    def k_insulin(self) -> float:
        """Return the insulin elimination rate constant.

        Returns
        -------
        float
            In 1/min.
        """
        return half_life_to_rate(self.params.insulin_half_life, time_unit="min", rate_unit="min")

    @property
    def k_glucagon(self) -> float:
        """Return the glucagon elimination rate constant.

        Returns
        -------
        float
            In 1/min.
        """
        return half_life_to_rate(self.params.glucagon_half_life, time_unit="min", rate_unit="min")

    def receptor_response(self, insulin: float | Array) -> float | Array:
        """Return the insulin receptor response, in ``[0, 1)``.

        The operational model with unit slope,
        ``E = tau I / ((1 + tau) I + K_A)``, evaluated in plasma insulin units.

        Parameters
        ----------
        insulin : float or numpy.ndarray
            Plasma insulin concentration.

        Returns
        -------
        float or numpy.ndarray
            The receptor response.
        """
        p = self.params
        tau = self.driven("receptor_tau", p.receptor_tau)
        conc = np.maximum(np.asarray(insulin, dtype=float), 0.0)
        response = tau * conc / ((1.0 + tau) * conc + p.receptor_ka)
        return float(response) if np.ndim(response) == 0 else response

    def endogenous_glucose_production(
        self, glucagon: float | Array, insulin_action: float | Array
    ) -> float | Array:
        """Return hepatic glucose output.

        Parameters
        ----------
        glucagon : float or numpy.ndarray
            Plasma glucagon.
        insulin_action : float or numpy.ndarray
            Remote insulin action ``X``.

        Returns
        -------
        float or numpy.ndarray
            Glucose production in mmol/min.
        """
        p = self.params
        glucagon_factor = relative_factor(glucagon, p.glucagon_basal, p.egp_glucagon_elasticity)
        cortisol_factor = relative_factor(
            self.driven("cortisol", p.cortisol), p.cortisol_basal, p.egp_cortisol_elasticity
        )
        insulin_factor = relative_factor(insulin_action, p.x_basal, p.egp_insulin_elasticity)
        return p.egp_basal * glucagon_factor * cortisol_factor / insulin_factor

    def glucose_appearance(self, t: float) -> float:
        """Return exogenous glucose appearance at time ``t``.

        Parameters
        ----------
        t : float
            Time in minutes.

        Returns
        -------
        float
            Glucose appearance in mmol/min; never negative.
        """
        if self.glucose_appearance_fn is None:
            return 0.0
        return max(0.0, float(self.glucose_appearance_fn(t)))

    # ------------------------------------------------------------------ dynamics

    def rhs(self, t: float, y: Array) -> Array:
        """Return the derivatives of the four states.

        Parameters
        ----------
        t : float
            Time in minutes, used by the glucose appearance function.
        y : numpy.ndarray
            State vector ``[G, X, I, N]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        p = self.params
        glucose = max(float(y[0]), 0.0)
        action = max(float(y[1]), 0.0)
        insulin = max(float(y[2]), 0.0)
        glucagon = max(float(y[3]), 0.0)

        production = float(self.endogenous_glucose_production(glucagon, action))
        d_glucose = (
            -(p.p1 + action) * glucose
            + (production + self.glucose_appearance(t)) / p.glucose_volume
        )
        d_action = p.p2 * (p.insulin_sensitivity * float(self.receptor_response(insulin)) - action)
        d_insulin = (
            p.insulin_secretion_max * float(activation(glucose, p.k_beta, p.n_beta))
            - self.k_insulin * insulin
        )
        d_glucagon = (
            p.glucagon_secretion_max * float(inhibition(glucose, p.k_glucagon, p.n_glucagon))
            - self.k_glucagon * glucagon
        )
        return np.array([d_glucose, d_action, d_insulin, d_glucagon], dtype=float)

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return receptor response, hepatic output and glucose disposal.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time, unused.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            ``insulin_receptor_response``, ``egp`` and ``glucose_disposal``.
        """
        del t
        states = np.asarray(y, dtype=float)
        glucose, action, insulin, glucagon = states[0], states[1], states[2], states[3]
        return {
            "insulin_receptor_response": np.asarray(self.receptor_response(insulin), dtype=float),
            "egp": np.asarray(self.endogenous_glucose_production(glucagon, action), dtype=float),
            "glucose_disposal": (self.params.p1 + action) * glucose * self.params.glucose_volume,
        }

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {
            "insulin_receptor_response": "dimensionless",
            "egp": "mmol/min",
            "glucose_disposal": "mmol/min",
        }

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            One string per equation.
        """
        return [
            r"\frac{dG}{dt} = -(p_1 + X)G + \frac{EGP(N,F,X) + R_a(t)}{V_G}",
            r"\frac{dX}{dt} = p_2\left(S_I E_{IR}(I) - X\right), \qquad "
            r"E_{IR}(I) = \frac{\tau I}{(1+\tau)I + K_A}",
            r"\frac{dI}{dt} = \sigma_\beta\frac{G^{n_\beta}}{G^{n_\beta}+K_\beta^{n_\beta}} "
            r"- k_I I",
            r"\frac{dN}{dt} = S_N\frac{K_G^{n_N}}{K_G^{n_N}+G^{n_N}} - k_N N",
            r"EGP = EGP_b\,\frac{\left[1+a_N\left(\frac{N}{N_b}-1\right)\right]"
            r"\left[1+a_F\left(\frac{F}{F_b}-1\right)\right]}"
            r"{1+a_X\left(\frac{X}{X_b}-1\right)}",
        ]
