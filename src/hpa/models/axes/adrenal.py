r"""Hypothalamic-pituitary-adrenal axis.

CRH from the hypothalamus drives pituitary ACTH, ACTH drives adrenal cortisol, and
cortisol inhibits both CRH and ACTH secretion. The axis is under a circadian drive that
peaks in the early morning.

.. math::

    \frac{dH}{dt} &= S_H\,c(t)\,\mathrm{inh}(F_e;K_H,n_H) - k_H H \\
    \frac{dA}{dt} &= S_A\,\mathrm{act}(H;K_{CRH})\,\mathrm{inh}(F_e;K_A,n_A) - k_A A \\
    \frac{dF}{dt} &= \left[S_F G_{adr}\,\mathrm{act}(A;K_{ACTH},m)
                     + S_F^{ind}\right] - k_{F,int}F_f

:math:`H` is CRH, :math:`A` is ACTH and :math:`F` is total cortisol. Feedback acts on the
free cortisol the tissues see, plus any exogenous glucocorticoid:
:math:`F_e = F_f + D`. That extra term makes the dexamethasone suppression test
representable -- synthetic glucocorticoid suppresses the axis without appearing in a
cortisol assay.

The circadian drive :math:`c(t)` is a cosine with a mean of 1, so switching it off
(amplitude 0, the default) leaves the baseline untouched and lets a steady state exist.
An oscillating system has no fixed point, so steady-state work uses amplitude 0 and time
courses turn it on.

The drive reaches cortisol by two routes. Applied to CRH alone it is largely cancelled:
the loop responds to the resulting rise in cortisol by suppressing CRH and ACTH, and the
modelled rhythm comes out at only 1.2-fold against a measured 4-6. The adrenal also has
its own clock, which gates its sensitivity to ACTH independently of the feedback loop
(Oster et al., *Cell Metab* 2006), and that second route is not cancelled. With both,
amplitude 1.0 gives a cortisol profile running from about 80 nmol/L at the nadir to
335 nmol/L at 08:20, a 4.3-fold swing.

Scenario handles are :math:`G_{adr}`, adrenal capacity, reduced in Addison's disease, and
:math:`S_F^{ind}`, an ACTH-independent cortisol secretion representing an adrenal
adenoma, raised in Cushing's syndrome.

Limitations
-----------
Feedback is instantaneous. The real axis has transport and transcriptional delays of
15-60 minutes, and the interaction of those delays with the feedback loop generates the
ultradian pulsatility seen in frequently sampled data (Walker et al., *Proc R Soc B*
2010). This model produces a smooth trajectory and cannot reproduce pulsatility; adding
it would need a delay differential equation.

Sources
-------
Half-lives and baseline concentrations from ``config/hormones.yaml``. Structure follows
the standard three-compartment HPA formulations, for example Bairagi et al.
(*J Theor Biol* 2008) and Bangsgaard & Ottesen (*Math Biosci* 2017).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param
from hpa.core.units import half_life_to_rate
from hpa.models.functions import activation, circadian_drive, inhibition
from hpa.models.kinetics import free_concentration

__all__ = ["AdrenalAxis", "AdrenalAxisParams"]

Array = npt.NDArray[np.float64]


class AdrenalAxisParams(ParamSet):
    """Parameters of the hypothalamic-pituitary-adrenal axis."""

    # --- CRH -------------------------------------------------------------
    crh_secretion: float = param(
        207.9,
        unit="pmol/(L*h)",
        bounds=(0.0, 400.0),
        ge=0.0,
        description="Maximal CRH secretion rate.",
        source="Set so that baseline CRH is 10 pmol/L while feedback holds secretion at "
        "20% of maximum; the level itself is nominal.",
    )
    crh_half_life: float = param(
        0.1667,
        unit="h",
        bounds=(0.01, 2.0),
        gt=0.0,
        log_scale=True,
        description="CRH half-life (10 min).",
        source="Schurmeyer et al., J Clin Endocrinol Metab 1984.",
    )
    k_feedback_crh: float = param(
        6.875,
        unit="nmol/L",
        bounds=(0.1, 200.0),
        gt=0.0,
        log_scale=True,
        description="Free cortisol giving half-maximal inhibition of CRH.",
        source="Half the baseline free cortisol, so that baseline inhibition is 80% at "
        "each of the two feedback sites. The resulting 25-fold combined reserve is what "
        "lets ACTH rise markedly in adrenal failure.",
    )
    n_feedback_crh: float = param(
        2.0,
        unit="dimensionless",
        bounds=(1.0, 6.0),
        gt=0.0,
        description="Hill coefficient of cortisol feedback at the hypothalamus.",
        source="Cooperative glucocorticoid receptor action; phenomenological.",
    )

    # --- ACTH ------------------------------------------------------------
    acth_secretion: float = param(
        207.9,
        unit="pmol/(L*h)",
        bounds=(0.0, 400.0),
        ge=0.0,
        description="Maximal ACTH secretion rate.",
        source="Set so that baseline ACTH is 5 pmol/L at half-maximal CRH drive with "
        "feedback holding secretion at 20% of maximum.",
    )
    acth_half_life: float = param(
        0.1667,
        unit="h",
        bounds=(0.02, 1.0),
        gt=0.0,
        log_scale=True,
        description="ACTH half-life (10 min).",
        source="Nicholson et al., Clin Endocrinol 1984.",
    )
    k_crh: float = param(
        10.0,
        unit="pmol/L",
        bounds=(0.5, 100.0),
        gt=0.0,
        description="CRH concentration giving half-maximal ACTH secretion.",
        source="Set to the baseline CRH level.",
    )
    k_feedback_acth: float = param(
        6.875,
        unit="nmol/L",
        bounds=(0.1, 200.0),
        gt=0.0,
        log_scale=True,
        description="Free cortisol giving half-maximal inhibition of ACTH.",
        source="Half the baseline free cortisol, so that baseline inhibition is 80% at "
        "each of the two feedback sites. The resulting 25-fold combined reserve is what "
        "lets ACTH rise markedly in adrenal failure.",
    )
    n_feedback_acth: float = param(
        2.0,
        unit="dimensionless",
        bounds=(1.0, 6.0),
        gt=0.0,
        description="Hill coefficient of cortisol feedback at the pituitary.",
        source="Phenomenological.",
    )

    # --- cortisol --------------------------------------------------------
    cortisol_secretion: float = param(
        326.8,
        unit="nmol/(L*h)",
        bounds=(0.0, 2000.0),
        ge=0.0,
        description="Maximal ACTH-driven cortisol secretion rate.",
        source="Set so that baseline total cortisol is 275 nmol/L at half-maximal ACTH "
        "drive, giving a daily production of about 20 mg.",
    )
    k_acth: float = param(
        5.0,
        unit="pmol/L",
        bounds=(0.2, 50.0),
        gt=0.0,
        description="ACTH concentration giving half-maximal cortisol secretion.",
        source="Set to the baseline ACTH level.",
    )
    n_acth: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.5, 4.0),
        gt=0.0,
        description="Hill coefficient of the adrenal response to ACTH.",
        source="A single melanocortin-2 receptor binding step.",
    )
    adrenal_capacity: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Functional capacity of the adrenal cortex; 1 is normal. Reduced in "
        "Addison's disease.",
        source="Scenario handle.",
    )
    acth_independent_secretion: float = param(
        0.0,
        unit="nmol/(L*h)",
        bounds=(0.0, 2000.0),
        ge=0.0,
        description="Autonomous cortisol secretion that does not respond to ACTH, "
        "representing an adrenal adenoma. Raised in Cushing's syndrome.",
        source="Scenario handle.",
    )
    exogenous_glucocorticoid: float = param(
        0.0,
        unit="nmol/L",
        bounds=(0.0, 500.0),
        ge=0.0,
        description="Synthetic glucocorticoid in cortisol-equivalent terms. Acts on "
        "feedback only and does not appear in the cortisol state, which is what a "
        "dexamethasone suppression test exploits.",
        source="Scenario handle.",
    )
    cortisol_half_life: float = param(
        1.1667,
        unit="h",
        bounds=(0.2, 6.0),
        gt=0.0,
        description="Observed half-life of total cortisol (70 min).",
        source="Esteban et al., J Clin Endocrinol Metab 1991.",
    )
    cortisol_protein_capacity: float = param(
        700.0,
        unit="nmol/L",
        bounds=(0.0, 2000.0),
        ge=0.0,
        description="Corticosteroid-binding globulin capacity.",
        source="CBG binding sites approximately 700 nmol/L.",
    )
    cortisol_protein_kd: float = param(
        23.1,
        unit="nmol/L",
        bounds=(0.1, 500.0),
        gt=0.0,
        log_scale=True,
        description="CBG dissociation constant for cortisol.",
        source="Gives a free fraction of 0.05 at 275 nmol/L total cortisol.",
    )
    cortisol_calibration_free_fraction: float = param(
        0.05,
        unit="dimensionless",
        bounds=(1e-4, 1.0),
        gt=0.0,
        log_scale=True,
        description="Free fraction at which the cortisol half-life was measured. Held "
        "fixed so that varying CBG changes the free fraction and the total "
        "concentration without changing intrinsic clearance.",
        source="About 5-10% of cortisol is free at a total of 275 nmol/L.",
    )
    cortisol_reference_total: float = param(
        275.0,
        unit="nmol/L",
        bounds=(10.0, 2000.0),
        gt=0.0,
        description="Total cortisol at which the half-life was observed.",
        source="Mean daily total cortisol, 10 ug/dL.",
    )

    # --- circadian drive -------------------------------------------------
    circadian_amplitude: float = param(
        0.0,
        unit="dimensionless",
        bounds=(0.0, 1.0),
        ge=0.0,
        description="Relative amplitude of the circadian drive on CRH. Zero gives a "
        "time-invariant axis with a steady state, which is what steady-state work "
        "needs; 1.0 reproduces the measured daily swing.",
        source="With amplitude 1.0 and the default adrenal coupling the model runs "
        "between about 80 and 335 nmol/L, peaking at 08:20: a peak-to-trough ratio of "
        "4.3 against a measured ratio of 4-6.",
    )
    circadian_peak_hour: float = param(
        8.0,
        unit="h",
        bounds=(0.0, 24.0),
        ge=0.0,
        description="Clock hour at which the circadian drive peaks.",
        source="Cortisol peaks shortly after waking, around 08:00.",
    )
    adrenal_circadian_coupling: float = param(
        0.8,
        unit="dimensionless",
        bounds=(0.0, 1.0),
        ge=0.0,
        description="How strongly the circadian drive also gates adrenal sensitivity to "
        "ACTH, from 0 (not at all) to 1 (fully). Without this the loop cancels most of "
        "a drive applied to CRH alone and the modelled cortisol rhythm is far flatter "
        "than the measured one.",
        source="The adrenal has its own clock that gates ACTH responsiveness "
        "(Oster et al., Cell Metab 2006; Son et al., PNAS 2008).",
    )
    circadian_period: float = param(
        24.0,
        unit="h",
        bounds=(1.0, 48.0),
        gt=0.0,
        description="Period of the circadian drive.",
        source="Entrained to the 24 h light-dark cycle.",
    )


class AdrenalAxis(ODEModel):
    """The hypothalamic-pituitary-adrenal feedback loop.

    Parameters
    ----------
    params : AdrenalAxisParams, optional
        Model parameters.
    initial : dict of str to float, optional
        Overrides for the initial state, keyed by state name.
    """

    name = "adrenal"
    time_unit = "h"
    PARAMS = AdrenalAxisParams
    description = "Hypothalamic-pituitary-adrenal axis: CRH to ACTH to cortisol."

    #: Baseline concentrations, used as the initial state.
    BASELINE = {"CRH": 10.0, "ACTH": 5.0, "cortisol": 275.0}

    def __init__(
        self,
        params: AdrenalAxisParams | None = None,
        *,
        initial: dict[str, float] | None = None,
    ) -> None:
        self.params = params or AdrenalAxisParams()
        self._initial = {**self.BASELINE, **(initial or {})}

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the three-state specification.

        Returns
        -------
        tuple of StateSpec
            CRH, ACTH and total cortisol.
        """
        return (
            StateSpec(
                name="CRH",
                unit="pmol/L",
                initial=self._initial["CRH"],
                description="Hypothalamic corticotropin-releasing hormone (nominal level).",
                latex=r"H",
            ),
            StateSpec(
                name="ACTH",
                unit="pmol/L",
                initial=self._initial["ACTH"],
                description="Pituitary adrenocorticotropic hormone.",
                latex=r"A",
            ),
            StateSpec(
                name="cortisol",
                unit="nmol/L",
                initial=self._initial["cortisol"],
                description="Total plasma cortisol.",
                latex=r"F",
            ),
        )

    # ------------------------------------------------------------------ algebra

    @property
    def k_crh_elimination(self) -> float:
        """Return the CRH elimination rate constant.

        Returns
        -------
        float
            In 1/h.
        """
        return half_life_to_rate(self.params.crh_half_life)

    @property
    def k_acth_elimination(self) -> float:
        """Return the ACTH elimination rate constant.

        Returns
        -------
        float
            In 1/h.
        """
        return half_life_to_rate(self.params.acth_half_life)

    @property
    def k_cortisol_intrinsic(self) -> float:
        """Return the cortisol elimination rate constant acting on free hormone.

        Returns
        -------
        float
            In 1/h.
        """
        p = self.params
        return half_life_to_rate(p.cortisol_half_life) / p.cortisol_calibration_free_fraction

    def free_cortisol(self, total: float | Array) -> float | Array:
        """Return free cortisol for a given total cortisol.

        Parameters
        ----------
        total : float or numpy.ndarray
            Total cortisol.

        Returns
        -------
        float or numpy.ndarray
            Free cortisol.
        """
        return free_concentration(
            total, self.params.cortisol_protein_capacity, self.params.cortisol_protein_kd
        )

    def drive(self, t: float | Array) -> float | Array:
        """Return the circadian drive at time ``t``.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time in hours, interpreted as a clock time.

        Returns
        -------
        float or numpy.ndarray
            The drive, averaging 1 over a period.
        """
        return circadian_drive(
            t,
            self.params.circadian_amplitude,
            self.params.circadian_peak_hour,
            self.params.circadian_period,
        )

    # ------------------------------------------------------------------ dynamics

    def rhs(self, t: float, y: Array) -> Array:
        """Return the derivatives of the three states.

        Parameters
        ----------
        t : float
            Time in hours, used by the circadian drive.
        y : numpy.ndarray
            State vector ``[CRH, ACTH, cortisol]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        p = self.params
        crh = max(float(y[0]), 0.0)
        acth = max(float(y[1]), 0.0)
        cortisol = max(float(y[2]), 0.0)

        cortisol_free = float(self.free_cortisol(cortisol))
        # Feedback sees endogenous free cortisol plus any synthetic glucocorticoid.
        effective = cortisol_free + p.exogenous_glucocorticoid

        d_crh = (
            p.crh_secretion
            * float(self.drive(t))
            * float(inhibition(effective, p.k_feedback_crh, p.n_feedback_crh))
            - self.k_crh_elimination * crh
        )

        d_acth = (
            p.acth_secretion
            * float(activation(crh, p.k_crh))
            * float(inhibition(effective, p.k_feedback_acth, p.n_feedback_acth))
            - self.k_acth_elimination * acth
        )

        # The adrenal clock gates responsiveness to ACTH, so the circadian signal
        # reaches cortisol by two routes: through CRH, where feedback largely cancels
        # it, and directly here, where it does not.
        adrenal_drive = float(activation(acth, p.k_acth, p.n_acth))
        adrenal_gate = 1.0 + p.adrenal_circadian_coupling * (float(self.drive(t)) - 1.0)
        d_cortisol = (
            p.cortisol_secretion * p.adrenal_capacity * adrenal_drive * max(adrenal_gate, 0.0)
            + p.acth_independent_secretion
            - self.k_cortisol_intrinsic * cortisol_free
        )

        return np.array([d_crh, d_acth, d_cortisol], dtype=float)

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return free cortisol and the circadian drive.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time in hours.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            ``cortisol_free`` and ``circadian_drive``.
        """
        states = np.asarray(y, dtype=float)
        free = np.asarray(self.free_cortisol(states[2]), dtype=float)
        drive = np.broadcast_to(np.asarray(self.drive(t), dtype=float), np.shape(free)).astype(
            float
        )
        return {"cortisol_free": free, "circadian_drive": drive}

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {"cortisol_free": "nmol/L", "circadian_drive": "dimensionless"}

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            One string per equation.
        """
        return [
            r"\frac{dH}{dt} = S_H\,c(t)\,\frac{1}{1+\left(F_e/K_H\right)^{n_H}} - k_H H",
            r"\frac{dA}{dt} = S_A\,\frac{H}{H+K_{CRH}}\,"
            r"\frac{1}{1+\left(F_e/K_A\right)^{n_A}} - k_A A",
            r"\frac{dF}{dt} = S_F G_{adr}\,g(t)\,\frac{A^{m}}{A^{m}+K_{ACTH}^{m}} "
            r"+ S_F^{ind} - k_{F}^{int} F_f",
            r"g(t) = 1 + w\left[c(t) - 1\right]",
            r"F_e = F_f + D, \qquad "
            r"c(t) = \max\left(0,\,1 + a\cos\frac{2\pi(t-t_{peak})}{P}\right)",
        ]
