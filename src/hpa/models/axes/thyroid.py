r"""Hypothalamic-pituitary-thyroid axis.

TRH from the hypothalamus drives pituitary TSH, TSH drives thyroidal secretion of T4 and
a little T3, most circulating T3 comes from peripheral deiodination of T4, and T3
(together with locally deiodinated T4) inhibits TSH secretion.

.. math::

    \frac{dH}{dt} &= S_H - k_H H \\
    \frac{dT}{dt} &= S_T\,\mathrm{act}(H;K_H)\,\mathrm{inh}(F;K_F,n_F) - k_T T \\
    \frac{dA}{dt} &= S_A\,G_{thy}\left[\mathrm{act}(T;K_T,m) + a_{TRAb}\right]
                     - k_{A,int}A_f \\
    \frac{dC}{dt} &= k_{deio}A_f
                     + \gamma_{thy}S_A G_{thy}\,\mathrm{act}(T;K_T,m) - k_{C,int}C_f

:math:`H` is TRH, :math:`T` is TSH, :math:`A` is total T4 and :math:`C` is total T3.
The feedback signal is :math:`F = w_3 C_f + w_4 A_f`, a weighted sum of free T3 and free
T4: the pituitary senses mostly T3, but a substantial part of that T3 is generated inside
the thyrotroph from T4 by type 2 deiodinase, so free T4 contributes as well. Lumping the
two into one signal avoids carrying an unidentifiable intrapituitary compartment.

Elimination acts on free hormone with an intrinsic rate constant derived from the
observed half-life, exactly as in :mod:`hpa.models.kinetics`; the carrier protein is a
single lumped site fitted to the measured free fraction.

Two handles drive the thyroid scenarios: :math:`G_{thy}`, the capacity of the gland
(reduced in primary hypothyroidism), and :math:`a_{TRAb}`, a TSH-independent stimulus
representing thyroid-stimulating immunoglobulin in Graves' disease.

Mass balance
------------
The T4 elimination constant is the *observed* one, which already includes the fraction of
T4 disposed of by deiodination. The T3 production term therefore reads the free T4 level
without debiting T4 a second time. With the default parameters the deiodination flux is
1.6 nmol/h against a total T4 disposal of 4.1 nmol/h, so 38% of T4 turnover appears as
T3 -- consistent with the 35-40% measured in humans.

Secretion parameters in the axis models are per-volume rates (concentration per time),
the convention used in the thyroid modelling literature, rather than the amount-per-time
plus volume-of-distribution pairing used in :mod:`hpa.models.kinetics`.

Limitations
-----------
T3 is **not** preferentially preserved in hypothyroidism here. Clinically, T3 falls
proportionally less than T4 as the gland fails, because TSH stimulation raises the
thyroidal T3:T4 secretion ratio and because type 2 deiodinase is up-regulated when
thyroid hormone is low. This model has a fixed thyroidal T3 fraction and a deiodination
rate constant that does not adapt, so T3 falls slightly more than T4 rather than less.
Adding either mechanism would need a parameter that is hard to identify from human data.

Feedback is instantaneous and the axis is deterministic, so neither the TSH response
delay nor the pulsatile component of TSH secretion is reproduced.

Sources
-------
Structure follows the feedback-loop models of Dietrich et al. (*J Clin Endocrinol Metab*
2012) and Eisenberg et al. (*Thyroid* 2008), simplified to one compartment per hormone.
Baseline concentrations and half-lives are from ``config/hormones.yaml``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param
from hpa.core.units import half_life_to_rate
from hpa.models.functions import activation, inhibition
from hpa.models.kinetics import free_concentration

__all__ = ["ThyroidAxis", "ThyroidAxisParams"]

Array = npt.NDArray[np.float64]


class ThyroidAxisParams(ParamSet):
    """Parameters of the hypothalamic-pituitary-thyroid axis."""

    # --- TRH -------------------------------------------------------------
    trh_secretion: float = param(
        41.57,
        unit="pmol/(L*h)",
        bounds=(0.0, 200.0),
        ge=0.0,
        description="TRH secretion rate.",
        source="Set so that baseline TRH is 4 pmol/L; the level is nominal.",
    )
    trh_half_life: float = param(
        0.0667,
        unit="h",
        bounds=(0.01, 1.0),
        gt=0.0,
        log_scale=True,
        description="TRH half-life (4 min).",
        source="Jackson, N Engl J Med 1982.",
    )

    # --- TSH -------------------------------------------------------------
    tsh_secretion: float = param(
        68.6216,
        unit="mU/(L*h)",
        bounds=(0.0, 400.0),
        ge=0.0,
        description="Maximal TSH secretion rate.",
        source="Set so that baseline TSH is 1.5 mU/L while feedback holds secretion at "
        "3% of maximum. That reserve is what lets TSH rise 30-fold in primary "
        "hypothyroidism, as it does clinically.",
    )
    tsh_half_life: float = param(
        1.0,
        unit="h",
        bounds=(0.1, 5.0),
        gt=0.0,
        description="TSH half-life (50-60 min).",
        source="Ridgway et al., J Clin Invest 1974.",
    )
    k_trh: float = param(
        4.0,
        unit="pmol/L",
        bounds=(0.1, 50.0),
        gt=0.0,
        description="TRH concentration giving half-maximal TSH secretion.",
        source="Set to the baseline TRH level, placing the axis mid-range.",
    )
    k_feedback: float = param(
        0.006337,
        unit="nmol/L",
        bounds=(1e-4, 1.0),
        gt=0.0,
        log_scale=True,
        description="Feedback signal giving half-maximal inhibition of TSH.",
        source="Set below the baseline signal w3*fT3 + w4*fT4 of 0.0104 nmol/L, so that "
        "baseline sits well down the inhibition curve: inhibition is 97% at baseline, "
        "leaving a 33-fold reserve for TSH to rise into.",
    )
    n_feedback: float = param(
        7.0,
        unit="dimensionless",
        bounds=(1.0, 20.0),
        gt=0.0,
        description="Hill coefficient of thyroid hormone feedback on TSH.",
        source="Calibrated against the log-linear TSH / free T4 relationship. With "
        "r = (F/K_F)^n = 32 at baseline the elasticity d(ln TSH)/d(ln F) is -n r/(1+r) "
        "= -6.8, against a measured value of about -7: TSH falls roughly 30-fold across "
        "a free T4 range of 12-22 pmol/L, which is what makes TSH the screening test.",
    )
    w_t3: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.0, 2.0),
        ge=0.0,
        description="Weight of free T3 in the pituitary feedback signal.",
        source="T3 is the receptor-active hormone.",
    )
    w_t4: float = param(
        0.25,
        unit="dimensionless",
        bounds=(0.0, 2.0),
        ge=0.0,
        description="Weight of free T4 in the pituitary feedback signal, representing "
        "T3 generated locally in the thyrotroph by type 2 deiodinase.",
        source="Lumped; intrapituitary T3 is not separately identifiable.",
    )

    # --- thyroid gland ---------------------------------------------------
    t4_secretion: float = param(
        0.8252,
        unit="nmol/(L*h)",
        bounds=(0.0, 5.0),
        ge=0.0,
        description="Maximal thyroidal T4 secretion rate.",
        source="Set so that baseline total T4 is 100 nmol/L at half-maximal TSH drive.",
    )
    k_tsh: float = param(
        1.5,
        unit="mU/L",
        bounds=(0.05, 20.0),
        gt=0.0,
        description="TSH concentration giving half-maximal thyroidal secretion.",
        source="Set to the baseline TSH level.",
    )
    n_tsh: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.5, 4.0),
        gt=0.0,
        description="Hill coefficient of the TSH response of the thyroid.",
        source="A single TSH receptor binding step.",
    )
    thyroid_capacity: float = param(
        1.0,
        unit="dimensionless",
        bounds=(0.0, 3.0),
        ge=0.0,
        description="Functional capacity of the thyroid gland; 1 is normal. Reduced in "
        "primary hypothyroidism.",
        source="Scenario handle.",
    )
    trab: float = param(
        0.0,
        unit="dimensionless",
        bounds=(0.0, 2.0),
        ge=0.0,
        description="TSH-independent stimulation of the thyroid by stimulating "
        "autoantibody, as a fraction of maximal secretion. Raised in Graves' disease.",
        source="Scenario handle.",
    )
    thyroidal_t3_fraction: float = param(
        0.025197,
        unit="dimensionless",
        bounds=(0.0, 0.5),
        ge=0.0,
        description="T3 secreted directly by the thyroid, per unit of T4 secretion.",
        source="About 20% of circulating T3 is of thyroidal origin.",
    )
    k_deiodination: float = param(
        2.0794,
        unit="1/h",
        bounds=(0.0, 20.0),
        ge=0.0,
        description="Rate constant for peripheral conversion of free T4 to T3.",
        source="Set so that 80% of circulating T3 derives from T4, giving a conversion "
        "flux of 38% of T4 turnover.",
    )

    # --- T4 disposition --------------------------------------------------
    t4_half_life: float = param(
        168.0,
        unit="h",
        bounds=(24.0, 400.0),
        gt=0.0,
        description="Observed half-life of total T4 (7 days).",
        source="Larsen & Davies, Williams Textbook of Endocrinology.",
    )
    t4_protein_capacity: float = param(
        300.0,
        unit="nmol/L",
        bounds=(0.0, 1000.0),
        ge=0.0,
        description="Lumped T4 carrier protein capacity, chiefly TBG.",
        source="TBG binding sites 270-300 nmol/L.",
    )
    t4_protein_kd: float = param(
        0.04,
        unit="nmol/L",
        bounds=(1e-4, 10.0),
        gt=0.0,
        log_scale=True,
        description="Lumped T4 carrier dissociation constant.",
        source="Gives a free fraction of 2.0e-4 at 100 nmol/L total T4.",
    )
    t4_calibration_free_fraction: float = param(
        2.0e-4,
        unit="dimensionless",
        bounds=(1e-6, 1.0),
        gt=0.0,
        log_scale=True,
        description="Free fraction at which the T4 half-life was measured. Held "
        "fixed so that varying the carrier protein changes the free fraction and the "
        "total concentration without changing intrinsic clearance.",
        source="The measured free fraction, 2.0e-4 at 100 nmol/L total T4.",
    )
    t4_reference_total: float = param(
        100.0,
        unit="nmol/L",
        bounds=(1.0, 500.0),
        gt=0.0,
        description="Total T4 at which the half-life was observed.",
        source="Mid-reference-range total T4.",
    )

    # --- T3 disposition --------------------------------------------------
    t3_half_life: float = param(
        24.0,
        unit="h",
        bounds=(4.0, 96.0),
        gt=0.0,
        description="Observed half-life of total T3 (1 day).",
        source="Larsen & Davies.",
    )
    t3_protein_capacity: float = param(
        300.0,
        unit="nmol/L",
        bounds=(0.0, 1000.0),
        ge=0.0,
        description="Lumped T3 carrier protein capacity.",
        source="The same TBG sites, with lower affinity for T3.",
    )
    t3_protein_kd: float = param(
        0.897,
        unit="nmol/L",
        bounds=(1e-3, 50.0),
        gt=0.0,
        log_scale=True,
        description="Lumped T3 carrier dissociation constant.",
        source="Gives a free fraction of 3.0e-3 at 1.8 nmol/L total T3; TBG binds T3 "
        "about 20-fold less tightly than T4.",
    )
    t3_calibration_free_fraction: float = param(
        3.0e-3,
        unit="dimensionless",
        bounds=(1e-6, 1.0),
        gt=0.0,
        log_scale=True,
        description="Free fraction at which the T3 half-life was measured. Held "
        "fixed so that varying the carrier protein changes the free fraction and the "
        "total concentration without changing intrinsic clearance.",
        source="The measured free fraction, 3.0e-3 at 1.8 nmol/L total T3.",
    )
    t3_reference_total: float = param(
        1.8,
        unit="nmol/L",
        bounds=(0.1, 10.0),
        gt=0.0,
        description="Total T3 at which the half-life was observed.",
        source="Mid-reference-range total T3.",
    )


class ThyroidAxis(ODEModel):
    """The hypothalamic-pituitary-thyroid feedback loop.

    Parameters
    ----------
    params : ThyroidAxisParams, optional
        Model parameters.
    initial : dict of str to float, optional
        Overrides for the initial state, keyed by state name.
    """

    name = "thyroid"
    time_unit = "h"
    PARAMS = ThyroidAxisParams
    description = "Hypothalamic-pituitary-thyroid axis: TRH to TSH to T4 and T3."

    #: Baseline concentrations, used as the initial state.
    BASELINE = {"TRH": 4.0, "TSH": 1.5, "T4": 100.0, "T3": 1.8}

    def __init__(
        self,
        params: ThyroidAxisParams | None = None,
        *,
        initial: dict[str, float] | None = None,
    ) -> None:
        self.params = params or ThyroidAxisParams()
        self._initial = {**self.BASELINE, **(initial or {})}

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the four-state specification.

        Returns
        -------
        tuple of StateSpec
            TRH, TSH, total T4 and total T3.
        """
        return (
            StateSpec(
                name="TRH",
                unit="pmol/L",
                initial=self._initial["TRH"],
                description="Hypothalamic thyrotropin-releasing hormone (nominal level).",
                latex=r"H",
            ),
            StateSpec(
                name="TSH",
                unit="mU/L",
                initial=self._initial["TSH"],
                description="Pituitary thyroid-stimulating hormone.",
                latex=r"T",
            ),
            StateSpec(
                name="T4",
                unit="nmol/L",
                initial=self._initial["T4"],
                description="Total plasma thyroxine.",
                latex=r"A",
            ),
            StateSpec(
                name="T3",
                unit="nmol/L",
                initial=self._initial["T3"],
                description="Total plasma triiodothyronine.",
                latex=r"C",
            ),
        )

    # ------------------------------------------------------------------ algebra

    @property
    def k_trh_elimination(self) -> float:
        """Return the TRH elimination rate constant.

        Returns
        -------
        float
            In 1/h.
        """
        return half_life_to_rate(self.params.trh_half_life)

    @property
    def k_tsh_elimination(self) -> float:
        """Return the TSH elimination rate constant.

        Returns
        -------
        float
            In 1/h.
        """
        return half_life_to_rate(self.params.tsh_half_life)

    @property
    def k_t4_intrinsic(self) -> float:
        """Return the T4 elimination rate constant acting on free hormone.

        Returns
        -------
        float
            In 1/h.
        """
        p = self.params
        return half_life_to_rate(p.t4_half_life) / p.t4_calibration_free_fraction

    @property
    def k_t3_intrinsic(self) -> float:
        """Return the T3 elimination rate constant acting on free hormone.

        Returns
        -------
        float
            In 1/h.
        """
        p = self.params
        return half_life_to_rate(p.t3_half_life) / p.t3_calibration_free_fraction

    def free_t4(self, total: float | Array) -> float | Array:
        """Return free T4 for a given total T4.

        Parameters
        ----------
        total : float or numpy.ndarray
            Total T4.

        Returns
        -------
        float or numpy.ndarray
            Free T4.
        """
        return free_concentration(total, self.params.t4_protein_capacity, self.params.t4_protein_kd)

    def free_t3(self, total: float | Array) -> float | Array:
        """Return free T3 for a given total T3.

        Parameters
        ----------
        total : float or numpy.ndarray
            Total T3.

        Returns
        -------
        float or numpy.ndarray
            Free T3.
        """
        return free_concentration(total, self.params.t3_protein_capacity, self.params.t3_protein_kd)

    def feedback_signal(self, t4_total: float | Array, t3_total: float | Array) -> float | Array:
        """Return the thyroid hormone signal the pituitary responds to.

        Parameters
        ----------
        t4_total : float or numpy.ndarray
            Total T4.
        t3_total : float or numpy.ndarray
            Total T3.

        Returns
        -------
        float or numpy.ndarray
            ``w3 * free T3 + w4 * free T4``.
        """
        return self.params.w_t3 * np.asarray(
            self.free_t3(t3_total), dtype=float
        ) + self.params.w_t4 * np.asarray(self.free_t4(t4_total), dtype=float)

    # ------------------------------------------------------------------ dynamics

    def rhs(self, t: float, y: Array) -> Array:
        """Return the derivatives of the four states.

        Parameters
        ----------
        t : float
            Time in hours, unused: the axis has no explicit time dependence.
        y : numpy.ndarray
            State vector ``[TRH, TSH, T4, T3]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        del t
        p = self.params
        trh = max(float(y[0]), 0.0)
        tsh = max(float(y[1]), 0.0)
        t4 = max(float(y[2]), 0.0)
        t3 = max(float(y[3]), 0.0)

        t4_free = float(self.free_t4(t4))
        t3_free = float(self.free_t3(t3))
        feedback = p.w_t3 * t3_free + p.w_t4 * t4_free

        d_trh = p.trh_secretion - self.k_trh_elimination * trh

        tsh_drive = float(activation(trh, p.k_trh))
        tsh_brake = float(inhibition(feedback, p.k_feedback, p.n_feedback))
        d_tsh = p.tsh_secretion * tsh_drive * tsh_brake - self.k_tsh_elimination * tsh

        thyroid_drive = float(activation(tsh, p.k_tsh, p.n_tsh))
        t4_production = p.t4_secretion * p.thyroid_capacity * (thyroid_drive + p.trab)
        d_t4 = t4_production - self.k_t4_intrinsic * t4_free

        t3_from_thyroid = (
            p.thyroidal_t3_fraction * p.t4_secretion * p.thyroid_capacity * thyroid_drive
        )
        t3_from_deiodination = p.k_deiodination * t4_free
        d_t3 = t3_from_thyroid + t3_from_deiodination - self.k_t3_intrinsic * t3_free

        return np.array([d_trh, d_tsh, d_t4, d_t3], dtype=float)

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return free hormone concentrations and the feedback signal.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time, unused.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            ``T4_free``, ``T3_free`` and ``feedback_signal``.
        """
        del t
        states = np.asarray(y, dtype=float)
        t4_free = np.asarray(self.free_t4(states[2]), dtype=float)
        t3_free = np.asarray(self.free_t3(states[3]), dtype=float)
        return {
            "T4_free": t4_free,
            "T3_free": t3_free,
            "feedback_signal": self.params.w_t3 * t3_free + self.params.w_t4 * t4_free,
        }

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {"T4_free": "nmol/L", "T3_free": "nmol/L", "feedback_signal": "nmol/L"}

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            One string per equation.
        """
        return [
            r"\frac{dH}{dt} = S_H - k_H H",
            r"\frac{dT}{dt} = S_T\,\frac{H}{H+K_H}\,"
            r"\frac{1}{1+\left(F/K_F\right)^{n_F}} - k_T T",
            r"\frac{dA}{dt} = S_A G_{thy}\left[\frac{T^{m}}{T^{m}+K_T^{m}} "
            r"+ a_{TRAb}\right] - k_{A}^{int} A_f",
            r"\frac{dC}{dt} = k_{deio}A_f + \gamma_{thy}S_A G_{thy}"
            r"\frac{T^{m}}{T^{m}+K_T^{m}} - k_{C}^{int} C_f",
            r"F = w_3 C_f + w_4 A_f",
        ]
