r"""Hormone kinetics: secretion, distribution, protein binding and clearance.

The model is the standard one-compartment system with first-order elimination:

.. math::

    \frac{dC_{tot}}{dt} = \frac{S(t)}{V_d} - k_{el} C_{free},
    \qquad k_{el} = \frac{\ln 2}{t_{1/2}}, \qquad CL = k_{el} V_d

Elimination acts on the *free* hormone, following the free hormone hypothesis: only
hormone not bound to a carrier protein is available for metabolism, renal filtration and
receptor binding (Mendel, *Endocr Rev* 1989). For a hormone with no appreciable carrier
protein the free and total concentrations coincide and the equation reduces to ordinary
first-order decay.

Protein binding uses a single lumped carrier with capacity ``B_max`` and dissociation
constant ``K_bp``. Conservation of hormone,

.. math::

    C_{tot} = C_f + \frac{B_{max} C_f}{K_{bp} + C_f}

is a quadratic in :math:`C_f` whose physical root is implemented in
:func:`free_concentration`. This is a simplification: thyroxine is really carried by TBG,
transthyretin and albumin with different affinities, and cortisol by CBG and albumin. One
site reproduces the key behaviour -- a small, buffered free fraction that rises
disproportionately once the carrier saturates -- without three sets of poorly identifiable
constants.

**Half-lives are observed half-lives.** The figures quoted in textbooks (7 days for T4,
70 minutes for cortisol) describe the decay of *total* hormone, which already includes the
buffering effect of the carrier protein. Applying :math:`k=\ln 2/t_{1/2}` directly to the
free concentration would therefore overstate clearance by a factor of :math:`1/f_u` -- for
T4 that is five thousandfold, and the implied secretion rate would be nonsense. The
intrinsic rate constant acting on free hormone is instead recovered from the observed
half-life at a reference total concentration:

.. math::

    k_{int} = \frac{\ln 2}{t_{1/2}\, f_u(C_{ref})}

so that at baseline the total hormone decays with exactly the observed half-life, while the
nonlinearity is retained: if the carrier saturates, :math:`f_u` rises and clearance
accelerates. With no carrier protein :math:`f_u = 1` and the equation reduces to ordinary
first-order decay with the quoted half-life.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param
from hpa.core.units import half_life_to_rate

__all__ = [
    "HormoneKinetics",
    "HormoneKineticsParams",
    "clearance",
    "elimination_rate",
    "exponential_decay",
    "free_concentration",
    "free_fraction",
    "total_concentration",
]

Array = npt.NDArray[np.float64]
Number = float | Array


def elimination_rate(half_life: float, time_unit: str = "h", rate_unit: str = "h") -> float:
    """Return the first-order elimination rate constant for a given half-life.

    Parameters
    ----------
    half_life : float
        Elimination half-life, in ``time_unit``.
    time_unit : str
        Unit the half-life is given in.
    rate_unit : str
        Time unit of the returned rate constant.

    Returns
    -------
    float
        ``ln(2) / t_half``, in ``1/rate_unit``.
    """
    return half_life_to_rate(half_life, time_unit=time_unit, rate_unit=rate_unit)


def clearance(k_el: float, volume_of_distribution: float) -> float:
    """Return plasma clearance from the elimination rate and volume of distribution.

    Parameters
    ----------
    k_el : float
        First-order elimination rate constant, in 1/time.
    volume_of_distribution : float
        Apparent volume of distribution, in L.

    Returns
    -------
    float
        Clearance ``CL = k_el * V_d``, in L/time.
    """
    return k_el * volume_of_distribution


def exponential_decay(c0: Number, k_el: float, t: Number) -> Number:
    """Return the analytic solution of free first-order decay.

    ``C(t) = C0 * exp(-k_el * t)``. Used as the reference the numerical integrator is
    tested against.

    Parameters
    ----------
    c0 : float or numpy.ndarray
        Concentration at ``t = 0``.
    k_el : float
        Elimination rate constant.
    t : float or numpy.ndarray
        Time.

    Returns
    -------
    float or numpy.ndarray
        The concentration at ``t``.
    """
    return np.asarray(c0, dtype=float) * np.exp(-k_el * np.asarray(t, dtype=float))


def free_concentration(c_total: Number, protein_capacity: float, protein_kd: float) -> Number:
    """Return the free hormone concentration given total concentration.

    Solves ``C_tot = C_f + B_max C_f / (K_bp + C_f)`` for the physical (non-negative) root:

    ``C_f = 0.5 [(C_tot - B_max - K_bp) + sqrt((C_tot - B_max - K_bp)^2 + 4 K_bp C_tot)]``

    Parameters
    ----------
    c_total : float or numpy.ndarray
        Total (bound plus free) concentration. Negative values are clamped to zero.
    protein_capacity : float
        Carrier protein binding capacity ``B_max``, in the same units. Zero means no
        carrier protein, in which case the free concentration equals the total.
    protein_kd : float
        Dissociation constant of the carrier protein, in the same units.

    Returns
    -------
    float or numpy.ndarray
        The free concentration.

    Raises
    ------
    ValueError
        If ``protein_capacity`` is negative, or ``protein_kd`` is not positive while a
        carrier protein is present.
    """
    total = np.maximum(np.asarray(c_total, dtype=float), 0.0)
    if protein_capacity < 0:
        raise ValueError(f"protein_capacity must be non-negative, got {protein_capacity}")
    if protein_capacity == 0.0:
        return total if total.ndim else float(total)
    if protein_kd <= 0:
        raise ValueError(f"protein_kd must be positive when a carrier is present, got {protein_kd}")

    b = total - protein_capacity - protein_kd
    free = 0.5 * (b + np.sqrt(b * b + 4.0 * protein_kd * total))
    return free if free.ndim else float(free)


def total_concentration(c_free: Number, protein_capacity: float, protein_kd: float) -> Number:
    """Return the total hormone concentration for a given free concentration.

    The forward direction of the binding relation,
    ``C_tot = C_f + B_max C_f / (K_bp + C_f)``, and the exact inverse of
    :func:`free_concentration`.

    Parameters
    ----------
    c_free : float or numpy.ndarray
        Free concentration. Negative values are clamped to zero.
    protein_capacity : float
        Carrier protein binding capacity.
    protein_kd : float
        Carrier protein dissociation constant.

    Returns
    -------
    float or numpy.ndarray
        The total concentration.

    Raises
    ------
    ValueError
        If ``protein_capacity`` is negative, or ``protein_kd`` is not positive while a
        carrier protein is present.
    """
    free = np.maximum(np.asarray(c_free, dtype=float), 0.0)
    if protein_capacity < 0:
        raise ValueError(f"protein_capacity must be non-negative, got {protein_capacity}")
    if protein_capacity == 0.0:
        return free if free.ndim else float(free)
    if protein_kd <= 0:
        raise ValueError(f"protein_kd must be positive when a carrier is present, got {protein_kd}")
    total = free + protein_capacity * free / (protein_kd + free)
    return total if total.ndim else float(total)


def free_fraction(c_total: Number, protein_capacity: float, protein_kd: float) -> Number:
    """Return the fraction of hormone that is free.

    Parameters
    ----------
    c_total : float or numpy.ndarray
        Total concentration.
    protein_capacity : float
        Carrier protein capacity.
    protein_kd : float
        Carrier protein dissociation constant.

    Returns
    -------
    float or numpy.ndarray
        ``C_free / C_total``, and 1.0 where the total concentration is zero.
    """
    total = np.maximum(np.asarray(c_total, dtype=float), 0.0)
    free = np.asarray(free_concentration(total, protein_capacity, protein_kd), dtype=float)
    fraction = np.where(total > 0.0, free / np.where(total > 0.0, total, 1.0), 1.0)
    return fraction if fraction.ndim else float(fraction)


class HormoneKineticsParams(ParamSet):
    """Parameters of the one-compartment hormone kinetics model.

    Defaults describe a generic hormone with no carrier protein; the shipped
    configuration files supply hormone-specific values with citations.
    """

    secretion: float = param(
        100.0,
        unit="nmol/h",
        bounds=(0.0, 1000.0),
        ge=0.0,
        description="Zero-order secretion rate into the central compartment.",
        source="Scaled so that the default clearance gives a mid-range concentration.",
    )
    half_life: float = param(
        6.0,
        unit="h",
        bounds=(0.05, 400.0),
        gt=0.0,
        log_scale=True,
        description="Elimination half-life of free hormone.",
        source="Hormone-specific; see config/hormones.yaml.",
    )
    volume_of_distribution: float = param(
        12.0,
        unit="L",
        bounds=(3.0, 60.0),
        gt=0.0,
        description="Apparent volume of distribution.",
        source="Plasma volume ~3 L; peptide hormones distribute through extracellular "
        "fluid ~12-15 L.",
    )
    protein_capacity: float = param(
        0.0,
        unit="nmol/L",
        bounds=(0.0, 1000.0),
        ge=0.0,
        description="Carrier protein binding capacity; zero means no carrier protein.",
        source="TBG ~ 350 nmol/L binding sites; CBG ~ 700 nmol/L.",
    )
    protein_kd: float = param(
        1.0,
        unit="nmol/L",
        bounds=(1e-4, 1000.0),
        gt=0.0,
        log_scale=True,
        description="Dissociation constant of the lumped carrier protein.",
        source="Chosen with protein_capacity to reproduce the measured free fraction.",
    )
    reference_total: float = param(
        1.0,
        unit="nmol/L",
        bounds=(1e-6, 1e4),
        gt=0.0,
        log_scale=True,
        description="Total concentration at which the quoted half-life was observed; "
        "sets the free fraction used to convert it into an intrinsic rate constant.",
        source="The hormone's healthy mid-range total concentration. Irrelevant when "
        "there is no carrier protein.",
    )
    calibration_free_fraction: float = param(
        0.0,
        unit="dimensionless",
        bounds=(0.0, 1.0),
        ge=0.0,
        le=1.0,
        description="Free fraction at which the quoted half-life was measured. Zero "
        "means derive it from the carrier parameters at reference_total. Set it "
        "explicitly whenever the carrier protein itself is varied: intrinsic clearance "
        "is a property of the metabolising tissues and must not change when binding "
        "changes.",
        source="Calibration constant, equal to the measured free fraction.",
    )


class HormoneKinetics(ODEModel):
    """One-compartment hormone kinetics with optional carrier protein binding.

    The state is the *total* plasma concentration, because that is what an assay without
    equilibrium dialysis reports; the free concentration is a derived output.

    Parameters
    ----------
    params : HormoneKineticsParams, optional
        Model parameters; defaults are used if omitted.
    name : str
        Identifier for this hormone.
    unit : str
        Concentration unit of the state.
    time_unit : str
        Time unit the equation is written in.
    secretion_fn : callable, optional
        ``S(t)`` overriding the constant ``secretion`` parameter, for pulsatile or
        circadian input. Takes time and returns a secretion rate in amount per time.
    initial : float, optional
        Initial total concentration; defaults to the steady state implied by the
        parameters when there is no carrier protein, otherwise to zero.
    """

    def __init__(
        self,
        params: HormoneKineticsParams | None = None,
        *,
        name: str = "hormone",
        unit: str = "nmol/L",
        time_unit: str = "h",
        secretion_fn: Callable[[float], float] | None = None,
        initial: float | None = None,
    ) -> None:
        self.params = params or HormoneKineticsParams()
        self.name = name
        self.unit = unit
        self.time_unit = time_unit
        self.secretion_fn = secretion_fn
        self._initial = initial

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the single-state specification.

        Returns
        -------
        tuple of StateSpec
            The total plasma concentration.
        """
        initial = self.steady_state_total() if self._initial is None else self._initial
        return (
            StateSpec(
                name=f"{self.name}_total",
                unit=self.unit,
                initial=initial,
                description=f"Total plasma {self.name} concentration.",
                latex=r"C_{tot}",
            ),
        )

    @property
    def k_observed(self) -> float:
        """Return the observed first-order rate constant for total hormone.

        Returns
        -------
        float
            ``ln(2) / half_life``, in 1 over the model's time unit.
        """
        return elimination_rate(
            self.params.half_life, time_unit=self.time_unit, rate_unit=self.time_unit
        )

    @property
    def reference_free_fraction(self) -> float:
        """Return the free fraction the observed half-life was measured at.

        This is a calibration constant, not a function of the current binding
        parameters. If ``calibration_free_fraction`` is set it is used directly, so that
        varying the carrier protein changes the free fraction and the total
        concentration while leaving intrinsic clearance alone -- which is the
        physiological behaviour, since clearance is a property of the metabolising
        tissues. Left at zero it is derived from the carrier parameters, which is
        convenient but ties the two together.

        Returns
        -------
        float
            ``f_u(C_ref)``, which is 1.0 when there is no carrier protein.
        """
        if self.params.calibration_free_fraction > 0.0:
            return self.params.calibration_free_fraction
        if self.params.protein_capacity == 0.0:
            return 1.0
        return float(
            free_fraction(
                self.params.reference_total,
                self.params.protein_capacity,
                self.params.protein_kd,
            )
        )

    @property
    def k_intrinsic(self) -> float:
        """Return the rate constant acting on free hormone.

        ``k_int = k_observed / f_u(C_ref)``, so that total hormone decays with the
        observed half-life at the reference concentration. Equals ``k_observed`` when
        there is no carrier protein.

        Returns
        -------
        float
            The intrinsic elimination rate constant.
        """
        return self.k_observed / self.reference_free_fraction

    @property
    def clearance(self) -> float:
        """Return intrinsic clearance, which acts on free hormone.

        Returns
        -------
        float
            ``k_intrinsic * V_d``, in L per the model's time unit.
        """
        return clearance(self.k_intrinsic, self.params.volume_of_distribution)

    @property
    def observed_clearance(self) -> float:
        """Return the apparent clearance referenced to total hormone.

        This is the quantity a metabolic clearance rate study measures.

        Returns
        -------
        float
            ``k_observed * V_d``, in L per the model's time unit.
        """
        return clearance(self.k_observed, self.params.volume_of_distribution)

    def secretion(self, t: float) -> float:
        """Return the secretion rate at time ``t``.

        Parameters
        ----------
        t : float
            Time, in the model's time unit.

        Returns
        -------
        float
            Secretion rate in amount per time; never negative.
        """
        if self.secretion_fn is None:
            return self.params.secretion
        return max(0.0, float(self.secretion_fn(t)))

    def steady_state_free(self) -> float:
        """Return the analytic steady-state free concentration.

        Setting ``dC_tot/dt = 0`` gives ``C_free = S / (k_int V_d)``, regardless of the
        carrier protein: the carrier changes how much total hormone that corresponds to,
        not the free level that balances secretion against clearance.

        Returns
        -------
        float
            The steady-state free concentration.
        """
        return self.params.secretion / self.clearance

    def steady_state_total(self) -> float:
        """Return the analytic steady-state total concentration.

        The free steady state is inverted exactly through the binding relation, so this
        is a closed form even when a carrier protein is present.

        Returns
        -------
        float
            The steady-state total concentration.
        """
        return float(
            total_concentration(
                self.steady_state_free(),
                self.params.protein_capacity,
                self.params.protein_kd,
            )
        )

    def free(self, c_total: Number) -> Number:
        """Return the free concentration for a given total concentration.

        Parameters
        ----------
        c_total : float or numpy.ndarray
            Total concentration.

        Returns
        -------
        float or numpy.ndarray
            The free concentration.
        """
        return free_concentration(c_total, self.params.protein_capacity, self.params.protein_kd)

    def rhs(self, t: float, y: Array) -> Array:
        """Return ``dC_tot/dt``.

        Parameters
        ----------
        t : float
            Time.
        y : numpy.ndarray
            State vector ``[C_tot]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        c_total = max(float(y[0]), 0.0)
        c_free = float(self.free(c_total))
        dc = self.secretion(t) / self.params.volume_of_distribution - self.k_intrinsic * c_free
        return np.array([dc], dtype=float)

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return free concentration and free fraction over the trajectory.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time, unused.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            ``free`` and ``free_fraction``.
        """
        del t
        total = np.asarray(y, dtype=float)[0]
        return {
            f"{self.name}_free": np.asarray(self.free(total), dtype=float),
            f"{self.name}_free_fraction": np.asarray(
                free_fraction(total, self.params.protein_capacity, self.params.protein_kd),
                dtype=float,
            ),
        }

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {
            f"{self.name}_free": self.unit,
            f"{self.name}_free_fraction": "dimensionless",
        }

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            The differential equation, the rate constant and the binding relation.
        """
        return [
            r"\frac{dC_{tot}}{dt} = \frac{S(t)}{V_d} - k_{int}\,C_{f}",
            r"k_{int} = \frac{\ln 2}{t_{1/2}\,f_u(C_{ref})}, \qquad CL = k_{int} V_d",
            r"C_{f} = \tfrac{1}{2}\left[(C_{tot}-B_{max}-K_{bp}) + "
            r"\sqrt{(C_{tot}-B_{max}-K_{bp})^2 + 4K_{bp}C_{tot}}\right]",
        ]
