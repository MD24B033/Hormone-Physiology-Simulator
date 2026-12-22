r"""Receptor binding and dose-response.

**Mass action.** A ligand :math:`L` and a receptor :math:`R` form a complex :math:`LR`:

.. math::

    \frac{d[LR]}{dt} = k_{on}[L][R_{free}] - k_{off}[LR], \qquad
    [R_{free}] = R_{tot} - [LR], \qquad K_d = \frac{k_{off}}{k_{on}}

When the ligand is in large excess over the receptor -- the usual situation in plasma --
the equilibrium fractional occupancy is the Langmuir isotherm
:math:`\rho = [L]/([L]+K_d)`. When it is not, binding depletes free ligand and the
equilibrium is the physical root of a quadratic; see :func:`occupancy_with_depletion`.

**Response.** Two models are provided.

*Hill*: the empirical description, :math:`E = E_{max}[L]^n/(EC_{50}^n + [L]^n)`. Fitting
data is what this is for; it says nothing about mechanism, and at :math:`[L] = EC_{50}` the
response is exactly :math:`E_{max}/2` by construction.

*Operational (Black & Leff, Proc R Soc Lond B 1983)*: response is a saturable function of
the occupied-receptor concentration, with transducer ratio :math:`\tau = R_{tot}/K_E`:

.. math::

    E = E_{max}\frac{\tau^n [L]^n}{([L]+K_A)^n + \tau^n [L]^n}

This is the model used throughout the package, because receptor density enters it
explicitly through :math:`\tau`, so changing receptor density or receptor sensitivity
changes the dose-response curve without any extra machinery. Two consequences follow
analytically and are verified in the tests:

.. math::

    E_{max}^{sys} = E_{max}\frac{\tau^n}{1+\tau^n}, \qquad
    EC_{50} = \frac{K_A}{(2+\tau^n)^{1/n} - 1}

For :math:`n = 1` the second reduces to :math:`EC_{50} = K_A/(1+\tau)`. **Spare receptors
are exactly this**: when :math:`\tau > 1` the half-maximal response occurs well below
half occupancy (at a fractional occupancy of :math:`1/(2+\tau)` for :math:`n=1`), so a
large fraction of receptors can be lost before the maximum response falls. Nothing in the
code special-cases it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec, param

__all__ = [
    "ReceptorBinding",
    "ReceptorBindingParams",
    "equilibrium_complex",
    "hill",
    "occupancy",
    "occupancy_at_half_response",
    "occupancy_with_depletion",
    "operational_ec50",
    "operational_response",
    "operational_system_emax",
    "spare_receptor_fraction",
]

Array = npt.NDArray[np.float64]
Number = float | Array


def _scalarise(value: Array) -> Number:
    """Return a Python float for 0-d arrays, leaving real arrays untouched.

    Parameters
    ----------
    value : numpy.ndarray
        Result of a vectorised computation.

    Returns
    -------
    float or numpy.ndarray
        A float if the input was 0-dimensional, otherwise the array.
    """
    return float(value) if np.ndim(value) == 0 else value


def occupancy(ligand: Number, kd: float, n: float = 1.0) -> Number:
    """Return fractional receptor occupancy at equilibrium, ligand in excess.

    ``rho = L^n / (L^n + Kd^n)``, evaluated as ``1 / (1 + (Kd/L)^n)`` so that large
    ligand concentrations and large Hill coefficients do not overflow.

    Parameters
    ----------
    ligand : float or numpy.ndarray
        Free ligand concentration. Negative values are clamped to zero.
    kd : float
        Dissociation constant, in the same units as ``ligand``.
    n : float
        Hill coefficient; 1 for simple mass action.

    Returns
    -------
    float or numpy.ndarray
        Fractional occupancy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``kd`` or ``n`` is not positive.
    """
    if kd <= 0:
        raise ValueError(f"kd must be positive, got {kd}")
    if n <= 0:
        raise ValueError(f"Hill coefficient must be positive, got {n}")
    conc = np.maximum(np.asarray(ligand, dtype=float), 0.0)
    with np.errstate(divide="ignore", over="ignore"):
        ratio = np.where(conc > 0.0, kd / np.where(conc > 0.0, conc, 1.0), np.inf)
        result = 1.0 / (1.0 + np.power(ratio, n))
    return _scalarise(np.where(conc > 0.0, result, 0.0))


def occupancy_with_depletion(ligand_total: Number, receptor_total: float, kd: float) -> Number:
    """Return fractional occupancy when binding appreciably depletes free ligand.

    Solves ``[LR]^2 - (L_tot + R_tot + Kd)[LR] + L_tot R_tot = 0`` for the physical root
    and divides by ``R_tot``. Relevant when receptor concentration is not small compared
    with ligand concentration, as in a tissue binding assay.

    Parameters
    ----------
    ligand_total : float or numpy.ndarray
        Total ligand concentration.
    receptor_total : float
        Total receptor concentration, same units.
    kd : float
        Dissociation constant, same units.

    Returns
    -------
    float or numpy.ndarray
        Fractional occupancy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``receptor_total`` is not positive.
    """
    if receptor_total <= 0:
        raise ValueError(f"receptor_total must be positive, got {receptor_total}")
    bound = np.asarray(equilibrium_complex(ligand_total, receptor_total, kd), dtype=float)
    return _scalarise(bound / receptor_total)


def equilibrium_complex(ligand_total: Number, receptor_total: float, kd: float) -> Number:
    """Return the equilibrium concentration of ligand-receptor complex, with depletion.

    The quadratic has two roots; the physical one is the smaller, since the complex
    cannot exceed either total.

    Parameters
    ----------
    ligand_total : float or numpy.ndarray
        Total ligand concentration. Negative values are clamped to zero.
    receptor_total : float
        Total receptor concentration.
    kd : float
        Dissociation constant.

    Returns
    -------
    float or numpy.ndarray
        Complex concentration ``[LR]``.

    Raises
    ------
    ValueError
        If ``kd`` or ``receptor_total`` is not positive.
    """
    if kd <= 0:
        raise ValueError(f"kd must be positive, got {kd}")
    if receptor_total <= 0:
        raise ValueError(f"receptor_total must be positive, got {receptor_total}")
    total = np.maximum(np.asarray(ligand_total, dtype=float), 0.0)
    b = total + receptor_total + kd
    discriminant = np.maximum(b * b - 4.0 * total * receptor_total, 0.0)
    return _scalarise(0.5 * (b - np.sqrt(discriminant)))


def hill(ligand: Number, emax: float, ec50: float, n: float = 1.0) -> Number:
    """Return the Hill (empirical) dose-response.

    ``E = Emax * L^n / (EC50^n + L^n)``, so ``E(EC50) = Emax / 2`` exactly.

    Parameters
    ----------
    ligand : float or numpy.ndarray
        Ligand concentration.
    emax : float
        Maximal response.
    ec50 : float
        Concentration giving half the maximal response.
    n : float
        Hill coefficient.

    Returns
    -------
    float or numpy.ndarray
        The response.
    """
    return _scalarise(emax * np.asarray(occupancy(ligand, ec50, n), dtype=float))


def operational_response(
    ligand: Number, emax: float, ka: float, tau: float, n: float = 1.0
) -> Number:
    """Return the response predicted by the operational (Black-Leff) model.

    ``E = Emax * tau^n L^n / ((L + KA)^n + tau^n L^n)``, evaluated as
    ``Emax * tau^n / ((1 + KA/L)^n + tau^n)`` for numerical robustness at high ligand.

    Parameters
    ----------
    ligand : float or numpy.ndarray
        Ligand concentration. Negative values are clamped to zero.
    emax : float
        Maximal response of the transduction machinery, approached only as ``tau``
        becomes large; the achievable system maximum is
        :func:`operational_system_emax`.
    ka : float
        Agonist dissociation constant for the receptor.
    tau : float
        Transducer ratio ``R_tot / K_E``. Values above 1 imply a receptor reserve.
    n : float
        Slope factor.

    Returns
    -------
    float or numpy.ndarray
        The response.

    Raises
    ------
    ValueError
        If ``ka`` or ``n`` is not positive, or ``tau`` is negative.
    """
    if ka <= 0:
        raise ValueError(f"ka must be positive, got {ka}")
    if n <= 0:
        raise ValueError(f"slope factor must be positive, got {n}")
    if tau < 0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    conc = np.maximum(np.asarray(ligand, dtype=float), 0.0)
    tau_n = tau**n
    with np.errstate(divide="ignore", over="ignore"):
        ratio = np.where(conc > 0.0, 1.0 + ka / np.where(conc > 0.0, conc, 1.0), np.inf)
        result = emax * tau_n / (np.power(ratio, n) + tau_n)
    return _scalarise(np.where(conc > 0.0, result, 0.0))


def operational_system_emax(emax: float, tau: float, n: float = 1.0) -> float:
    """Return the maximal response the system can actually reach.

    ``Emax_sys = Emax * tau^n / (1 + tau^n)``: the plateau of
    :func:`operational_response` as ligand goes to infinity.

    Parameters
    ----------
    emax : float
        Maximal response of the transduction machinery.
    tau : float
        Transducer ratio.
    n : float
        Slope factor.

    Returns
    -------
    float
        The achievable maximum.
    """
    tau_n = tau**n
    return emax * tau_n / (1.0 + tau_n)


def operational_ec50(ka: float, tau: float, n: float = 1.0) -> float:
    """Return the EC50 of the operational model.

    Setting the response to half the system maximum gives
    ``EC50 = KA / ((2 + tau^n)^(1/n) - 1)``, which for ``n = 1`` is ``KA / (1 + tau)``.

    Parameters
    ----------
    ka : float
        Agonist dissociation constant.
    tau : float
        Transducer ratio.
    n : float
        Slope factor.

    Returns
    -------
    float
        The concentration producing half the system maximal response.

    Raises
    ------
    ValueError
        If ``ka`` or ``n`` is not positive, or ``tau`` is not positive.
    """
    if ka <= 0:
        raise ValueError(f"ka must be positive, got {ka}")
    if n <= 0:
        raise ValueError(f"slope factor must be positive, got {n}")
    if tau <= 0:
        raise ValueError(f"tau must be positive to define an EC50, got {tau}")
    return ka / ((2.0 + tau**n) ** (1.0 / n) - 1.0)


def occupancy_at_half_response(tau: float, n: float = 1.0) -> float:
    """Return the fractional occupancy at which the response is half-maximal.

    Occupancy follows the Langmuir isotherm, so substituting :func:`operational_ec50`
    gives ``rho_50 = EC50 / (EC50 + KA)``, which for ``n = 1`` is ``1 / (2 + tau)``.
    Values well below 0.5 are the signature of a receptor reserve: with ``tau = 9`` the
    response is already half-maximal at 9% occupancy.

    Parameters
    ----------
    tau : float
        Transducer ratio.
    n : float
        Slope factor.

    Returns
    -------
    float
        Fractional occupancy at the EC50.
    """
    ec50 = operational_ec50(1.0, tau, n)  # KA = 1, so the result is EC50 / KA
    return float(ec50 / (ec50 + 1.0))


def spare_receptor_fraction(tau: float, n: float = 1.0) -> float:
    """Return the fraction of receptors spare at the half-maximal response.

    ``1 - rho_50``: the proportion of receptors that are unoccupied when the response is
    already half-maximal.

    Parameters
    ----------
    tau : float
        Transducer ratio.
    n : float
        Slope factor.

    Returns
    -------
    float
        The spare fraction, in ``[0, 1)``.
    """
    return 1.0 - occupancy_at_half_response(tau, n)


class ReceptorBindingParams(ParamSet):
    """Parameters of the mass-action receptor binding model.

    Defaults are those of a typical high-affinity nuclear hormone receptor, with
    concentrations in nmol/L and time in hours.
    """

    k_on: float = param(
        3.6e3,
        unit="L/(nmol*h)",
        bounds=(1.0, 1e6),
        gt=0.0,
        log_scale=True,
        description="Association rate constant.",
        source="Nuclear receptor association is near-diffusion-limited; 1e6 /(M s) "
        "is 3.6e3 L/(nmol h).",
    )
    k_off: float = param(
        3.6,
        unit="1/h",
        bounds=(1e-3, 1e4),
        gt=0.0,
        log_scale=True,
        description="Dissociation rate constant; Kd = k_off / k_on.",
        source="Gives Kd = 1 pmol/L with the default k_on, typical of a nuclear "
        "hormone receptor.",
    )
    r_total: float = param(
        1.0,
        unit="nmol/L",
        bounds=(0.01, 100.0),
        gt=0.0,
        log_scale=True,
        description="Total receptor concentration (receptor density).",
        source="Tissue receptor densities are in the 0.1-10 nmol/L range.",
    )
    ligand: float = param(
        0.01,
        unit="nmol/L",
        bounds=(0.0, 100.0),
        ge=0.0,
        log_scale=False,
        description="Free ligand concentration held constant during the simulation.",
        source="Set by the hormone kinetics model when the two are coupled.",
    )


class ReceptorBinding(ODEModel):
    """Mass-action binding of one ligand to one receptor population.

    The ligand concentration is held constant by default, which is the physiologically
    relevant case: plasma hormone is buffered by secretion and clearance on a far slower
    timescale than binding. Setting ``deplete_ligand`` treats the ligand as a closed pool,
    the situation in a binding assay, and the equilibrium then follows the quadratic in
    :func:`equilibrium_complex`.

    Parameters
    ----------
    params : ReceptorBindingParams, optional
        Model parameters.
    name : str
        Identifier for this receptor.
    unit : str
        Concentration unit.
    time_unit : str
        Time unit of the rate constants.
    deplete_ligand : bool
        Whether binding depletes the free ligand pool.
    """

    def __init__(
        self,
        params: ReceptorBindingParams | None = None,
        *,
        name: str = "receptor",
        unit: str = "nmol/L",
        time_unit: str = "h",
        deplete_ligand: bool = False,
    ) -> None:
        self.params = params or ReceptorBindingParams()
        self.name = name
        self.unit = unit
        self.time_unit = time_unit
        self.deplete_ligand = deplete_ligand

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the state specification: the ligand-receptor complex.

        Returns
        -------
        tuple of StateSpec
            One state, starting from no complex formed.
        """
        return (
            StateSpec(
                name=f"{self.name}_complex",
                unit=self.unit,
                initial=0.0,
                description=f"Concentration of ligand bound to {self.name}.",
                latex=r"[LR]",
            ),
        )

    @property
    def kd(self) -> float:
        """Return the equilibrium dissociation constant.

        Returns
        -------
        float
            ``k_off / k_on``.
        """
        return self.params.k_off / self.params.k_on

    def equilibrium_occupancy(self) -> float:
        """Return the analytic equilibrium fractional occupancy.

        Uses the Langmuir isotherm, or the depletion-corrected quadratic when
        ``deplete_ligand`` is set.

        Returns
        -------
        float
            Fractional occupancy in ``[0, 1]``.
        """
        if self.deplete_ligand:
            return float(occupancy_with_depletion(self.params.ligand, self.params.r_total, self.kd))
        return float(occupancy(self.params.ligand, self.kd))

    def rhs(self, t: float, y: Array) -> Array:
        """Return ``d[LR]/dt``.

        Parameters
        ----------
        t : float
            Time, unused: the ligand concentration is a parameter.
        y : numpy.ndarray
            State vector ``[[LR]]``.

        Returns
        -------
        numpy.ndarray
            The derivative.
        """
        del t
        bound = min(max(float(y[0]), 0.0), self.params.r_total)
        free_receptor = self.params.r_total - bound
        free_ligand = self.params.ligand - bound if self.deplete_ligand else self.params.ligand
        free_ligand = max(free_ligand, 0.0)
        return np.array(
            [self.params.k_on * free_ligand * free_receptor - self.params.k_off * bound],
            dtype=float,
        )

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return fractional occupancy and free ligand over the trajectory.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time, unused.
        y : numpy.ndarray
            State vector or stack of state vectors.

        Returns
        -------
        dict of str to numpy.ndarray
            ``occupancy`` and ``free_ligand``.
        """
        del t
        bound = np.asarray(y, dtype=float)[0]
        free_ligand = (
            np.maximum(self.params.ligand - bound, 0.0)
            if self.deplete_ligand
            else np.full_like(bound, self.params.ligand)
        )
        return {
            f"{self.name}_occupancy": bound / self.params.r_total,
            f"{self.name}_free_ligand": free_ligand,
        }

    def output_units(self) -> dict[str, str]:
        """Return the units of the derived outputs.

        Returns
        -------
        dict of str to str
            Output name to unit.
        """
        return {
            f"{self.name}_occupancy": "dimensionless",
            f"{self.name}_free_ligand": self.unit,
        }

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX.

        Returns
        -------
        list of str
            Mass action, the dissociation constant and the equilibrium occupancy.
        """
        return [
            r"\frac{d[LR]}{dt} = k_{on}[L][R_{free}] - k_{off}[LR]",
            r"[R_{free}] = R_{tot} - [LR], \qquad K_d = \frac{k_{off}}{k_{on}}",
            r"\rho_{eq} = \frac{[LR]}{R_{tot}} = \frac{[L]}{[L] + K_d}",
        ]
