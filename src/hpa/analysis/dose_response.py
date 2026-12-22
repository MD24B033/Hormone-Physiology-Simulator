r"""Dose-response curves for any hormone-receptor pair.

Two curves are produced for each pair: fractional occupancy, which is the Langmuir
isotherm, and response, which is the operational model. Plotting them together is the
clearest demonstration of a receptor reserve, because the gap between them *is* the
reserve: when the response curve lies to the left of the occupancy curve, a maximal
response is reached while most receptors are still empty.

The summary reports the quantities that follow analytically from the operational model
(see :mod:`hpa.models.binding`):

.. math::

    E_{max}^{sys} = E_{max}\frac{\tau^n}{1+\tau^n}, \qquad
    EC_{50} = \frac{K_A}{(2+\tau^n)^{1/n}-1}, \qquad
    \rho_{50} = \frac{EC_{50}}{EC_{50}+K_A}

:func:`receptor_reserve_series` sweeps receptor density to show what the reserve buys:
with a large :math:`\tau`, receptor number can fall a long way before the maximal
response does, and the first thing to move is the EC50.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hpa.core.registry import get_hormone, get_receptor
from hpa.models.binding import (
    occupancy,
    occupancy_at_half_response,
    operational_ec50,
    operational_response,
    operational_system_emax,
    spare_receptor_fraction,
)

__all__ = [
    "DoseResponseSummary",
    "dose_response_curve",
    "dose_response_summary",
    "receptor_reserve_series",
]


@dataclass(frozen=True)
class DoseResponseSummary:
    """The analytic landmarks of one dose-response curve.

    Attributes
    ----------
    receptor : str
        Receptor key.
    ligand : str
        Hormone key.
    unit : str
        Concentration unit of the curve.
    kd : float
        Binding dissociation constant.
    ka : float
        Agonist dissociation constant used by the operational model.
    tau : float
        Transducer ratio.
    hill_n : float
        Slope factor.
    ec50 : float
        Concentration giving half the achievable maximal response.
    system_emax : float
        The achievable maximal response.
    occupancy_at_ec50 : float
        Fractional occupancy at the EC50.
    spare_fraction : float
        Fraction of receptors unoccupied at the half-maximal response.
    baseline_ligand : float
        The hormone's healthy free concentration.
    baseline_occupancy : float
        Fractional occupancy at that concentration.
    baseline_response : float
        Response at that concentration.
    """

    receptor: str
    ligand: str
    unit: str
    kd: float
    ka: float
    tau: float
    hill_n: float
    ec50: float
    system_emax: float
    occupancy_at_ec50: float
    spare_fraction: float
    baseline_ligand: float
    baseline_occupancy: float
    baseline_response: float

    def has_reserve(self) -> bool:
        """Return whether this receptor has a meaningful receptor reserve.

        In the operational model the EC50 lies below the agonist dissociation constant
        for any positive transducer ratio, so that comparison on its own says nothing.
        The conventional threshold is ``tau > 1``: above it the achievable maximum is
        more than half of Emax and the half-maximal response needs under a third of the
        receptors occupied, so receptors can be lost without losing the maximum.

        Returns
        -------
        bool
            True when ``tau > 1``.
        """
        return self.tau > 1.0


def _receptor_response_params(
    receptor_key: str, *, tau_scale: float = 1.0
) -> tuple[float, float, float, float, float]:
    """Return the operational-model parameters of a configured receptor.

    Parameters
    ----------
    receptor_key : str
        Receptor key.
    tau_scale : float
        Factor applied to the transducer ratio, standing for a change in receptor
        density or in receptor sensitivity.

    Returns
    -------
    tuple of float
        ``(emax, ka, tau, hill_n, kd)``.

    Raises
    ------
    ValueError
        If the receptor declares no response block, or ``tau_scale`` is not positive.
    """
    if tau_scale <= 0:
        raise ValueError(f"tau_scale must be positive, got {tau_scale}")
    spec = get_receptor(receptor_key)
    if spec.response is None:
        raise ValueError(f"receptor {receptor_key!r} declares no response block")
    response = spec.response
    return response.emax, response.ka, response.tau * tau_scale, response.hill_n, spec.kd


def dose_response_curve(
    receptor_key: str,
    *,
    ligand_values: np.ndarray | None = None,
    n_points: int = 80,
    decades: float = 3.0,
    tau_scale: float = 1.0,
) -> pd.DataFrame:
    """Return occupancy and response across a range of ligand concentrations.

    Parameters
    ----------
    receptor_key : str
        Receptor key, for example ``"ir"``.
    ligand_values : numpy.ndarray, optional
        Concentrations to evaluate; defaults to a log-spaced range centred on the
        agonist dissociation constant.
    n_points : int
        Number of points when the range is generated.
    decades : float
        How many decades either side of the dissociation constant to span.
    tau_scale : float
        Factor applied to the transducer ratio, for showing the effect of receptor loss
        or of reduced sensitivity.

    Returns
    -------
    pandas.DataFrame
        Columns ``ligand``, ``occupancy``, ``response`` and ``response_fraction``, the
        last being the response as a fraction of the achievable maximum.
    """
    emax, ka, tau, hill_n, kd = _receptor_response_params(receptor_key, tau_scale=tau_scale)
    if ligand_values is None:
        ligand_values = np.logspace(np.log10(ka) - decades, np.log10(ka) + decades, n_points)
    ligand_values = np.asarray(ligand_values, dtype=float)

    response = np.asarray(operational_response(ligand_values, emax, ka, tau, hill_n), dtype=float)
    system_emax = operational_system_emax(emax, tau, hill_n)
    return pd.DataFrame(
        {
            "ligand": ligand_values,
            "occupancy": np.asarray(occupancy(ligand_values, kd), dtype=float),
            "response": response,
            "response_fraction": response / system_emax if system_emax > 0 else response,
        }
    )


def dose_response_summary(receptor_key: str, *, tau_scale: float = 1.0) -> DoseResponseSummary:
    """Return the analytic landmarks of a receptor's dose-response curve.

    Parameters
    ----------
    receptor_key : str
        Receptor key.
    tau_scale : float
        Factor applied to the transducer ratio.

    Returns
    -------
    DoseResponseSummary
        EC50, achievable maximum, occupancy at the EC50 and the spare fraction, along
        with the values at the hormone's healthy concentration.
    """
    emax, ka, tau, hill_n, kd = _receptor_response_params(receptor_key, tau_scale=tau_scale)
    spec = get_receptor(receptor_key)
    baseline_ligand = spec.binding.ligand
    return DoseResponseSummary(
        receptor=receptor_key,
        ligand=spec.ligand,
        unit=spec.unit,
        kd=kd,
        ka=ka,
        tau=tau,
        hill_n=hill_n,
        ec50=operational_ec50(ka, tau, hill_n),
        system_emax=operational_system_emax(emax, tau, hill_n),
        occupancy_at_ec50=occupancy_at_half_response(tau, hill_n),
        spare_fraction=spare_receptor_fraction(tau, hill_n),
        baseline_ligand=baseline_ligand,
        baseline_occupancy=float(occupancy(baseline_ligand, kd)),
        baseline_response=float(operational_response(baseline_ligand, emax, ka, tau, hill_n)),
    )


def receptor_reserve_series(
    receptor_key: str, *, fractions: np.ndarray | None = None
) -> pd.DataFrame:
    """Show how losing receptors moves the EC50 before it moves the maximum.

    Parameters
    ----------
    receptor_key : str
        Receptor key.
    fractions : numpy.ndarray, optional
        Fractions of the baseline receptor density to evaluate; defaults to 1.0 down
        to 0.01.

    Returns
    -------
    pandas.DataFrame
        Columns ``receptor_fraction``, ``tau``, ``ec50``, ``ec50_ratio``,
        ``system_emax``, ``emax_ratio`` and ``baseline_response``.
    """
    if fractions is None:
        fractions = np.array([1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.01])
    reference = dose_response_summary(receptor_key)
    rows = []
    for fraction in np.asarray(fractions, dtype=float):
        summary = dose_response_summary(receptor_key, tau_scale=float(fraction))
        rows.append(
            {
                "receptor_fraction": float(fraction),
                "tau": summary.tau,
                "ec50": summary.ec50,
                "ec50_ratio": summary.ec50 / reference.ec50,
                "system_emax": summary.system_emax,
                "emax_ratio": summary.system_emax / reference.system_emax,
                "baseline_response": summary.baseline_response,
            }
        )
    return pd.DataFrame(rows)


def hormone_display_name(receptor_key: str) -> str:
    """Return the display name of the hormone a receptor binds.

    Parameters
    ----------
    receptor_key : str
        Receptor key.

    Returns
    -------
    str
        The hormone's display name.
    """
    return get_hormone(get_receptor(receptor_key).ligand).display_name
