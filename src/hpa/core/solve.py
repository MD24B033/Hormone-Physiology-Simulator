"""Integration of the ODE models.

Endocrine systems are stiff: within one model, receptor binding equilibrates in seconds
while thyroxine turns over in a week. The default solver is therefore LSODA, which
switches between non-stiff and stiff methods automatically, with BDF as an explicit
fallback if LSODA fails to converge.

Concentrations and receptor numbers cannot be negative. Rather than clipping a negative
state silently -- which hides a sign error in a right-hand side -- the integrator checks
the trajectory and raises :class:`NonNegativityError` naming the offending state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.integrate import solve_ivp

# LSODA has process-global integration state. Protect the entire integration.
_LSODA_LOCK = RLock()


def _integrate(method, **kwargs):
    if method == "LSODA":
        with _LSODA_LOCK:
            return solve_ivp(method=method, **kwargs)
    return solve_ivp(method=method, **kwargs)


if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from hpa.core.model import ODEModel

__all__ = ["IntegrationError", "NonNegativityError", "Solution", "simulate"]

Array = npt.NDArray[np.float64]

#: Default solver tolerances. Tight enough that the analytic tests in ``tests/`` pass at
#: 1e-8 relative, loose enough that a day of simulated time still solves quickly.
DEFAULT_RTOL = 1e-8
DEFAULT_ATOL = 1e-10


class IntegrationError(RuntimeError):
    """Raised when the solver fails to integrate the system."""


class NonNegativityError(RuntimeError):
    """Raised when a state declared non-negative goes negative during integration.

    This is a modelling error, not a numerical nuisance: it means a right-hand side can
    drive a concentration below zero, so the equation or the parameters are wrong.
    """


@dataclass
class Solution:
    """The result of integrating a model.

    Attributes
    ----------
    t : numpy.ndarray
        Time points, in the model's time unit.
    y : numpy.ndarray
        States, shape ``(n_states, n_times)``.
    model : ODEModel
        The model that produced this trajectory.
    method : str
        The solver that succeeded.
    success : bool
        Whether the solver reported success.
    message : str
        The solver's message.
    """

    t: Array
    y: Array
    model: ODEModel
    method: str
    success: bool
    message: str = ""
    _outputs: dict[str, Array] | None = field(default=None, repr=False)

    @property
    def time_unit(self) -> str:
        """Return the time unit of :attr:`t`.

        Returns
        -------
        str
            The model's time unit.
        """
        return self.model.time_unit

    def state(self, name: str) -> Array:
        """Return the trajectory of one named state.

        Parameters
        ----------
        name : str
            State name.

        Returns
        -------
        numpy.ndarray
            Its values over time.
        """
        return self.y[self.model.index(name)]

    def final(self) -> Array:
        """Return the state vector at the last time point.

        Returns
        -------
        numpy.ndarray
            The final state.
        """
        return self.y[:, -1]

    def outputs(self) -> dict[str, Array]:
        """Return the model's derived outputs over the whole trajectory.

        Returns
        -------
        dict of str to numpy.ndarray
            Computed once and cached.
        """
        if self._outputs is None:
            self._outputs = {
                k: np.asarray(v, dtype=float) for k, v in self.model.outputs(self.t, self.y).items()
            }
        return self._outputs

    def to_frame(self, *, include_outputs: bool = True) -> pd.DataFrame:
        """Return the trajectory as a wide DataFrame, one row per time point.

        Column names carry their units, for example ``"T4 [nmol/L]"``, so an exported CSV
        is self-describing.

        Parameters
        ----------
        include_outputs : bool
            Whether to append the derived outputs.

        Returns
        -------
        pandas.DataFrame
            The trajectory.
        """
        data: dict[str, Array] = {f"time [{self.time_unit}]": self.t}
        for spec, row in zip(self.model.states, self.y, strict=True):
            data[f"{spec.name} [{spec.unit}]"] = row
        if include_outputs:
            units = self.model.output_units()
            for name, values in self.outputs().items():
                values = np.broadcast_to(np.asarray(values, dtype=float), self.t.shape)
                unit = units.get(name, "")
                data[f"{name} [{unit}]" if unit else name] = values
        return pd.DataFrame(data)


def _event_times(model: ODEModel, t: Array, y: Array, atol: float) -> tuple[str, float, float]:
    """Find the first violation of a non-negativity constraint.

    Parameters
    ----------
    model : ODEModel
        The model, for state names and flags.
    t : numpy.ndarray
        Time points.
    y : numpy.ndarray
        States over time.
    atol : float
        How far below zero a state may stray before it counts as a violation.

    Returns
    -------
    tuple of (str, float, float)
        State name, time and value of the first violation, or ``("", nan, nan)``.
    """
    for spec, row in zip(model.states, y, strict=True):
        if not spec.non_negative:
            continue
        bad = np.flatnonzero(row < -abs(atol))
        if bad.size:
            first = int(bad[0])
            return spec.name, float(t[first]), float(row[first])
    return "", float("nan"), float("nan")


def simulate(
    model: ODEModel,
    t_end: float,
    *,
    t0: float = 0.0,
    y0: Array | None = None,
    t_eval: Array | None = None,
    n_points: int = 400,
    method: str = "LSODA",
    fallback_method: str = "BDF",
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = np.inf,
    check_non_negative: bool = True,
    non_negative_atol: float = 1e-6,
    **solver_kwargs: Any,
) -> Solution:
    """Integrate a model from ``t0`` to ``t_end``.

    Parameters
    ----------
    model : ODEModel
        The model to integrate.
    t_end : float
        End time, in the model's time unit.
    t0 : float
        Start time.
    y0 : numpy.ndarray, optional
        Initial state; defaults to the model's baseline initial state.
    t_eval : numpy.ndarray, optional
        Times at which to store the solution; defaults to ``n_points`` evenly spaced.
    n_points : int
        Number of stored points when ``t_eval`` is not given.
    method : str
        Primary solver, LSODA by default (automatic stiff/non-stiff switching).
    fallback_method : str
        Solver tried if the primary one fails; BDF by default.
    rtol, atol : float
        Solver tolerances.
    max_step : float
        Maximum step size; useful when a forcing function such as the circadian drive
        would otherwise be stepped over.
    check_non_negative : bool
        Whether to verify that states declared non-negative stayed non-negative.
    non_negative_atol : float
        Tolerance for that check, to allow for ordinary solver noise around zero.
    **solver_kwargs
        Passed through to :func:`scipy.integrate.solve_ivp`.

    Returns
    -------
    Solution
        The trajectory.

    Raises
    ------
    ValueError
        If ``t_end`` is not after ``t0``.
    IntegrationError
        If both the primary and the fallback solver fail.
    NonNegativityError
        If a state declared non-negative went negative.
    """
    if t_end <= t0:
        raise ValueError(f"t_end ({t_end}) must be greater than t0 ({t0})")

    y_init = model.initial_state() if y0 is None else np.asarray(y0, dtype=float)
    if y_init.shape != (model.n_states,):
        raise ValueError(
            f"y0 has shape {y_init.shape}, expected ({model.n_states},) for {model.name}"
        )
    if t_eval is None:
        t_eval = np.linspace(t0, t_end, n_points)

    jac = model.jacobian(t0, y_init)
    kwargs: dict[str, Any] = dict(
        fun=model.rhs,
        t_span=(t0, t_end),
        y0=y_init,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        **solver_kwargs,
    )
    if jac is not None:
        kwargs["jac"] = model.jacobian

    sol = _integrate(method=method, **kwargs)
    used = method
    if not sol.success:
        sol = _integrate(method=fallback_method, **kwargs)
        used = fallback_method
    if not sol.success:
        raise IntegrationError(
            f"{model.name}: both {method} and {fallback_method} failed: {sol.message}"
        )

    y = np.atleast_2d(sol.y)
    if check_non_negative:
        name, when, value = _event_times(model, sol.t, y, non_negative_atol)
        if name:
            raise NonNegativityError(
                f"{model.name}: state {name!r} went negative ({value:.3e}) at "
                f"t={when:g} {model.time_unit}. The right-hand side or the parameters "
                "are wrong; states are not clipped."
            )

    return Solution(t=sol.t, y=y, model=model, method=used, success=True, message=sol.message)
