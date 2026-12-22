"""Steady-state solving.

Most of what this package reports -- percentage change at a downstream node, dose-response
curves, clinical scenarios -- is a comparison of steady states, so finding them has to be
reliable rather than merely fast.

Strategy:

1. Solve ``f(x) = 0`` with :func:`scipy.optimize.root` from the baseline state. The system
   is solved in scaled coordinates ``z = x / scale`` because endocrine states span orders
   of magnitude within one model (TSH is around 1.5 mU/L while total T4 is around
   100 nmol/L), and an unscaled residual norm is dominated by the largest state.
2. If that fails, integrate for a long time -- by default 200 times the slowest time
   constant, estimated from the eigenvalues of the numerical Jacobian -- and re-run the
   root finder from where the trajectory ended.
3. If both fail, raise :class:`SteadyStateError` with the residual, rather than return a
   point that is not a steady state.

A result is accepted only when the largest *fractional* rate of change,
``max_i |dx_i/dt| / scale_i``, is below ``tol`` and no state is negative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.optimize import root

from hpa.core.solve import simulate

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from hpa.core.model import ODEModel

__all__ = [
    "SteadyStateError",
    "SteadyStateResult",
    "estimate_time_constants",
    "jacobian",
    "steady_state",
]

Array = npt.NDArray[np.float64]

DEFAULT_TOL = 1e-8
#: Multiple of the slowest time constant integrated over in the fallback.
SETTLING_MULTIPLE = 200.0


class SteadyStateError(RuntimeError):
    """Raised when no acceptable steady state could be found."""


@dataclass(frozen=True)
class SteadyStateResult:
    """A converged steady state and the diagnostics behind it.

    Attributes
    ----------
    y : numpy.ndarray
        The steady state vector.
    residual : float
        The largest fractional rate of change at ``y``, in units of 1/time.
    method : str
        How it was found: ``"root"``, ``"integrate+root"`` or ``"integrate"``.
    success : bool
        Whether the result met the tolerance.
    message : str
        Diagnostic detail.
    """

    y: Array
    residual: float
    method: str
    success: bool
    message: str = ""

    def as_dict(self, model: ODEModel) -> dict[str, float]:
        """Return the steady state keyed by state name.

        Parameters
        ----------
        model : ODEModel
            The model the state belongs to.

        Returns
        -------
        dict of str to float
            State name to steady-state value.
        """
        return dict(zip(model.state_names, (float(v) for v in self.y), strict=True))


def _scale(model: ODEModel, y: Array) -> Array:
    """Return per-state scaling factors for the residual and the root finder.

    The scale of a state is the larger of its current magnitude and its declared baseline,
    floored away from zero so that a state which is legitimately zero at baseline does not
    produce a division by zero.

    Parameters
    ----------
    model : ODEModel
        The model, for its baseline initial state.
    y : numpy.ndarray
        The current state.

    Returns
    -------
    numpy.ndarray
        Strictly positive scaling factors.
    """
    baseline = np.abs(model.initial_state())
    current = np.abs(np.asarray(y, dtype=float))
    scale = np.maximum(baseline, current)
    typical = scale[scale > 0].mean() if np.any(scale > 0) else 1.0
    return np.where(scale > 0, scale, typical)


def _residual(model: ODEModel, y: Array, scale: Array) -> float:
    """Return the largest fractional rate of change at ``y``.

    Parameters
    ----------
    model : ODEModel
        The model.
    y : numpy.ndarray
        Candidate steady state.
    scale : numpy.ndarray
        Per-state scaling factors.

    Returns
    -------
    float
        ``max_i |f_i(y)| / scale_i``.
    """
    return float(np.max(np.abs(model.rhs(0.0, y) / scale)))


def jacobian(model: ODEModel, y: Array, *, rel_step: float = 1e-6) -> Array:
    """Return the Jacobian of the right-hand side at ``y``.

    Uses the model's analytic Jacobian when it provides one, otherwise a central
    finite difference with a per-state step.

    Near the origin the central difference is replaced by a forward difference for any
    state declared non-negative. Right-hand sides clamp such states at zero, so a
    backward step below the boundary returns the value at zero and the central
    difference comes out at half the true derivative.

    Parameters
    ----------
    model : ODEModel
        The model.
    y : numpy.ndarray
        The state to linearise about.
    rel_step : float
        Relative finite-difference step.

    Returns
    -------
    numpy.ndarray
        The ``(n_states, n_states)`` Jacobian.
    """
    y = np.asarray(y, dtype=float)
    analytic = model.jacobian(0.0, y)
    if analytic is not None:
        return np.asarray(analytic, dtype=float)

    n = y.size
    scale = _scale(model, y)
    base = model.rhs(0.0, y)
    jac = np.empty((n, n), dtype=float)
    for j, spec in enumerate(model.states):
        step = rel_step * scale[j]
        up = y.copy()
        up[j] += step
        if spec.non_negative and y[j] - step < 0.0:
            jac[:, j] = (model.rhs(0.0, up) - base) / step
        else:
            down = y.copy()
            down[j] -= step
            jac[:, j] = (model.rhs(0.0, up) - model.rhs(0.0, down)) / (2.0 * step)
    return jac


def estimate_time_constants(model: ODEModel, y: Array) -> Array:
    """Estimate the system's time constants from the Jacobian eigenvalues.

    For a linearisation ``dx/dt = J x`` the time constants are ``1 / |Re(lambda_i)|``.
    Eigenvalues with a negligible real part correspond to directions that do not decay;
    they are reported as ``inf``.

    Parameters
    ----------
    model : ODEModel
        The model.
    y : numpy.ndarray
        The state to linearise about.

    Returns
    -------
    numpy.ndarray
        Time constants in the model's time unit, ascending.
    """
    eigenvalues = np.linalg.eigvals(jacobian(model, y))
    real = np.abs(eigenvalues.real)
    with np.errstate(divide="ignore"):
        taus = np.where(real > 1e-14, 1.0 / np.maximum(real, 1e-300), np.inf)
    return np.sort(taus)


def _settling_time(model: ODEModel, y: Array, multiple: float) -> float:
    """Return a conservative integration horizon for the fallback.

    Parameters
    ----------
    model : ODEModel
        The model.
    y : numpy.ndarray
        The state to linearise about.
    multiple : float
        How many slow time constants to cover.

    Returns
    -------
    float
        The horizon, in the model's time unit.
    """
    taus = estimate_time_constants(model, y)
    finite = taus[np.isfinite(taus)]
    slowest = float(finite[-1]) if finite.size else 1.0
    return max(multiple * slowest, 1.0)


def steady_state(
    model: ODEModel,
    *,
    y0: Array | None = None,
    tol: float = DEFAULT_TOL,
    max_time: float | None = None,
    settling_multiple: float = SETTLING_MULTIPLE,
    require_non_negative: bool = True,
) -> SteadyStateResult:
    """Find a steady state of the model.

    Parameters
    ----------
    model : ODEModel
        The model to solve.
    y0 : numpy.ndarray, optional
        Starting guess; defaults to the model's baseline initial state.
    tol : float
        Acceptance tolerance on the largest fractional rate of change.
    max_time : float, optional
        Horizon for the long-integration fallback; defaults to ``settling_multiple``
        times the slowest estimated time constant.
    settling_multiple : float
        Multiple of the slowest time constant used when ``max_time`` is not given.
    require_non_negative : bool
        Whether to reject candidate steady states with negative states.

    Returns
    -------
    SteadyStateResult
        The converged steady state.

    Raises
    ------
    SteadyStateError
        If neither the root finder nor the long integration produced an acceptable
        steady state.
    """
    start = model.initial_state() if y0 is None else np.asarray(y0, dtype=float)
    scale = _scale(model, start)

    def scaled_rhs(z: Array) -> Array:
        """Right-hand side in scaled coordinates."""
        return model.rhs(0.0, z * scale) / scale

    def acceptable(y: Array) -> tuple[bool, float]:
        """Return whether a candidate meets the tolerance, and its residual."""
        if not np.all(np.isfinite(y)):
            return False, float("inf")
        if require_non_negative and np.any(y < -tol * scale):
            return False, float("inf")
        res = _residual(model, y, scale)
        return res < tol, res

    attempts: list[str] = []

    # 1. Root find from the starting guess.
    solution = root(scaled_rhs, start / scale, method="hybr", tol=tol)
    candidate = np.asarray(solution.x, dtype=float) * scale
    ok, residual = acceptable(candidate)
    if ok:
        return SteadyStateResult(
            y=candidate, residual=residual, method="root", success=True, message=solution.message
        )
    attempts.append(f"root: residual={residual:.3e} ({solution.message.strip()})")

    # 2. Long integration, then root find from the end of the trajectory.
    horizon = _settling_time(model, start, settling_multiple) if max_time is None else max_time
    try:
        trajectory = simulate(
            model, horizon, y0=start, n_points=2, check_non_negative=require_non_negative
        )
    except Exception as exc:  # noqa: BLE001 - reported verbatim in the error below
        attempts.append(f"integrate to t={horizon:g}: {exc}")
    else:
        settled = trajectory.final()
        ok, residual = acceptable(settled)
        if ok:
            return SteadyStateResult(
                y=settled,
                residual=residual,
                method="integrate",
                success=True,
                message=f"integrated to t={horizon:g} {model.time_unit}",
            )
        attempts.append(f"integrate to t={horizon:g}: residual={residual:.3e}")

        polished = root(scaled_rhs, settled / scale, method="hybr", tol=tol)
        candidate = np.asarray(polished.x, dtype=float) * scale
        ok, residual = acceptable(candidate)
        if ok:
            return SteadyStateResult(
                y=candidate,
                residual=residual,
                method="integrate+root",
                success=True,
                message=polished.message,
            )
        attempts.append(f"integrate+root: residual={residual:.3e}")

    raise SteadyStateError(
        f"{model.name}: no steady state within tol={tol:g}. Attempts: " + "; ".join(attempts)
    )
