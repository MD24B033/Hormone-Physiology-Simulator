r"""Shared response functions used by the feedback axes.

Endocrine feedback loops are built from two shapes: a saturating stimulus and a saturating
inhibition. Both are the same Hill function, so they are defined here once rather than
written out in every axis.

.. math::

    \mathrm{act}(x) = \frac{x^n}{x^n + k^n}, \qquad
    \mathrm{inh}(x) = \frac{k^n}{k^n + x^n} = 1 - \mathrm{act}(x)

The identity on the right is used directly, which keeps the inhibition branch as
numerically well behaved as :func:`hpa.models.binding.occupancy` at extreme arguments.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from hpa.models.binding import occupancy

__all__ = ["activation", "circadian_drive", "inhibition", "relative_factor"]

Array = npt.NDArray[np.float64]
Number = float | Array


def activation(x: Number, k: float, n: float = 1.0) -> Number:
    """Return a saturating stimulatory Hill function.

    ``act(x) = x^n / (x^n + k^n)``, which is 0.5 at ``x = k`` and approaches 1 for large
    ``x``. Identical in form to fractional receptor occupancy.

    Parameters
    ----------
    x : float or numpy.ndarray
        The stimulus. Negative values are clamped to zero.
    k : float
        Half-maximal stimulus.
    n : float
        Hill coefficient; larger values make the response more switch-like.

    Returns
    -------
    float or numpy.ndarray
        A value in ``[0, 1]``.
    """
    return occupancy(x, k, n)


def inhibition(x: Number, k: float, n: float = 1.0) -> Number:
    """Return a saturating inhibitory Hill function.

    ``inh(x) = k^n / (k^n + x^n) = 1 - act(x)``, which is 1 with no inhibitor, 0.5 at
    ``x = k`` and tends to 0 for large ``x``. This is the negative feedback term in every
    axis in this package.

    Parameters
    ----------
    x : float or numpy.ndarray
        The inhibitor concentration. Negative values are clamped to zero.
    k : float
        Concentration giving half-maximal inhibition.
    n : float
        Hill coefficient.

    Returns
    -------
    float or numpy.ndarray
        A value in ``(0, 1]``.
    """
    return 1.0 - np.asarray(activation(x, k, n), dtype=float)


def circadian_drive(
    t: Number, amplitude: float, peak_hour: float = 8.0, period: float = 24.0
) -> Number:
    """Return a cosine circadian drive, normalised to a mean of 1.

    ``c(t) = max(0, 1 + a cos(2 pi (t - t_peak) / period))``. With ``amplitude <= 1`` the
    clamp never engages and the function is smooth, so the solver sees no discontinuity;
    it exists only to keep a drive non-negative if an amplitude above 1 is dialled in.

    Setting ``amplitude = 0`` gives a constant drive of 1, which is what makes a steady
    state exist: an oscillating system has none, so the non-circadian form is the default
    for steady-state work and the circadian form is used for time courses.

    Parameters
    ----------
    t : float or numpy.ndarray
        Time, in hours.
    amplitude : float
        Relative amplitude of the oscillation.
    peak_hour : float
        Clock hour of the peak of the drive.
    period : float
        Period in hours.

    Returns
    -------
    float or numpy.ndarray
        The drive, averaging 1 over a period.
    """
    phase = 2.0 * np.pi * (np.asarray(t, dtype=float) - peak_hour) / period
    drive = np.maximum(0.0, 1.0 + amplitude * np.cos(phase))
    return float(drive) if np.ndim(drive) == 0 else drive


def relative_factor(
    value: Number, baseline: float, elasticity: float, floor: float = 0.05
) -> Number:
    """Return a multiplicative modulation factor that is 1 at baseline.

    ``f = 1 + e (value / baseline - 1)``, floored at ``floor`` so that a strong negative
    elasticity cannot drive a rate negative. The coefficient ``e`` is an elasticity: a 10%
    rise in ``value`` changes the factor by ``10 e`` percent.

    Parameters
    ----------
    value : float or numpy.ndarray
        Current value of the modulating quantity.
    baseline : float
        Its baseline value, at which the factor is exactly 1.
    elasticity : float
        Fractional change in the factor per fractional change in ``value``.
    floor : float
        Smallest value the factor may take.

    Returns
    -------
    float or numpy.ndarray
        The modulation factor.

    Raises
    ------
    ValueError
        If ``baseline`` is not positive.
    """
    if baseline <= 0:
        raise ValueError(f"baseline must be positive, got {baseline}")
    factor = 1.0 + elasticity * (np.asarray(value, dtype=float) / baseline - 1.0)
    factor = np.maximum(factor, floor)
    return float(factor) if np.ndim(factor) == 0 else factor
