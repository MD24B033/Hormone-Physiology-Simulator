r"""Downstream physiological effects.

These map receptor activation onto tissue-level readouts: thyroid receptor activation
onto resting metabolic rate and heart rate, glucocorticoid receptor activation onto
protein catabolism.

**Every mapping in this module is phenomenological.** They are curve shapes chosen to
have the right sign, the right rough magnitude and the right baseline, not mechanistic
descriptions of how a tissue works. None of them is fitted to data, and none should be
read as a prediction of what a particular change would do to a particular patient. They
exist so that a change in an endocrine parameter can be followed through to something a
reader recognises. Each effect carries a ``phenomenological`` flag that the user
interface renders as a caption, and the flag is checked by the test suite.

Two functional forms are available, both constructed so that the output equals its
baseline when activation equals its baseline value:

*proportional* -- a constant elasticity,

.. math::

    y = y_0\left[1 + g\left(\frac{a}{a_0} - 1\right)\right]

*hill* -- a saturating response, offset so that it passes through the baseline,

.. math::

    y = y_0 + \Delta_{max}\left[\frac{a^n}{a^n + k^n} - \frac{a_0^n}{a_0^n + k^n}\right]

The proportional form suits a readout that scales with hormone action over the range of
interest, such as metabolic rate. The Hill form suits one that saturates, such as heart
rate, which cannot rise indefinitely.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from hpa.core.units import validate_unit
from hpa.models.binding import occupancy

__all__ = ["EffectModel", "FORMULAS", "hill_effect", "proportional_effect"]

Array = npt.NDArray[np.float64]
Number = float | Array

#: The formula names an effect may declare.
FORMULAS = ("proportional", "hill")

FormulaName = Literal["proportional", "hill"]


def proportional_effect(
    activation: Number,
    baseline_output: float,
    baseline_activation: float,
    elasticity: float,
    floor: float = 0.0,
) -> Number:
    """Return a readout that scales linearly with relative receptor activation.

    ``y = y0 [1 + g (a / a0 - 1)]``, floored so that a strong negative swing cannot
    produce a physically impossible negative readout.

    Parameters
    ----------
    activation : float or numpy.ndarray
        Current receptor activation.
    baseline_output : float
        Readout at baseline activation.
    baseline_activation : float
        Activation at which the readout equals ``baseline_output``.
    elasticity : float
        Fractional change in the readout per fractional change in activation.
    floor : float
        Smallest value the readout may take.

    Returns
    -------
    float or numpy.ndarray
        The readout.

    Raises
    ------
    ValueError
        If ``baseline_activation`` is not positive.
    """
    if baseline_activation <= 0:
        raise ValueError(f"baseline_activation must be positive, got {baseline_activation}")
    ratio = np.asarray(activation, dtype=float) / baseline_activation
    value = np.maximum(baseline_output * (1.0 + elasticity * (ratio - 1.0)), floor)
    return float(value) if np.ndim(value) == 0 else value


def hill_effect(
    activation: Number,
    baseline_output: float,
    baseline_activation: float,
    delta_max: float,
    k_half: float,
    hill_n: float = 1.0,
    floor: float = 0.0,
) -> Number:
    """Return a saturating readout, offset to pass through its baseline.

    ``y = y0 + dmax [Hill(a) - Hill(a0)]``.

    Parameters
    ----------
    activation : float or numpy.ndarray
        Current receptor activation.
    baseline_output : float
        Readout at baseline activation.
    baseline_activation : float
        Activation at which the readout equals ``baseline_output``.
    delta_max : float
        Span of the saturating term from zero to full activation.
    k_half : float
        Activation giving half of ``delta_max``.
    hill_n : float
        Hill coefficient.
    floor : float
        Smallest value the readout may take.

    Returns
    -------
    float or numpy.ndarray
        The readout.
    """
    current = np.asarray(occupancy(activation, k_half, hill_n), dtype=float)
    at_baseline = float(occupancy(baseline_activation, k_half, hill_n))
    value = np.maximum(baseline_output + delta_max * (current - at_baseline), floor)
    return float(value) if np.ndim(value) == 0 else value


class EffectModel(BaseModel):
    """A phenomenological map from receptor activation to a tissue readout.

    Effects are algebraic, not differential: they are read off the receptor activation
    at whatever time or steady state is being examined, with no dynamics of their own.
    That is itself a simplification -- a real change in metabolic rate lags a change in
    thyroid hormone by weeks -- and is noted in the limitations.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    unit: str
    driver: str = Field(..., description="Source of the activation signal, as 'component.output'.")
    formula: FormulaName
    baseline_output: float
    baseline_activation: float = Field(..., gt=0.0)
    elasticity: float = 0.0
    delta_max: float = 0.0
    k_half: float = Field(1.0, gt=0.0)
    hill_n: float = Field(1.0, gt=0.0)
    floor: float = 0.0
    phenomenological: bool = True
    description: str = ""
    source: str = ""

    def model_post_init(self, _context: object) -> None:
        """Validate the unit string after construction."""
        validate_unit(self.unit)

    def evaluate(self, activation: Number) -> Number:
        """Return the readout for a given receptor activation.

        Parameters
        ----------
        activation : float or numpy.ndarray
            Receptor activation from the driving component.

        Returns
        -------
        float or numpy.ndarray
            The tissue readout, in :attr:`unit`.
        """
        if self.formula == "proportional":
            return proportional_effect(
                activation,
                self.baseline_output,
                self.baseline_activation,
                self.elasticity,
                self.floor,
            )
        return hill_effect(
            activation,
            self.baseline_output,
            self.baseline_activation,
            self.delta_max,
            self.k_half,
            self.hill_n,
            self.floor,
        )

    def baseline(self) -> float:
        """Return the readout at baseline activation.

        Returns
        -------
        float
            Equal to ``baseline_output`` by construction, which the tests check.
        """
        return float(self.evaluate(self.baseline_activation))

    def latex(self) -> str:
        """Return the effect equation as LaTeX.

        Returns
        -------
        str
            The formula, without delimiters.
        """
        if self.formula == "proportional":
            return r"y = y_0\left[1 + g\left(\frac{a}{a_0} - 1\right)\right]"
        return (
            r"y = y_0 + \Delta_{max}\left[\frac{a^{n}}{a^{n}+k^{n}} "
            r"- \frac{a_0^{n}}{a_0^{n}+k^{n}}\right]"
        )
