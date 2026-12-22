"""Steady-state solver tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hpa.core.model import ODEModel
from hpa.core.schemas import StateSpec
from hpa.core.steady_state import (
    SteadyStateError,
    estimate_time_constants,
    jacobian,
    steady_state,
)
from hpa.models.kinetics import HormoneKinetics, HormoneKineticsParams


def relaxing_hormone(initial: float = 0.0) -> HormoneKinetics:
    """Return a hormone that relaxes to a non-trivial steady state.

    Parameters
    ----------
    initial : float
        Starting concentration.

    Returns
    -------
    HormoneKinetics
        The model.
    """
    params = HormoneKineticsParams(
        secretion=50.0, half_life=4.0, volume_of_distribution=10.0, protein_capacity=0.0
    )
    return HormoneKinetics(params, name="h", initial=initial)


class _Runaway(ODEModel):
    """A model with no steady state: the state grows without bound."""

    name = "runaway"
    time_unit = "h"

    def __init__(self) -> None:
        """Initialise with unused but schema-valid parameters."""
        self.params = HormoneKineticsParams()

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return one state starting at 1.0."""
        return (StateSpec(name="x", unit="nmol/L", initial=1.0),)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return a constant positive derivative."""
        del t, y
        return np.array([1.0])


class _NegativeFixedPoint(ODEModel):
    """A model whose only fixed point is negative."""

    name = "negative"
    time_unit = "h"

    def __init__(self) -> None:
        """Initialise with unused but schema-valid parameters."""
        self.params = HormoneKineticsParams()

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return one state that is allowed to go negative."""
        return (StateSpec(name="x", unit="nmol/L", initial=0.0, non_negative=False),)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return ``-(x + 1)``, whose fixed point is at ``x = -1``."""
        del t
        return np.array([-(y[0] + 1.0)])


class TestConvergence:
    """The solver finds the steady state and reports how."""

    def test_finds_analytic_steady_state(self) -> None:
        model = relaxing_hormone()
        result = model.steady_state()
        assert result.success
        assert result.method == "root"
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-9)

    def test_residual_below_tolerance(self) -> None:
        result = relaxing_hormone().steady_state(tol=1e-10)
        assert result.residual < 1e-10

    @pytest.mark.parametrize("start", [0.0, 1e-6, 1.0, 1e4])
    def test_converges_from_any_starting_point(self, start: float) -> None:
        model = relaxing_hormone(initial=start)
        result = model.steady_state()
        assert result.success
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-6)

    def test_explicit_initial_guess(self) -> None:
        model = relaxing_hormone()
        result = steady_state(model, y0=np.array([1e3]))
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-6)

    def test_as_dict(self) -> None:
        model = relaxing_hormone()
        result = model.steady_state()
        assert set(result.as_dict(model)) == {"h_total"}


class TestFailures:
    """Failures are reported rather than papered over."""

    def test_no_steady_state_raises(self) -> None:
        with pytest.raises(SteadyStateError, match="no steady state"):
            steady_state(_Runaway())

    def test_error_message_reports_attempts(self) -> None:
        with pytest.raises(SteadyStateError, match="root:"):
            steady_state(_Runaway())

    def test_negative_fixed_point_rejected_by_default(self) -> None:
        with pytest.raises(SteadyStateError):
            steady_state(_NegativeFixedPoint())

    def test_negative_fixed_point_allowed_when_asked(self) -> None:
        result = steady_state(_NegativeFixedPoint(), require_non_negative=False)
        assert result.success
        assert result.y[0] == pytest.approx(-1.0, rel=1e-6)


class TestLinearisation:
    """The Jacobian and the time constants derived from it."""

    def test_jacobian_of_first_order_decay(self) -> None:
        model = relaxing_hormone()
        jac = jacobian(model, model.initial_state())
        assert jac.shape == (1, 1)
        assert jac[0, 0] == pytest.approx(-model.k_intrinsic, rel=1e-5)

    def test_time_constant_is_the_reciprocal_rate(self) -> None:
        model = relaxing_hormone()
        taus = estimate_time_constants(model, model.initial_state())
        assert taus[0] == pytest.approx(1.0 / model.k_intrinsic, rel=1e-5)

    def test_time_constant_relates_to_half_life(self) -> None:
        model = relaxing_hormone()
        tau = estimate_time_constants(model, model.initial_state())[0]
        assert tau * math.log(2.0) == pytest.approx(model.params.half_life, rel=1e-5)

    def test_undecaying_direction_reported_as_infinite(self) -> None:
        taus = estimate_time_constants(_Runaway(), np.array([1.0]))
        assert np.isinf(taus).all()
