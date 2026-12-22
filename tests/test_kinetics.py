"""Hormone kinetics tests, checked against analytic results where they exist."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from hpa.core.model import ODEModel
from hpa.core.schemas import StateSpec
from hpa.core.solve import NonNegativityError, simulate
from hpa.models.kinetics import (
    HormoneKinetics,
    HormoneKineticsParams,
    clearance,
    elimination_rate,
    exponential_decay,
    free_concentration,
    free_fraction,
    total_concentration,
)


def decaying_hormone(half_life: float = 6.0, initial: float = 100.0) -> HormoneKinetics:
    """Return a hormone with no secretion and no carrier protein, for decay tests.

    Parameters
    ----------
    half_life : float
        Elimination half-life in hours.
    initial : float
        Starting concentration.

    Returns
    -------
    HormoneKinetics
        The model.
    """
    params = HormoneKineticsParams(secretion=0.0, half_life=half_life, protein_capacity=0.0)
    return HormoneKinetics(params, name="test", initial=initial)


class TestRateConstants:
    """Half-life, rate constant and clearance relationships."""

    def test_elimination_rate(self) -> None:
        assert elimination_rate(1.0) == pytest.approx(math.log(2.0))

    def test_clearance_definition(self) -> None:
        assert clearance(0.5, 10.0) == pytest.approx(5.0)

    def test_observed_rate_matches_half_life(self) -> None:
        model = decaying_hormone(half_life=6.0)
        assert model.k_observed == pytest.approx(math.log(2.0) / 6.0)

    def test_clearance_property(self) -> None:
        model = decaying_hormone()
        assert model.clearance == pytest.approx(
            model.k_intrinsic * model.params.volume_of_distribution
        )

    def test_no_carrier_means_intrinsic_equals_observed(self) -> None:
        model = decaying_hormone()
        assert model.reference_free_fraction == 1.0
        assert model.k_intrinsic == pytest.approx(model.k_observed)


class TestFirstOrderDecay:
    """The numerical solution must reproduce C(t) = C0 exp(-k t)."""

    def test_half_life_halves_the_concentration(self) -> None:
        half_life, c0 = 6.0, 100.0
        model = decaying_hormone(half_life, c0)
        solution = simulate(model, t_end=half_life, n_points=2)
        assert solution.final()[0] == pytest.approx(c0 / 2.0, rel=1e-6)

    def test_three_half_lives(self) -> None:
        half_life, c0 = 6.0, 100.0
        model = decaying_hormone(half_life, c0)
        solution = simulate(model, t_end=3 * half_life, n_points=2)
        assert solution.final()[0] == pytest.approx(c0 / 8.0, rel=1e-6)

    def test_matches_analytic_solution_throughout(self) -> None:
        half_life, c0 = 6.0, 100.0
        model = decaying_hormone(half_life, c0)
        solution = simulate(model, t_end=24.0, n_points=50)
        expected = exponential_decay(c0, model.k_observed, solution.t)
        assert np.allclose(solution.state("test_total"), expected, rtol=1e-6)

    def test_decay_stays_non_negative(self) -> None:
        # After 100 half-lives the concentration is ~1e-29, far below the solver's
        # absolute tolerance, so the trajectory may sit a hair either side of zero.
        # What must not happen is a meaningfully negative concentration.
        model = decaying_hormone(half_life=0.5, initial=10.0)
        solution = simulate(model, t_end=50.0)
        assert np.all(solution.y >= -1e-9)


class TestProteinBinding:
    """The closed-form free concentration must satisfy the conservation equation."""

    @pytest.mark.parametrize("total", [0.1, 1.0, 10.0, 100.0, 1000.0])
    def test_closed_form_solves_conservation(self, total: float) -> None:
        bmax, kd = 300.0, 0.04

        def residual(free: float) -> float:
            return free + bmax * free / (kd + free) - total

        numeric = brentq(residual, 0.0, total, xtol=1e-14, rtol=1e-15)
        assert free_concentration(total, bmax, kd) == pytest.approx(numeric, rel=1e-9)

    def test_round_trip_through_total(self) -> None:
        bmax, kd = 700.0, 23.1
        free = free_concentration(275.0, bmax, kd)
        assert total_concentration(free, bmax, kd) == pytest.approx(275.0, rel=1e-12)

    def test_no_carrier_means_free_equals_total(self) -> None:
        assert free_concentration(42.0, 0.0, 1.0) == pytest.approx(42.0)
        assert free_fraction(42.0, 0.0, 1.0) == pytest.approx(1.0)

    def test_free_fraction_of_t4_configuration(self) -> None:
        # 300 nmol/L of sites with Kd 0.04 nmol/L gives 0.02% free at 100 nmol/L total.
        assert free_fraction(100.0, 300.0, 0.04) == pytest.approx(2.0e-4, rel=1e-3)

    def test_saturating_carrier_raises_free_fraction(self) -> None:
        bmax, kd = 300.0, 0.04
        fractions = [float(free_fraction(c, bmax, kd)) for c in (50.0, 100.0, 400.0, 2000.0)]
        assert fractions == sorted(fractions), "free fraction must rise as the carrier saturates"
        assert fractions[-1] > 10 * fractions[0]

    def test_vectorised(self) -> None:
        totals = np.array([1.0, 10.0, 100.0])
        free = free_concentration(totals, 300.0, 0.04)
        assert isinstance(free, np.ndarray)
        assert free.shape == totals.shape
        assert np.all(np.diff(free) > 0)

    def test_negative_total_clamped(self) -> None:
        assert free_concentration(-5.0, 300.0, 0.04) == pytest.approx(0.0)

    def test_invalid_parameters(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            free_concentration(1.0, -1.0, 1.0)
        with pytest.raises(ValueError, match="must be positive"):
            free_concentration(1.0, 10.0, 0.0)


class TestSteadyState:
    """Analytic and numerical steady states must agree."""

    def test_analytic_steady_state_without_carrier(self) -> None:
        params = HormoneKineticsParams(
            secretion=50.0, half_life=4.0, volume_of_distribution=10.0, protein_capacity=0.0
        )
        model = HormoneKinetics(params, name="h")
        expected = params.secretion / model.clearance
        assert model.steady_state_total() == pytest.approx(expected)

    def test_numerical_matches_analytic_without_carrier(self) -> None:
        params = HormoneKineticsParams(secretion=50.0, half_life=4.0, protein_capacity=0.0)
        model = HormoneKinetics(params, name="h", initial=0.0)
        result = model.steady_state()
        assert result.success
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-8)

    def test_numerical_matches_analytic_with_carrier(self) -> None:
        params = HormoneKineticsParams(
            secretion=4.13,
            half_life=168.0,
            volume_of_distribution=10.0,
            protein_capacity=300.0,
            protein_kd=0.04,
            reference_total=100.0,
        )
        model = HormoneKinetics(params, name="t4", initial=1.0)
        result = model.steady_state()
        assert result.success
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-6)

    def test_integration_converges_to_steady_state(self) -> None:
        params = HormoneKineticsParams(secretion=50.0, half_life=4.0, protein_capacity=0.0)
        model = HormoneKinetics(params, name="h", initial=0.0)
        solution = simulate(model, t_end=200.0)
        assert solution.final()[0] == pytest.approx(model.steady_state_total(), rel=1e-6)

    def test_carrier_buffers_most_of_the_hormone(self) -> None:
        model = HormoneKinetics(
            HormoneKineticsParams(
                secretion=4.13,
                half_life=168.0,
                volume_of_distribution=10.0,
                protein_capacity=300.0,
                protein_kd=0.04,
                reference_total=100.0,
            ),
            name="t4",
        )
        total = model.steady_state_total()
        assert float(model.free(total)) < 0.001 * total


class TestObservedHalfLife:
    """The quoted half-life must be the one the model actually exhibits."""

    def test_total_hormone_decays_at_the_quoted_rate(self) -> None:
        # The intrinsic rate constant is derived from the observed half-life through the
        # free fraction. At the reference concentration the two must cancel exactly, so
        # total hormone decays with the quoted half-life despite clearance acting only
        # on the free fraction.
        reference, half_life = 100.0, 168.0
        params = HormoneKineticsParams(
            secretion=0.0,
            half_life=half_life,
            volume_of_distribution=10.0,
            protein_capacity=300.0,
            protein_kd=0.04,
            reference_total=reference,
        )
        model = HormoneKinetics(params, name="t4", initial=reference)
        derivative = model.rhs(0.0, np.array([reference]))[0]
        assert derivative == pytest.approx(-model.k_observed * reference, rel=1e-12)

    def test_intrinsic_rate_exceeds_observed_when_bound(self) -> None:
        params = HormoneKineticsParams(
            secretion=0.0,
            half_life=168.0,
            protein_capacity=300.0,
            protein_kd=0.04,
            reference_total=100.0,
        )
        model = HormoneKinetics(params, name="t4")
        assert model.k_intrinsic == pytest.approx(model.k_observed / model.reference_free_fraction)
        assert model.k_intrinsic > 1000 * model.k_observed


class TestSecretionFunction:
    """A time-varying secretion function overrides the constant parameter."""

    def test_pulse_raises_concentration(self) -> None:
        params = HormoneKineticsParams(secretion=0.0, half_life=2.0, protein_capacity=0.0)
        model = HormoneKinetics(
            params,
            name="pulsed",
            secretion_fn=lambda t: 100.0 if t < 1.0 else 0.0,
            initial=0.0,
        )
        solution = simulate(model, t_end=1.0, max_step=0.05)
        assert solution.final()[0] > 0.0

    def test_negative_secretion_is_clamped(self) -> None:
        params = HormoneKineticsParams(secretion=0.0, half_life=2.0, protein_capacity=0.0)
        model = HormoneKinetics(params, name="neg", secretion_fn=lambda t: -10.0, initial=1.0)
        assert model.secretion(0.0) == 0.0
        solution = simulate(model, t_end=5.0)
        assert np.all(solution.y >= 0.0)


class TestOutputsAndMetadata:
    """Derived outputs, units and the exported frame."""

    def test_outputs_present(self) -> None:
        model = HormoneKinetics(
            HormoneKineticsParams(protein_capacity=300.0, protein_kd=0.04, reference_total=100.0),
            name="t4",
        )
        solution = simulate(model, t_end=1.0, n_points=5)
        outputs = solution.outputs()
        assert set(outputs) == {"t4_free", "t4_free_fraction"}
        assert outputs["t4_free"].shape == solution.t.shape

    def test_frame_columns_carry_units(self) -> None:
        model = decaying_hormone()
        frame = simulate(model, t_end=1.0, n_points=3).to_frame()
        assert "time [h]" in frame.columns
        assert "test_total [nmol/L]" in frame.columns
        assert "test_free [nmol/L]" in frame.columns
        assert len(frame) == 3

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in decaying_hormone().latex())

    def test_state_lookup(self) -> None:
        model = decaying_hormone()
        assert model.index("test_total") == 0
        with pytest.raises(KeyError, match="no state"):
            model.index("missing")

    def test_with_params_does_not_mutate(self) -> None:
        model = decaying_hormone(half_life=6.0)
        faster = model.with_params(half_life=3.0)
        assert faster.params.half_life == 3.0
        assert model.params.half_life == 6.0
        assert faster.k_observed == pytest.approx(2 * model.k_observed)

    def test_with_scaled_params(self) -> None:
        model = decaying_hormone(half_life=6.0)
        assert model.with_scaled_params(half_life=0.5).params.half_life == pytest.approx(3.0)


class _Leaky(ODEModel):
    """A deliberately broken model whose state runs below zero."""

    name = "leaky"
    time_unit = "h"

    def __init__(self) -> None:
        """Initialise with unused but schema-valid parameters."""
        self.params = HormoneKineticsParams()

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return a single non-negative state starting at 1.0."""
        return (StateSpec(name="x", unit="nmol/L", initial=1.0),)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return a constant negative derivative."""
        del t, y
        return np.array([-1.0])


class TestNonNegativity:
    """A state declared non-negative must not be allowed to go negative silently."""

    def test_violation_raises(self) -> None:
        with pytest.raises(NonNegativityError, match="went negative"):
            simulate(_Leaky(), t_end=2.0)

    def test_check_can_be_disabled(self) -> None:
        solution = simulate(_Leaky(), t_end=2.0, check_non_negative=False)
        assert solution.final()[0] < 0.0
