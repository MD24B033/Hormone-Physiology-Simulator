"""Glucose-insulin-glucagon axis tests."""

from __future__ import annotations

import numpy as np
import pytest

from hpa.core.solve import simulate
from hpa.models.axes.glucose import GlucoseAxis, GlucoseAxisParams

BASELINE = GlucoseAxis.BASELINE


def axis(**overrides: float) -> GlucoseAxis:
    """Return a glucose axis with optional parameter overrides.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    GlucoseAxis
        The model.
    """
    return GlucoseAxis(GlucoseAxisParams(**overrides))


def steady(**overrides: float) -> dict[str, float]:
    """Return the steady state of a glucose axis, keyed by state name.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    dict of str to float
        Steady-state values.
    """
    model = axis(**overrides)
    return model.steady_state().as_dict(model)


class TestBaseline:
    """The default parameters must reproduce the intended fasting state."""

    def test_baseline_is_a_steady_state(self) -> None:
        model = axis()
        assert np.allclose(model.rhs(0.0, model.initial_state()), 0.0, atol=1e-3)

    @pytest.mark.parametrize("state", ["glucose", "insulin_action", "insulin", "glucagon"])
    def test_steady_state_matches_baseline(self, state: str) -> None:
        assert steady()[state] == pytest.approx(BASELINE[state], rel=0.01)

    def test_production_balances_disposal(self) -> None:
        model = axis()
        state = model.initial_state()
        outputs = model.outputs(0.0, state)
        assert float(outputs["glucose_disposal"]) == pytest.approx(model.params.egp_basal, rel=1e-3)

    def test_most_basal_disposal_is_insulin_independent(self) -> None:
        # Brain and red cells take up glucose without insulin; that fraction should be
        # around three quarters of basal disposal.
        p = axis().params
        independent = p.p1 / (p.p1 + p.x_basal)
        assert 0.6 < independent < 0.85

    def test_basal_production_is_physiological(self) -> None:
        # About 2 mg/kg/min for 70 kg, i.e. 0.78 mmol/min.
        mg_per_min = axis().params.egp_basal * 180.156
        assert 100.0 < mg_per_min < 180.0

    def test_insulin_receptor_response_at_baseline(self) -> None:
        # A large receptor reserve means basal insulin already produces most of the
        # achievable response.
        model = axis()
        response = float(model.receptor_response(BASELINE["insulin"]))
        assert 0.5 < response < 0.75


class TestIntravenousGlucoseTolerance:
    """A glucose bolus must be cleared back to fasting."""

    def test_glucose_returns_to_basal(self) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index("glucose")] += 10.0
        solution = simulate(model, t_end=300.0, y0=start)
        assert solution.final()[model.index("glucose")] == pytest.approx(
            BASELINE["glucose"], rel=0.02
        )

    def test_insulin_rises_then_falls(self) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index("glucose")] += 10.0
        solution = simulate(model, t_end=300.0, y0=start, n_points=300)
        insulin = solution.state("insulin")
        assert insulin.max() > 2.0 * BASELINE["insulin"]
        assert insulin[-1] == pytest.approx(BASELINE["insulin"], rel=0.02)

    def test_glucagon_is_suppressed_by_hyperglycaemia(self) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index("glucose")] += 10.0
        solution = simulate(model, t_end=300.0, y0=start, n_points=300)
        assert solution.state("glucagon").min() < 0.6 * BASELINE["glucagon"]

    def test_insulin_action_lags_insulin(self) -> None:
        # The remote compartment is what makes insulin action lag the plasma peak.
        model = axis()
        start = model.initial_state().copy()
        start[model.index("glucose")] += 10.0
        solution = simulate(model, t_end=300.0, y0=start, n_points=600)
        insulin_peak = solution.t[int(np.argmax(solution.state("insulin")))]
        action_peak = solution.t[int(np.argmax(solution.state("insulin_action")))]
        assert action_peak > insulin_peak

    def test_glucose_appearance_function_raises_glucose(self) -> None:
        model = GlucoseAxis(glucose_appearance_fn=lambda t: 2.0 if t < 60.0 else 0.0)
        solution = simulate(model, t_end=60.0, max_step=5.0)
        assert solution.final()[0] > BASELINE["glucose"]

    def test_negative_appearance_is_clamped(self) -> None:
        model = GlucoseAxis(glucose_appearance_fn=lambda t: -5.0)
        assert model.glucose_appearance(0.0) == 0.0


class TestInsulinResistance:
    """Reduced insulin sensitivity raises both glucose and insulin."""

    def test_halving_sensitivity_raises_glucose_and_insulin(self) -> None:
        baseline = steady()
        resistant = steady(insulin_sensitivity=0.00276)
        assert resistant["glucose"] > baseline["glucose"]
        assert resistant["insulin"] > baseline["insulin"]

    def test_compensatory_hyperinsulinaemia(self) -> None:
        # The characteristic early picture: insulin rises proportionally more than
        # glucose, so glucose is nearly normal while insulin is clearly raised.
        baseline = steady()
        resistant = steady(insulin_sensitivity=0.00276)
        glucose_ratio = resistant["glucose"] / baseline["glucose"]
        insulin_ratio = resistant["insulin"] / baseline["insulin"]
        assert insulin_ratio > glucose_ratio

    def test_glucose_rises_monotonically_as_sensitivity_falls(self) -> None:
        glucose = [steady(insulin_sensitivity=s)["glucose"] for s in (0.00552, 0.004, 0.002, 0.001)]
        assert glucose == sorted(glucose)

    def test_beta_cell_failure_on_top_of_resistance_raises_glucose_further(self) -> None:
        # Type 2 diabetes needs both: resistance alone is compensated, and it is the
        # loss of beta-cell reserve that lets glucose climb.
        resistant = steady(insulin_sensitivity=0.0015)
        decompensated = steady(insulin_sensitivity=0.0015, insulin_secretion_max=8.0)
        assert decompensated["glucose"] > resistant["glucose"]
        assert decompensated["insulin"] < resistant["insulin"]

    def test_receptor_downregulation_acts_like_resistance(self) -> None:
        # Lowering the transducer ratio is receptor-level resistance, and must move
        # glucose in the same direction as lowering whole-body sensitivity.
        assert steady(receptor_tau=2.0)["glucose"] > steady()["glucose"]


class TestCortisolCoupling:
    """Cortisol raises blood glucose through hepatic glucose output."""

    def test_high_cortisol_raises_glucose(self) -> None:
        assert steady(cortisol=550.0)["glucose"] > steady()["glucose"]

    def test_low_cortisol_lowers_glucose(self) -> None:
        assert steady(cortisol=100.0)["glucose"] < steady()["glucose"]

    def test_effect_scales_with_the_elasticity(self) -> None:
        weak = steady(cortisol=550.0, egp_cortisol_elasticity=0.1)["glucose"]
        strong = steady(cortisol=550.0, egp_cortisol_elasticity=0.9)["glucose"]
        assert strong > weak

    def test_no_effect_when_elasticity_is_zero(self) -> None:
        assert steady(cortisol=550.0, egp_cortisol_elasticity=0.0)["glucose"] == pytest.approx(
            steady()["glucose"], rel=1e-6
        )

    def test_cortisol_also_raises_insulin(self) -> None:
        # Glucose rises, so the beta cell responds: the hyperinsulinaemia of
        # glucocorticoid excess.
        assert steady(cortisol=550.0)["insulin"] > steady()["insulin"]


class TestHepaticGlucoseProduction:
    """The endogenous production term behaves as documented."""

    def test_unity_at_baseline(self) -> None:
        model = axis()
        production = model.endogenous_glucose_production(
            BASELINE["glucagon"], BASELINE["insulin_action"]
        )
        assert float(production) == pytest.approx(model.params.egp_basal)

    def test_glucagon_raises_production(self) -> None:
        model = axis()
        assert float(model.endogenous_glucose_production(40.0, BASELINE["insulin_action"])) > float(
            model.endogenous_glucose_production(20.0, BASELINE["insulin_action"])
        )

    def test_insulin_action_suppresses_production(self) -> None:
        model = axis()
        assert float(model.endogenous_glucose_production(20.0, 0.01)) < float(
            model.endogenous_glucose_production(20.0, BASELINE["insulin_action"])
        )

    def test_production_stays_positive_under_strong_suppression(self) -> None:
        model = axis()
        assert float(model.endogenous_glucose_production(0.0, 10.0)) > 0.0


class TestPlumbing:
    """States, outputs and metadata."""

    def test_state_names(self) -> None:
        assert axis().state_names == ("glucose", "insulin_action", "insulin", "glucagon")

    def test_time_unit_is_minutes(self) -> None:
        assert axis().time_unit == "min"

    def test_rate_constants(self) -> None:
        model = axis()
        assert model.k_insulin == pytest.approx(np.log(2.0) / 5.0)
        assert model.k_glucagon == pytest.approx(np.log(2.0) / 6.0)

    def test_outputs(self) -> None:
        solution = simulate(axis(), t_end=60.0, n_points=10)
        assert set(solution.outputs()) == {
            "insulin_receptor_response",
            "egp",
            "glucose_disposal",
        }

    def test_states_stay_non_negative(self) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index("glucose")] = 25.0
        solution = simulate(model, t_end=600.0, y0=start)
        assert np.all(solution.y >= -1e-9)

    def test_receptor_response_is_bounded(self) -> None:
        model = axis()
        for insulin in (0.0, 60.0, 1e6):
            assert 0.0 <= float(model.receptor_response(insulin)) < 1.0

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in axis().latex())

    def test_frame_export(self) -> None:
        frame = simulate(axis(), t_end=30.0, n_points=4).to_frame()
        assert "time [min]" in frame.columns
        assert "glucose [mmol/L]" in frame.columns
        assert "egp [mmol/min]" in frame.columns
