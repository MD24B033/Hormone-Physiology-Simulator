"""Hypothalamic-pituitary-thyroid axis tests."""

from __future__ import annotations

import numpy as np
import pytest

from hpa.core.solve import simulate
from hpa.models.axes.thyroid import ThyroidAxis, ThyroidAxisParams

BASELINE = ThyroidAxis.BASELINE


def axis(**overrides: float) -> ThyroidAxis:
    """Return a thyroid axis with optional parameter overrides.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    ThyroidAxis
        The model.
    """
    return ThyroidAxis(ThyroidAxisParams(**overrides))


def steady(**overrides: float) -> dict[str, float]:
    """Return the steady state of a thyroid axis, keyed by state name.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    dict of str to float
        Steady-state concentrations.
    """
    model = axis(**overrides)
    return model.steady_state().as_dict(model)


class TestBaseline:
    """The default parameters must reproduce the intended healthy baseline."""

    def test_baseline_is_a_steady_state(self) -> None:
        model = axis()
        assert np.allclose(model.rhs(0.0, model.initial_state()), 0.0, atol=2e-3)

    @pytest.mark.parametrize("state", ["TRH", "TSH", "T4", "T3"])
    def test_steady_state_matches_baseline(self, state: str) -> None:
        assert steady()[state] == pytest.approx(BASELINE[state], rel=0.01)

    def test_free_fractions_are_physiological(self) -> None:
        model = axis()
        assert float(model.free_t4(100.0)) == pytest.approx(0.02, rel=0.02)
        assert float(model.free_t3(1.8)) == pytest.approx(0.0054, rel=0.02)

    def test_free_t4_is_in_the_clinical_range(self) -> None:
        # Free T4 reference range is roughly 12-22 pmol/L.
        free_pmol = float(axis().free_t4(BASELINE["T4"])) * 1000.0
        assert 12.0 < free_pmol < 22.0

    def test_deiodination_supplies_most_circulating_t3(self) -> None:
        model = axis()
        p = model.params
        t4_free = float(model.free_t4(BASELINE["T4"]))
        from_t4 = p.k_deiodination * t4_free
        from_thyroid = p.thyroidal_t3_fraction * p.t4_secretion * p.thyroid_capacity * 0.5
        assert from_t4 / (from_t4 + from_thyroid) == pytest.approx(0.8, rel=0.05)

    def test_conversion_flux_is_a_realistic_share_of_t4_turnover(self) -> None:
        # About 35-40% of T4 turnover should appear as T3, accounting for the two
        # hormones having different distribution volumes (10 L for T4, 38 L for T3).
        model = axis()
        t4_free = float(model.free_t4(BASELINE["T4"]))
        t3_flux = model.params.k_deiodination * t4_free * 38.0
        t4_flux = model.k_t4_intrinsic * t4_free * 10.0
        assert 0.3 < t3_flux / t4_flux < 0.45


class TestFeedbackRestoration:
    """Negative feedback must return the axis to the same steady state."""

    @pytest.mark.parametrize("state", ["TSH", "T4", "T3"])
    @pytest.mark.parametrize("factor", [0.95, 1.05])
    def test_small_perturbation_is_corrected(self, state: str, factor: float) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index(state)] *= factor
        recovered = simulate(model, t_end=4000.0, y0=start).final()
        assert np.allclose(recovered, model.initial_state(), rtol=0.01)

    def test_large_perturbation_is_corrected(self) -> None:
        model = axis()
        start = np.array([1.0, 0.1, 10.0, 0.2])
        recovered = simulate(model, t_end=8000.0, y0=start).final()
        assert np.allclose(recovered, model.initial_state(), rtol=0.01)

    def test_feedback_direction_on_tsh(self) -> None:
        # Raising thyroid hormone must suppress TSH secretion.
        model = axis()
        baseline = model.initial_state()
        raised = baseline.copy()
        raised[model.index("T3")] *= 2.0
        assert (
            model.rhs(0.0, raised)[model.index("TSH")]
            < model.rhs(0.0, baseline)[model.index("TSH")]
        )

    def test_feedback_signal_combines_both_hormones(self) -> None:
        model = axis()
        signal = float(model.feedback_signal(BASELINE["T4"], BASELINE["T3"]))
        assert signal > float(model.free_t3(BASELINE["T3"]))
        assert signal == pytest.approx(
            model.params.w_t3 * float(model.free_t3(BASELINE["T3"]))
            + model.params.w_t4 * float(model.free_t4(BASELINE["T4"]))
        )

    def test_baseline_sits_low_on_the_inhibition_curve(self) -> None:
        # Baseline TSH secretion must be heavily inhibited, otherwise there is no
        # reserve for TSH to rise into when the gland fails.
        model = axis()
        from hpa.models.functions import inhibition

        signal = float(model.feedback_signal(BASELINE["T4"], BASELINE["T3"]))
        brake = float(inhibition(signal, model.params.k_feedback, model.params.n_feedback))
        assert brake < 0.05
        assert 1.0 / brake > 20.0, "TSH must be able to rise at least 20-fold"

    def test_tsh_elasticity_matches_the_log_linear_relationship(self) -> None:
        # Clinically, ln(TSH) falls almost linearly with free T4: TSH drops about
        # 30-fold across a free T4 range of 12-22 pmol/L, an elasticity near -7.
        # Here d(ln TSH)/d(ln F) = -n r / (1 + r) at baseline.
        model = axis()
        p = model.params
        signal = float(model.feedback_signal(BASELINE["T4"], BASELINE["T3"]))
        r = (signal / p.k_feedback) ** p.n_feedback
        elasticity = -p.n_feedback * r / (1.0 + r)
        assert -8.0 < elasticity < -5.0


class TestPrimaryHypothyroidism:
    """Reduced thyroid capacity: low thyroid hormone, high TSH."""

    def test_low_capacity_raises_tsh_and_lowers_hormone(self) -> None:
        result = steady(thyroid_capacity=0.3)
        assert result["TSH"] > BASELINE["TSH"]
        assert result["T4"] < BASELINE["T4"]
        assert result["T3"] < BASELINE["T3"]

    def test_tsh_rises_monotonically_as_capacity_falls(self) -> None:
        tsh = [steady(thyroid_capacity=c)["TSH"] for c in (1.0, 0.7, 0.5, 0.3)]
        assert tsh == sorted(tsh)

    def test_subclinical_pattern_at_mild_impairment(self) -> None:
        # Mild loss of capacity raises TSH while thyroid hormone is still nearly normal,
        # which is what makes subclinical hypothyroidism a biochemical diagnosis.
        result = steady(thyroid_capacity=0.85)
        assert result["TSH"] > 1.2 * BASELINE["TSH"]
        assert result["T4"] > 0.95 * BASELINE["T4"]

    def test_overt_hypothyroidism_raises_tsh_into_the_clinical_range(self) -> None:
        # Severe gland failure must produce a TSH of tens of mU/L, as it does
        # clinically, and a frankly low free T4.
        model = axis(thyroid_capacity=0.3)
        result = model.steady_state().as_dict(model)
        assert result["TSH"] > 20.0 * BASELINE["TSH"]
        assert float(model.free_t4(result["T4"])) * 1000.0 < 12.0

    def test_t3_is_not_preferentially_preserved(self) -> None:
        # A documented limitation rather than a result: the model has no TSH-driven
        # shift in the thyroidal T3:T4 ratio and no deiodinase up-regulation, so it
        # does not reproduce the relative preservation of T3 seen clinically. The test
        # pins the behaviour so that adding either mechanism later shows up here.
        result = steady(thyroid_capacity=0.4)
        assert (result["T3"] / BASELINE["T3"]) < (result["T4"] / BASELINE["T4"])


class TestGravesDisease:
    """TSH-independent stimulation: high thyroid hormone, suppressed TSH."""

    def test_stimulating_antibody_raises_hormone_and_suppresses_tsh(self) -> None:
        result = steady(trab=0.8)
        assert result["T4"] > BASELINE["T4"]
        assert result["T3"] > BASELINE["T3"]
        assert result["TSH"] < 0.5 * BASELINE["TSH"]

    def test_tsh_suppression_deepens_with_antibody_titre(self) -> None:
        tsh = [steady(trab=a)["TSH"] for a in (0.0, 0.3, 0.6, 1.0)]
        assert tsh == sorted(tsh, reverse=True)

    def test_hormone_rises_despite_no_tsh_drive(self) -> None:
        # The defining feature: the gland is driven even though TSH is suppressed.
        result = steady(trab=1.0)
        assert result["TSH"] < 0.2 * BASELINE["TSH"]
        assert result["T4"] > 1.5 * BASELINE["T4"]


class TestBindingProteinChanges:
    """A change in carrier protein must move total hormone without a thyroid problem."""

    def test_tbg_excess_raises_total_but_not_free_t4(self) -> None:
        # The classic pregnancy or oestrogen pattern: total T4 up, free T4 and TSH
        # essentially unchanged, so the patient is euthyroid.
        model = axis(t4_protein_capacity=600.0)
        result = model.steady_state().as_dict(model)
        assert result["T4"] > 1.3 * BASELINE["T4"]
        free = float(model.free_t4(result["T4"]))
        assert free == pytest.approx(float(axis().free_t4(BASELINE["T4"])), rel=0.1)
        assert result["TSH"] == pytest.approx(BASELINE["TSH"], rel=0.15)

    def test_tbg_deficiency_lowers_total_t4(self) -> None:
        assert steady(t4_protein_capacity=100.0)["T4"] < BASELINE["T4"]


class TestImpairedConversion:
    """Reduced deiodination lowers T3 while T4 is preserved or raised."""

    def test_low_deiodination_lowers_t3(self) -> None:
        result = steady(k_deiodination=1.0)
        assert result["T3"] < BASELINE["T3"]
        assert result["T4"] >= BASELINE["T4"]


class TestPlumbing:
    """States, outputs and metadata."""

    def test_state_names(self) -> None:
        assert axis().state_names == ("TRH", "TSH", "T4", "T3")

    def test_time_unit_is_hours(self) -> None:
        assert axis().time_unit == "h"

    def test_outputs(self) -> None:
        solution = simulate(axis(), t_end=24.0, n_points=10)
        outputs = solution.outputs()
        assert set(outputs) == {"T4_free", "T3_free", "feedback_signal"}
        assert outputs["T4_free"].shape == solution.t.shape

    def test_states_stay_non_negative(self) -> None:
        solution = simulate(axis(thyroid_capacity=0.0), t_end=2000.0)
        assert np.all(solution.y >= -1e-9)

    def test_rate_constants(self) -> None:
        model = axis()
        assert model.k_tsh_elimination == pytest.approx(np.log(2.0) / 1.0)
        assert model.k_t4_intrinsic > 1000 * np.log(2.0) / 168.0

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in axis().latex())

    def test_frame_export(self) -> None:
        frame = simulate(axis(), t_end=10.0, n_points=4).to_frame()
        assert "TSH [mU/L]" in frame.columns
        assert "T4_free [nmol/L]" in frame.columns
