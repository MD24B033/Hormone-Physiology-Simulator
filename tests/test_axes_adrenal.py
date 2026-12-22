"""Hypothalamic-pituitary-adrenal axis tests."""

from __future__ import annotations

import numpy as np
import pytest

from hpa.core.solve import simulate
from hpa.models.axes.adrenal import AdrenalAxis, AdrenalAxisParams

BASELINE = AdrenalAxis.BASELINE


def axis(**overrides: float) -> AdrenalAxis:
    """Return an adrenal axis with optional parameter overrides.

    Parameters
    ----------
    **overrides
        Parameter values to override.

    Returns
    -------
    AdrenalAxis
        The model.
    """
    return AdrenalAxis(AdrenalAxisParams(**overrides))


def steady(**overrides: float) -> dict[str, float]:
    """Return the steady state of an adrenal axis, keyed by state name.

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
        assert np.allclose(model.rhs(0.0, model.initial_state()), 0.0, atol=0.05)

    @pytest.mark.parametrize("state", ["CRH", "ACTH", "cortisol"])
    def test_steady_state_matches_baseline(self, state: str) -> None:
        assert steady()[state] == pytest.approx(BASELINE[state], rel=0.01)

    def test_free_cortisol_fraction(self) -> None:
        model = axis()
        free = float(model.free_cortisol(BASELINE["cortisol"]))
        assert free / BASELINE["cortisol"] == pytest.approx(0.05, rel=0.02)

    def test_daily_cortisol_production_is_physiological(self) -> None:
        # Secretion at baseline, over 24 h and across a 14 L volume, should come to
        # roughly 20 mg: 55 umol/day at a molar mass of 362.5 g/mol.
        model = axis()
        rate = model.k_cortisol_intrinsic * float(model.free_cortisol(BASELINE["cortisol"]))
        mg_per_day = rate * 24.0 * 14.0 * 362.46 / 1e6
        assert 12.0 < mg_per_day < 28.0

    def test_feedback_reserve_exists(self) -> None:
        # Baseline must sit well down the inhibition curve at both sites, or ACTH
        # cannot rise when the adrenal fails.
        from hpa.models.functions import inhibition

        model = axis()
        p = model.params
        free = float(model.free_cortisol(BASELINE["cortisol"]))
        for k, n in ((p.k_feedback_crh, p.n_feedback_crh), (p.k_feedback_acth, p.n_feedback_acth)):
            assert float(inhibition(free, k, n)) < 0.3


class TestFeedbackRestoration:
    """Negative feedback must return the axis to the same steady state."""

    @pytest.mark.parametrize("state", ["CRH", "ACTH", "cortisol"])
    @pytest.mark.parametrize("factor", [0.95, 1.05])
    def test_small_perturbation_is_corrected(self, state: str, factor: float) -> None:
        model = axis()
        start = model.initial_state().copy()
        start[model.index(state)] *= factor
        recovered = simulate(model, t_end=200.0, y0=start).final()
        assert np.allclose(recovered, model.initial_state(), rtol=0.01)

    def test_large_perturbation_is_corrected(self) -> None:
        model = axis()
        recovered = simulate(model, t_end=400.0, y0=np.array([1.0, 0.5, 20.0])).final()
        assert np.allclose(recovered, model.initial_state(), rtol=0.01)

    def test_cortisol_suppresses_both_upstream_hormones(self) -> None:
        model = axis()
        baseline = model.initial_state()
        raised = baseline.copy()
        raised[model.index("cortisol")] *= 2.0
        base_rates = model.rhs(0.0, baseline)
        raised_rates = model.rhs(0.0, raised)
        assert raised_rates[model.index("CRH")] < base_rates[model.index("CRH")]
        assert raised_rates[model.index("ACTH")] < base_rates[model.index("ACTH")]

    def test_recovery_is_fast(self) -> None:
        # Every hormone in this axis has a half-life under 70 minutes, so the axis
        # should resettle within a day.
        model = axis()
        start = model.initial_state() * 0.5
        recovered = simulate(model, t_end=24.0, y0=start).final()
        assert np.allclose(recovered, model.initial_state(), rtol=0.02)


class TestAddisonsDisease:
    """Adrenal failure: low cortisol, high ACTH."""

    def test_low_capacity_lowers_cortisol_and_raises_acth(self) -> None:
        result = steady(adrenal_capacity=0.1)
        assert result["cortisol"] < 0.4 * BASELINE["cortisol"]
        assert result["ACTH"] > 5.0 * BASELINE["ACTH"]
        assert result["CRH"] > BASELINE["CRH"]

    def test_acth_rises_monotonically_as_capacity_falls(self) -> None:
        acth = [steady(adrenal_capacity=c)["ACTH"] for c in (1.0, 0.5, 0.2, 0.1)]
        assert acth == sorted(acth)

    def test_partial_failure_is_compensated(self) -> None:
        # With half the adrenal capacity, rising ACTH keeps cortisol much closer to
        # normal than the loss of capacity alone would suggest.
        result = steady(adrenal_capacity=0.5)
        assert result["cortisol"] > 0.6 * BASELINE["cortisol"]


class TestCushingsSyndrome:
    """Autonomous cortisol secretion: high cortisol, suppressed ACTH."""

    def test_adenoma_raises_cortisol_and_suppresses_acth(self) -> None:
        result = steady(acth_independent_secretion=600.0)
        assert result["cortisol"] > 1.5 * BASELINE["cortisol"]
        assert result["ACTH"] < 0.1 * BASELINE["ACTH"]
        assert result["CRH"] < 0.3 * BASELINE["CRH"]

    def test_free_cortisol_rises_faster_than_total(self) -> None:
        # CBG saturates within the physiological range, so free cortisol rises
        # disproportionately -- which is why urinary free cortisol is the sensitive
        # screening test.
        model = axis(acth_independent_secretion=600.0)
        result = model.steady_state().as_dict(model)
        total_ratio = result["cortisol"] / BASELINE["cortisol"]
        free_ratio = float(model.free_cortisol(result["cortisol"])) / float(
            model.free_cortisol(BASELINE["cortisol"])
        )
        assert free_ratio > total_ratio


class TestDexamethasoneSuppression:
    """Synthetic glucocorticoid suppresses the axis without appearing in the assay."""

    def test_suppresses_cortisol(self) -> None:
        result = steady(exogenous_glucocorticoid=50.0)
        assert result["cortisol"] < 0.1 * BASELINE["cortisol"]
        assert result["ACTH"] < 0.1 * BASELINE["ACTH"]

    def test_suppression_deepens_with_dose(self) -> None:
        cortisol = [steady(exogenous_glucocorticoid=d)["cortisol"] for d in (0.0, 10.0, 30.0, 60.0)]
        assert cortisol == sorted(cortisol, reverse=True)

    def test_autonomous_secretion_resists_suppression(self) -> None:
        # The basis of the test: an adenoma does not switch off when the axis above it
        # is suppressed.
        normal = steady(exogenous_glucocorticoid=50.0)["cortisol"]
        adenoma = steady(exogenous_glucocorticoid=50.0, acth_independent_secretion=600.0)[
            "cortisol"
        ]
        assert adenoma > 10.0 * normal


class TestCircadianRhythm:
    """The circadian drive produces a morning peak."""

    def test_no_oscillation_without_amplitude(self) -> None:
        # Past the initial transient the trajectory must be exactly flat.
        model = axis()
        solution = simulate(model, t_end=48.0, n_points=200)
        settled = solution.state("cortisol")[solution.t >= 24.0]
        assert np.ptp(settled) < 1e-6

    def test_cortisol_peaks_after_the_drive(self) -> None:
        # Sample the second simulated day, by which point the transient from the
        # initial condition has gone.
        model = axis(circadian_amplitude=1.0)
        solution = simulate(model, t_end=72.0, n_points=2000, max_step=0.25)
        mask = solution.t >= 48.0
        times, cortisol = solution.t[mask], solution.state("cortisol")[mask]
        peak_hour = float(times[int(np.argmax(cortisol))]) % 24.0
        # The peak lags the drive by the response time of the two downstream steps.
        assert (
            model.params.circadian_peak_hour
            <= peak_hour
            <= (model.params.circadian_peak_hour + 4.0)
        )

    def test_peak_to_trough_ratio_is_realistic(self) -> None:
        # Morning cortisol is several times the midnight nadir.
        model = axis(circadian_amplitude=1.0)
        solution = simulate(model, t_end=72.0, n_points=2000, max_step=0.25)
        cortisol = solution.state("cortisol")[solution.t >= 48.0]
        # Measured ratios are 4-6; the model should be in that neighbourhood.
        assert 3.0 < cortisol.max() / cortisol.min() < 8.0
        assert 40.0 < cortisol.min() < 150.0
        assert 250.0 < cortisol.max() < 500.0

    def test_mean_is_close_to_the_non_circadian_steady_state(self) -> None:
        # The drive has a mean of 1, so switching it on should not move the daily mean
        # much; it is not exactly equal because the loop is nonlinear.
        model = axis(circadian_amplitude=1.0)
        solution = simulate(model, t_end=72.0, n_points=2000, max_step=0.25)
        mean = float(np.mean(solution.state("cortisol")[solution.t >= 48.0]))
        assert mean == pytest.approx(BASELINE["cortisol"], rel=0.25)

    def test_shifting_the_peak_shifts_the_rhythm(self) -> None:
        model = axis(circadian_amplitude=1.0, circadian_peak_hour=20.0)
        solution = simulate(model, t_end=72.0, n_points=2000, max_step=0.25)
        mask = solution.t >= 48.0
        times, cortisol = solution.t[mask], solution.state("cortisol")[mask]
        peak_hour = float(times[int(np.argmax(cortisol))]) % 24.0
        assert 20.0 <= peak_hour <= 24.0

    def test_drive_is_reported_as_an_output(self) -> None:
        model = axis(circadian_amplitude=1.0)
        solution = simulate(model, t_end=48.0, n_points=100, max_step=0.25)
        drive = solution.outputs()["circadian_drive"]
        assert drive.shape == solution.t.shape
        assert np.isclose(np.mean(drive), 1.0, atol=0.05)


class TestPlumbing:
    """States, outputs and metadata."""

    def test_state_names(self) -> None:
        assert axis().state_names == ("CRH", "ACTH", "cortisol")

    def test_outputs(self) -> None:
        solution = simulate(axis(), t_end=24.0, n_points=10)
        assert set(solution.outputs()) == {"cortisol_free", "circadian_drive"}

    def test_states_stay_non_negative(self) -> None:
        solution = simulate(axis(adrenal_capacity=0.0), t_end=200.0)
        assert np.all(solution.y >= -1e-9)

    def test_states_stay_non_negative_under_circadian_drive(self) -> None:
        solution = simulate(axis(circadian_amplitude=1.0), t_end=96.0, max_step=0.25)
        assert np.all(solution.y >= -1e-9)

    def test_latex_is_non_empty(self) -> None:
        assert all(eq.strip() for eq in axis().latex())

    def test_frame_export(self) -> None:
        frame = simulate(axis(), t_end=10.0, n_points=4).to_frame()
        assert "cortisol [nmol/L]" in frame.columns
        assert "cortisol_free [nmol/L]" in frame.columns
