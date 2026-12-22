"""Analysis module tests: comparison, sensitivity, sweeps, dose-response and export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hpa.analysis.compare import compare_models, compare_scenarios, compare_time_courses
from hpa.analysis.dose_response import (
    dose_response_curve,
    dose_response_summary,
    hormone_display_name,
    receptor_reserve_series,
)
from hpa.analysis.local_sensitivity import local_sensitivity, tornado
from hpa.analysis.sobol import sobol_indices
from hpa.analysis.sweeps import sweep_1d, sweep_2d
from hpa.graph.build import EndocrineSystem, build_system
from hpa.io.export import (
    dataframe_to_csv_bytes,
    figure_to_html_bytes,
    figure_to_png_bytes,
    png_export_available,
    safe_filename,
)
from hpa.models.axes.thyroid import ThyroidAxis, ThyroidAxisParams


@pytest.fixture(scope="module")
def system() -> EndocrineSystem:
    """Return the configured endocrine system, built once for the module."""
    return build_system()


class TestCompareModels:
    """Two models put side by side."""

    def test_identical_models_show_no_change(self) -> None:
        frame = compare_models(ThyroidAxis(), ThyroidAxis())
        assert np.allclose(frame["percent_change"].dropna(), 0.0, atol=1e-6)

    def test_columns_present(self) -> None:
        frame = compare_models(ThyroidAxis(), ThyroidAxis())
        assert {"node", "baseline", "perturbed", "absolute_change", "percent_change"} <= set(
            frame.columns
        )

    def test_hypothyroid_comparison(self) -> None:
        perturbed = ThyroidAxis(ThyroidAxisParams(thyroid_capacity=0.3))
        frame = compare_models(ThyroidAxis(), perturbed).set_index("node")
        assert frame.loc["TSH", "percent_change"] > 100.0
        assert frame.loc["T4", "percent_change"] < 0.0

    def test_sorted_by_magnitude(self) -> None:
        perturbed = ThyroidAxis(ThyroidAxisParams(thyroid_capacity=0.3))
        frame = compare_models(ThyroidAxis(), perturbed)
        magnitudes = frame["percent_change"].abs().dropna().to_numpy()
        assert np.all(np.diff(magnitudes) <= 1e-9)

    def test_custom_labels(self) -> None:
        frame = compare_models(
            ThyroidAxis(), ThyroidAxis(), baseline_label="healthy", perturbed_label="sick"
        )
        assert {"healthy", "sick"} <= set(frame.columns)

    def test_mismatched_models_rejected(self) -> None:
        from hpa.models.axes.adrenal import AdrenalAxis

        with pytest.raises(ValueError, match="different nodes"):
            compare_models(ThyroidAxis(), AdrenalAxis())


class TestCompareScenarios:
    """Several parameter sets in one table."""

    def test_table_shape(self, system: EndocrineSystem) -> None:
        frame = compare_scenarios(
            system,
            {
                "hypothyroid": {"thyroid.thyroid_capacity": 0.3},
                "graves": {"thyroid.trab": 0.8},
            },
            nodes=["thyroid.TSH", "thyroid.T4"],
        )
        assert list(frame.columns) == ["baseline", "hypothyroid", "graves"]
        assert list(frame.index) == ["thyroid.TSH", "thyroid.T4"]

    def test_directions(self, system: EndocrineSystem) -> None:
        frame = compare_scenarios(
            system,
            {"hypothyroid": {"thyroid.thyroid_capacity": 0.3}},
            nodes=["thyroid.TSH"],
        )
        assert frame.loc["thyroid.TSH", "hypothyroid"] > frame.loc["thyroid.TSH", "baseline"]

    def test_unknown_node(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown node"):
            compare_scenarios(system, {"a": {}}, nodes=["nope"])


class TestCompareTimeCourses:
    """Several trajectories in one tidy frame."""

    def test_long_format(self) -> None:
        frame = compare_time_courses(
            {"healthy": ThyroidAxis()}, t_end=48.0, nodes=["TSH"], n_points=10
        )
        assert set(frame.columns) == {"label", "time", "node", "value"}
        assert frame["node"].unique().tolist() == ["TSH"]
        assert len(frame) == 10

    def test_several_labels(self) -> None:
        frame = compare_time_courses(
            {
                "healthy": ThyroidAxis(),
                "hypothyroid": ThyroidAxis(ThyroidAxisParams(thyroid_capacity=0.3)),
            },
            t_end=48.0,
            nodes=["TSH"],
            n_points=10,
        )
        assert set(frame["label"]) == {"healthy", "hypothyroid"}

    def test_outputs_are_included(self) -> None:
        frame = compare_time_courses(
            {"healthy": ThyroidAxis()}, t_end=10.0, nodes=["T4_free"], n_points=5
        )
        assert frame["node"].unique().tolist() == ["T4_free"]

    def test_empty_input(self) -> None:
        frame = compare_time_courses({}, t_end=1.0)
        assert frame.empty


class TestLocalSensitivity:
    """Normalised derivatives at the operating point."""

    def test_elasticity_of_a_known_relationship(self, system: EndocrineSystem) -> None:
        # Resting metabolic rate is proportional to tr.emax through the receptor
        # response, and the effect has an elasticity of 0.7, so the composite
        # elasticity must be 0.7.
        frame = local_sensitivity(system, parameters=["tr.emax"], outputs=["metabolic_rate.value"])
        assert frame.iloc[0]["elasticity"] == pytest.approx(0.7, rel=0.02)

    def test_sensitivity_parameter_matches_receptor_density(self, system: EndocrineSystem) -> None:
        # The sensitivity multiplier and the synthesis rate both act on the transducer
        # ratio, so they must have the same elasticity.
        frame = local_sensitivity(
            system,
            parameters=["tr.sensitivity", "tr.k_syn"],
            outputs=["tr.response"],
        ).set_index("parameter")
        assert frame.loc["tr.sensitivity", "elasticity"] == pytest.approx(
            frame.loc["tr.k_syn", "elasticity"], rel=1e-3
        )

    def test_thyroid_capacity_raises_tsh(self, system: EndocrineSystem) -> None:
        frame = local_sensitivity(
            system, parameters=["thyroid.thyroid_capacity"], outputs=["thyroid.TSH"]
        )
        assert frame.iloc[0]["elasticity"] < -1.0

    def test_unrelated_parameter_has_no_effect(self, system: EndocrineSystem) -> None:
        frame = local_sensitivity(
            system, parameters=["adrenal.crh_half_life"], outputs=["thyroid.TSH"]
        )
        assert frame.iloc[0]["elasticity"] == pytest.approx(0.0, abs=1e-6)

    def test_sorted_by_magnitude(self, system: EndocrineSystem) -> None:
        frame = local_sensitivity(
            system,
            parameters=["tr.emax", "tr.k_deg", "adrenal.crh_half_life"],
            outputs=["metabolic_rate.value"],
        )
        magnitudes = frame["elasticity"].abs().dropna().to_numpy()
        assert np.all(np.diff(magnitudes) <= 1e-9)

    def test_unknown_parameter(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="has no parameter"):
            local_sensitivity(system, parameters=["tr.nope"], outputs=["tr.response"])

    def test_unknown_output(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown output"):
            local_sensitivity(system, parameters=["tr.emax"], outputs=["nope"])

    def test_zero_valued_parameter_reports_nan(self, system: EndocrineSystem) -> None:
        # trab is zero at baseline, so a multiplicative step cannot move it.
        frame = local_sensitivity(system, parameters=["thyroid.trab"], outputs=["thyroid.T4"])
        assert np.isnan(frame.iloc[0]["elasticity"])


class TestTornado:
    """The ranked view used by the tornado chart."""

    def test_returns_metadata(self, system: EndocrineSystem) -> None:
        frame = tornado(
            system,
            "metabolic_rate.value",
            parameters=["tr.emax", "tr.k_deg", "tr.k_syn"],
            top=3,
        )
        assert set(frame.columns) >= {"parameter", "elasticity", "unit", "description"}
        assert all(frame["description"].str.len() > 0)

    def test_respects_top(self, system: EndocrineSystem) -> None:
        frame = tornado(
            system,
            "metabolic_rate.value",
            parameters=["tr.emax", "tr.k_deg", "tr.k_syn", "tr.k_e"],
            top=2,
        )
        assert len(frame) == 2

    def test_drops_negligible_parameters(self, system: EndocrineSystem) -> None:
        frame = tornado(
            system,
            "thyroid.TSH",
            parameters=["thyroid.thyroid_capacity", "adrenal.crh_half_life"],
        )
        assert "adrenal.crh_half_life" not in set(frame["parameter"])


class TestSweeps:
    """One- and two-dimensional parameter sweeps."""

    def test_sweep_1d_shape(self, system: EndocrineSystem) -> None:
        frame = sweep_1d(
            system,
            "thyroid.thyroid_capacity",
            values=[0.3, 0.6, 1.0],
            outputs=["thyroid.TSH", "thyroid.T4"],
        )
        assert len(frame) == 3
        assert list(frame.columns) == ["thyroid.thyroid_capacity", "thyroid.TSH", "thyroid.T4"]

    def test_sweep_1d_is_monotonic_where_it_should_be(self, system: EndocrineSystem) -> None:
        frame = sweep_1d(
            system,
            "thyroid.thyroid_capacity",
            values=[0.3, 0.5, 0.7, 1.0],
            outputs=["thyroid.TSH"],
        )
        assert np.all(np.diff(frame["thyroid.TSH"]) < 0)

    def test_sweep_1d_uses_declared_bounds_by_default(self, system: EndocrineSystem) -> None:
        frame = sweep_1d(system, "thyroid.thyroid_capacity", outputs=["thyroid.TSH"], n=4)
        meta = system.parameter_meta("thyroid.thyroid_capacity")
        assert frame.iloc[0]["thyroid.thyroid_capacity"] == pytest.approx(meta.bounds[0])
        assert frame.iloc[-1]["thyroid.thyroid_capacity"] == pytest.approx(meta.bounds[1])

    def test_sweep_1d_unknown_output(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown output"):
            sweep_1d(system, "thyroid.trab", values=[0.0], outputs=["nope"])

    def test_sweep_2d_grid(self, system: EndocrineSystem) -> None:
        frame = sweep_2d(
            system,
            "glucose.insulin_sensitivity",
            "glucose.insulin_secretion_max",
            "glucose.glucose",
            values_x=[0.002, 0.005],
            values_y=[15.0, 25.0],
        )
        assert frame.shape == (2, 2)
        assert frame.index.name == "glucose.insulin_secretion_max"
        assert frame.columns.name == "glucose.insulin_sensitivity"

    def test_sweep_2d_directions(self, system: EndocrineSystem) -> None:
        # Glucose falls as either insulin sensitivity or secretion rises.
        frame = sweep_2d(
            system,
            "glucose.insulin_sensitivity",
            "glucose.insulin_secretion_max",
            "glucose.glucose",
            values_x=[0.002, 0.004, 0.006],
            values_y=[15.0, 25.0, 35.0],
        )
        assert np.all(np.diff(frame.to_numpy(), axis=1) < 0)
        assert np.all(np.diff(frame.to_numpy(), axis=0) < 0)


class TestDoseResponse:
    """Dose-response curves and the receptor reserve."""

    @pytest.mark.parametrize("receptor", ["tr", "gr", "ir", "tshr"])
    def test_curve_columns(self, receptor: str) -> None:
        frame = dose_response_curve(receptor, n_points=20)
        assert list(frame.columns) == ["ligand", "occupancy", "response", "response_fraction"]
        assert len(frame) == 20

    @pytest.mark.parametrize("receptor", ["tr", "gr", "ir", "tshr"])
    def test_curves_are_monotonic(self, receptor: str) -> None:
        frame = dose_response_curve(receptor, n_points=40)
        assert np.all(np.diff(frame["occupancy"]) > 0)
        assert np.all(np.diff(frame["response"]) > 0)

    @pytest.mark.parametrize("receptor", ["tr", "gr", "ir", "tshr"])
    def test_response_leads_occupancy_when_there_is_a_reserve(self, receptor: str) -> None:
        # With a reserve the response curve lies above the occupancy curve: the same
        # concentration produces proportionally more response than occupancy.
        summary = dose_response_summary(receptor)
        frame = dose_response_curve(receptor, n_points=40)
        gap = frame["response_fraction"] - frame["occupancy"]
        if summary.has_reserve():
            assert gap.max() > 0.1
        assert np.all(gap > -1e-9)

    def test_ec50_matches_the_curve(self) -> None:
        summary = dose_response_summary("ir")
        frame = dose_response_curve("ir", ligand_values=np.array([summary.ec50]))
        assert frame.iloc[0]["response_fraction"] == pytest.approx(0.5, rel=1e-6)

    def test_insulin_receptor_has_a_reserve(self) -> None:
        summary = dose_response_summary("ir")
        assert summary.has_reserve()
        assert summary.occupancy_at_ec50 < 0.1
        assert summary.spare_fraction > 0.9

    def test_nuclear_receptors_have_little_reserve(self) -> None:
        # Transcriptional output tracks occupancy, so tau is 1 and there is no reserve
        # by the conventional threshold.
        for receptor in ("tr", "gr"):
            assert not dose_response_summary(receptor).has_reserve()

    def test_baseline_values_are_reported(self) -> None:
        summary = dose_response_summary("gr")
        assert summary.baseline_ligand == pytest.approx(13.75)
        assert 0.0 < summary.baseline_occupancy < 1.0
        assert 0.0 < summary.baseline_response < summary.system_emax

    def test_lowering_tau_raises_ec50_and_lowers_the_maximum(self) -> None:
        full = dose_response_summary("ir")
        reduced = dose_response_summary("ir", tau_scale=0.1)
        assert reduced.ec50 > full.ec50
        assert reduced.system_emax < full.system_emax

    def test_reserve_series_shows_ec50_moving_first(self) -> None:
        frame = receptor_reserve_series("ir").set_index("receptor_fraction")
        # Halving receptor number should shift the EC50 appreciably while costing less
        # than a tenth of the maximal response.
        assert frame.loc[0.5, "ec50_ratio"] > 1.5
        assert frame.loc[0.5, "emax_ratio"] > 0.9

    def test_reserve_series_without_reserve(self) -> None:
        # A receptor with tau = 1 loses maximal response much sooner.
        frame = receptor_reserve_series("tr").set_index("receptor_fraction")
        assert frame.loc[0.5, "emax_ratio"] < 0.75

    def test_tau_scale_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="tau_scale"):
            dose_response_summary("tr", tau_scale=0.0)

    def test_hormone_display_name(self) -> None:
        assert "hyroxine" in hormone_display_name("tr") or "riiodo" in hormone_display_name("tr")


class TestSobol:
    """Global sensitivity analysis. Small sample sizes: this is a smoke test."""

    def test_indices_sum_to_about_one_for_a_simple_output(self, system: EndocrineSystem) -> None:
        result = sobol_indices(
            system,
            "tr.response",
            ["tr.emax", "tr.sensitivity", "tr.k_deg"],
            n_samples=16,
            span=0.3,
        )
        assert result.n_evaluations == 16 * (3 + 2)
        assert result.reliable
        assert 0.5 < result.indices["ST"].sum() < 3.0

    def test_frame_shape(self, system: EndocrineSystem) -> None:
        result = sobol_indices(
            system,
            "metabolic_rate.value",
            ["tr.emax", "tr.k_syn"],
            n_samples=8,
            span=0.2,
        )
        assert list(result.indices.columns) == [
            "parameter",
            "S1",
            "S1_conf",
            "ST",
            "ST_conf",
        ]
        assert len(result.indices) == 2

    def test_sorted_by_total_index(self, system: EndocrineSystem) -> None:
        result = sobol_indices(
            system,
            "metabolic_rate.value",
            ["tr.emax", "tr.k_syn", "adrenal.crh_half_life"],
            n_samples=8,
            span=0.2,
        )
        assert np.all(np.diff(result.indices["ST"]) <= 1e-9)

    def test_irrelevant_parameter_scores_near_zero(self, system: EndocrineSystem) -> None:
        result = sobol_indices(
            system,
            "thyroid.TSH",
            ["thyroid.thyroid_capacity", "adrenal.crh_half_life"],
            n_samples=16,
            span=0.3,
        )
        indices = result.indices.set_index("parameter")
        assert indices.loc["adrenal.crh_half_life", "ST"] < 0.01
        assert indices.loc["thyroid.thyroid_capacity", "ST"] > 0.5

    def test_needs_two_parameters(self, system: EndocrineSystem) -> None:
        with pytest.raises(ValueError, match="at least two"):
            sobol_indices(system, "tr.response", ["tr.emax"], n_samples=8)

    def test_unknown_output(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown output"):
            sobol_indices(system, "nope", ["tr.emax", "tr.k_syn"], n_samples=8)

    def test_reproducible_with_a_seed(self, system: EndocrineSystem) -> None:
        kwargs = {"n_samples": 8, "span": 0.2, "seed": 42}
        first = sobol_indices(system, "tr.response", ["tr.emax", "tr.k_syn"], **kwargs)
        second = sobol_indices(system, "tr.response", ["tr.emax", "tr.k_syn"], **kwargs)
        assert np.allclose(first.indices["ST"], second.indices["ST"])

    def test_failure_fraction_reported(self, system: EndocrineSystem) -> None:
        result = sobol_indices(
            system, "tr.response", ["tr.emax", "tr.k_syn"], n_samples=8, span=0.2
        )
        assert result.failure_fraction == pytest.approx(0.0)


class TestExport:
    """Download helpers."""

    def test_csv_bytes(self) -> None:
        frame = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})
        data = dataframe_to_csv_bytes(frame)
        assert isinstance(data, bytes)
        assert data.decode("utf-8").splitlines()[0] == "a,b"

    def test_csv_with_index(self) -> None:
        frame = pd.DataFrame({"a": [1]}, index=pd.Index(["row"], name="node"))
        assert b"node" in dataframe_to_csv_bytes(frame, index=True)

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("thyroid.TSH", "thyroid_TSH.csv"),
            ("Resting metabolic rate", "Resting_metabolic_rate.csv"),
            ("", "export.csv"),
        ],
    )
    def test_safe_filename(self, stem: str, expected: str) -> None:
        assert safe_filename(stem, "csv") == expected

    def test_safe_filename_adds_the_dot(self) -> None:
        assert safe_filename("x", ".png") == safe_filename("x", "png")

    def test_figure_to_html(self) -> None:
        import plotly.graph_objects as go

        data = figure_to_html_bytes(go.Figure(go.Scatter(x=[1, 2], y=[1, 2])))
        assert data.startswith(b"<html") or b"<div" in data

    def test_figure_to_png_degrades_gracefully(self) -> None:
        import plotly.graph_objects as go

        result = figure_to_png_bytes(go.Figure(go.Scatter(x=[1], y=[1])))
        if png_export_available():
            assert result is None or isinstance(result, bytes)
        else:
            assert result is None
