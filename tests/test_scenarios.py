"""Clinical scenario tests.

The important test here is :meth:`TestExpectations.test_scenario_matches_its_own_claim`:
each scenario declares in its configuration which direction named nodes should move, and
this checks the model actually does that. It turns the prose in ``scenarios.yaml`` into
something that fails the build when it stops being true.
"""

from __future__ import annotations

import numpy as np
import pytest

from hpa.analysis.scenarios import (
    Scenario,
    ScenarioOverrides,
    apply_scenario,
    check_expectations,
    get_scenario,
    load_scenarios,
    scenario_table,
)
from hpa.graph.build import EndocrineSystem, build_system

SCENARIO_KEYS = sorted(load_scenarios())


@pytest.fixture(scope="module")
def system() -> EndocrineSystem:
    """Return the configured endocrine system, built once for the module."""
    return build_system()


@pytest.fixture(scope="module")
def baseline(system: EndocrineSystem) -> dict[str, float]:
    """Return the baseline node values."""
    return system.node_values(system.steady_state().y)


class TestConfiguration:
    """The scenario file is complete and well formed."""

    def test_required_scenarios_present(self) -> None:
        required = {
            "primary_hypothyroidism",
            "graves_disease",
            "cushings_syndrome",
            "addisons_disease",
            "insulin_resistance",
            "type_2_diabetes",
            "thyroid_hormone_resistance",
        }
        assert required <= set(SCENARIO_KEYS)

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_documented(self, key: str) -> None:
        scenario = get_scenario(key)
        assert scenario.display_name
        assert scenario.summary.strip()
        assert len(scenario.explanation.strip()) > 80, "each scenario needs a real explanation"

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_declares_expectations(self, key: str) -> None:
        assert get_scenario(key).expected, "a scenario with no expectations cannot be checked"

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_overrides_resolve(self, key: str, system: EndocrineSystem) -> None:
        resolved = get_scenario(key).changed_parameters(system)
        assert resolved
        for qualified in resolved:
            component, _, name = qualified.partition(".")
            assert component in system.components
            assert name in system.components[component].params.metas()

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_expected_nodes_exist(self, key: str, baseline: dict[str, float]) -> None:
        unknown = set(get_scenario(key).expected) - set(baseline)
        assert unknown == set()

    def test_unknown_scenario(self) -> None:
        with pytest.raises(KeyError, match="unknown scenario"):
            get_scenario("myxoedema_coma")

    def test_caching(self) -> None:
        assert load_scenarios() is load_scenarios()


class TestExpectations:
    """Each scenario must reproduce the clinical picture it claims."""

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_scenario_matches_its_own_claim(self, key: str, system: EndocrineSystem) -> None:
        report = check_expectations(system, key)
        mismatches = {
            node: (expected, observed, change)
            for node, (expected, observed, change) in report.items()
            if expected != observed
        }
        assert mismatches == {}, f"{key} did not behave as declared: {mismatches}"

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_scenario_solves_and_stays_non_negative(
        self, key: str, system: EndocrineSystem
    ) -> None:
        perturbed = apply_scenario(system, key)
        result = perturbed.steady_state()
        assert result.success
        assert np.all(result.y >= -1e-9)

    @pytest.mark.parametrize("key", SCENARIO_KEYS)
    def test_scenario_changes_something(self, key: str, system: EndocrineSystem) -> None:
        report = check_expectations(system, key)
        assert any(observed != "unchanged" for _, observed, _ in report.values())


class TestClinicalPictures:
    """Spot checks on the magnitudes, not just the directions."""

    def test_primary_hypothyroidism_reaches_clinical_tsh(self, system: EndocrineSystem) -> None:
        values = _values(system, "primary_hypothyroidism")
        assert values["thyroid.TSH"] > 10.0
        free_t4_pmol = values["thyroid.T4_free"] * 1000.0
        assert free_t4_pmol < 12.0

    def test_subclinical_hypothyroidism_keeps_free_t4_normal(self, system: EndocrineSystem) -> None:
        values = _values(system, "subclinical_hypothyroidism")
        assert values["thyroid.TSH"] > 1.8
        assert 12.0 < values["thyroid.T4_free"] * 1000.0 < 22.0

    def test_graves_suppresses_tsh_to_near_zero(self, system: EndocrineSystem) -> None:
        assert _values(system, "graves_disease")["thyroid.TSH"] < 0.2

    def test_cushings_free_cortisol_rises_faster_than_total(
        self, system: EndocrineSystem, baseline: dict[str, float]
    ) -> None:
        values = _values(system, "cushings_syndrome")
        total_ratio = values["adrenal.cortisol"] / baseline["adrenal.cortisol"]
        free_ratio = values["adrenal.cortisol_free"] / baseline["adrenal.cortisol_free"]
        assert free_ratio > total_ratio

    def test_addisons_raises_acth_markedly(
        self, system: EndocrineSystem, baseline: dict[str, float]
    ) -> None:
        values = _values(system, "addisons_disease")
        assert values["adrenal.ACTH"] / baseline["adrenal.ACTH"] > 5.0

    def test_insulin_resistance_is_compensated(
        self, system: EndocrineSystem, baseline: dict[str, float]
    ) -> None:
        values = _values(system, "insulin_resistance")
        glucose_ratio = values["glucose.glucose"] / baseline["glucose.glucose"]
        insulin_ratio = values["glucose.insulin"] / baseline["glucose.insulin"]
        assert insulin_ratio > glucose_ratio

    def test_type_2_diabetes_is_worse_than_resistance_alone(self, system: EndocrineSystem) -> None:
        resistant = _values(system, "insulin_resistance")
        diabetic = _values(system, "type_2_diabetes")
        assert diabetic["glucose.glucose"] > resistant["glucose.glucose"]
        assert diabetic["glucose.insulin"] < resistant["glucose.insulin"]

    def test_receptor_resistance_leaves_hormone_normal(
        self, system: EndocrineSystem, baseline: dict[str, float]
    ) -> None:
        # The point of this scenario: the assay is normal and the tissue is not.
        values = _values(system, "thyroid_hormone_resistance")
        assert values["thyroid.T3"] == pytest.approx(baseline["thyroid.T3"], rel=1e-6)
        assert values["thyroid.TSH"] == pytest.approx(baseline["thyroid.TSH"], rel=1e-6)
        assert values["metabolic_rate.value"] < 0.8 * baseline["metabolic_rate.value"]

    def test_dexamethasone_suppresses_a_normal_axis(self, system: EndocrineSystem) -> None:
        values = _values(system, "dexamethasone_suppression")
        assert values["adrenal.cortisol"] < 50.0

    def test_dexamethasone_does_not_suppress_an_adenoma(self, system: EndocrineSystem) -> None:
        # The basis of the test: autonomous secretion ignores the feedback signal.
        suppressed = apply_scenario(system, "dexamethasone_suppression")
        both = suppressed.with_parameters(
            get_scenario("cushings_syndrome").changed_parameters(system)
        )
        normal = _values(system, "dexamethasone_suppression")["adrenal.cortisol"]
        adenoma = both.node_values(both.steady_state().y)["adrenal.cortisol"]
        assert adenoma > 10.0 * normal


class TestScenarioTable:
    """The side-by-side comparison table."""

    def test_absolute_table_includes_baseline(self, system: EndocrineSystem) -> None:
        frame = scenario_table(system, ["graves_disease"], nodes=["thyroid.TSH", "thyroid.T4"])
        assert "baseline" in frame.columns
        assert frame.shape == (2, 2)

    def test_percent_table_omits_baseline(self, system: EndocrineSystem) -> None:
        frame = scenario_table(
            system, ["graves_disease"], nodes=["thyroid.TSH"], as_percent_change=True
        )
        assert "baseline" not in frame.columns
        assert frame.iloc[0, 0] < -50.0

    def test_all_scenarios_fit_in_one_table(self, system: EndocrineSystem) -> None:
        frame = scenario_table(system, nodes=["thyroid.TSH", "glucose.glucose"])
        assert frame.shape[1] == len(SCENARIO_KEYS) + 1

    def test_columns_use_display_names(self, system: EndocrineSystem) -> None:
        frame = scenario_table(system, ["graves_disease"], nodes=["thyroid.TSH"])
        assert "Graves' disease" in frame.columns

    def test_unknown_node(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown node"):
            scenario_table(system, ["graves_disease"], nodes=["nope"])


class TestOverrideResolution:
    """Multiplicative and absolute overrides."""

    def test_multiply_resolves_against_the_current_value(self, system: EndocrineSystem) -> None:
        overrides = ScenarioOverrides(multiply={"tr.sensitivity": 0.5})
        current = system.components["tr"].params.sensitivity
        assert overrides.resolve(system)["tr.sensitivity"] == pytest.approx(0.5 * current)

    def test_set_passes_through(self, system: EndocrineSystem) -> None:
        overrides = ScenarioOverrides(set={"tr.sensitivity": 0.25})
        assert overrides.resolve(system)["tr.sensitivity"] == 0.25

    def test_unknown_component(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown component"):
            ScenarioOverrides(multiply={"pituitary.x": 0.5}).resolve(system)

    def test_unknown_parameter(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="has no parameter"):
            ScenarioOverrides(multiply={"tr.nope": 0.5}).resolve(system)

    def test_scenario_does_not_mutate_the_system(self, system: EndocrineSystem) -> None:
        before = system.components["tr"].params.sensitivity
        apply_scenario(system, "thyroid_hormone_resistance")
        assert system.components["tr"].params.sensitivity == before

    def test_scenario_model_rejects_unknown_fields(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Scenario(
                key="x",
                display_name="X",
                summary="s",
                overrides=ScenarioOverrides(),
                surprise=1,
            )


def _values(system: EndocrineSystem, key: str) -> dict[str, float]:
    """Return the node values of a system under a named scenario.

    Parameters
    ----------
    system : EndocrineSystem
        The baseline system.
    key : str
        Scenario key.

    Returns
    -------
    dict of str to float
        Node name to steady-state value.
    """
    perturbed = apply_scenario(system, key)
    return perturbed.node_values(perturbed.steady_state().y)
