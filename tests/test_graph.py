"""Composite system and propagation tests."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from hpa.core.solve import simulate
from hpa.graph.build import (
    EdgeSpec,
    EndocrineSystem,
    SystemError,
    Wire,
    build_system,
    load_system_spec,
)
from hpa.graph.propagate import Perturbation, propagate
from hpa.models.axes.adrenal import AdrenalAxis
from hpa.models.axes.thyroid import ThyroidAxis


@pytest.fixture(scope="module")
def system() -> EndocrineSystem:
    """Return the configured endocrine system, built once for the module."""
    return build_system()


@pytest.fixture(scope="module")
def baseline(system: EndocrineSystem) -> dict[str, float]:
    """Return the baseline node values of the system."""
    return system.node_values(system.steady_state().y)


class TestComposition:
    """The system is assembled correctly from its parts."""

    def test_components_present(self, system: EndocrineSystem) -> None:
        assert set(system.components) == {"thyroid", "adrenal", "glucose", "tr", "gr", "ir"}
        assert set(system.effects) == {"metabolic_rate", "heart_rate", "protein_catabolism"}

    def test_state_vector_is_the_concatenation(self, system: EndocrineSystem) -> None:
        expected = sum(c.n_states for c in system.components.values())
        assert system.n_states == expected

    def test_state_names_are_namespaced(self, system: EndocrineSystem) -> None:
        assert "thyroid.TSH" in system.state_names
        assert "tr.surface" in system.state_names
        assert all("." in name for name in system.state_names)

    def test_slices_cover_the_vector_without_overlap(self, system: EndocrineSystem) -> None:
        covered: list[int] = []
        for key in system.components:
            covered.extend(range(*system.slice_for(key).indices(system.n_states)))
        assert sorted(covered) == list(range(system.n_states))

    def test_unknown_component_slice(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown component"):
            system.slice_for("pituitary")

    def test_nodes_include_states_outputs_and_effects(self, system: EndocrineSystem) -> None:
        nodes = set(system.node_names())
        assert {"thyroid.T4", "thyroid.T4_free", "tr.response"} <= nodes
        assert {"metabolic_rate.value", "heart_rate.value"} <= nodes

    def test_every_node_has_a_unit(self, system: EndocrineSystem) -> None:
        units = system.node_units()
        assert all(units.get(node) for node in system.node_names())

    def test_parameter_names_are_qualified(self, system: EndocrineSystem) -> None:
        names = system.parameter_names()
        assert "thyroid.thyroid_capacity" in names
        assert "tr.sensitivity" in names

    def test_parameter_meta_round_trip(self, system: EndocrineSystem) -> None:
        meta = system.parameter_meta("glucose.insulin_sensitivity")
        assert meta.unit == "1/min"
        assert meta.bounds is not None

    def test_unknown_parameter_meta(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown component"):
            system.parameter_meta("pituitary.something")

    def test_latex_covers_every_component(self, system: EndocrineSystem) -> None:
        equations = system.latex()
        assert any("thyroid" in eq for eq in equations)
        assert any("metabolic_rate" in eq for eq in equations)


class TestTimeUnits:
    """Components with different time units are rescaled into the system's unit."""

    def test_system_runs_in_hours(self, system: EndocrineSystem) -> None:
        assert system.time_unit == "h"

    def test_glucose_component_runs_in_minutes(self, system: EndocrineSystem) -> None:
        assert system.components["glucose"].time_unit == "min"

    def test_glucose_derivatives_are_scaled_by_sixty(self, system: EndocrineSystem) -> None:
        # Perturb glucose away from its steady state and compare the composite
        # derivative with the component's own, which is per minute.
        y = system.initial_state().copy()
        index = system.state_names.index("glucose.glucose")
        y[index] += 2.0
        composite = system.rhs(0.0, y)[index]

        component = system.components["glucose"]
        local = component.rhs(0.0, y[system.slice_for("glucose")])[0]
        assert composite == pytest.approx(60.0 * local, rel=1e-9)

    def test_thyroid_derivatives_are_unscaled(self, system: EndocrineSystem) -> None:
        y = system.initial_state().copy()
        index = system.state_names.index("thyroid.TSH")
        y[index] *= 1.2
        composite = system.rhs(0.0, y)[index]
        local = system.components["thyroid"].rhs(0.0, y[system.slice_for("thyroid")])[1]
        assert composite == pytest.approx(local, rel=1e-9)


class TestWiring:
    """Couplings are pushed from upstream components into downstream ones."""

    def test_wires_declared(self, system: EndocrineSystem) -> None:
        targets = {(w.target, w.input_name) for w in system.wires}
        assert ("glucose", "cortisol") in targets
        assert ("glucose", "receptor_tau") in targets
        assert ("tr", "ligand") in targets

    def test_effect_wires_come_from_the_effect_definition(self, system: EndocrineSystem) -> None:
        wire = next(w for w in system.wires if w.target == "metabolic_rate")
        assert (wire.source, wire.node) == ("tr", "response")

    def test_insulin_wire_converts_units(self, system: EndocrineSystem) -> None:
        wire = next(w for w in system.wires if w.target == "ir" and w.input_name == "ligand")
        assert wire.scale == pytest.approx(0.001)

    def test_receptor_sees_the_upstream_ligand(self, system: EndocrineSystem) -> None:
        system.rhs(0.0, system.initial_state())
        expected = system.components["thyroid"].outputs(
            0.0, system.initial_state()[system.slice_for("thyroid")]
        )["T3_free"]
        assert system.components["tr"].inputs["ligand"] == pytest.approx(float(expected))

    def test_insulin_receptor_sees_converted_insulin(self, system: EndocrineSystem) -> None:
        y = system.initial_state()
        system.rhs(0.0, y)
        insulin = y[system.state_names.index("glucose.insulin")]
        assert system.components["ir"].inputs["ligand"] == pytest.approx(insulin * 0.001)

    def test_unknown_source_component_rejected(self) -> None:
        with pytest.raises(SystemError, match="unknown source component"):
            EndocrineSystem(
                {"thyroid": ThyroidAxis()},
                wires=[Wire("thyroid", "x", "nowhere", "y")],
            )

    def test_unknown_source_node_rejected(self) -> None:
        with pytest.raises(SystemError, match="has no node"):
            EndocrineSystem(
                {"thyroid": ThyroidAxis(), "adrenal": AdrenalAxis()},
                wires=[Wire("adrenal", "x", "thyroid", "not_a_node")],
            )

    def test_algebraic_loop_rejected(self) -> None:
        # Two components each reading the other's derived output cannot be evaluated.
        with pytest.raises(SystemError, match="algebraic loop"):
            EndocrineSystem(
                {"thyroid": ThyroidAxis(), "adrenal": AdrenalAxis()},
                wires=[
                    Wire("adrenal", "a", "thyroid", "T3_free"),
                    Wire("thyroid", "b", "adrenal", "cortisol_free"),
                ],
            )

    def test_state_sourced_cycle_is_allowed(self, system: EndocrineSystem) -> None:
        # glucose.insulin drives the insulin receptor and the receptor's transducer
        # ratio feeds back into glucose. That is a feedback loop in time, not an
        # algebraic one, and must be permitted.
        sources = {(w.source, w.target) for w in system.wires}
        assert ("glucose", "ir") in sources
        assert ("ir", "glucose") in sources


class TestBaseline:
    """The composed system sits at the baseline its components were calibrated to."""

    def test_steady_state_converges(self, system: EndocrineSystem) -> None:
        result = system.steady_state()
        assert result.success
        assert result.residual < 1e-8

    @pytest.mark.parametrize(
        ("node", "expected"),
        [
            ("thyroid.TSH", 1.5),
            ("thyroid.T4", 100.0),
            ("adrenal.cortisol", 275.0),
            ("glucose.glucose", 5.0),
            ("glucose.insulin", 60.0),
            ("metabolic_rate.value", 1600.0),
            ("heart_rate.value", 70.0),
            ("protein_catabolism.value", 1.0),
        ],
    )
    def test_node_sits_at_its_reference_value(
        self, baseline: dict[str, float], node: str, expected: float
    ) -> None:
        assert baseline[node] == pytest.approx(expected, rel=0.01)

    def test_initial_state_is_near_the_steady_state(self, system: EndocrineSystem) -> None:
        assert np.allclose(system.steady_state().y, system.initial_state(), rtol=0.01)

    def test_simulation_stays_at_baseline(self, system: EndocrineSystem) -> None:
        solution = simulate(system, t_end=200.0, y0=system.steady_state().y, n_points=20)
        assert np.allclose(solution.final(), system.steady_state().y, rtol=1e-4)

    def test_outputs_broadcast_over_a_trajectory(self, system: EndocrineSystem) -> None:
        solution = simulate(system, t_end=24.0, n_points=8)
        outputs = solution.outputs()
        assert outputs["metabolic_rate.value"].shape == solution.t.shape

    def test_frame_export_includes_effects(self, system: EndocrineSystem) -> None:
        frame = simulate(system, t_end=10.0, n_points=4).to_frame()
        assert "heart_rate.value [bpm]" in frame.columns
        assert "thyroid.TSH [mU/L]" in frame.columns


class TestGraphStructure:
    """The influence graph is well formed."""

    def test_graph_is_directed_and_populated(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        assert isinstance(graph, nx.DiGraph)
        assert graph.number_of_nodes() == len(system.node_names())
        assert graph.number_of_edges() > 20

    def test_every_edge_endpoint_is_a_node(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        nodes = set(system.node_names())
        for source, target in graph.edges():
            assert source in nodes
            assert target in nodes

    def test_declared_edges_carry_signs(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        assert graph["thyroid.T3_free"]["thyroid.TSH"]["sign"] == "-"
        assert graph["thyroid.TSH"]["thyroid.T4"]["sign"] == "+"

    def test_feedback_loop_is_a_cycle(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        assert nx.has_path(graph, "thyroid.TSH", "thyroid.T3_free")
        assert nx.has_path(graph, "thyroid.T3_free", "thyroid.TSH")

    def test_path_from_thyroid_to_heart_rate_exists(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        assert nx.has_path(graph, "thyroid.T3_free", "heart_rate.value")

    def test_path_from_adrenal_to_glucose_exists(self, system: EndocrineSystem) -> None:
        graph = system.graph()
        assert nx.has_path(graph, "adrenal.cortisol", "glucose.glucose")

    def test_every_config_edge_resolves(self) -> None:
        spec = load_system_spec()
        system = build_system(spec)
        nodes = set(system.node_names())
        unresolved = [
            (e.source, e.target)
            for e in spec.edges
            if e.source not in nodes or e.target not in nodes
        ]
        assert unresolved == []

    def test_edge_spec_rejects_a_bad_sign(self) -> None:
        with pytest.raises(ValueError, match="sign"):
            EdgeSpec(source="a", target="b", sign="?")


class TestPerturbationObject:
    """The Perturbation dataclass validates its own arguments."""

    def test_multiplier_resolves_against_the_system(self, system: EndocrineSystem) -> None:
        current = system.components["tr"].params.k_syn
        assert Perturbation("tr", "k_syn", multiplier=0.5).resolve(system) == pytest.approx(
            0.5 * current
        )

    def test_absolute_value_resolves_to_itself(self, system: EndocrineSystem) -> None:
        assert Perturbation("tr", "k_syn", value=0.02).resolve(system) == 0.02

    def test_exactly_one_of_multiplier_and_value(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            Perturbation("tr", "k_syn")
        with pytest.raises(ValueError, match="exactly one"):
            Perturbation("tr", "k_syn", multiplier=0.5, value=1.0)

    def test_unknown_component(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="unknown component"):
            Perturbation("pituitary", "x", multiplier=1.0).resolve(system)

    def test_unknown_parameter(self, system: EndocrineSystem) -> None:
        with pytest.raises(KeyError, match="has no parameter"):
            Perturbation("tr", "not_a_parameter", multiplier=1.0).resolve(system)

    def test_describe_uses_the_label(self) -> None:
        assert Perturbation("tr", "k_syn", multiplier=0.5, label="Halved").describe() == "Halved"

    def test_describe_falls_back_to_a_generated_string(self) -> None:
        assert "tr.k_syn" in Perturbation("tr", "k_syn", multiplier=0.5).describe()


class TestPropagation:
    """Propagating a perturbation through the system."""

    def test_null_perturbation_changes_nothing(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=1.0), with_time_course=False
        )
        frame = result.to_frame()
        finite = frame["percent_change"].dropna()
        assert np.allclose(finite, 0.0, atol=1e-6)

    def test_halving_receptor_density_lowers_thyroid_effects(self, system: EndocrineSystem) -> None:
        result = propagate(
            system,
            Perturbation("tr", "k_syn", multiplier=0.5, label="Thyroid receptor halved"),
            with_time_course=False,
        )
        assert result.change_for("tr.surface").percent_change == pytest.approx(-50.0, abs=0.5)
        assert result.change_for("tr.response").percent_change < 0
        assert result.change_for("metabolic_rate.value").percent_change < 0
        assert result.change_for("heart_rate.value").percent_change < 0

    def test_receptor_reserve_softens_the_loss(self, system: EndocrineSystem) -> None:
        # The response must fall by less than the receptor density does, because some
        # of the loss is absorbed by the transducer relationship.
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        density = abs(result.change_for("tr.surface").percent_change)
        response = abs(result.change_for("tr.response").percent_change)
        assert response < density

    def test_upstream_nodes_are_untouched(self, system: EndocrineSystem) -> None:
        # The tissue thyroid receptor does not mediate pituitary feedback in this
        # model, so changing it must not move thyroid hormone levels.
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        assert result.change_for("thyroid.T4").percent_change == pytest.approx(0.0, abs=1e-6)
        assert result.change_for("thyroid.TSH").percent_change == pytest.approx(0.0, abs=1e-6)

    def test_cortisol_propagates_into_glucose(self, system: EndocrineSystem) -> None:
        result = propagate(
            system,
            Perturbation("adrenal", "acth_independent_secretion", value=600.0),
            with_time_course=False,
        )
        assert result.change_for("adrenal.cortisol").percent_change > 0
        assert result.change_for("glucose.glucose").percent_change > 0
        assert result.change_for("protein_catabolism.value").percent_change > 0

    def test_results_are_ranked_by_magnitude(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        magnitudes = result.to_frame()["percent_change"].abs().dropna().to_numpy()
        assert np.all(np.diff(magnitudes) <= 1e-9)

    def test_ranking_by_absolute_change(self, system: EndocrineSystem) -> None:
        result = propagate(
            system,
            Perturbation("tr", "k_syn", multiplier=0.5),
            with_time_course=False,
            rank_by="absolute",
        )
        # Metabolic rate is in the hundreds of kcal, so it dominates an absolute ranking.
        assert result.to_frame().iloc[0]["node"] == "metabolic_rate.value"

    def test_min_percent_filters_the_tail(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        assert len(result.to_frame(min_percent=1.0)) < len(result.to_frame())

    def test_top_returns_the_largest(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        assert len(result.top(3)) == 3

    def test_several_perturbations_at_once(self, system: EndocrineSystem) -> None:
        result = propagate(
            system,
            [
                Perturbation("glucose", "insulin_sensitivity", multiplier=0.3),
                Perturbation("glucose", "insulin_secretion_max", multiplier=0.35),
            ],
            with_time_course=False,
        )
        assert result.change_for("glucose.glucose").percent_change > 20.0
        assert len(result.perturbations) == 2

    def test_unknown_node_lookup(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.9), with_time_course=False
        )
        with pytest.raises(KeyError, match="no node"):
            result.change_for("nonexistent.node")

    def test_original_system_is_not_mutated(self, system: EndocrineSystem) -> None:
        before = system.components["tr"].params.k_syn
        propagate(system, Perturbation("tr", "k_syn", multiplier=0.1), with_time_course=False)
        assert system.components["tr"].params.k_syn == before


class TestTimeCourse:
    """The transition between steady states."""

    def test_trajectory_starts_at_baseline_and_ends_at_the_new_steady_state(
        self, system: EndocrineSystem
    ) -> None:
        result = propagate(system, Perturbation("tr", "k_syn", multiplier=0.5), n_points=120)
        assert result.trajectory is not None
        start = result.trajectory.y[:, 0]
        end = result.trajectory.final()
        assert np.allclose(start, result.baseline.y, rtol=1e-6)
        assert np.allclose(end, result.perturbed.y, rtol=0.02)

    def test_settling_times_are_reported(self, system: EndocrineSystem) -> None:
        result = propagate(system, Perturbation("tr", "k_syn", multiplier=0.5), n_points=120)
        change = result.change_for("tr.surface")
        assert change.settled
        assert change.settling_time > 0.0

    def test_unaffected_nodes_settle_immediately(self, system: EndocrineSystem) -> None:
        result = propagate(system, Perturbation("tr", "k_syn", multiplier=0.5), n_points=120)
        assert result.change_for("adrenal.cortisol").settling_time == pytest.approx(0.0)

    def test_a_truncated_horizon_reports_not_settled(self, system: EndocrineSystem) -> None:
        # Thyroxine has a one-week half-life, so an hour is nowhere near enough.
        result = propagate(
            system,
            Perturbation("thyroid", "thyroid_capacity", value=0.3),
            horizon=1.0,
            n_points=50,
        )
        assert not result.change_for("thyroid.T4").settled
        assert np.isnan(result.change_for("thyroid.T4").settling_time)

    def test_the_axis_is_paced_by_its_slowest_hormone(self, system: EndocrineSystem) -> None:
        # TSH turns over in an hour, but it cannot reach its new level until T4 has
        # reached its own, and thyroxine has a one-week half-life. So TSH settles on
        # the timescale of T4, not of TSH: a loop is only as fast as its slowest arm.
        result = propagate(
            system,
            Perturbation("thyroid", "thyroid_capacity", value=0.5),
            n_points=400,
        )
        tsh = result.change_for("thyroid.TSH")
        t4 = result.change_for("thyroid.T4")
        assert tsh.settled and t4.settled
        tsh_half_life = system.components["thyroid"].params.tsh_half_life
        assert tsh.settling_time > 50 * tsh_half_life
        assert t4.settling_time > 50 * tsh_half_life


class TestPaths:
    """Routes through the graph from the perturbation to an affected node."""

    def test_path_to_heart_rate(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        paths = result.paths_to("heart_rate.value")
        assert paths
        assert ["tr.response", "heart_rate.value"] in paths

    def test_highlighted_edges_follow_a_path(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.5), with_time_course=False
        )
        edges = result.highlighted_edges("heart_rate.value")
        assert ("tr.response", "heart_rate.value") in edges

    def test_path_from_adrenal_to_glucose(self, system: EndocrineSystem) -> None:
        result = propagate(
            system,
            Perturbation("adrenal", "adrenal_capacity", value=0.2),
            with_time_course=False,
        )
        assert result.paths_to("glucose.glucose")

    def test_unknown_destination(self, system: EndocrineSystem) -> None:
        result = propagate(
            system, Perturbation("tr", "k_syn", multiplier=0.9), with_time_course=False
        )
        with pytest.raises(KeyError, match="no node"):
            result.paths_to("nowhere.at_all")
