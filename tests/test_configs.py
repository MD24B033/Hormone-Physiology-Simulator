"""Configuration tests.

These check that the shipped YAML is internally consistent, which is the property that
makes the configuration-driven design safe: a hormone whose secretion rate does not
reproduce its own reference concentration would silently shift every downstream result.
"""

from __future__ import annotations

import numpy as np
import pytest

from hpa.core.registry import (
    ConfigError,
    build_axis,
    build_hormone,
    build_receptor,
    config_dir,
    get_axis,
    get_hormone,
    get_receptor,
    load_axes,
    load_hormones,
    load_receptors,
    load_yaml,
)
from hpa.core.units import UnitError, convert_concentration, validate_unit
from hpa.models.binding import occupancy
from hpa.models.kinetics import free_fraction

HORMONE_KEYS = sorted(load_hormones())
RECEPTOR_KEYS = sorted(load_receptors())
AXIS_KEYS = sorted(load_axes())


class TestLoading:
    """Every shipped configuration file loads and validates."""

    def test_hormones_present(self) -> None:
        assert {"t4", "t3", "tsh", "cortisol", "acth", "insulin"} <= set(HORMONE_KEYS)

    def test_receptors_present(self) -> None:
        assert {"tr", "gr", "ir", "tshr"} <= set(RECEPTOR_KEYS)

    def test_config_dir_exists(self) -> None:
        assert config_dir().is_dir()

    def test_caching_returns_the_same_mapping(self) -> None:
        assert load_hormones() is load_hormones()

    def test_unknown_hormone(self) -> None:
        with pytest.raises(KeyError, match="unknown hormone"):
            get_hormone("adrenaline")

    def test_unknown_receptor(self) -> None:
        with pytest.raises(KeyError, match="unknown receptor"):
            get_receptor("nope")


class TestHormoneEntries:
    """Each hormone entry is self-consistent."""

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_units_are_well_formed(self, key: str) -> None:
        spec = get_hormone(key)
        assert validate_unit(spec.unit)
        assert spec.time_unit in {"s", "min", "h", "d"}

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_documented(self, key: str) -> None:
        spec = get_hormone(key)
        assert spec.display_name and spec.symbol
        assert spec.source.strip(), "every hormone must cite a source for its defaults"

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_secretion_reproduces_the_reference_concentration(self, key: str) -> None:
        # The steady state implied by secretion, half-life and volume of distribution
        # must land on the reference concentration the half-life was quoted at.
        model = build_hormone(key)
        reference = get_hormone(key).kinetics.reference_total
        assert model.steady_state_total() == pytest.approx(reference, rel=0.01)

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_numerical_steady_state_agrees(self, key: str) -> None:
        model = build_hormone(key)
        result = model.steady_state()
        assert result.success
        assert result.y[0] == pytest.approx(model.steady_state_total(), rel=1e-6)

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_free_fraction_is_physiological(self, key: str) -> None:
        model = build_hormone(key)
        assert 0.0 < model.reference_free_fraction <= 1.0

    @pytest.mark.parametrize(
        ("key", "expected"), [("t4", 2.0e-4), ("t3", 3.0e-3), ("cortisol", 0.05)]
    )
    def test_carrier_bound_hormones_match_measured_free_fractions(
        self, key: str, expected: float
    ) -> None:
        assert build_hormone(key).reference_free_fraction == pytest.approx(expected, rel=0.02)

    def test_unbound_hormones_are_fully_free(self) -> None:
        for key in ("tsh", "acth", "insulin", "glucagon", "crh", "trh"):
            assert build_hormone(key).reference_free_fraction == 1.0

    @pytest.mark.parametrize("key", HORMONE_KEYS)
    def test_calibration_free_fraction_matches_the_carrier_parameters(self, key: str) -> None:
        # The calibration constant is held fixed so that varying the carrier protein
        # does not change intrinsic clearance. That makes it a second source of truth,
        # so it must agree with the carrier parameters it was derived from.
        kinetics = get_hormone(key).kinetics
        if kinetics.calibration_free_fraction == 0.0:
            return
        derived = float(
            free_fraction(
                kinetics.reference_total,
                kinetics.protein_capacity,
                kinetics.protein_kd,
            )
        )
        assert kinetics.calibration_free_fraction == pytest.approx(derived, rel=0.02)


class TestReceptorEntries:
    """Each receptor entry is consistent with its ligand."""

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_ligand_resolves_to_a_configured_hormone(self, key: str) -> None:
        assert get_receptor(key).ligand in load_hormones()

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_documented(self, key: str) -> None:
        spec = get_receptor(key)
        assert spec.display_name and spec.symbol
        assert spec.notes.strip() or spec.source.strip()

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_ligand_concentration_matches_the_hormone_steady_state(self, key: str) -> None:
        # The binding block holds the baseline free ligand concentration. It must agree
        # with the free steady state of the hormone it refers to, converting units where
        # the two entries are quoted differently (insulin in pmol/L, its receptor in
        # nmol/L).
        spec = get_receptor(key)
        hormone = get_hormone(spec.ligand)
        model = hormone.build()
        free = float(model.free(model.steady_state_total()))
        try:
            free_in_receptor_units = convert_concentration(free, hormone.unit, spec.unit)
        except UnitError:
            assert hormone.unit == spec.unit, (
                f"{key}: ligand unit {hormone.unit!r} and receptor unit {spec.unit!r} "
                "are neither equal nor inter-convertible"
            )
            free_in_receptor_units = free
        assert spec.binding.ligand == pytest.approx(free_in_receptor_units, rel=0.02)

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_baseline_occupancy_is_on_the_responsive_part_of_the_curve(self, key: str) -> None:
        # A receptor sitting at 1% or 99% occupancy at baseline would make the simulator
        # unresponsive in one direction.
        spec = get_receptor(key)
        model = spec.build()
        assert 0.05 < model.equilibrium_occupancy() < 0.95

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_response_block_is_present_and_plausible(self, key: str) -> None:
        spec = get_receptor(key)
        assert spec.response is not None
        assert spec.response.tau > 0
        assert spec.response.ka > 0

    @pytest.mark.parametrize("key", RECEPTOR_KEYS)
    def test_response_ka_places_baseline_within_the_dynamic_range(self, key: str) -> None:
        spec = get_receptor(key)
        assert spec.response is not None
        baseline = occupancy(spec.binding.ligand, spec.response.ka, spec.response.hill_n)
        assert 0.05 < float(baseline) < 0.95

    def test_kd_matches_the_rate_constants(self) -> None:
        spec = get_receptor("tr")
        assert spec.kd == pytest.approx(spec.binding.k_off / spec.binding.k_on)

    def test_insulin_receptor_has_the_largest_reserve(self) -> None:
        # The insulin receptor is the textbook spare-receptor system; the configuration
        # should reflect that.
        taus = {
            key: get_receptor(key).response.tau
            for key in RECEPTOR_KEYS
            if get_receptor(key).response
        }
        assert max(taus, key=lambda k: taus[k]) == "ir"


class TestBuilders:
    """Models built from configuration carry the configured metadata."""

    def test_build_hormone(self) -> None:
        model = build_hormone("t4")
        assert model.name == "t4"
        assert model.unit == "nmol/L"
        assert model.time_unit == "h"

    def test_build_receptor(self) -> None:
        model = build_receptor("gr")
        assert model.name == "gr"
        assert model.kd == pytest.approx(15.0)

    def test_build_receptor_with_depletion(self) -> None:
        assert build_receptor("gr", deplete_ligand=True).deplete_ligand is True

    def test_insulin_runs_in_minutes(self) -> None:
        assert build_hormone("insulin").time_unit == "min"


class TestMalformedConfiguration:
    """Bad configuration fails loudly, naming the file."""

    def test_missing_file(self) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_yaml(config_dir() / "does_not_exist.yaml")

    def test_invalid_yaml(self, tmp_path) -> None:  # noqa: ANN001 - pytest fixture
        bad = tmp_path / "bad.yaml"
        bad.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="invalid YAML"):
            load_yaml(bad)

    def test_non_mapping(self, tmp_path) -> None:  # noqa: ANN001 - pytest fixture
        bad = tmp_path / "list.yaml"
        bad.write_text("- 1\n- 2\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="expected a mapping"):
            load_yaml(bad)


class TestAxisEntries:
    """Each axis configuration builds and behaves."""

    def test_all_three_axes_present(self) -> None:
        assert set(AXIS_KEYS) == {"thyroid", "adrenal", "glucose"}

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_documented(self, key: str) -> None:
        spec = get_axis(key)
        assert spec.display_name and spec.description.strip()
        assert spec.references, "every axis must cite its sources"

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_builds(self, key: str) -> None:
        model = build_axis(key)
        assert model.n_states >= 3
        assert model.time_unit == get_axis(key).time_unit

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_initial_state_names_match_the_model(self, key: str) -> None:
        spec = get_axis(key)
        model = spec.build()
        assert set(spec.initial_state) == set(model.state_names)

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_configured_baseline_is_a_steady_state(self, key: str) -> None:
        model = build_axis(key)
        result = model.steady_state()
        assert result.success
        assert np.allclose(result.y, model.initial_state(), rtol=0.01)

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_scenario_handles_are_real_parameters(self, key: str) -> None:
        spec = get_axis(key)
        known = set(spec.build().params.metas())
        assert set(spec.scenario_handles) <= known

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_every_parameter_documents_a_source(self, key: str) -> None:
        for name, meta in build_axis(key).params.metas().items():
            assert meta.description.strip(), f"{key}.{name} has no description"
            assert meta.source.strip(), f"{key}.{name} has no source"

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_defaults_lie_within_their_own_bounds(self, key: str) -> None:
        assert build_axis(key).params.out_of_bounds() == {}

    @pytest.mark.parametrize("key", AXIS_KEYS)
    def test_latex_is_provided(self, key: str) -> None:
        equations = build_axis(key).latex()
        assert equations and all(eq.strip() for eq in equations)

    def test_unknown_axis(self) -> None:
        with pytest.raises(KeyError, match="unknown axis"):
            get_axis("pancreatic")

    def test_parameter_override_is_validated(self) -> None:
        spec = get_axis("thyroid").model_copy(update={"parameters": {"not_a_parameter": 1.0}})
        with pytest.raises(ConfigError, match="invalid parameter override"):
            spec.build()

    def test_unknown_model_rejected(self) -> None:
        spec = get_axis("thyroid").model_copy(update={"model": "pituitary"})
        with pytest.raises(ConfigError, match="unknown model"):
            spec.build()

    def test_axis_overrides_are_applied(self) -> None:
        spec = get_axis("thyroid").model_copy(update={"parameters": {"thyroid_capacity": 0.5}})
        assert spec.build().params.thyroid_capacity == 0.5
