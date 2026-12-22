"""Parameter schema tests."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from hpa.core.schemas import ParamSet, StateSpec, param


class Demo(ParamSet):
    """A two-parameter set used for testing."""

    rate: float = param(
        2.0,
        unit="1/h",
        bounds=(0.1, 10.0),
        gt=0.0,
        log_scale=True,
        description="A rate constant.",
        source="Invented for the tests.",
    )
    offset: float = param(5.0, unit="nmol/L", bounds=(0.0, 20.0), description="An offset.")
    unbounded: float = param(1.0, unit="dimensionless", description="No bounds declared.")


class TestMetadata:
    """Metadata is carried through from the field declaration."""

    def test_units_and_bounds(self) -> None:
        meta = Demo.meta("rate")
        assert meta.unit == "1/h"
        assert meta.bounds == (0.1, 10.0)
        assert meta.log_scale is True
        assert "rate constant" in meta.description
        assert meta.source

    def test_all_parameters_listed(self) -> None:
        assert set(Demo.metas()) == {"rate", "offset", "unbounded"}

    def test_unknown_parameter(self) -> None:
        with pytest.raises(KeyError, match="no parameter"):
            Demo.meta("nope")

    def test_values(self) -> None:
        assert Demo().values() == {"rate": 2.0, "offset": 5.0, "unbounded": 1.0}


class TestSweepValues:
    """Sweep values follow the declared bounds and scale."""

    def test_linear(self) -> None:
        values = Demo.meta("offset").sweep_values(5)
        assert values[0] == pytest.approx(0.0)
        assert values[-1] == pytest.approx(20.0)
        assert np.allclose(np.diff(values), 5.0)

    def test_logarithmic(self) -> None:
        values = Demo.meta("rate").sweep_values(3)
        assert values[0] == pytest.approx(0.1)
        assert values[-1] == pytest.approx(10.0)
        assert values[1] == pytest.approx(1.0)

    def test_without_bounds(self) -> None:
        with pytest.raises(ValueError, match="no bounds"):
            Demo.meta("unbounded").sweep_values()


class TestOverrides:
    """Overriding and scaling return validated copies."""

    def test_overridden(self) -> None:
        base = Demo()
        changed = base.overridden(rate=4.0)
        assert changed.rate == 4.0
        assert base.rate == 2.0, "the original must not be mutated"
        assert changed.offset == base.offset

    def test_scaled(self) -> None:
        assert Demo().scaled(rate=0.5).rate == pytest.approx(1.0)

    def test_scaling_several(self) -> None:
        changed = Demo().scaled(rate=2.0, offset=0.0)
        assert (changed.rate, changed.offset) == (4.0, 0.0)

    def test_unknown_name_rejected(self) -> None:
        with pytest.raises(KeyError, match="unknown parameter"):
            Demo().overridden(nonexistent=1.0)

    def test_field_constraint_enforced(self) -> None:
        with pytest.raises(ValidationError):
            Demo().overridden(rate=-1.0)

    def test_non_finite_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Demo(rate=float("nan"))

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Demo(surprise=1.0)


class TestBoundsReporting:
    """Out-of-bounds values are reported but allowed."""

    def test_within_bounds(self) -> None:
        assert Demo().out_of_bounds() == {}

    def test_outside_bounds(self) -> None:
        report = Demo(rate=50.0).out_of_bounds()
        assert "rate" in report
        assert report["rate"][0] == 50.0


class TestSalibProblem:
    """The SALib problem definition is derived from the declared bounds."""

    def test_defaults_to_bounded_parameters(self) -> None:
        problem = Demo().salib_problem()
        assert problem["names"] == ["rate", "offset"]
        assert problem["num_vars"] == 2
        assert problem["bounds"] == [[0.1, 10.0], [0.0, 20.0]]

    def test_explicit_subset(self) -> None:
        problem = Demo().salib_problem(["offset"])
        assert problem == {"num_vars": 1, "names": ["offset"], "bounds": [[0.0, 20.0]]}

    def test_unbounded_parameter_rejected(self) -> None:
        with pytest.raises(ValueError, match="no bounds"):
            Demo().salib_problem(["unbounded"])


class TestStateSpec:
    """State specifications validate their units."""

    def test_defaults(self) -> None:
        spec = StateSpec(name="C", unit="nmol/L", initial=1.0)
        assert spec.non_negative is True

    def test_bad_unit(self) -> None:
        with pytest.raises(ValidationError):
            StateSpec(name="C", unit="", initial=1.0)
