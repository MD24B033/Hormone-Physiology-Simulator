"""Unit conversion tests."""

from __future__ import annotations

import math

import pytest

from hpa.core.units import (
    MOLAR_MASS,
    UnitError,
    convert_concentration,
    convert_time,
    half_life_to_rate,
    rate_to_half_life,
    validate_unit,
)


class TestTime:
    """Time conversions."""

    @pytest.mark.parametrize(
        ("value", "src", "dst", "expected"),
        [
            (90.0, "min", "h", 1.5),
            (1.0, "h", "min", 60.0),
            (7.0, "d", "h", 168.0),
            (1.0, "week", "d", 7.0),
            (3600.0, "s", "h", 1.0),
        ],
    )
    def test_known_conversions(self, value: float, src: str, dst: str, expected: float) -> None:
        assert convert_time(value, src, dst) == pytest.approx(expected)

    def test_round_trip(self) -> None:
        assert convert_time(convert_time(12.3, "h", "s"), "s", "h") == pytest.approx(12.3)

    def test_unknown_unit(self) -> None:
        with pytest.raises(UnitError, match="unknown time unit"):
            convert_time(1.0, "fortnight", "h")


class TestHalfLife:
    """Half-life and rate constant conversions."""

    def test_rate_from_half_life(self) -> None:
        assert half_life_to_rate(1.0) == pytest.approx(math.log(2.0))

    def test_cross_unit(self) -> None:
        # A 30 minute half-life is ln(2) / 0.5 per hour.
        assert half_life_to_rate(30.0, time_unit="min", rate_unit="h") == pytest.approx(
            math.log(2.0) / 0.5
        )

    def test_round_trip(self) -> None:
        assert rate_to_half_life(half_life_to_rate(7.5)) == pytest.approx(7.5)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_non_positive_rejected(self, bad: float) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            half_life_to_rate(bad)
        with pytest.raises(ValueError, match="must be positive"):
            rate_to_half_life(bad)


class TestConcentration:
    """Concentration conversions."""

    @pytest.mark.parametrize(
        ("value", "src", "dst", "expected"),
        [
            (1.0, "nmol/L", "pmol/L", 1000.0),
            (1000.0, "pmol/L", "nmol/L", 1.0),
            (1.0, "mmol/L", "umol/L", 1000.0),
            (1.0, "g/L", "mg/dL", 100.0),
            (5.0, "nmol/L", "nmol/L", 5.0),
        ],
    )
    def test_within_family(self, value: float, src: str, dst: str, expected: float) -> None:
        assert convert_concentration(value, src, dst) == pytest.approx(expected)

    def test_micro_sign_variants_agree(self) -> None:
        a = convert_concentration(1.0, "µmol/L", "nmol/L")
        b = convert_concentration(1.0, "μmol/L", "nmol/L")
        assert a == pytest.approx(b) == pytest.approx(1000.0)

    def test_glucose_clinical_to_si(self) -> None:
        # 90 mg/dL is the textbook 5.0 mmol/L fasting glucose.
        result = convert_concentration(90.0, "mg/dL", "mmol/L", molar_mass=MOLAR_MASS["glucose"])
        assert result == pytest.approx(4.996, abs=1e-3)

    def test_mass_molar_round_trip(self) -> None:
        there = convert_concentration(5.0, "mmol/L", "mg/dL", molar_mass=MOLAR_MASS["glucose"])
        back = convert_concentration(there, "mg/dL", "mmol/L", molar_mass=MOLAR_MASS["glucose"])
        assert back == pytest.approx(5.0)

    def test_mass_molar_needs_molar_mass(self) -> None:
        with pytest.raises(UnitError, match="molar_mass"):
            convert_concentration(1.0, "mg/dL", "mmol/L")

    def test_unparseable_unit(self) -> None:
        with pytest.raises(UnitError, match="not a supported concentration unit"):
            convert_concentration(1.0, "mU/L", "nmol/L")


class TestValidateUnit:
    """Shape validation of unit strings."""

    @pytest.mark.parametrize("unit", ["nmol/L", "1/h", "L/(nmol*h)", "dimensionless", "mU/L"])
    def test_accepts(self, unit: str) -> None:
        assert validate_unit(unit) == unit

    @pytest.mark.parametrize("unit", ["", "nmol per L", "nmol/L "])
    def test_rejects(self, unit: str) -> None:
        with pytest.raises(UnitError):
            validate_unit(unit)
