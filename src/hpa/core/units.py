"""Unit handling for the endocrine models.

A full unit library (``pint``) is deliberately not used: the models need only a small,
predictable set of conversions, and keeping the state vector as plain ``float`` keeps the
ODE right-hand sides fast and keeps SALib and ``solve_ivp`` happy.

What is supported:

* time conversions between seconds, minutes, hours, days and weeks, because the models run
  on different natural timescales (hours for the thyroid and adrenal axes, minutes for the
  glucose axis) and the propagation graph has to reconcile them;
* concentration conversions within the molar family (``pmol/L`` to ``nmol/L``) and within
  the mass family (``mg/dL`` to ``g/L``), plus molar/mass conversion when a molar mass is
  supplied (needed for glucose, quoted as ``mg/dL`` clinically and ``mmol/L`` in SI).

Everything else -- ``mU/L``, ``uU/mL``, ``bpm``, ``kcal/day`` -- is carried as an opaque
label. Unit strings are validated for shape only, never silently reinterpreted.
"""

from __future__ import annotations

import math
import re

__all__ = [
    "MOLAR_MASS",
    "UnitError",
    "convert_concentration",
    "convert_time",
    "half_life_to_rate",
    "rate_to_half_life",
    "validate_unit",
]


class UnitError(ValueError):
    """Raised when a unit string cannot be parsed or a conversion is not defined."""


#: Multiplicative factor converting a time expressed in the key unit into hours.
_TIME_IN_HOURS: dict[str, float] = {
    "s": 1.0 / 3600.0,
    "sec": 1.0 / 3600.0,
    "second": 1.0 / 3600.0,
    "seconds": 1.0 / 3600.0,
    "min": 1.0 / 60.0,
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "h": 1.0,
    "hr": 1.0,
    "hour": 1.0,
    "hours": 1.0,
    "d": 24.0,
    "day": 24.0,
    "days": 24.0,
    "wk": 168.0,
    "week": 168.0,
    "weeks": 168.0,
}

#: SI prefixes, including the two Unicode spellings of micro that appear in clinical text.
_PREFIX: dict[str, float] = {
    "": 1.0,
    "k": 1e3,
    "d": 1e-1,
    "c": 1e-2,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,  # MICRO SIGN
    "μ": 1e-6,  # GREEK SMALL LETTER MU
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}

_CONCENTRATION_RE = re.compile(
    r"^(?P<amount_prefix>[a-zµμ]*)(?P<amount>mol|g)" r"/(?P<volume_prefix>[a-zµμ]*)(?P<volume>L|l)$"
)

_UNIT_SHAPE_RE = re.compile(r"^[A-Za-z0-9µμ%^/*().+-]+$")

#: Molar masses in g/mol, for the few conversions that cross between mass and moles.
MOLAR_MASS: dict[str, float] = {
    "glucose": 180.156,
    "cortisol": 362.46,
    "thyroxine": 776.87,  # T4
    "triiodothyronine": 650.98,  # T3
}


def validate_unit(unit: str) -> str:
    """Check that a unit string has a plausible shape and return it unchanged.

    This is a shape check, not a semantic one: it rejects empty strings and strings with
    whitespace or unexpected characters, so that a typo surfaces at model definition time
    rather than in a plot axis label.

    Parameters
    ----------
    unit : str
        The unit string, for example ``"nmol/L"``, ``"1/h"`` or ``"dimensionless"``.

    Returns
    -------
    str
        The same string.

    Raises
    ------
    UnitError
        If the string is empty or contains unexpected characters.
    """
    if not isinstance(unit, str) or not unit:
        raise UnitError("unit must be a non-empty string")
    if not _UNIT_SHAPE_RE.match(unit):
        raise UnitError(f"unit {unit!r} contains unexpected characters")
    return unit


def convert_time(value: float, src: str, dst: str) -> float:
    """Convert a time or duration between units.

    Parameters
    ----------
    value : float
        The magnitude in ``src`` units.
    src, dst : str
        Time units, for example ``"min"`` and ``"h"``.

    Returns
    -------
    float
        The magnitude in ``dst`` units.

    Raises
    ------
    UnitError
        If either unit is not a recognised time unit.

    Examples
    --------
    >>> convert_time(90.0, "min", "h")
    1.5
    """
    try:
        factor = _TIME_IN_HOURS[src] / _TIME_IN_HOURS[dst]
    except KeyError as exc:  # pragma: no cover - message construction only
        known = ", ".join(sorted(_TIME_IN_HOURS))
        raise UnitError(f"unknown time unit {exc.args[0]!r}; known units: {known}") from exc
    return value * factor


def half_life_to_rate(half_life: float, time_unit: str = "h", rate_unit: str = "h") -> float:
    """Convert an elimination half-life into a first-order rate constant.

    ``k = ln(2) / t_half`` for the one-compartment first-order model.

    Parameters
    ----------
    half_life : float
        Half-life, in ``time_unit``. Must be strictly positive.
    time_unit : str
        Unit the half-life is expressed in.
    rate_unit : str
        Time unit of the returned rate constant, which has units ``1/rate_unit``.

    Returns
    -------
    float
        The first-order rate constant.

    Raises
    ------
    ValueError
        If ``half_life`` is not strictly positive.
    """
    if half_life <= 0:
        raise ValueError(f"half-life must be positive, got {half_life}")
    return math.log(2.0) / convert_time(half_life, time_unit, rate_unit)


def rate_to_half_life(rate: float, rate_unit: str = "h", time_unit: str = "h") -> float:
    """Convert a first-order rate constant into a half-life.

    Inverse of :func:`half_life_to_rate`.

    Parameters
    ----------
    rate : float
        First-order rate constant, in ``1/rate_unit``. Must be strictly positive.
    rate_unit : str
        Time unit of the rate constant.
    time_unit : str
        Unit of the returned half-life.

    Returns
    -------
    float
        The half-life.

    Raises
    ------
    ValueError
        If ``rate`` is not strictly positive.
    """
    if rate <= 0:
        raise ValueError(f"rate constant must be positive, got {rate}")
    return convert_time(math.log(2.0) / rate, rate_unit, time_unit)


def _parse_concentration(unit: str) -> tuple[str, float]:
    """Split a concentration unit into its family and its factor relative to the SI base.

    Parameters
    ----------
    unit : str
        A concentration unit such as ``"nmol/L"`` or ``"mg/dL"``.

    Returns
    -------
    tuple of (str, float)
        The family (``"mol"`` or ``"g"``) and the factor converting a magnitude in this
        unit into ``mol/L`` or ``g/L`` respectively.

    Raises
    ------
    UnitError
        If the string is not a recognised concentration unit.
    """
    match = _CONCENTRATION_RE.match(unit)
    if match is None:
        raise UnitError(f"{unit!r} is not a supported concentration unit (expected e.g. nmol/L)")
    try:
        amount = _PREFIX[match["amount_prefix"]]
        volume = _PREFIX[match["volume_prefix"]]
    except KeyError as exc:
        raise UnitError(f"unknown SI prefix {exc.args[0]!r} in unit {unit!r}") from exc
    return match["amount"], amount / volume


def convert_concentration(
    value: float, src: str, dst: str, *, molar_mass: float | None = None
) -> float:
    """Convert a concentration between units.

    Conversions within the molar family and within the mass family need no extra
    information. Crossing between them requires ``molar_mass`` in g/mol; see
    :data:`MOLAR_MASS` for the values used in this package.

    Parameters
    ----------
    value : float
        The magnitude in ``src`` units.
    src, dst : str
        Concentration units, for example ``"mg/dL"`` and ``"mmol/L"``.
    molar_mass : float, optional
        Molar mass in g/mol, required only when converting between mass and moles.

    Returns
    -------
    float
        The magnitude in ``dst`` units.

    Raises
    ------
    UnitError
        If a unit cannot be parsed, or a mass/molar conversion is requested without a
        molar mass.

    Examples
    --------
    >>> round(convert_concentration(90.0, "mg/dL", "mmol/L", molar_mass=MOLAR_MASS["glucose"]), 3)
    4.996
    """
    src_family, src_factor = _parse_concentration(src)
    dst_family, dst_factor = _parse_concentration(dst)

    in_base = value * src_factor  # mol/L or g/L
    if src_family != dst_family:
        if molar_mass is None or molar_mass <= 0:
            raise UnitError(
                f"converting {src!r} to {dst!r} crosses mass and moles; "
                "pass a positive molar_mass in g/mol"
            )
        # g/L -> mol/L divides by the molar mass; mol/L -> g/L multiplies by it.
        in_base = in_base / molar_mass if src_family == "g" else in_base * molar_mass
    return in_base / dst_factor
