"""Parameter schemas.

Every model parameter carries a value, a unit, plausible bounds, a description and a
source. The bounds are the single source of truth for three things that would otherwise
drift apart: the Streamlit slider ranges, the SALib problem definition used for global
sensitivity analysis, and the sweep ranges.

Parameters are stored as plain ``float`` fields on a pydantic model so that a right-hand
side can write ``p.k_el`` rather than ``p.k_el.value``; the metadata lives in the field's
``json_schema_extra`` and is read back through :meth:`ParamSet.meta`.
"""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from hpa.core.units import validate_unit

__all__ = ["ParamMeta", "ParamSet", "StateSpec", "param"]


class ParamMeta(BaseModel):
    """Metadata attached to a single model parameter."""

    model_config = ConfigDict(frozen=True)

    name: str
    unit: str
    bounds: tuple[float, float] | None = None
    description: str = ""
    source: str = ""
    log_scale: bool = False

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, value: str) -> str:
        """Validate the shape of the unit string."""
        return validate_unit(value)

    @field_validator("bounds")
    @classmethod
    def _check_bounds(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        """Ensure the lower bound is strictly below the upper bound."""
        if value is not None and not value[0] < value[1]:
            raise ValueError(f"bounds must satisfy low < high, got {value}")
        return value

    def sweep_values(self, n: int = 25) -> np.ndarray:
        """Return ``n`` values spanning the parameter bounds.

        Spacing is logarithmic when ``log_scale`` is set, which suits dissociation
        constants and rate constants that span orders of magnitude.

        Parameters
        ----------
        n : int
            Number of points.

        Returns
        -------
        numpy.ndarray
            The sweep values, ascending.

        Raises
        ------
        ValueError
            If the parameter has no bounds, or log spacing is requested across zero.
        """
        if self.bounds is None:
            raise ValueError(f"parameter {self.name!r} has no bounds to sweep over")
        low, high = self.bounds
        if self.log_scale:
            if low <= 0:
                raise ValueError(f"log sweep of {self.name!r} needs a positive lower bound")
            return np.logspace(np.log10(low), np.log10(high), n)
        return np.linspace(low, high, n)


def param(
    default: float,
    *,
    unit: str,
    bounds: tuple[float, float] | None = None,
    description: str = "",
    source: str = "",
    log_scale: bool = False,
    **field_kwargs: Any,
) -> Any:
    """Declare a model parameter field with units, bounds and provenance.

    Parameters
    ----------
    default : float
        The literature-plausible default value.
    unit : str
        Unit of the value, for example ``"1/h"`` or ``"nmol/L"``.
    bounds : tuple of float, optional
        Plausible ``(low, high)`` range, used for sliders, sweeps and Sobol sampling.
    description : str
        One line describing what the parameter does.
    source : str
        Literature citation or the reasoning behind the default.
    log_scale : bool
        Whether the parameter is naturally explored on a log scale.
    **field_kwargs
        Passed through to :func:`pydantic.Field`, for example ``gt=0``.

    Returns
    -------
    Any
        A :func:`pydantic.Field` carrying the metadata.
    """
    return Field(
        default,
        description=description,
        json_schema_extra={
            "unit": unit,
            "bounds": list(bounds) if bounds is not None else None,
            "source": source,
            "log_scale": log_scale,
        },
        **field_kwargs,
    )


class ParamSet(BaseModel):
    """Base class for a model's parameter object.

    Subclasses declare float fields with :func:`param`. Instances are immutable in
    practice: :meth:`overridden` and :meth:`scaled` return modified copies, which is what
    the perturbation engine and the sensitivity analyses need.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @field_validator("*")
    @classmethod
    def _finite(cls, value: Any) -> Any:
        """Reject NaN and infinite parameter values."""
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("parameter values must be finite")
        return value

    @classmethod
    def metas(cls) -> dict[str, ParamMeta]:
        """Return the metadata for every parameter, keyed by name.

        Returns
        -------
        dict of str to ParamMeta
            Metadata in field declaration order.
        """
        out: dict[str, ParamMeta] = {}
        for name, field in cls.model_fields.items():
            extra = field.json_schema_extra or {}
            if not isinstance(extra, dict) or "unit" not in extra:
                continue
            bounds = extra.get("bounds")
            out[name] = ParamMeta(
                name=name,
                unit=str(extra["unit"]),
                bounds=tuple(bounds) if bounds is not None else None,  # type: ignore[arg-type]
                description=field.description or "",
                source=str(extra.get("source", "")),
                log_scale=bool(extra.get("log_scale", False)),
            )
        return out

    @classmethod
    def meta(cls, name: str) -> ParamMeta:
        """Return the metadata for one parameter.

        Parameters
        ----------
        name : str
            Parameter name.

        Returns
        -------
        ParamMeta
            Its metadata.

        Raises
        ------
        KeyError
            If the parameter is not declared on this class.
        """
        try:
            return cls.metas()[name]
        except KeyError:
            raise KeyError(f"{cls.__name__} has no parameter {name!r}") from None

    def values(self) -> dict[str, float]:
        """Return the parameter values as a plain dictionary.

        Returns
        -------
        dict of str to float
            Name to value.
        """
        return {name: getattr(self, name) for name in self.metas()}

    def overridden(self, **absolute: float) -> Self:
        """Return a copy with parameters replaced by absolute values.

        Parameters
        ----------
        **absolute
            Parameter name to new value.

        Returns
        -------
        ParamSet
            A validated copy.

        Raises
        ------
        KeyError
            If a name is not a declared parameter.
        """
        self._check_names(absolute)
        return type(self).model_validate({**self.model_dump(), **absolute})

    def scaled(self, **multipliers: float) -> Self:
        """Return a copy with parameters multiplied by the given factors.

        This is how perturbations are usually expressed: ``scaled(r_total=0.5)`` halves
        receptor density.

        Parameters
        ----------
        **multipliers
            Parameter name to multiplicative factor.

        Returns
        -------
        ParamSet
            A validated copy.

        Raises
        ------
        KeyError
            If a name is not a declared parameter.
        """
        self._check_names(multipliers)
        return self.overridden(**{k: getattr(self, k) * v for k, v in multipliers.items()})

    def out_of_bounds(self) -> dict[str, tuple[float, tuple[float, float]]]:
        """Report parameters whose value falls outside their declared bounds.

        Values outside the bounds are allowed -- a sweep may legitimately run past the
        plausible range -- but the UI flags them.

        Returns
        -------
        dict
            Parameter name to ``(value, bounds)`` for each violation.
        """
        bad: dict[str, tuple[float, tuple[float, float]]] = {}
        for name, meta in self.metas().items():
            if meta.bounds is None:
                continue
            value = getattr(self, name)
            if not meta.bounds[0] <= value <= meta.bounds[1]:
                bad[name] = (value, meta.bounds)
        return bad

    def salib_problem(self, names: list[str] | None = None) -> dict[str, Any]:
        """Build a SALib problem definition from the declared bounds.

        Parameters
        ----------
        names : list of str, optional
            Parameters to include; defaults to every parameter that has bounds.

        Returns
        -------
        dict
            A dictionary with ``num_vars``, ``names`` and ``bounds`` keys.

        Raises
        ------
        ValueError
            If a requested parameter has no bounds.
        """
        metas = self.metas()
        chosen = names if names is not None else [n for n, m in metas.items() if m.bounds]
        self._check_names(dict.fromkeys(chosen, 0.0))
        bounds = []
        for name in chosen:
            meta = metas[name]
            if meta.bounds is None:
                raise ValueError(f"parameter {name!r} has no bounds and cannot be sampled")
            bounds.append(list(meta.bounds))
        return {"num_vars": len(chosen), "names": list(chosen), "bounds": bounds}

    def _check_names(self, mapping: dict[str, float]) -> None:
        """Raise if any key is not a declared parameter.

        Parameters
        ----------
        mapping : dict
            Candidate parameter names.

        Raises
        ------
        KeyError
            Naming the unknown parameter and listing the valid ones.
        """
        known = set(self.metas())
        unknown = set(mapping) - known
        if unknown:
            raise KeyError(
                f"unknown parameter(s) {sorted(unknown)} for {type(self).__name__}; "
                f"valid names: {sorted(known)}"
            )


class StateSpec(BaseModel):
    """Description of one entry in a model's state vector."""

    model_config = ConfigDict(frozen=True)

    name: str
    unit: str
    initial: float
    description: str = ""
    non_negative: bool = True
    latex: str = ""

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, value: str) -> str:
        """Validate the shape of the unit string."""
        return validate_unit(value)
