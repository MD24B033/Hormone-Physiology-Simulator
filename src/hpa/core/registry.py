"""Configuration registry.

Hormones, receptors, axes and scenarios live in YAML under ``hpa/config``. This module
loads them, validates them against pydantic schemas and builds model objects from them,
so that adding a hormone or a receptor never requires touching engine code.

Validation failures are re-raised with the file path and the offending field, because a
mistyped key in a YAML file is otherwise one of the least pleasant things to debug.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hpa.core.model import ODEModel
from hpa.models.axes import AXIS_MODELS
from hpa.models.binding import ReceptorBinding, ReceptorBindingParams, occupancy
from hpa.models.effects import EffectModel
from hpa.models.kinetics import HormoneKinetics, HormoneKineticsParams
from hpa.models.receptor_dynamics import ReceptorDynamics, ReceptorDynamicsParams

__all__ = [
    "AxisSpec",
    "ConfigError",
    "HormoneSpec",
    "ReceptorResponseSpec",
    "ReceptorSpec",
    "build_axis",
    "build_hormone",
    "build_receptor",
    "build_receptor_dynamics",
    "config_dir",
    "get_axis",
    "get_effect",
    "get_hormone",
    "get_receptor",
    "load_axes",
    "load_effects",
    "load_hormones",
    "load_receptors",
    "load_yaml",
]


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or fails validation."""


def config_dir() -> Path:
    """Return the directory holding the packaged YAML configuration.

    Returns
    -------
    pathlib.Path
        The ``hpa/config`` directory.
    """
    return Path(__file__).resolve().parent.parent / "config"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary.

    Parameters
    ----------
    path : pathlib.Path
        File to read.

    Returns
    -------
    dict
        The parsed contents.

    Raises
    ------
    ConfigError
        If the file is missing, is not valid YAML, or does not contain a mapping.
    """
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
    return data


class HormoneSpec(BaseModel):
    """A hormone as declared in ``config/hormones.yaml``."""

    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    symbol: str
    unit: str
    time_unit: str = "h"
    kinetics: HormoneKineticsParams
    notes: str = ""
    source: str = ""

    def build(self) -> HormoneKinetics:
        """Build the kinetics model for this hormone.

        Returns
        -------
        HormoneKinetics
            A model initialised at its analytic steady state.
        """
        return HormoneKinetics(
            self.kinetics,
            name=self.key,
            unit=self.unit,
            time_unit=self.time_unit,
        )


class ReceptorResponseSpec(BaseModel):
    """Operational-model response parameters for a receptor."""

    model_config = ConfigDict(extra="forbid")

    emax: float = Field(1.0, gt=0.0)
    ka: float = Field(..., gt=0.0)
    tau: float = Field(..., gt=0.0)
    hill_n: float = Field(1.0, gt=0.0)
    unit: str = "dimensionless"
    source: str = ""


class ReceptorSpec(BaseModel):
    """A receptor as declared in ``config/receptors.yaml``.

    The ``unit`` field is the authority on this receptor's concentration unit. The unit
    strings carried by :class:`~hpa.models.binding.ReceptorBindingParams` are generic
    declarations attached to the class, so they read ``nmol/L`` even for a receptor whose
    ligand is quoted in bioassay units such as mU/L.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    symbol: str
    ligand: str
    unit: str
    time_unit: str = "h"
    binding: ReceptorBindingParams
    response: ReceptorResponseSpec | None = None
    dynamics: dict[str, float] = Field(default_factory=dict)
    notes: str = ""
    source: str = ""

    @property
    def kd(self) -> float:
        """Return the equilibrium dissociation constant.

        Returns
        -------
        float
            ``k_off / k_on``.
        """
        return self.binding.k_off / self.binding.k_on

    def build(self, *, deplete_ligand: bool = False) -> ReceptorBinding:
        """Build the mass-action binding model for this receptor.

        Parameters
        ----------
        deplete_ligand : bool
            Whether binding depletes the free ligand pool.

        Returns
        -------
        ReceptorBinding
            The binding model.
        """
        return ReceptorBinding(
            self.binding,
            name=self.key,
            unit=self.unit,
            time_unit=self.time_unit,
            deplete_ligand=deplete_ligand,
        )

    def build_dynamics(
        self, *, name: str | None = None, prefix_states: bool = True
    ) -> ReceptorDynamics:
        """Build the receptor dynamics model for this receptor.

        Turnover parameters come from the ``dynamics`` block if present and from the
        documented defaults otherwise. Two parameters are derived rather than declared:
        the reference occupancy is the baseline occupancy implied by the binding block,
        and ``k_e`` is solved so that the baseline transducer ratio equals the ``tau``
        in the response block. That keeps the dynamic model consistent with the static
        dose-response curve instead of letting the two drift apart.

        Parameters
        ----------
        name : str, optional
            Name for the model; defaults to the receptor key.
        prefix_states : bool
            Whether state and output names carry the receptor name as a prefix.

        Returns
        -------
        ReceptorDynamics
            The model.

        Raises
        ------
        ConfigError
            If the receptor declares no response block, or the dynamics overrides are
            invalid.
        """
        if self.response is None:
            raise ConfigError(
                f"receptor {self.key!r} has no response block, so no transducer ratio "
                "to calibrate the dynamics against"
            )
        rho_reference = float(occupancy(self.binding.ligand, self.kd))
        if not 0.0 < rho_reference < 1.0:
            raise ConfigError(
                f"receptor {self.key!r}: baseline occupancy {rho_reference:.3g} is not "
                "strictly between 0 and 1; check the ligand concentration"
            )
        try:
            params = ReceptorDynamicsParams(
                kd=self.kd,
                ligand=self.binding.ligand,
                rho_reference=rho_reference,
                emax=self.response.emax,
                hill_n=self.response.hill_n,
                **self.dynamics,
            )
        except ValidationError as exc:
            raise ConfigError(f"receptor {self.key!r}: invalid dynamics block:\n{exc}") from exc

        probe = ReceptorDynamics(
            params,
            name=name or self.key,
            unit=self.unit,
            time_unit=self.time_unit,
            prefix_states=prefix_states,
        )
        surface, _, _, coupling = probe.analytic_steady_state()
        return probe.with_params(k_e=coupling * surface / self.response.tau)


def _load_section(filename: str, section: str, schema: type[BaseModel]) -> dict[str, Any]:
    """Load one keyed section of a configuration file into validated specs.

    Parameters
    ----------
    filename : str
        File name within the configuration directory.
    section : str
        Top-level key holding the mapping of entries.
    schema : type
        The pydantic model each entry is validated against.

    Returns
    -------
    dict
        Entry key to validated spec.

    Raises
    ------
    ConfigError
        If the section is missing or any entry fails validation.
    """
    path = config_dir() / filename
    data = load_yaml(path)
    entries = data.get(section)
    if not isinstance(entries, dict):
        raise ConfigError(f"{path}: expected a '{section}:' mapping at the top level")

    out: dict[str, Any] = {}
    for key, body in entries.items():
        if not isinstance(body, dict):
            raise ConfigError(f"{path}: entry {key!r} must be a mapping")
        try:
            out[key] = schema.model_validate({"key": key, **body})
        except ValidationError as exc:
            raise ConfigError(f"{path}: entry {key!r} failed validation:\n{exc}") from exc
    return out


@lru_cache(maxsize=1)
def load_hormones() -> dict[str, HormoneSpec]:
    """Load every hormone declared in ``config/hormones.yaml``.

    Returns
    -------
    dict of str to HormoneSpec
        Hormone key to spec. Cached.
    """
    return _load_section("hormones.yaml", "hormones", HormoneSpec)


@lru_cache(maxsize=1)
def load_receptors() -> dict[str, ReceptorSpec]:
    """Load every receptor declared in ``config/receptors.yaml``.

    Returns
    -------
    dict of str to ReceptorSpec
        Receptor key to spec. Cached.
    """
    return _load_section("receptors.yaml", "receptors", ReceptorSpec)


class AxisSpec(BaseModel):
    """A feedback axis as declared in ``config/axes/<key>.yaml``.

    Parameter defaults, with their units and sources, live on the axis model's parameter
    class. This spec carries the metadata, the baseline state and any overrides of those
    defaults, so adding a variant of an axis needs no code change.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    model: str
    description: str = ""
    time_unit: str = "h"
    initial_state: dict[str, float] = Field(default_factory=dict)
    parameters: dict[str, float] = Field(default_factory=dict)
    scenario_handles: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    notes: str = ""

    def build(self) -> ODEModel:
        """Build the axis model.

        Returns
        -------
        ODEModel
            The model, with configured parameter overrides and initial state applied.

        Raises
        ------
        ConfigError
            If the ``model`` key is unknown, or an override names a parameter the model
            does not have, or the initial state names a state it does not have.
        """
        try:
            model_class = AXIS_MODELS[self.model]
        except KeyError:
            raise ConfigError(
                f"axis {self.key!r}: unknown model {self.model!r}; "
                f"available: {sorted(AXIS_MODELS)}"
            ) from None
        try:
            params = model_class.PARAMS(**self.parameters)
        except ValidationError as exc:
            raise ConfigError(f"axis {self.key!r}: invalid parameter override:\n{exc}") from exc

        built = model_class(params, initial=self.initial_state or None)
        unknown = set(self.initial_state) - set(built.state_names)
        if unknown:
            raise ConfigError(
                f"axis {self.key!r}: initial_state names unknown state(s) "
                f"{sorted(unknown)}; states are {list(built.state_names)}"
            )
        return built


@lru_cache(maxsize=1)
def load_effects() -> dict[str, EffectModel]:
    """Load every downstream effect declared in ``config/effects.yaml``.

    Returns
    -------
    dict of str to EffectModel
        Effect key to model. Cached.
    """
    return _load_section("effects.yaml", "effects", EffectModel)


def get_effect(key: str) -> EffectModel:
    """Return one effect model.

    Parameters
    ----------
    key : str
        Effect key, for example ``"metabolic_rate"``.

    Returns
    -------
    EffectModel
        The model.

    Raises
    ------
    KeyError
        If no such effect is configured.
    """
    effects = load_effects()
    try:
        return effects[key]
    except KeyError:
        raise KeyError(f"unknown effect {key!r}; configured: {sorted(effects)}") from None


def build_receptor_dynamics(key: str) -> ReceptorDynamics:
    """Build the receptor dynamics model for a configured receptor.

    Parameters
    ----------
    key : str
        Receptor key.

    Returns
    -------
    ReceptorDynamics
        The model.
    """
    return get_receptor(key).build_dynamics()


@lru_cache(maxsize=1)
def load_axes() -> dict[str, AxisSpec]:
    """Load every axis declared under ``config/axes``.

    Each file holds a single ``axis:`` mapping and is keyed by its file name.

    Returns
    -------
    dict of str to AxisSpec
        Axis key to spec. Cached.

    Raises
    ------
    ConfigError
        If a file is malformed or fails validation.
    """
    directory = config_dir() / "axes"
    if not directory.is_dir():
        raise ConfigError(f"axis configuration directory not found: {directory}")

    out: dict[str, AxisSpec] = {}
    for path in sorted(directory.glob("*.yaml")):
        data = load_yaml(path)
        body = data.get("axis")
        if not isinstance(body, dict):
            raise ConfigError(f"{path}: expected an 'axis:' mapping at the top level")
        try:
            out[path.stem] = AxisSpec.model_validate({"key": path.stem, **body})
        except ValidationError as exc:
            raise ConfigError(f"{path}: failed validation:\n{exc}") from exc
    if not out:
        raise ConfigError(f"no axis configuration files found in {directory}")
    return out


def get_axis(key: str) -> AxisSpec:
    """Return one axis specification.

    Parameters
    ----------
    key : str
        Axis key, for example ``"thyroid"``.

    Returns
    -------
    AxisSpec
        Its specification.

    Raises
    ------
    KeyError
        If no such axis is configured.
    """
    axes = load_axes()
    try:
        return axes[key]
    except KeyError:
        raise KeyError(f"unknown axis {key!r}; configured: {sorted(axes)}") from None


def build_axis(key: str) -> ODEModel:
    """Build a configured axis model.

    Parameters
    ----------
    key : str
        Axis key.

    Returns
    -------
    ODEModel
        The model.
    """
    return get_axis(key).build()


def get_hormone(key: str) -> HormoneSpec:
    """Return one hormone specification.

    Parameters
    ----------
    key : str
        Hormone key, for example ``"t4"``.

    Returns
    -------
    HormoneSpec
        Its specification.

    Raises
    ------
    KeyError
        If no such hormone is configured.
    """
    hormones = load_hormones()
    try:
        return hormones[key]
    except KeyError:
        raise KeyError(f"unknown hormone {key!r}; configured: {sorted(hormones)}") from None


def get_receptor(key: str) -> ReceptorSpec:
    """Return one receptor specification.

    Parameters
    ----------
    key : str
        Receptor key, for example ``"gr"``.

    Returns
    -------
    ReceptorSpec
        Its specification.

    Raises
    ------
    KeyError
        If no such receptor is configured.
    """
    receptors = load_receptors()
    try:
        return receptors[key]
    except KeyError:
        raise KeyError(f"unknown receptor {key!r}; configured: {sorted(receptors)}") from None


def build_hormone(key: str) -> HormoneKinetics:
    """Build the kinetics model for a configured hormone.

    Parameters
    ----------
    key : str
        Hormone key.

    Returns
    -------
    HormoneKinetics
        The model.
    """
    return get_hormone(key).build()


def build_receptor(key: str, *, deplete_ligand: bool = False) -> ReceptorBinding:
    """Build the binding model for a configured receptor.

    Parameters
    ----------
    key : str
        Receptor key.
    deplete_ligand : bool
        Whether binding depletes the free ligand pool.

    Returns
    -------
    ReceptorBinding
        The model.
    """
    return get_receptor(key).build(deplete_ligand=deplete_ligand)
