r"""Composing the individual models into one endocrine system.

The axes, receptors and effects are separate models so that each can be read, tested and
reasoned about on its own. To ask what halving thyroid receptor density does to heart
rate, they have to become one system.

How the composition works
-------------------------
:class:`EndocrineSystem` is itself an :class:`~hpa.core.model.ODEModel`. Its state vector
is the concatenation of its components' state vectors, and its right-hand side evaluates
each component's right-hand side on that component's slice. Because it satisfies the same
contract as any other model, the existing steady-state solver, integrator, CSV export and
sensitivity analyses work on the whole system unchanged.

Two details make this work.

**Time units.** The thyroid and adrenal axes are written in hours and the glucose axis in
minutes. The system runs in hours and rescales each component's derivative by the number
of that component's time units per system time unit, so the glucose derivatives are
multiplied by 60.

**Wiring.** A component reads some quantities from upstream rather than from its own
parameters: the glucose axis takes cortisol from the adrenal axis, a receptor takes its
ligand from the hormone that binds it, and the glucose axis takes its insulin transducer
ratio from the insulin receptor, so that receptor downregulation reaches glucose
disposal. Those are declared as wires in ``config/graph.yaml`` and pushed in through
:meth:`~hpa.core.model.ODEModel.set_inputs` on every solver step.

A wire whose source is a **state** can be read straight off the state vector. A wire whose
source is an **output** needs that component's outputs computed first, so those wires
impose an ordering, which is resolved once at construction by a topological sort. A cycle
among output-sourced wires is an algebraic loop and is rejected: breaking it requires a
state variable, which is a modelling decision rather than something to resolve silently.
A cycle through states is fine and expected -- plasma insulin drives the insulin receptor
whose transducer ratio feeds back into glucose disposal, which is a feedback loop in time,
not an algebraic one.

Nodes
-----
A **node** is one observable of the system, named ``component.quantity``: every state,
every derived output, and every effect. Nodes are what the propagation engine reports
percentage changes for and what the Overview page draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from hpa.core.model import ODEModel
from hpa.core.schemas import ParamSet, StateSpec
from hpa.core.units import convert_time
from hpa.models.effects import EffectModel

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Iterable

__all__ = [
    "ComponentSpec",
    "EdgeSpec",
    "EndocrineSystem",
    "SystemSpec",
    "Wire",
    "build_system",
    "load_system_spec",
]

Array = npt.NDArray[np.float64]

ComponentKind = Literal["axis", "receptor", "effect"]


class SystemError(ValueError):
    """Raised when a system cannot be composed from its specification."""


@dataclass(frozen=True)
class Wire:
    """One connection feeding an upstream value into a downstream component's input.

    Attributes
    ----------
    target : str
        Component receiving the value.
    input_name : str
        Name of the input on that component, matching a parameter it reads through
        :meth:`~hpa.core.model.ODEModel.driven`.
    source : str
        Component the value comes from.
    node : str
        Name of the state or output on the source component.
    scale : float
        Multiplier applied in transit, for unit conversion. Plasma insulin is carried in
        pmol/L and the insulin receptor expects nmol/L, so that wire scales by 0.001.
    note : str
        Why the wire exists, shown in the interface.
    """

    target: str
    input_name: str
    source: str
    node: str
    scale: float = 1.0
    note: str = ""


class EdgeSpec(BaseModel):
    """A declared influence between two nodes, for display and path finding."""

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    sign: Literal["+", "-"] = "+"
    label: str = ""


class ComponentSpec(BaseModel):
    """One component of the system as declared in ``config/graph.yaml``."""

    model_config = ConfigDict(extra="forbid")

    key: str
    kind: ComponentKind
    source: str = Field("", description="Registry key; defaults to the component key.")
    inputs: dict[str, str] = Field(
        default_factory=dict,
        description="Input name to 'component.node', optionally suffixed '* factor'.",
    )
    note: str = ""

    def registry_key(self) -> str:
        """Return the configuration key this component is built from.

        Returns
        -------
        str
            ``source`` if given, otherwise the component key.
        """
        return self.source or self.key


class SystemSpec(BaseModel):
    """The whole endocrine graph as declared in ``config/graph.yaml``."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = "Endocrine system"
    description: str = ""
    time_unit: str = "h"
    components: dict[str, ComponentSpec]
    edges: list[EdgeSpec] = Field(default_factory=list)
    notes: str = ""


class _SystemParams(ParamSet):
    """Placeholder parameter set.

    The system holds no parameters of its own: every parameter belongs to a component,
    and is addressed as ``component.parameter``.
    """


def _parse_wire(target: str, input_name: str, reference: str) -> Wire:
    """Parse a wire reference of the form ``component.node`` or ``component.node * 0.001``.

    Parameters
    ----------
    target : str
        Component receiving the value.
    input_name : str
        Input name on that component.
    reference : str
        The reference string from the configuration.

    Returns
    -------
    Wire
        The parsed wire.

    Raises
    ------
    SystemError
        If the reference cannot be parsed.
    """
    body, _, factor = reference.partition("*")
    body = body.strip()
    scale = 1.0
    if factor.strip():
        try:
            scale = float(factor)
        except ValueError:
            raise SystemError(
                f"{target}.{input_name}: cannot read scale factor from {reference!r}"
            ) from None
    if body.count(".") != 1:
        raise SystemError(f"{target}.{input_name}: wire {reference!r} must name 'component.node'")
    source, node = body.split(".")
    return Wire(target=target, input_name=input_name, source=source, node=node, scale=scale)


@dataclass
class _Slot:
    """Where one component's states live in the composite state vector."""

    start: int
    stop: int
    time_factor: float
    state_index: dict[str, int] = field(default_factory=dict)


class EndocrineSystem(ODEModel):
    """Several models composed into one ODE system with wired couplings.

    Parameters
    ----------
    components : dict of str to ODEModel
        The dynamic components, keyed by name.
    effects : dict of str to EffectModel
        Algebraic tissue readouts, keyed by name.
    wires : iterable of Wire
        The couplings between components, and from components to effects.
    edges : list of EdgeSpec
        Declared influences, used for display and path finding.
    time_unit : str
        Time unit the composite runs in.
    display_name : str
        Human-readable name.
    """

    name = "endocrine_system"
    description = "The coupled endocrine system."

    def __init__(
        self,
        components: dict[str, ODEModel],
        effects: dict[str, EffectModel] | None = None,
        wires: Iterable[Wire] = (),
        edges: list[EdgeSpec] | None = None,
        *,
        time_unit: str = "h",
        display_name: str = "Endocrine system",
    ) -> None:
        self.params = _SystemParams()
        self.components = dict(components)
        self.effects = dict(effects or {})
        self.wires = list(wires)
        self.edges = list(edges or [])
        self.time_unit = time_unit
        self.display_name = display_name

        self._validate_wires()
        self._slots = self._build_slots()
        self._states = self._build_states()
        self._state_wires = [w for w in self.wires if self._is_state_wire(w)]
        self._output_wires = [w for w in self.wires if not self._is_state_wire(w)]
        self._order = self._resolve_order()

    # ------------------------------------------------------------------ setup

    def _validate_wires(self) -> None:
        """Check that every wire names a real component and a real node.

        Raises
        ------
        SystemError
            Naming the offending wire.
        """
        for wire in self.wires:
            if wire.target not in self.components and wire.target not in self.effects:
                raise SystemError(f"wire targets unknown component {wire.target!r}")
            if wire.source not in self.components:
                raise SystemError(
                    f"{wire.target}.{wire.input_name}: unknown source component "
                    f"{wire.source!r}; components are {sorted(self.components)}"
                )
            available = self._component_nodes(wire.source)
            if wire.node not in available:
                raise SystemError(
                    f"{wire.target}.{wire.input_name}: component {wire.source!r} has no "
                    f"node {wire.node!r}; available: {sorted(available)}"
                )

    def _component_nodes(self, key: str) -> set[str]:
        """Return the state and output names a component exposes.

        Parameters
        ----------
        key : str
            Component key.

        Returns
        -------
        set of str
            Node names.
        """
        component = self.components[key]
        probe = component.outputs(0.0, component.initial_state())
        return set(component.state_names) | set(probe)

    def _is_state_wire(self, wire: Wire) -> bool:
        """Return whether a wire reads a state rather than a derived output.

        Parameters
        ----------
        wire : Wire
            The wire.

        Returns
        -------
        bool
            True if the source node is a state.
        """
        return wire.node in self.components[wire.source].state_names

    def _build_slots(self) -> dict[str, _Slot]:
        """Lay out the composite state vector.

        Returns
        -------
        dict of str to _Slot
            Component key to its slice, time factor and state index.
        """
        slots: dict[str, _Slot] = {}
        cursor = 0
        for key, component in self.components.items():
            width = component.n_states
            # How many of the component's time units fit in one system time unit.
            factor = convert_time(1.0, self.time_unit, component.time_unit)
            slots[key] = _Slot(
                start=cursor,
                stop=cursor + width,
                time_factor=factor,
                state_index={name: i for i, name in enumerate(component.state_names)},
            )
            cursor += width
        return slots

    def _build_states(self) -> tuple[StateSpec, ...]:
        """Return the composite state specification with namespaced names.

        Returns
        -------
        tuple of StateSpec
            One entry per component state, named ``component.state``.
        """
        specs: list[StateSpec] = []
        for key, component in self.components.items():
            for spec in component.states:
                specs.append(spec.model_copy(update={"name": f"{key}.{spec.name}"}))
        return tuple(specs)

    def _resolve_order(self) -> list[str]:
        """Return the order in which component outputs must be computed.

        Only wires that read an output impose an ordering; wires that read a state can
        be satisfied directly from the state vector.

        Returns
        -------
        list of str
            Component keys in a valid evaluation order.

        Raises
        ------
        SystemError
            If the output-sourced wires form an algebraic loop.
        """
        graph = nx.DiGraph()
        graph.add_nodes_from(self.components)
        for wire in self._output_wires:
            if wire.target in self.components:
                graph.add_edge(wire.source, wire.target)
        try:
            return list(nx.topological_sort(graph))
        except nx.NetworkXUnfeasible:
            cycle = nx.find_cycle(graph)
            raise SystemError(
                "the wiring contains an algebraic loop: "
                + " -> ".join(a for a, _, *_ in cycle)
                + ". Break it by wiring from a state rather than a derived output."
            ) from None

    # ------------------------------------------------------------------ contract

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """Return the composite state specification.

        Returns
        -------
        tuple of StateSpec
            One entry per component state.
        """
        return self._states

    def slice_for(self, key: str) -> slice:
        """Return the slice of the composite state vector belonging to a component.

        Parameters
        ----------
        key : str
            Component key.

        Returns
        -------
        slice
            Its slice.

        Raises
        ------
        KeyError
            If there is no such component.
        """
        try:
            slot = self._slots[key]
        except KeyError:
            raise KeyError(
                f"unknown component {key!r}; components are {sorted(self.components)}"
            ) from None
        return slice(slot.start, slot.stop)

    def _local_time(self, t: float, key: str) -> float:
        """Convert system time into a component's own time unit.

        Parameters
        ----------
        t : float
            Time in system units.
        key : str
            Component key.

        Returns
        -------
        float
            Time in the component's units.
        """
        return t * self._slots[key].time_factor

    def _apply_inputs(self, t: float, y: Array) -> dict[str, dict[str, Array]]:
        """Push every wired value into its destination and return the output cache.

        Parameters
        ----------
        t : float
            Time in system units.
        y : numpy.ndarray
            Composite state vector.

        Returns
        -------
        dict
            Component key to its computed outputs, for the components that needed them.
        """
        for wire in self._state_wires:
            slot = self._slots[wire.source]
            value = float(y[slot.start + slot.state_index[wire.node]]) * wire.scale
            if wire.target in self.components:
                self.components[wire.target].set_inputs(**{wire.input_name: value})

        cache: dict[str, dict[str, Array]] = {}
        needed = {w.source for w in self._output_wires}
        for key in self._order:
            if key not in needed:
                continue
            component = self.components[key]
            cache[key] = component.outputs(self._local_time(t, key), y[self.slice_for(key)])
            for wire in self._output_wires:
                if wire.source != key or wire.target not in self.components:
                    continue
                value = float(np.asarray(cache[key][wire.node], dtype=float)) * wire.scale
                self.components[wire.target].set_inputs(**{wire.input_name: value})
        return cache

    def rhs(self, t: float, y: Array) -> Array:
        """Return the composite derivative.

        Parameters
        ----------
        t : float
            Time in system units.
        y : numpy.ndarray
            Composite state vector.

        Returns
        -------
        numpy.ndarray
            ``dy/dt`` in system time units.
        """
        self._apply_inputs(t, y)
        derivative = np.empty_like(np.asarray(y, dtype=float))
        for key, component in self.components.items():
            slot = self._slots[key]
            local = component.rhs(self._local_time(t, key), y[slot.start : slot.stop])
            # Convert the component's per-its-own-time derivative into per-system-time.
            derivative[slot.start : slot.stop] = np.asarray(local, dtype=float) * slot.time_factor
        return derivative

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return every component output and every effect, namespaced.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time or times in system units.
        y : numpy.ndarray
            Composite state vector, or a stack of them.

        Returns
        -------
        dict of str to numpy.ndarray
            Node name to value.
        """
        states = np.asarray(y, dtype=float)
        times = np.asarray(t, dtype=float)
        if states.ndim == 1:
            return self._outputs_at(float(times), states)

        columns = [self._outputs_at(float(times[i]), states[:, i]) for i in range(states.shape[1])]
        return {
            name: np.array([column[name] for column in columns], dtype=float) for name in columns[0]
        }

    def _outputs_at(self, t: float, y: Array) -> dict[str, Array]:
        """Return every output and effect at a single time point.

        Parameters
        ----------
        t : float
            Time in system units.
        y : numpy.ndarray
            Composite state vector.

        Returns
        -------
        dict of str to numpy.ndarray
            Node name to scalar value.
        """
        cache = self._apply_inputs(t, y)
        result: dict[str, Array] = {}
        for key, component in self.components.items():
            computed = cache.get(key)
            if computed is None:
                computed = component.outputs(self._local_time(t, key), y[self.slice_for(key)])
            for node, value in computed.items():
                result[f"{key}.{node}"] = np.asarray(float(np.asarray(value)), dtype=float)

        for key, effect in self.effects.items():
            source, _, node = effect.driver.partition(".")
            activation = self._lookup(source, node, y, result)
            result[f"{key}.value"] = np.asarray(float(effect.evaluate(activation)), dtype=float)
        return result

    def _lookup(self, component: str, node: str, y: Array, computed: dict[str, Array]) -> float:
        """Return the value of one node, from the state vector or the computed outputs.

        Parameters
        ----------
        component : str
            Component key.
        node : str
            State or output name.
        y : numpy.ndarray
            Composite state vector.
        computed : dict
            Outputs already computed, keyed by namespaced name.

        Returns
        -------
        float
            The node value.

        Raises
        ------
        SystemError
            If the node cannot be found.
        """
        slot = self._slots.get(component)
        if slot is not None and node in slot.state_index:
            return float(y[slot.start + slot.state_index[node]])
        key = f"{component}.{node}"
        if key in computed:
            return float(np.asarray(computed[key]))
        raise SystemError(f"no node {key!r} in the system")

    def output_units(self) -> dict[str, str]:
        """Return the unit of every output node.

        Returns
        -------
        dict of str to str
            Node name to unit.
        """
        units: dict[str, str] = {}
        for key, component in self.components.items():
            for node, unit in component.output_units().items():
                units[f"{key}.{node}"] = unit
        for key, effect in self.effects.items():
            units[f"{key}.value"] = effect.unit
        return units

    # ------------------------------------------------------------------ nodes

    def node_names(self) -> list[str]:
        """Return every node in the system, states first.

        Returns
        -------
        list of str
            Namespaced node names.
        """
        probe = self._outputs_at(0.0, self.initial_state())
        return list(self.state_names) + list(probe)

    def node_units(self) -> dict[str, str]:
        """Return the unit of every node.

        Returns
        -------
        dict of str to str
            Node name to unit.
        """
        units = {spec.name: spec.unit for spec in self.states}
        units.update(self.output_units())
        return units

    def node_values(self, y: Array, t: float = 0.0) -> dict[str, float]:
        """Return every node's value for a given composite state.

        Parameters
        ----------
        y : numpy.ndarray
            Composite state vector.
        t : float
            Time in system units.

        Returns
        -------
        dict of str to float
            Node name to value.
        """
        values = dict(zip(self.state_names, (float(v) for v in y), strict=True))
        for node, value in self._outputs_at(t, np.asarray(y, dtype=float)).items():
            values[node] = float(np.asarray(value))
        return values

    def parameter_names(self) -> list[str]:
        """Return every parameter in the system, as ``component.parameter``.

        Returns
        -------
        list of str
            Fully qualified parameter names.
        """
        names: list[str] = []
        for key, component in self.components.items():
            names.extend(f"{key}.{name}" for name in component.params.metas())
        return names

    def adjustable_parameters(self) -> list[str]:
        """Exclude defaults overridden by live inputs in the coupled model."""
        driven = {f"{w.target}.{w.input_name}" for w in self.wires}
        return [name for name in self.parameter_names() if name not in driven]

    def parameter_meta(self, qualified: str) -> Any:
        """Return the metadata of one parameter.

        Parameters
        ----------
        qualified : str
            ``component.parameter``.

        Returns
        -------
        ParamMeta
            Its metadata.

        Raises
        ------
        KeyError
            If the component or parameter is unknown.
        """
        component, _, name = qualified.partition(".")
        if component not in self.components:
            raise KeyError(
                f"unknown component {component!r} in {qualified!r}; "
                f"components are {sorted(self.components)}"
            )
        return self.components[component].params.meta(name)

    def with_parameters(self, overrides: dict[str, float]) -> EndocrineSystem:
        """Return a copy of the system with parameters changed.

        Parameters
        ----------
        overrides : dict of str to float
            ``component.parameter`` to absolute value.

        Returns
        -------
        EndocrineSystem
            A new system; the original is untouched.

        Raises
        ------
        KeyError
            If a name does not resolve to a component parameter.
        """
        grouped: dict[str, dict[str, float]] = {}
        for qualified, value in overrides.items():
            component, _, name = qualified.partition(".")
            if component not in self.components:
                raise KeyError(
                    f"unknown component {component!r} in {qualified!r}; "
                    f"components are {sorted(self.components)}"
                )
            grouped.setdefault(component, {})[name] = value

        rebuilt = {
            key: component.with_params(**grouped.get(key, {}))
            for key, component in self.components.items()
        }
        return EndocrineSystem(
            rebuilt,
            effects=self.effects,
            wires=self.wires,
            edges=self.edges,
            time_unit=self.time_unit,
            display_name=self.display_name,
        )

    # ------------------------------------------------------------------ graph

    def graph(self) -> nx.DiGraph:
        """Return the influence graph for display and path finding.

        Nodes carry their component, unit and kind; edges carry a sign and a label. The
        graph includes the declared edges from the configuration and one edge per wire.

        Returns
        -------
        networkx.DiGraph
            The graph.
        """
        graph = nx.DiGraph()
        units = self.node_units()
        for name in self.node_names():
            component = name.split(".", 1)[0]
            kind = "effect" if component in self.effects else "component"
            graph.add_node(
                name,
                component=component,
                unit=units.get(name, ""),
                kind=kind,
                label=name.split(".", 1)[1],
            )
        for edge in self.edges:
            if graph.has_node(edge.source) and graph.has_node(edge.target):
                graph.add_edge(edge.source, edge.target, sign=edge.sign, label=edge.label)
        for wire in self.wires:
            source = f"{wire.source}.{wire.node}"
            target_node = self._wire_target_node(wire)
            if graph.has_node(source) and graph.has_node(target_node):
                graph.add_edge(source, target_node, sign="+", label=wire.note or wire.input_name)
        return graph

    def _wire_target_node(self, wire: Wire) -> str:
        """Return the node a wire should point at in the display graph.

        Parameters
        ----------
        wire : Wire
            The wire.

        Returns
        -------
        str
            A node name belonging to the wire's target component.
        """
        if wire.target in self.effects:
            return f"{wire.target}.value"
        component = self.components[wire.target]
        return f"{wire.target}.{component.state_names[0]}"

    def latex(self) -> list[str]:
        """Return the equations of every component, in order.

        Returns
        -------
        list of str
            LaTeX strings, each prefixed with a comment naming its component.
        """
        equations: list[str] = []
        for key, component in self.components.items():
            equations.extend(f"\\text{{{key}}}:\\quad {eq}" for eq in component.latex())
        for key, effect in self.effects.items():
            equations.append(f"\\text{{{key}}}:\\quad {effect.latex()}")
        return equations


def load_system_spec() -> SystemSpec:
    """Load the endocrine graph specification from ``config/graph.yaml``.

    Returns
    -------
    SystemSpec
        The validated specification.

    Raises
    ------
    ConfigError
        If the file is missing or malformed.
    """
    from pydantic import ValidationError

    from hpa.core.registry import ConfigError, config_dir, load_yaml

    path = config_dir() / "graph.yaml"
    data = load_yaml(path)
    body = data.get("system")
    if not isinstance(body, dict):
        raise ConfigError(f"{path}: expected a 'system:' mapping at the top level")
    components = body.get("components")
    if isinstance(components, dict):
        body = {
            **body,
            "components": {key: {"key": key, **value} for key, value in components.items()},
        }
    try:
        return SystemSpec.model_validate(body)
    except ValidationError as exc:
        raise ConfigError(f"{path}: failed validation:\n{exc}") from exc


def build_system(spec: SystemSpec | None = None) -> EndocrineSystem:
    """Build the endocrine system from configuration.

    Parameters
    ----------
    spec : SystemSpec, optional
        The specification; loaded from ``config/graph.yaml`` if omitted.

    Returns
    -------
    EndocrineSystem
        The composed system.

    Raises
    ------
    SystemError
        If a component cannot be built or the wiring is inconsistent.
    """
    from hpa.core.registry import build_axis, get_effect, get_receptor

    spec = spec or load_system_spec()
    components: dict[str, ODEModel] = {}
    effects: dict[str, EffectModel] = {}
    wires: list[Wire] = []

    for key, component in spec.components.items():
        if component.kind == "axis":
            components[key] = build_axis(component.registry_key())
        elif component.kind == "receptor":
            components[key] = get_receptor(component.registry_key()).build_dynamics(
                name=key, prefix_states=False
            )
        elif component.kind == "effect":
            effects[key] = get_effect(component.registry_key())
        else:  # pragma: no cover - pydantic restricts the literal
            raise SystemError(f"component {key!r} has unknown kind {component.kind!r}")

        for input_name, reference in component.inputs.items():
            wires.append(_parse_wire(key, input_name, reference))

    # An effect's driver is declared on the effect itself, so the wire is derived from
    # it rather than repeated in the graph configuration.
    for key, effect in effects.items():
        wires.append(_parse_wire(key, "activation", effect.driver))

    return EndocrineSystem(
        components,
        effects=effects,
        wires=wires,
        edges=spec.edges,
        time_unit=spec.time_unit,
        display_name=spec.display_name,
    )
