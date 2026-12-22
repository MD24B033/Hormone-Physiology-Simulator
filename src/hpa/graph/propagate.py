r"""Propagating a perturbation through the endocrine graph.

The question this module answers is the one the whole package is built around: change
one endocrine parameter, and what happens everywhere else?

The procedure is:

1. solve the baseline steady state of the coupled system;
2. apply the perturbation -- a set of parameter overrides, given as multipliers or as
   absolute values -- and solve the perturbed steady state;
3. report, for every node, the baseline value, the perturbed value and the percentage
   change between them;
4. integrate from the baseline steady state under the perturbed parameters to get the
   time course, and report how long each node takes to settle;
5. rank the nodes by the size of the change, and find the paths through the declared
   graph from the perturbed component to each affected node, so the route can be drawn.

Percentage change is undefined for a node whose baseline is zero, and misleading for one
whose baseline is merely tiny. Such nodes are reported with a ``NaN`` percentage and a
flag rather than a large meaningless number; the absolute change is always reported.

Settling time is the first time after which a trajectory stays within a tolerance band
of its new steady value for the rest of the simulation. A node that has not settled by
the end of the horizon is reported as not settled rather than given the horizon as its
answer, because the two mean quite different things.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import networkx as nx
import numpy as np
import pandas as pd

from hpa.core.solve import Solution, simulate
from hpa.core.steady_state import SteadyStateResult

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = ["NodeChange", "Perturbation", "PropagationResult", "propagate"]

#: Nodes whose baseline magnitude is below this fraction of the largest baseline in the
#: system are treated as effectively zero for percentage change.
RELATIVE_ZERO = 1e-12


@dataclass(frozen=True)
class Perturbation:
    """A change to one parameter of one component.

    Attributes
    ----------
    component : str
        Component key, for example ``"tr"``.
    parameter : str
        Parameter name on that component, for example ``"k_syn"``.
    multiplier : float, optional
        Factor applied to the current value. Mutually exclusive with ``value``.
    value : float, optional
        Absolute replacement value. Mutually exclusive with ``multiplier``.
    label : str
        Human-readable description, shown in the interface.
    """

    component: str
    parameter: str
    multiplier: float | None = None
    value: float | None = None
    label: str = ""

    def __post_init__(self) -> None:
        """Check that exactly one of multiplier and value was given.

        Raises
        ------
        ValueError
            If both or neither were given.
        """
        if (self.multiplier is None) == (self.value is None):
            raise ValueError(
                f"{self.qualified}: give exactly one of multiplier or value, "
                f"got multiplier={self.multiplier!r}, value={self.value!r}"
            )

    @property
    def qualified(self) -> str:
        """Return the fully qualified parameter name.

        Returns
        -------
        str
            ``component.parameter``.
        """
        return f"{self.component}.{self.parameter}"

    def describe(self) -> str:
        """Return a one-line description of the perturbation.

        Returns
        -------
        str
            The label if one was given, otherwise a generated description.
        """
        if self.label:
            return self.label
        if self.multiplier is not None:
            return f"{self.qualified} x{self.multiplier:g}"
        return f"{self.qualified} = {self.value:g}"

    def resolve(self, system: EndocrineSystem) -> float:
        """Return the absolute value this perturbation sets.

        Parameters
        ----------
        system : EndocrineSystem
            The system the perturbation applies to.

        Returns
        -------
        float
            The new parameter value.

        Raises
        ------
        KeyError
            If the component or parameter does not exist.
        """
        if self.value is not None:
            return self.value
        if self.component not in system.components:
            raise KeyError(
                f"unknown component {self.component!r}; "
                f"components are {sorted(system.components)}"
            )
        params = system.components[self.component].params
        if self.parameter not in params.metas():
            raise KeyError(
                f"component {self.component!r} has no parameter {self.parameter!r}; "
                f"valid names: {sorted(params.metas())}"
            )
        return float(getattr(params, self.parameter)) * float(self.multiplier)


@dataclass(frozen=True)
class NodeChange:
    """How one node responded to a perturbation.

    Attributes
    ----------
    node : str
        Node name.
    unit : str
        Its unit.
    baseline : float
        Steady-state value before the perturbation.
    perturbed : float
        Steady-state value after it.
    absolute_change : float
        ``perturbed - baseline``.
    percent_change : float
        ``100 (perturbed - baseline) / baseline``, or ``NaN`` where the baseline is
        effectively zero.
    settling_time : float
        Time for the node to settle into its tolerance band, or ``NaN`` if it had not
        settled by the end of the horizon.
    settled : bool
        Whether the node settled within the horizon.
    """

    node: str
    unit: str
    baseline: float
    perturbed: float
    absolute_change: float
    percent_change: float
    settling_time: float = float("nan")
    settled: bool = True


@dataclass
class PropagationResult:
    """The outcome of propagating a perturbation through the system.

    Attributes
    ----------
    perturbations : list of Perturbation
        What was changed.
    changes : list of NodeChange
        One entry per node, ranked by the size of the percentage change.
    baseline : SteadyStateResult
        The unperturbed steady state.
    perturbed : SteadyStateResult
        The perturbed steady state.
    trajectory : Solution or None
        The time course from the baseline state under the perturbed parameters.
    system : EndocrineSystem
        The system this was run on.
    """

    perturbations: list[Perturbation]
    changes: list[NodeChange]
    baseline: SteadyStateResult
    perturbed: SteadyStateResult
    system: EndocrineSystem
    trajectory: Solution | None = None
    _frame: pd.DataFrame | None = field(default=None, repr=False)

    def describe(self) -> str:
        """Return a one-line description of what was perturbed.

        Returns
        -------
        str
            The perturbations, comma separated.
        """
        return ", ".join(p.describe() for p in self.perturbations)

    def to_frame(self, *, min_percent: float = 0.0) -> pd.DataFrame:
        """Return the ranked table of changes.

        Parameters
        ----------
        min_percent : float
            Drop nodes whose absolute percentage change is below this, which is how the
            interface hides the long tail of nodes that barely moved. Nodes with an
            undefined percentage change are always kept.

        Returns
        -------
        pandas.DataFrame
            Columns: node, unit, baseline, perturbed, absolute change, % change,
            settling time, settled.
        """
        if self._frame is None:
            self._frame = pd.DataFrame(
                [
                    {
                        "node": c.node,
                        "unit": c.unit,
                        "baseline": c.baseline,
                        "perturbed": c.perturbed,
                        "absolute_change": c.absolute_change,
                        "percent_change": c.percent_change,
                        "settling_time": c.settling_time,
                        "settled": c.settled,
                    }
                    for c in self.changes
                ]
            )
        frame = self._frame
        if min_percent > 0.0:
            keep = frame["percent_change"].abs() >= min_percent
            frame = frame[keep | frame["percent_change"].isna()]
        return frame.reset_index(drop=True)

    def top(self, n: int = 10) -> pd.DataFrame:
        """Return the ``n`` most strongly affected nodes.

        Parameters
        ----------
        n : int
            How many rows to return.

        Returns
        -------
        pandas.DataFrame
            The head of the ranked table.
        """
        return self.to_frame().head(n)

    def change_for(self, node: str) -> NodeChange:
        """Return the change recorded for one node.

        Parameters
        ----------
        node : str
            Node name.

        Returns
        -------
        NodeChange
            Its entry.

        Raises
        ------
        KeyError
            If the node is not in the system.
        """
        for change in self.changes:
            if change.node == node:
                return change
        raise KeyError(f"no node {node!r} in this result")

    def paths_to(self, node: str, *, cutoff: int = 6) -> list[list[str]]:
        """Return the routes through the graph from the perturbed components to a node.

        Parameters
        ----------
        node : str
            Destination node.
        cutoff : int
            Longest path to consider, in edges.

        Returns
        -------
        list of list of str
            Each path as a list of node names, shortest first. Empty if the graph has
            no route, which happens when the influence runs through a coupling that is
            not drawn as an edge.
        """
        graph = self.system.graph()
        if node not in graph:
            raise KeyError(f"no node {node!r} in the graph")
        paths: list[list[str]] = []
        for start in self._source_nodes(graph):
            if start == node:
                continue
            paths.extend(nx.all_simple_paths(graph, start, node, cutoff=cutoff))
        return sorted(paths, key=len)

    def _source_nodes(self, graph: nx.DiGraph) -> list[str]:
        """Return the graph nodes belonging to the perturbed components.

        Parameters
        ----------
        graph : networkx.DiGraph
            The influence graph.

        Returns
        -------
        list of str
            Node names in the perturbed components.
        """
        components = {p.component for p in self.perturbations}
        return [n for n, data in graph.nodes(data=True) if data.get("component") in components]

    def highlighted_edges(self, node: str, *, cutoff: int = 6) -> set[tuple[str, str]]:
        """Return the edges on any route from the perturbation to a node.

        Parameters
        ----------
        node : str
            Destination node.
        cutoff : int
            Longest path to consider.

        Returns
        -------
        set of tuple of str
            Edges to highlight when drawing the graph.
        """
        edges: set[tuple[str, str]] = set()
        for path in self.paths_to(node, cutoff=cutoff):
            edges.update(zip(path, path[1:], strict=False))
        return edges


def _percent_change(baseline: float, perturbed: float, scale: float) -> float:
    """Return the percentage change, or NaN when the baseline is effectively zero.

    Parameters
    ----------
    baseline : float
        Baseline value.
    perturbed : float
        Perturbed value.
    scale : float
        Typical magnitude in the system, used to decide what counts as zero.

    Returns
    -------
    float
        The percentage change, or ``NaN``.
    """
    if abs(baseline) <= RELATIVE_ZERO * max(scale, 1.0):
        return float("nan")
    return 100.0 * (perturbed - baseline) / baseline


def _settling_times(
    system: EndocrineSystem,
    trajectory: Solution,
    final_values: dict[str, float],
    baseline_values: dict[str, float],
    tolerance: float,
) -> dict[str, tuple[float, bool]]:
    """Return, per node, the time after which it stays inside its tolerance band.

    Parameters
    ----------
    system : EndocrineSystem
        The system, for node bookkeeping.
    trajectory : Solution
        The time course under the perturbed parameters.
    final_values : dict of str to float
        The perturbed steady state, per node.
    baseline_values : dict of str to float
        The baseline steady state, per node.
    tolerance : float
        Fraction of the total excursion the node must stay within.

    Returns
    -------
    dict of str to tuple of (float, bool)
        Node name to settling time and whether it settled.
    """
    times = trajectory.t
    series: dict[str, np.ndarray] = {
        name: trajectory.y[i] for i, name in enumerate(system.state_names)
    }
    series.update({k: np.asarray(v, dtype=float) for k, v in trajectory.outputs().items()})

    settling: dict[str, tuple[float, bool]] = {}
    for node, values in series.items():
        target = final_values.get(node, float(values[-1]))
        start = baseline_values.get(node, float(values[0]))
        excursion = abs(target - start)
        # A node that did not really move still differs between the two steady-state
        # solves by solver noise. Judging it against a band proportional to that noise
        # would report it as never settling, so the band has an absolute floor tied to
        # the node's own magnitude.
        magnitude = max(abs(target), abs(start), 1e-30)
        if excursion <= 1e-9 * magnitude:
            settling[node] = (0.0, True)
            continue
        band = max(tolerance * excursion, 1e-9 * magnitude)
        outside = np.flatnonzero(np.abs(values - target) > band)
        if outside.size == 0:
            settling[node] = (0.0, True)
        elif int(outside[-1]) >= values.size - 1:
            settling[node] = (float("nan"), False)
        else:
            settling[node] = (float(times[int(outside[-1]) + 1]), True)
    return settling


def propagate(
    system: EndocrineSystem,
    perturbations: Perturbation | Sequence[Perturbation],
    *,
    with_time_course: bool = True,
    horizon: float | None = None,
    n_points: int = 400,
    settle_tolerance: float = 0.05,
    rank_by: Literal["percent", "absolute"] = "percent",
) -> PropagationResult:
    """Propagate one or more perturbations through the coupled system.

    Parameters
    ----------
    system : EndocrineSystem
        The system to perturb.
    perturbations : Perturbation or sequence of Perturbation
        What to change.
    with_time_course : bool
        Whether to integrate the transition and report settling times.
    horizon : float, optional
        Length of the time course, in the system's time unit. Defaults to four times
        the slowest time constant of the perturbed system, which for an axis containing
        thyroxine is several weeks.
    n_points : int
        Number of stored points in the time course.
    settle_tolerance : float
        Fraction of the total excursion a node must stay within to count as settled.
    rank_by : {"percent", "absolute"}
        Whether to rank nodes by percentage or absolute change.

    Returns
    -------
    PropagationResult
        Baseline and perturbed steady states, the ranked table of changes and, unless
        suppressed, the time course.

    Raises
    ------
    KeyError
        If a perturbation names an unknown component or parameter.
    SteadyStateError
        If either steady state cannot be found.
    """
    if isinstance(perturbations, Perturbation):
        perturbations = [perturbations]
    perturbations = list(perturbations)

    overrides = {p.qualified: p.resolve(system) for p in perturbations}
    perturbed_system = system.with_parameters(overrides)

    baseline_state = system.steady_state()
    baseline_values = system.node_values(baseline_state.y)
    perturbed_state = perturbed_system.steady_state(y0=baseline_state.y)
    perturbed_values = perturbed_system.node_values(perturbed_state.y)

    trajectory: Solution | None = None
    settling: dict[str, tuple[float, bool]] = {}
    if with_time_course:
        from hpa.core.steady_state import estimate_time_constants

        if horizon is None:
            taus = estimate_time_constants(perturbed_system, perturbed_state.y)
            finite = taus[np.isfinite(taus)]
            horizon = 4.0 * float(finite[-1]) if finite.size else 100.0
        trajectory = simulate(perturbed_system, horizon, y0=baseline_state.y, n_points=n_points)
        settling = _settling_times(
            perturbed_system, trajectory, perturbed_values, baseline_values, settle_tolerance
        )

    units = system.node_units()
    scale = max((abs(v) for v in baseline_values.values()), default=1.0)
    changes = [
        NodeChange(
            node=node,
            unit=units.get(node, ""),
            baseline=baseline,
            perturbed=perturbed_values[node],
            absolute_change=perturbed_values[node] - baseline,
            percent_change=_percent_change(baseline, perturbed_values[node], scale),
            settling_time=settling.get(node, (float("nan"), True))[0],
            settled=settling.get(node, (float("nan"), True))[1],
        )
        for node, baseline in baseline_values.items()
    ]

    def sort_key(change: NodeChange) -> float:
        """Return the ranking magnitude for a node, putting undefined changes last."""
        value = change.percent_change if rank_by == "percent" else change.absolute_change
        return -abs(value) if np.isfinite(value) else np.inf

    changes.sort(key=sort_key)

    return PropagationResult(
        perturbations=perturbations,
        changes=changes,
        baseline=baseline_state,
        perturbed=perturbed_state,
        system=system,
        trajectory=trajectory,
    )
