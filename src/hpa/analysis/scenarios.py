"""Clinical scenario presets.

A scenario is a named set of parameter overrides plus the prose that explains what it
represents, loaded from ``config/scenarios.yaml``.

Each scenario also declares the direction it expects named nodes to move. That turns the
prose into something the test suite can check: if a change elsewhere in the model stops
Graves' disease suppressing TSH, the build fails rather than the interface quietly
showing a wrong table. :func:`check_expectations` is what performs that check.

These are teaching illustrations of mechanism, not diagnostic criteria, and the numbers
they produce are not reference ranges.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = [
    "Direction",
    "Scenario",
    "ScenarioOverrides",
    "apply_scenario",
    "check_expectations",
    "get_scenario",
    "load_scenarios",
    "scenario_table",
]

Direction = Literal["up", "down", "unchanged"]

#: Fractional change below which a node counts as unchanged.
UNCHANGED_TOLERANCE = 0.01


class ScenarioOverrides(BaseModel):
    """The parameter changes a scenario makes."""

    model_config = ConfigDict(extra="forbid")

    set: dict[str, float] = Field(default_factory=dict)
    multiply: dict[str, float] = Field(default_factory=dict)

    def resolve(self, system: EndocrineSystem) -> dict[str, float]:
        """Return the absolute parameter values this scenario sets.

        Parameters
        ----------
        system : EndocrineSystem
            The system the overrides apply to.

        Returns
        -------
        dict of str to float
            Fully qualified parameter name to absolute value.

        Raises
        ------
        KeyError
            If an override names an unknown component or parameter.
        """
        resolved = dict(self.set)
        for qualified, factor in self.multiply.items():
            component, _, name = qualified.partition(".")
            if component not in system.components:
                raise KeyError(
                    f"unknown component {component!r} in override {qualified!r}; "
                    f"components are {sorted(system.components)}"
                )
            params = system.components[component].params
            if name not in params.metas():
                raise KeyError(
                    f"component {component!r} has no parameter {name!r}; "
                    f"valid names: {sorted(params.metas())}"
                )
            resolved[qualified] = float(getattr(params, name)) * float(factor)
        return resolved


class Scenario(BaseModel):
    """One clinical preset."""

    model_config = ConfigDict(extra="forbid")

    key: str
    display_name: str
    summary: str
    explanation: str = ""
    overrides: ScenarioOverrides
    expected: dict[str, Direction] = Field(default_factory=dict)

    def apply(self, system: EndocrineSystem) -> EndocrineSystem:
        """Return the system with this scenario's overrides applied.

        Parameters
        ----------
        system : EndocrineSystem
            The baseline system.

        Returns
        -------
        EndocrineSystem
            A new system; the original is untouched.
        """
        return system.with_parameters(self.overrides.resolve(system))

    def changed_parameters(self, system: EndocrineSystem) -> dict[str, float]:
        """Return the absolute parameter values this scenario sets.

        Parameters
        ----------
        system : EndocrineSystem
            The baseline system.

        Returns
        -------
        dict of str to float
            Parameter name to value.
        """
        return self.overrides.resolve(system)


@lru_cache(maxsize=1)
def load_scenarios() -> dict[str, Scenario]:
    """Load every scenario declared in ``config/scenarios.yaml``.

    Returns
    -------
    dict of str to Scenario
        Scenario key to preset. Cached.
    """
    from hpa.core.registry import _load_section

    return _load_section("scenarios.yaml", "scenarios", Scenario)


def get_scenario(key: str) -> Scenario:
    """Return one scenario.

    Parameters
    ----------
    key : str
        Scenario key, for example ``"graves_disease"``.

    Returns
    -------
    Scenario
        The preset.

    Raises
    ------
    KeyError
        If no such scenario is configured.
    """
    scenarios = load_scenarios()
    try:
        return scenarios[key]
    except KeyError:
        raise KeyError(f"unknown scenario {key!r}; configured: {sorted(scenarios)}") from None


def apply_scenario(system: EndocrineSystem, key: str) -> EndocrineSystem:
    """Apply a named scenario to a system.

    Parameters
    ----------
    system : EndocrineSystem
        The baseline system.
    key : str
        Scenario key.

    Returns
    -------
    EndocrineSystem
        The modified system.
    """
    return get_scenario(key).apply(system)


def check_expectations(
    system: EndocrineSystem, key: str, *, tolerance: float = UNCHANGED_TOLERANCE
) -> dict[str, tuple[Direction, Direction, float]]:
    """Compare a scenario's declared directions against what the model does.

    Parameters
    ----------
    system : EndocrineSystem
        The baseline system.
    key : str
        Scenario key.
    tolerance : float
        Fractional change below which a node counts as unchanged.

    Returns
    -------
    dict
        Node name to ``(expected, observed, fractional change)``, for every node the
        scenario declares an expectation for. A node where expected and observed differ
        is a failure.
    """
    scenario = get_scenario(key)
    baseline = system.node_values(system.steady_state().y)
    perturbed_system = scenario.apply(system)
    perturbed = perturbed_system.node_values(perturbed_system.steady_state().y)

    report: dict[str, tuple[Direction, Direction, float]] = {}
    for node, expected in scenario.expected.items():
        before, after = baseline[node], perturbed[node]
        change = (after - before) / before if before != 0.0 else float("inf")
        if abs(change) < tolerance:
            observed: Direction = "unchanged"
        else:
            observed = "up" if change > 0 else "down"
        report[node] = (expected, observed, change)
    return report


def scenario_table(
    system: EndocrineSystem,
    keys: Sequence[str] | None = None,
    *,
    nodes: Sequence[str] | None = None,
    as_percent_change: bool = False,
) -> pd.DataFrame:
    """Put several scenarios side by side against the healthy baseline.

    Parameters
    ----------
    system : EndocrineSystem
        The baseline system.
    keys : sequence of str, optional
        Scenarios to include; defaults to all of them.
    nodes : sequence of str, optional
        Nodes to report; defaults to every node.
    as_percent_change : bool
        Report percentage change from baseline instead of absolute values.

    Returns
    -------
    pandas.DataFrame
        Indexed by node, one column per scenario, with a baseline column first when
        reporting absolute values.
    """
    scenarios = load_scenarios()
    chosen = list(keys) if keys is not None else list(scenarios)
    baseline = system.node_values(system.steady_state().y)

    columns: dict[str, dict[str, float]] = {}
    if not as_percent_change:
        columns["baseline"] = baseline
    for key in chosen:
        perturbed = get_scenario(key).apply(system)
        values = perturbed.node_values(perturbed.steady_state().y)
        name = scenarios[key].display_name
        if as_percent_change:
            columns[name] = {
                node: (
                    100.0 * (value - baseline[node]) / baseline[node]
                    if baseline[node] != 0.0
                    else float("nan")
                )
                for node, value in values.items()
            }
        else:
            columns[name] = values

    frame = pd.DataFrame(columns)
    frame.index.name = "node"
    if nodes is not None:
        missing = [n for n in nodes if n not in frame.index]
        if missing:
            raise KeyError(f"unknown node(s): {missing}")
        frame = frame.loc[list(nodes)]
    return frame
