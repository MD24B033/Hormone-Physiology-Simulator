"""Shared, cached access to the model layer.

Every page needs the composed system and its baseline steady state, and solving a
23-state stiff system on every widget interaction would make the app unusable. These
helpers wrap the model layer in Streamlit's caches.

Cache keys have to be hashable, so parameter overrides are passed as a sorted tuple of
pairs rather than a dictionary. :func:`as_key` does that conversion.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit puts the entrypoint's directory on the path, but adding it explicitly lets
# the pages be imported or linted outside Streamlit too.
_APP_ROOT = Path(__file__).resolve().parents[1]
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from hpa.analysis.scenarios import load_scenarios  # noqa: E402
from hpa.core.registry import load_axes, load_effects, load_receptors  # noqa: E402
from hpa.core.solve import Solution, simulate  # noqa: E402
from hpa.graph.build import EndocrineSystem, build_system  # noqa: E402

__all__ = [
    "as_key",
    "axis_models",
    "baseline_nodes",
    "effects",
    "get_system",
    "node_table",
    "receptors",
    "scenarios",
    "simulate_system",
    "solve_nodes",
    "system_with",
]

Overrides = dict[str, float]
Key = tuple[tuple[str, float], ...]


def as_key(overrides: Overrides | None) -> Key:
    """Convert a mapping of overrides into a hashable, order-independent cache key.

    Parameters
    ----------
    overrides : dict or None
        Fully qualified parameter name to value.

    Returns
    -------
    tuple
        Sorted tuple of pairs.
    """
    return tuple(sorted((overrides or {}).items()))


def get_system() -> EndocrineSystem:
    """Return the composed endocrine system.

    Build a private instance per caller because solver steps write component inputs.
    Only the serializable results of expensive analyses are shared.

    Returns
    -------
    EndocrineSystem
        The baseline system.
    """
    return build_system()


def system_with(overrides: Overrides | None = None) -> EndocrineSystem:
    """Return the system with parameter overrides applied.

    Parameters
    ----------
    overrides : dict, optional
        Fully qualified parameter name to absolute value.

    Returns
    -------
    EndocrineSystem
        A new system, or the baseline when there is nothing to override.
    """
    system = get_system()
    return system.with_parameters(dict(overrides)) if overrides else system


@st.cache_data(show_spinner="Solving steady state...")
def solve_nodes(key: Key) -> dict[str, float]:
    """Return every node at steady state for a given set of overrides.

    Parameters
    ----------
    key : tuple
        Cache key from :func:`as_key`.

    Returns
    -------
    dict of str to float
        Node name to steady-state value.
    """
    system = system_with(dict(key))
    return system.node_values(system.steady_state().y)


def baseline_nodes() -> dict[str, float]:
    """Return the healthy baseline steady state.

    Returns
    -------
    dict of str to float
        Node name to value.
    """
    return solve_nodes(())


def simulate_system(
    overrides: Overrides | None,
    t_end: float,
    *,
    from_baseline: bool = False,
    n_points: int = 400,
    max_step: float | None = None,
) -> Solution:
    """Integrate the system, optionally starting from the healthy steady state.

    Not cached: the returned object holds a reference to a model, which does not
    survive Streamlit's cache serialisation. The underlying steady-state solves that
    dominate the cost are cached.

    Parameters
    ----------
    overrides : dict, optional
        Parameter overrides.
    t_end : float
        End time in hours.
    from_baseline : bool
        Start from the healthy steady state rather than the configured initial state,
        which is what shows the transition into a perturbed state.
    n_points : int
        Stored points.
    max_step : float, optional
        Maximum solver step, needed when a forcing function such as the circadian drive
        would otherwise be stepped over.

    Returns
    -------
    Solution
        The trajectory.
    """
    system = system_with(overrides)
    y0 = None
    if from_baseline:
        baseline = get_system().steady_state()
        y0 = baseline.y
    kwargs = {"n_points": n_points}
    if max_step is not None:
        kwargs["max_step"] = max_step
    return simulate(system, t_end, y0=y0, **kwargs)


def node_table(values: dict[str, float], units: dict[str, str]) -> pd.DataFrame:
    """Return node values as a display table.

    Parameters
    ----------
    values : dict of str to float
        Node name to value.
    units : dict of str to str
        Node name to unit.

    Returns
    -------
    pandas.DataFrame
        Columns ``node``, ``value`` and ``unit``.
    """
    return pd.DataFrame(
        {
            "node": list(values),
            "value": [values[k] for k in values],
            "unit": [units.get(k, "") for k in values],
        }
    )


@st.cache_data(show_spinner=False)
def axis_models() -> dict[str, str]:
    """Return the configured axes as key to display name.

    Returns
    -------
    dict of str to str
        Axis key to display name.
    """
    return {key: spec.display_name for key, spec in load_axes().items()}


@st.cache_data(show_spinner=False)
def receptors() -> dict[str, str]:
    """Return the configured receptors as key to display name.

    Returns
    -------
    dict of str to str
        Receptor key to display name.
    """
    return {key: spec.display_name for key, spec in load_receptors().items()}


@st.cache_data(show_spinner=False)
def effects() -> dict[str, str]:
    """Return the configured effects as key to display name.

    Returns
    -------
    dict of str to str
        Effect key to display name.
    """
    return {key: spec.display_name for key, spec in load_effects().items()}


@st.cache_data(show_spinner=False)
def scenarios() -> dict[str, str]:
    """Return the configured scenarios as key to display name.

    Returns
    -------
    dict of str to str
        Scenario key to display name.
    """
    return {key: spec.display_name for key, spec in load_scenarios().items()}
