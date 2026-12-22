"""Comparing a baseline against one or more perturbed systems.

:func:`~hpa.graph.propagate.propagate` answers the question for a single perturbation and
adds ranking, paths and settling times. The functions here are the plainer utilities: put
two or more steady states side by side, or two or more time courses in one tidy frame
ready for plotting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hpa.core.solve import simulate

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Mapping, Sequence

    from hpa.core.model import ODEModel
    from hpa.graph.build import EndocrineSystem

__all__ = ["compare_models", "compare_scenarios", "compare_time_courses"]


def _node_values(model: ODEModel) -> dict[str, float]:
    """Return every node of a model at its steady state.

    Parameters
    ----------
    model : ODEModel
        The model, which may be an :class:`~hpa.graph.build.EndocrineSystem`.

    Returns
    -------
    dict of str to float
        Node name to steady-state value.
    """
    result = model.steady_state()
    if hasattr(model, "node_values"):
        return model.node_values(result.y)
    values = dict(zip(model.state_names, (float(v) for v in result.y), strict=True))
    for name, value in model.outputs(0.0, result.y).items():
        values[name] = float(np.asarray(value))
    return values


def compare_models(
    baseline: ODEModel,
    perturbed: ODEModel,
    *,
    baseline_label: str = "baseline",
    perturbed_label: str = "perturbed",
) -> pd.DataFrame:
    """Compare the steady states of two models node by node.

    Parameters
    ----------
    baseline, perturbed : ODEModel
        The two models. They must expose the same nodes.
    baseline_label, perturbed_label : str
        Column names for the two value columns.

    Returns
    -------
    pandas.DataFrame
        One row per node, with both values, the absolute change and the percentage
        change, sorted by the size of the percentage change. Percentage change is
        ``NaN`` where the baseline is zero.

    Raises
    ------
    ValueError
        If the two models do not expose the same nodes.
    """
    before = _node_values(baseline)
    after = _node_values(perturbed)
    if set(before) != set(after):
        missing = set(before).symmetric_difference(after)
        raise ValueError(f"the two models expose different nodes: {sorted(missing)}")

    frame = pd.DataFrame(
        {
            "node": list(before),
            baseline_label: [before[k] for k in before],
            perturbed_label: [after[k] for k in before],
        }
    )
    frame["absolute_change"] = frame[perturbed_label] - frame[baseline_label]
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["percent_change"] = np.where(
            frame[baseline_label] != 0.0,
            100.0 * frame["absolute_change"] / frame[baseline_label],
            np.nan,
        )
    return frame.reindex(
        frame["percent_change"].abs().sort_values(ascending=False, na_position="last").index
    ).reset_index(drop=True)


def compare_scenarios(
    system: EndocrineSystem,
    scenarios: Mapping[str, Mapping[str, float]],
    *,
    nodes: Sequence[str] | None = None,
    include_baseline: bool = True,
) -> pd.DataFrame:
    """Put several parameter sets side by side in one table.

    Parameters
    ----------
    system : EndocrineSystem
        The baseline system.
    scenarios : mapping
        Scenario name to a mapping of ``component.parameter`` to absolute value.
    nodes : sequence of str, optional
        Nodes to report; defaults to every node.
    include_baseline : bool
        Whether to include an unperturbed column.

    Returns
    -------
    pandas.DataFrame
        Indexed by node, one column per scenario.
    """
    columns: dict[str, dict[str, float]] = {}
    if include_baseline:
        columns["baseline"] = _node_values(system)
    for name, overrides in scenarios.items():
        columns[name] = _node_values(system.with_parameters(dict(overrides)))

    frame = pd.DataFrame(columns)
    frame.index.name = "node"
    if nodes is not None:
        missing = [n for n in nodes if n not in frame.index]
        if missing:
            raise KeyError(f"unknown node(s): {missing}")
        frame = frame.loc[list(nodes)]
    return frame


def compare_time_courses(
    models: Mapping[str, ODEModel],
    t_end: float,
    *,
    nodes: Sequence[str] | None = None,
    n_points: int = 300,
    y0: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Simulate several models and return their trajectories in one tidy frame.

    Parameters
    ----------
    models : mapping
        Label to model.
    t_end : float
        End time, in each model's own time unit.
    nodes : sequence of str, optional
        Nodes to keep; defaults to all states and outputs.
    n_points : int
        Points per trajectory.
    y0 : mapping, optional
        Label to initial state, for starting a perturbed model from a baseline state.

    Returns
    -------
    pandas.DataFrame
        Long format with columns ``label``, ``time``, ``node`` and ``value``.
    """
    frames: list[pd.DataFrame] = []
    for label, model in models.items():
        start = None if y0 is None else y0.get(label)
        solution = simulate(model, t_end, y0=start, n_points=n_points)
        series: dict[str, np.ndarray] = {
            name: solution.y[i] for i, name in enumerate(model.state_names)
        }
        series.update(
            {
                k: np.broadcast_to(np.asarray(v, dtype=float), solution.t.shape).astype(float)
                for k, v in solution.outputs().items()
            }
        )
        if nodes is not None:
            series = {k: v for k, v in series.items() if k in set(nodes)}
        for node, values in series.items():
            frames.append(
                pd.DataFrame(
                    {
                        "label": label,
                        "time": solution.t,
                        "node": node,
                        "value": values,
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=["label", "time", "node", "value"])
    return pd.concat(frames, ignore_index=True)
