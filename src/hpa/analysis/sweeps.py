"""Parameter sweeps: one-dimensional curves and two-dimensional heatmaps.

A sweep re-solves the steady state at every point, so the cost is the number of points
times the cost of a solve. Each solve starts from the previous solution, which both
speeds things up and keeps the solver on the same branch of a nonlinear system rather
than letting it jump to a different fixed point partway along a curve.

Points where the solver fails are returned as ``NaN`` rather than dropped, so a gap in a
curve is visible as a gap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hpa.core.steady_state import SteadyStateError

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = ["sweep_1d", "sweep_2d"]


def _values_for(parameter: str, system: EndocrineSystem, n: int) -> np.ndarray:
    """Return default sweep values for a parameter, from its declared bounds.

    Parameters
    ----------
    parameter : str
        Fully qualified parameter name.
    system : EndocrineSystem
        The system.
    n : int
        Number of points.

    Returns
    -------
    numpy.ndarray
        The sweep values.
    """
    return system.parameter_meta(parameter).sweep_values(n)


def sweep_1d(
    system: EndocrineSystem,
    parameter: str,
    values: Sequence[float] | np.ndarray | None = None,
    *,
    outputs: Sequence[str] | None = None,
    n: int = 25,
) -> pd.DataFrame:
    """Sweep one parameter and report the steady state at each value.

    Parameters
    ----------
    system : EndocrineSystem
        The system to sweep.
    parameter : str
        Fully qualified ``component.parameter``.
    values : sequence of float, optional
        Values to sweep over; defaults to ``n`` points spanning the parameter's declared
        bounds, log-spaced if the parameter declares a log scale.
    outputs : sequence of str, optional
        Nodes to record; defaults to every node.
    n : int
        Number of points when ``values`` is not given.

    Returns
    -------
    pandas.DataFrame
        One row per swept value, with the parameter in the first column and one column
        per recorded node. Failed solves are ``NaN``.

    Raises
    ------
    KeyError
        If the parameter or an output node is unknown.
    """
    sweep_values = (
        np.asarray(values, dtype=float) if values is not None else _values_for(parameter, system, n)
    )
    baseline = system.steady_state()
    chosen = list(outputs) if outputs is not None else list(system.node_values(baseline.y))
    known = set(system.node_values(baseline.y))
    missing = [name for name in chosen if name not in known]
    if missing:
        raise KeyError(f"unknown output node(s): {missing}")

    rows: list[dict[str, float]] = []
    guess = baseline.y
    for value in sweep_values:
        perturbed = system.with_parameters({parameter: float(value)})
        try:
            result = perturbed.steady_state(y0=guess)
        except SteadyStateError:
            rows.append({parameter: float(value), **dict.fromkeys(chosen, float("nan"))})
            continue
        guess = result.y
        nodes = perturbed.node_values(result.y)
        rows.append({parameter: float(value), **{name: nodes[name] for name in chosen}})
    return pd.DataFrame(rows)


def sweep_2d(
    system: EndocrineSystem,
    parameter_x: str,
    parameter_y: str,
    output: str,
    *,
    values_x: Sequence[float] | np.ndarray | None = None,
    values_y: Sequence[float] | np.ndarray | None = None,
    n: int = 15,
) -> pd.DataFrame:
    """Sweep two parameters and report one output as a grid.

    Parameters
    ----------
    system : EndocrineSystem
        The system to sweep.
    parameter_x, parameter_y : str
        Fully qualified parameter names for the two axes.
    output : str
        The node to record.
    values_x, values_y : sequence of float, optional
        Values for each axis; default to ``n`` points across the declared bounds.
    n : int
        Points per axis when values are not given.

    Returns
    -------
    pandas.DataFrame
        A grid indexed by ``parameter_y`` with one column per ``parameter_x`` value,
        ready to pass to a heatmap. Failed solves are ``NaN``.
    """
    xs = (
        np.asarray(values_x, dtype=float)
        if values_x is not None
        else _values_for(parameter_x, system, n)
    )
    ys = (
        np.asarray(values_y, dtype=float)
        if values_y is not None
        else _values_for(parameter_y, system, n)
    )

    baseline = system.steady_state()
    grid = np.full((len(ys), len(xs)), np.nan)
    for i, y_value in enumerate(ys):
        # Restart each row from the baseline rather than from the end of the previous
        # row, so that a failure in one corner cannot drag the next row off course.
        guess = baseline.y
        for j, x_value in enumerate(xs):
            perturbed = system.with_parameters(
                {parameter_x: float(x_value), parameter_y: float(y_value)}
            )
            try:
                result = perturbed.steady_state(y0=guess)
            except SteadyStateError:
                continue
            guess = result.y
            grid[i, j] = perturbed.node_values(result.y)[output]

    frame = pd.DataFrame(grid, index=pd.Index(ys, name=parameter_y), columns=xs)
    frame.columns.name = parameter_x
    return frame
