r"""Local sensitivity analysis.

The elasticity of an output with respect to a parameter is the normalised derivative

.. math::

    E_{y,p} = \frac{\partial \ln y}{\partial \ln p}
            = \frac{p}{y}\frac{\partial y}{\partial p}

which answers "if this parameter rises 1%, by what percentage does that output move?".
Normalising matters here: the parameters of an endocrine model span many orders of
magnitude and several unit systems, so raw derivatives are not comparable and a ranking
of them would be meaningless.

The derivative is taken by central difference on the **steady state**, so each elasticity
costs two steady-state solves. Parameters whose perturbation fails to converge are
reported as ``NaN`` rather than dropped, so the failure is visible.

This is a local measure: it describes the system at its current operating point only. A
feedback axis is strongly nonlinear, so an elasticity computed at the healthy baseline
need not hold in disease. :mod:`hpa.analysis.sobol` covers the global case.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hpa.core.steady_state import SteadyStateError

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = ["local_sensitivity", "tornado"]

DEFAULT_REL_STEP = 1e-3


def _steady_nodes(system: EndocrineSystem, y0: np.ndarray | None = None) -> dict[str, float]:
    """Return every node at the system's steady state.

    Parameters
    ----------
    system : EndocrineSystem
        The system.
    y0 : numpy.ndarray, optional
        Starting guess, which speeds up a perturbed solve considerably.

    Returns
    -------
    dict of str to float
        Node name to value.
    """
    result = system.steady_state(y0=y0)
    return system.node_values(result.y)


def local_sensitivity(
    system: EndocrineSystem,
    *,
    parameters: Sequence[str] | None = None,
    outputs: Sequence[str] | None = None,
    rel_step: float = DEFAULT_REL_STEP,
) -> pd.DataFrame:
    """Return the elasticity of each output with respect to each parameter.

    Parameters
    ----------
    system : EndocrineSystem
        The system to analyse, at its current operating point.
    parameters : sequence of str, optional
        Fully qualified ``component.parameter`` names; defaults to every parameter with
        a non-zero baseline value, since the elasticity of a parameter that is zero is
        undefined.
    outputs : sequence of str, optional
        Nodes to report; defaults to every node.
    rel_step : float
        Relative step for the central difference.

    Returns
    -------
    pandas.DataFrame
        Columns ``parameter``, ``output``, ``elasticity``, ``baseline_output`` and
        ``baseline_parameter``, sorted by the size of the elasticity.

    Raises
    ------
    KeyError
        If a named parameter or output does not exist.
    """
    baseline_state = system.steady_state()
    baseline = system.node_values(baseline_state.y)

    if outputs is not None:
        missing = [n for n in outputs if n not in baseline]
        if missing:
            raise KeyError(f"unknown output node(s): {missing}")
    chosen_outputs = list(outputs) if outputs is not None else list(baseline)

    if parameters is None:
        parameters = [
            name
            for name in system.adjustable_parameters()
            if float(getattr(system.components[name.split(".")[0]].params, name.split(".")[1]))
            != 0.0
        ]

    rows: list[dict[str, object]] = []
    for qualified in parameters:
        component, _, name = qualified.partition(".")
        if component not in system.components:
            raise KeyError(f"unknown component {component!r} in {qualified!r}")
        params = system.components[component].params
        if name not in params.metas():
            raise KeyError(f"component {component!r} has no parameter {name!r}")
        value = float(getattr(params, name))

        if value == 0.0:
            # A multiplicative step cannot move a parameter that is zero, and the
            # elasticity is undefined there; report it rather than silently skip it.
            for output in chosen_outputs:
                rows.append(
                    {
                        "parameter": qualified,
                        "output": output,
                        "elasticity": float("nan"),
                        "baseline_output": baseline[output],
                        "baseline_parameter": value,
                    }
                )
            continue

        step = abs(value) * rel_step
        try:
            up = _steady_nodes(
                system.with_parameters({qualified: value + step}), y0=baseline_state.y
            )
            down = _steady_nodes(
                system.with_parameters({qualified: value - step}), y0=baseline_state.y
            )
        except SteadyStateError:
            up = down = None

        for output in chosen_outputs:
            y = baseline[output]
            if up is None or down is None or y == 0.0:
                elasticity = float("nan")
            else:
                derivative = (up[output] - down[output]) / (2.0 * step)
                elasticity = derivative * value / y
            rows.append(
                {
                    "parameter": qualified,
                    "output": output,
                    "elasticity": elasticity,
                    "baseline_output": y,
                    "baseline_parameter": value,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.reindex(
        frame["elasticity"].abs().sort_values(ascending=False, na_position="last").index
    ).reset_index(drop=True)


def tornado(
    system: EndocrineSystem,
    output: str,
    *,
    parameters: Sequence[str] | None = None,
    top: int = 15,
    rel_step: float = DEFAULT_REL_STEP,
    drop_negligible: float = 1e-9,
) -> pd.DataFrame:
    """Return the parameters that move one output most, ready for a tornado chart.

    Parameters
    ----------
    system : EndocrineSystem
        The system to analyse.
    output : str
        The node of interest.
    parameters : sequence of str, optional
        Parameters to consider; defaults to all of them.
    top : int
        How many to return.
    rel_step : float
        Relative step for the central difference.
    drop_negligible : float
        Discard parameters whose elasticity is smaller than this in magnitude, which
        removes the many parameters that do not touch the chosen output at all.

    Returns
    -------
    pandas.DataFrame
        Columns ``parameter``, ``elasticity``, ``unit`` and ``description``, ordered by
        the size of the elasticity.
    """
    frame = local_sensitivity(system, parameters=parameters, outputs=[output], rel_step=rel_step)
    frame = frame[frame["elasticity"].abs() > drop_negligible].head(top).copy()
    metas = [system.parameter_meta(name) for name in frame["parameter"]]
    frame["unit"] = [m.unit for m in metas]
    frame["description"] = [m.description for m in metas]
    return frame.reset_index(drop=True)
