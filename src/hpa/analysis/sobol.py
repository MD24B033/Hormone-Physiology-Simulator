"""Global sensitivity analysis with Sobol indices.

Local sensitivity describes the system at one operating point. A feedback axis is
strongly nonlinear -- the whole point of the TSH response is that it is not linear -- so
an elasticity measured at the healthy baseline can be a poor guide to what matters in
disease. Sobol indices instead sample the whole parameter space and decompose the
variance of an output:

* the **first-order index** ``S1`` is the share of the output variance explained by
  varying that parameter alone, averaged over everything else;
* the **total index** ``ST`` adds the share it explains through interactions with other
  parameters.

A parameter with a small ``S1`` but a large ``ST`` matters only in combination with
others, which in an endocrine model usually means a feedback loop is involved.

Cost: SALib's Saltelli sampler needs ``N(D+2)`` evaluations for ``D`` parameters without
second-order indices, and every evaluation is a steady-state solve. With six parameters
and ``N = 512`` that is over four thousand solves, so this is the slowest thing in the
package and the user interface warns about it.

Incomplete designs and constant outputs are rejected before variance decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hpa.core.steady_state import SteadyStateError

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = ["SobolResult", "sobol_indices"]

#: Fraction of failed samples above which the result is flagged as unreliable.
FAILURE_WARNING_FRACTION = 0.05


@dataclass
class SobolResult:
    """Sobol indices for one output.

    Attributes
    ----------
    output : str
        The node analysed.
    indices : pandas.DataFrame
        Columns ``parameter``, ``S1``, ``S1_conf``, ``ST`` and ``ST_conf``, sorted by
        total index.
    n_samples : int
        The base sample size passed to the sampler.
    n_evaluations : int
        How many steady states were solved.
    n_failures : int
        How many of those failed to converge.
    problem : dict
        The SALib problem definition used.
    """

    output: str
    indices: pd.DataFrame
    n_samples: int
    n_evaluations: int
    n_failures: int
    problem: dict

    @property
    def failure_fraction(self) -> float:
        """Return the fraction of samples that failed to converge.

        Returns
        -------
        float
            Between 0 and 1.
        """
        return self.n_failures / self.n_evaluations if self.n_evaluations else 0.0

    @property
    def reliable(self) -> bool:
        """Return whether few enough samples failed for the indices to be trusted.

        Returns
        -------
        bool
            False when more than :data:`FAILURE_WARNING_FRACTION` of samples failed.
        """
        return self.failure_fraction <= FAILURE_WARNING_FRACTION

    def top(self, n: int = 10) -> pd.DataFrame:
        """Return the parameters with the largest total index.

        Parameters
        ----------
        n : int
            How many rows.

        Returns
        -------
        pandas.DataFrame
            The head of the index table.
        """
        return self.indices.head(n)


def _bounds_for(
    system: EndocrineSystem, parameters: Sequence[str], span: float
) -> list[list[float]]:
    """Return sampling bounds for each parameter.

    The declared bounds are used where they exist, narrowed to a span around the current
    value when ``span`` is given, because the full declared range of every parameter at
    once produces many physiologically absurd combinations that the solver cannot solve.

    Parameters
    ----------
    system : EndocrineSystem
        The system.
    parameters : sequence of str
        Fully qualified parameter names.
    span : float
        Fractional half-width around the current value, for example 0.5 for plus or
        minus 50%. Zero means use the declared bounds in full.

    Returns
    -------
    list of list of float
        ``[low, high]`` per parameter.

    Raises
    ------
    ValueError
        If a parameter has no declared bounds and no span was given.
    """
    bounds: list[list[float]] = []
    for qualified in parameters:
        component, _, name = qualified.partition(".")
        meta = system.parameter_meta(qualified)
        value = float(getattr(system.components[component].params, name))
        if span > 0.0 and value != 0.0:
            low, high = value * (1.0 - span), value * (1.0 + span)
            if meta.bounds is not None:
                low = max(low, meta.bounds[0])
                high = min(high, meta.bounds[1])
        elif meta.bounds is not None:
            low, high = meta.bounds
        else:
            raise ValueError(f"parameter {qualified!r} has no declared bounds; give a span instead")
        if not low < high:
            raise ValueError(f"parameter {qualified!r} has an empty sampling range")
        bounds.append([float(low), float(high)])
    return bounds


def _validate_design(values: np.ndarray) -> None:
    """Reject invalid samples before variance decomposition."""
    invalid = int(np.count_nonzero(~np.isfinite(values)))
    if invalid:
        raise ValueError(
            f"{invalid} of {len(values)} samples failed or were non-finite. "
            "No indices computed. Narrow the range or change parameters."
        )
    if np.ptp(values) <= 1e-10 * max(float(np.max(np.abs(values))), 1e-14):
        raise ValueError("Output is effectively constant. Choose parameters that affect it.")


def sobol_indices(
    system: EndocrineSystem,
    output: str,
    parameters: Sequence[str],
    *,
    n_samples: int = 256,
    span: float = 0.5,
    seed: int | None = 0,
) -> SobolResult:
    """Compute Sobol first-order and total indices for one output.

    Parameters
    ----------
    system : EndocrineSystem
        The system to analyse.
    output : str
        Node whose variance is to be decomposed.
    parameters : sequence of str
        Fully qualified ``component.parameter`` names to vary.
    n_samples : int
        Base sample size. SALib evaluates ``n_samples * (len(parameters) + 2)`` points.
        Powers of two are recommended by the sampler.
    span : float
        Fractional half-width of the sampling range around each parameter's current
        value. Zero uses the full declared bounds.
    seed : int, optional
        Seed for the sampler, so results are reproducible.

    Returns
    -------
    SobolResult
        The indices and the diagnostics.

    Raises
    ------
    KeyError
        If the output node or a parameter is unknown.
    ValueError
        If fewer than two parameters are given, since a variance decomposition over one
        parameter is not meaningful.
    """
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    parameters = list(parameters)
    if len(parameters) < 2:
        raise ValueError("Sobol analysis needs at least two parameters")

    if len(set(parameters)) != len(parameters):
        raise ValueError("Choose distinct parameters.")
    driven = set(system.parameter_names()) - set(system.adjustable_parameters())
    if driven.intersection(parameters):
        raise ValueError("Choose independent parameters instead of externally driven inputs.")
    baseline = system.steady_state()
    known = system.node_values(baseline.y)
    if output not in known:
        raise KeyError(f"unknown output node {output!r}")

    problem = {
        "num_vars": len(parameters),
        "names": list(parameters),
        "bounds": _bounds_for(system, parameters, span),
    }
    samples = sobol_sample.sample(problem, n_samples, calc_second_order=False, seed=seed)

    values = np.empty(samples.shape[0], dtype=float)
    for i, row in enumerate(samples):
        overrides = {name: float(value) for name, value in zip(parameters, row, strict=True)}
        try:
            perturbed = system.with_parameters(overrides)
            result = perturbed.steady_state(y0=baseline.y)
            values[i] = perturbed.node_values(result.y)[output]
        except (SteadyStateError, RuntimeError, ValueError):
            values[i] = np.nan

    _validate_design(values)

    analysis = sobol_analyze.analyze(
        problem, values, calc_second_order=False, print_to_console=False,
        seed=seed if seed != 0 else 1,
    )
    indices = pd.DataFrame(
        {
            "parameter": parameters,
            "S1": np.asarray(analysis["S1"], dtype=float),
            "S1_conf": np.asarray(analysis["S1_conf"], dtype=float),
            "ST": np.asarray(analysis["ST"], dtype=float),
            "ST_conf": np.asarray(analysis["ST_conf"], dtype=float),
        }
    ).sort_values("ST", ascending=False, ignore_index=True)

    if not np.isfinite(indices[["S1", "ST", "S1_conf", "ST_conf"]].to_numpy()).all():
        raise ValueError("Unstable sensitivity estimates. Increase the sample size.")
    return SobolResult(
        output=output,
        indices=indices,
        n_samples=n_samples,
        n_evaluations=int(samples.shape[0]),
        n_failures=0,
        problem=problem,
    )
