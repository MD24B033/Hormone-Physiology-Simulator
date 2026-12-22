"""The base class every model in this package implements.

A model is an ODE system with an explicit state vector, a parameter object carrying units
and provenance, and a set of derived outputs. Keeping that contract uniform is what lets
the propagation engine, the sensitivity analyses and the Streamlit UI treat the thyroid
axis, the glucose axis and a single receptor identically.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import numpy.typing as npt

from hpa.core.schemas import ParamSet, StateSpec

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from hpa.core.solve import Solution
    from hpa.core.steady_state import SteadyStateResult

__all__ = ["ODEModel", "StateSpec"]

Array = npt.NDArray[np.float64]


class ODEModel(ABC):
    """Abstract base class for an ODE model.

    Subclasses must set :attr:`name` and :attr:`time_unit`, implement :attr:`states` and
    :meth:`rhs`, and should implement :meth:`outputs` and :meth:`latex`.

    Attributes
    ----------
    name : str
        Short identifier, used as a key in the configuration and the UI.
    time_unit : str
        The time unit the right-hand side is written in: ``"h"`` for the thyroid and
        adrenal axes, ``"min"`` for the glucose axis. The propagation engine converts
        between models using this.
    description : str
        One line describing the model, shown in the UI.
    params : ParamSet
        The parameter object.
    """

    name: ClassVar[str] = "model"
    time_unit: ClassVar[str] = "h"
    description: ClassVar[str] = ""

    params: ParamSet

    # ------------------------------------------------------------------ contract

    @property
    @abstractmethod
    def states(self) -> tuple[StateSpec, ...]:
        """Return the state vector specification, in state vector order.

        Returns
        -------
        tuple of StateSpec
            One entry per state.
        """

    @abstractmethod
    def rhs(self, t: float, y: Array) -> Array:
        """Return the time derivative of the state vector.

        Parameters
        ----------
        t : float
            Time, in :attr:`time_unit`.
        y : numpy.ndarray
            The state vector, ordered as :attr:`states`.

        Returns
        -------
        numpy.ndarray
            ``dy/dt``.
        """

    def outputs(self, t: float | Array, y: Array) -> dict[str, Array]:
        """Return derived observables such as free fractions, occupancy and effects.

        Implementations must broadcast: ``y`` is either a 1-D state vector or a 2-D array
        of shape ``(n_states, n_times)``, and the returned arrays must match.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time or times.
        y : numpy.ndarray
            State vector, or a stack of state vectors over time.

        Returns
        -------
        dict of str to numpy.ndarray
            Named derived quantities. Empty by default.
        """
        del t, y
        return {}

    def output_units(self) -> dict[str, str]:
        """Return the unit of each derived output.

        Returns
        -------
        dict of str to str
            Output name to unit. Empty by default.
        """
        return {}

    def latex(self) -> list[str]:
        """Return the model equations as LaTeX strings for the Overview page.

        Returns
        -------
        list of str
            One string per equation, without delimiters.
        """
        return []

    def jacobian(self, t: float, y: Array) -> Array | None:
        """Return the analytic Jacobian, or ``None`` to let the solver estimate it.

        Parameters
        ----------
        t : float
            Time.
        y : numpy.ndarray
            State vector.

        Returns
        -------
        numpy.ndarray or None
            The ``(n_states, n_states)`` Jacobian, or ``None``.
        """
        del t, y
        return None

    # ------------------------------------------------------------------ inputs

    def set_inputs(self, **values: float) -> None:
        """Set externally driven quantities, overriding the matching parameters.

        A component of a coupled system reads some of its inputs from upstream rather
        than from its own parameters: the glucose axis takes cortisol from the adrenal
        axis, a receptor takes its ligand from the hormone that binds it. Those
        quantities are declared as parameters so that the model also runs standalone,
        and are read through :meth:`driven` so that the composite system can override
        them without touching the parameter object on every solver step.

        Parameters
        ----------
        **values
            Input name to value.
        """
        if not hasattr(self, "_inputs"):
            self._inputs: dict[str, float] = {}
        self._inputs.update(values)

    def clear_inputs(self) -> None:
        """Remove every externally driven input, returning the model to standalone use."""
        self._inputs = {}

    @property
    def inputs(self) -> dict[str, float]:
        """Return the currently driven inputs.

        Returns
        -------
        dict of str to float
            Input name to value; empty when the model runs standalone.
        """
        return dict(getattr(self, "_inputs", {}))

    def driven(self, name: str, default: float) -> float:
        """Return an externally driven value if one is set, otherwise the parameter.

        Parameters
        ----------
        name : str
            Input name.
        default : float
            The model's own parameter value, used when nothing drives this input.

        Returns
        -------
        float
            The effective value.
        """
        return getattr(self, "_inputs", {}).get(name, default)

    # ------------------------------------------------------------------ helpers

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names in state vector order.

        Returns
        -------
        tuple of str
            State names.
        """
        return tuple(s.name for s in self.states)

    @property
    def state_units(self) -> tuple[str, ...]:
        """Return the state units in state vector order.

        Returns
        -------
        tuple of str
            State units.
        """
        return tuple(s.unit for s in self.states)

    @property
    def n_states(self) -> int:
        """Return the number of states.

        Returns
        -------
        int
            Length of the state vector.
        """
        return len(self.states)

    def initial_state(self) -> Array:
        """Return the baseline initial state vector.

        Returns
        -------
        numpy.ndarray
            The ``initial`` field of each :class:`StateSpec`.
        """
        return np.array([s.initial for s in self.states], dtype=float)

    def index(self, name: str) -> int:
        """Return the position of a named state in the state vector.

        Parameters
        ----------
        name : str
            State name.

        Returns
        -------
        int
            Its index.

        Raises
        ------
        KeyError
            If the model has no such state.
        """
        try:
            return self.state_names.index(name)
        except ValueError:
            raise KeyError(
                f"{type(self).__name__} has no state {name!r}; states: {self.state_names}"
            ) from None

    def unpack(self, y: Array) -> dict[str, Any]:
        """Return the state vector as a name-keyed dictionary.

        Parameters
        ----------
        y : numpy.ndarray
            State vector, or a 2-D stack of state vectors.

        Returns
        -------
        dict
            State name to value or trajectory.
        """
        return dict(zip(self.state_names, y, strict=True))

    def with_params(self, **overrides: float) -> Self:
        """Return a copy of the model with parameters set to absolute values.

        Structural options, such as a custom secretion function, are carried over.

        Parameters
        ----------
        **overrides
            Parameter name to new value.

        Returns
        -------
        ODEModel
            A shallow copy with a new parameter object.
        """
        clone = copy.copy(self)
        clone.params = self.params.overridden(**overrides)
        clone._inputs = dict(getattr(self, "_inputs", {}))
        return clone

    def with_scaled_params(self, **multipliers: float) -> Self:
        """Return a copy of the model with parameters multiplied by the given factors.

        Parameters
        ----------
        **multipliers
            Parameter name to multiplicative factor.

        Returns
        -------
        ODEModel
            A shallow copy with a new parameter object.
        """
        clone = copy.copy(self)
        clone.params = self.params.scaled(**multipliers)
        clone._inputs = dict(getattr(self, "_inputs", {}))
        return clone

    # ------------------------------------------------------- solver conveniences

    def simulate(self, t_end: float, **kwargs: Any) -> Solution:
        """Integrate the model from its initial state.

        Thin wrapper over :func:`hpa.core.solve.simulate`.

        Parameters
        ----------
        t_end : float
            End time, in :attr:`time_unit`.
        **kwargs
            Passed to :func:`hpa.core.solve.simulate`.

        Returns
        -------
        Solution
            The trajectory.
        """
        from hpa.core.solve import simulate  # local import: solve imports this module

        return simulate(self, t_end, **kwargs)

    def steady_state(self, **kwargs: Any) -> SteadyStateResult:
        """Find the steady state of the model.

        Thin wrapper over :func:`hpa.core.steady_state.steady_state`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`hpa.core.steady_state.steady_state`.

        Returns
        -------
        SteadyStateResult
            The converged state and diagnostics.
        """
        from hpa.core.steady_state import steady_state  # local import: avoids a cycle

        return steady_state(self, **kwargs)

    def __repr__(self) -> str:
        """Return a short representation naming the model and its states."""
        return f"{type(self).__name__}(name={self.name!r}, states={list(self.state_names)})"
