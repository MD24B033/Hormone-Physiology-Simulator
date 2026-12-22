"""Parameter widgets generated from the schema.

No page hard-codes a slider range. Each parameter already declares its bounds, its unit,
whether it is naturally explored on a log scale, a description and a source, and those
declarations drive the widget: the range, the step, the label, the help text and the
formatting all come from the metadata. Adding a parameter to a model therefore makes it
adjustable in the interface with no change here.

A parameter marked as log-scaled gets a slider over its exponent, because dissociation
constants and rate constants span orders of magnitude and a linear slider over such a
range spends almost all of its travel on the top decade.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Sequence

    from hpa.graph.build import EndocrineSystem

__all__ = ["parameter_controls", "parameter_slider", "reset_button"]


def _format_value(value: float) -> str:
    """Return a readable string for a parameter value.

    Parameters
    ----------
    value : float
        The value.

    Returns
    -------
    str
        Fixed notation for ordinary magnitudes, scientific for very large or small.
    """
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-3 or magnitude >= 1e5:
        return f"{value:.3g}"
    return f"{value:.4g}".rstrip("0").rstrip(".") or "0"


def parameter_slider(
    system: EndocrineSystem,
    qualified: str,
    *,
    key_prefix: str = "",
    current: float | None = None,
) -> float:
    """Render one parameter widget and return the chosen value.

    Parameters
    ----------
    system : EndocrineSystem
        The system the parameter belongs to.
    qualified : str
        Fully qualified ``component.parameter``.
    key_prefix : str
        Prefix for the widget key, so the same parameter can appear on two pages.
    current : float, optional
        Starting value; defaults to the system's current value.

    Returns
    -------
    float
        The selected value.
    """
    component, _, name = qualified.partition(".")
    meta = system.parameter_meta(qualified)
    default = (
        float(getattr(system.components[component].params, name)) if current is None else current
    )

    label = f"{name} ({meta.unit})" if meta.unit != "dimensionless" else name
    help_text = meta.description
    if meta.source:
        help_text = (
            f"{help_text}\n\n**Default:** {_format_value(default)} {meta.unit}. {meta.source}"
        )

    key = f"{key_prefix}{qualified}"
    if meta.bounds is None:
        return float(st.number_input(label, value=default, key=key, help=help_text, format="%g"))

    low, high = meta.bounds
    if meta.log_scale and low > 0:
        # Slide over the exponent: a linear slider from 1e-5 to 1e3 would put every
        # value below 1 in the first half-percent of its travel.
        chosen_exponent = st.slider(
            f"{label} — log scale",
            min_value=float(math.log10(low)),
            max_value=float(math.log10(high)),
            value=float(math.log10(min(max(default, low), high))),
            step=0.01,
            key=key,
            help=help_text,
            format="1e%.2f",
        )
        value = 10.0**chosen_exponent
        st.caption(f"{name} = {_format_value(value)} {meta.unit}")
        return float(value)

    span = high - low
    step = span / 200.0
    return float(
        st.slider(
            label,
            min_value=float(low),
            max_value=float(high),
            value=float(min(max(default, low), high)),
            step=float(step),
            key=key,
            help=help_text,
        )
    )


def parameter_controls(
    system: EndocrineSystem,
    parameters: Sequence[str],
    *,
    key_prefix: str = "",
    only_changed: bool = True,
) -> dict[str, float]:
    """Render a widget per parameter and return the overrides they imply.

    Parameters
    ----------
    system : EndocrineSystem
        The system.
    parameters : sequence of str
        Fully qualified parameter names, in display order.
    key_prefix : str
        Prefix for widget keys.
    only_changed : bool
        Return only parameters the user actually moved, which keeps the cache key
        small and makes "no change" compare equal to the baseline.

    Returns
    -------
    dict of str to float
        Parameter name to chosen value.
    """
    chosen: dict[str, float] = {}
    for qualified in parameters:
        component, _, name = qualified.partition(".")
        default = float(getattr(system.components[component].params, name))
        value = parameter_slider(system, qualified, key_prefix=key_prefix)
        if not only_changed or not math.isclose(value, default, rel_tol=1e-9, abs_tol=1e-15):
            chosen[qualified] = value
    return chosen


def reset_button(parameters: Sequence[str], *, key_prefix: str = "", label: str = "Reset") -> bool:
    """Render a button that clears the widgets for a set of parameters.

    Parameters
    ----------
    parameters : sequence of str
        The parameters whose widget state should be dropped.
    key_prefix : str
        The prefix those widgets were created with.
    label : str
        Button label.

    Returns
    -------
    bool
        Whether the button was pressed.
    """
    if st.button(label, key=f"{key_prefix}__reset"):
        for qualified in parameters:
            st.session_state.pop(f"{key_prefix}{qualified}", None)
        st.rerun()
    return False
