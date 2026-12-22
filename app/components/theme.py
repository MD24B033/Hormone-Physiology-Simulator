"""Colour and chart chrome for the whole application.

Every chart in the app draws its colours from here, so the palette is defined once and
the charts are written against roles rather than raw hex.

The palette was checked with a colour-vision-deficiency validator rather than chosen by
eye. Three results shaped the design:

* the six categorical slots below pass the adjacent-pair separation gates on a light
  surface, which covers lines, bars and stacked marks, where only neighbouring series
  need to be told apart;
* scatter-like forms, where any two colours can end up side by side, are held to a
  stricter all-pairs gate that only the **first three** slots clear. The network diagram
  is therefore coloured by three semantic groups -- hormone, receptor, tissue effect --
  and distinguishes the individual axes by layout and labels instead of by more hues;
* aqua, yellow and magenta fall below 3:1 contrast against the light surface. The
  mitigation is that identity is never carried by colour alone: every chart has a
  legend or direct labels, and every page exposes the underlying table.

The app pins a light theme in ``.streamlit/config.toml`` because these values were
validated against the light surface. A dark palette would need its own steps and its own
validation run, not an automatic inversion.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

__all__ = [
    "AXIS",
    "CATEGORICAL",
    "DIVERGING_HIGH",
    "DIVERGING_LOW",
    "DIVERGING_MID",
    "GRID",
    "INK_MUTED",
    "INK_PRIMARY",
    "INK_SECONDARY",
    "NETWORK_GROUPS",
    "SEQUENTIAL",
    "SURFACE",
    "TEMPLATE",
    "apply_palette",
    "register_template",
    "series_colour",
]

#: Chart surface the palette was validated against.
SURFACE = "#fcfcfb"
#: The page plane behind the charts.
PLANE = "#f9f9f7"

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

#: Categorical slots in fixed order. Never cycled, never reordered: the order is what
#: makes adjacent pairs distinguishable under colour-vision deficiency.
CATEGORICAL = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
)

#: Diverging pair for signed quantities such as percentage change. Red for an increase
#: and blue for a decrease, with a neutral grey midpoint. The choice carries no
#: judgement: a rise in TSH is not "bad", it is a rise.
DIVERGING_HIGH = "#e34948"
DIVERGING_LOW = "#2a78d6"
DIVERGING_MID = "#f0efec"

#: Single-hue ramp for continuous magnitude, light to dark.
SEQUENTIAL = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

#: The three node groups of the network diagram, each with a marker symbol so that
#: identity never rests on colour alone.
NETWORK_GROUPS = {
    "hormone": {"colour": CATEGORICAL[0], "symbol": "circle", "label": "Hormone or state"},
    "receptor": {"colour": CATEGORICAL[1], "symbol": "diamond", "label": "Receptor"},
    "effect": {"colour": CATEGORICAL[2], "symbol": "square", "label": "Tissue effect"},
}

TEMPLATE = "hpa"

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def register_template() -> None:
    """Register the application's Plotly template and make it the default.

    Safe to call repeatedly; Streamlit reruns the whole script on every interaction.
    """
    template = go.layout.Template()
    template.layout = go.Layout(
        font={"family": FONT_FAMILY, "size": 13, "color": INK_SECONDARY},
        title={"font": {"size": 16, "color": INK_PRIMARY}, "x": 0.0, "xanchor": "left"},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=list(CATEGORICAL),
        margin={"l": 70, "r": 30, "t": 56, "b": 56},
        hoverlabel={"font": {"family": FONT_FAMILY, "size": 12}, "namelength": -1},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": INK_SECONDARY},
            "title": {"text": ""},
        },
        xaxis={
            "gridcolor": GRID,
            "linecolor": AXIS,
            "zerolinecolor": AXIS,
            "tickfont": {"color": INK_MUTED},
            "title": {"font": {"color": INK_SECONDARY}},
            "automargin": True,
        },
        yaxis={
            "gridcolor": GRID,
            "linecolor": AXIS,
            "zerolinecolor": AXIS,
            "tickfont": {"color": INK_MUTED},
            "title": {"font": {"color": INK_SECONDARY}},
            "automargin": True,
        },
        colorscale={"sequential": _ramp(SEQUENTIAL)},
    )
    pio.templates[TEMPLATE] = template
    pio.templates.default = TEMPLATE


def _ramp(colours: tuple[str, ...]) -> list[list]:
    """Return a Plotly colourscale from an ordered list of hex steps.

    Parameters
    ----------
    colours : tuple of str
        Hex steps, lightest first.

    Returns
    -------
    list
        Plotly colourscale pairs.
    """
    last = len(colours) - 1
    return [[i / last, colour] for i, colour in enumerate(colours)]


def sequential_scale() -> list[list]:
    """Return the sequential colourscale for heatmaps.

    Returns
    -------
    list
        Plotly colourscale pairs, light to dark.
    """
    return _ramp(SEQUENTIAL)


def diverging_scale() -> list[list]:
    """Return the diverging colourscale, blue to grey to red.

    Returns
    -------
    list
        Plotly colourscale pairs.
    """
    return [[0.0, DIVERGING_LOW], [0.5, DIVERGING_MID], [1.0, DIVERGING_HIGH]]


def series_colour(index: int) -> str:
    """Return the categorical colour for a series position.

    Positions beyond the palette reuse the last slot rather than generating a new hue;
    callers with more series than slots should fold the tail into one group or use
    small multiples instead.

    Parameters
    ----------
    index : int
        Zero-based series position.

    Returns
    -------
    str
        A hex colour.
    """
    return CATEGORICAL[min(index, len(CATEGORICAL) - 1)]


def signed_colour(value: float) -> str:
    """Return the diverging colour for a signed value.

    Parameters
    ----------
    value : float
        The quantity; its sign chooses the pole.

    Returns
    -------
    str
        A hex colour.
    """
    return DIVERGING_HIGH if value >= 0 else DIVERGING_LOW


def apply_palette() -> None:
    """Register the template. Call once at the top of every page."""
    register_template()
