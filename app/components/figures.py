"""Plotly figure factories.

Every chart in the app is built here so that the mark specification is applied once:
2px lines, 8px markers, rounded bar ends, recessive grid and axes, a legend whenever
there is more than one series and none when there is only one, and a hover layer on
everything.

Colour follows :mod:`components.theme`: categorical slots in fixed order for identity,
a diverging blue-to-red scale for signed change, and a single-hue blue ramp for
magnitude. No chart uses two y-axes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from components.theme import (
    AXIS,
    DIVERGING_HIGH,
    DIVERGING_LOW,
    GRID,
    INK_MUTED,
    INK_SECONDARY,
    diverging_scale,
    sequential_scale,
    series_colour,
    signed_colour,
)

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Mapping, Sequence

    import pandas as pd

__all__ = [
    "bar_change_figure",
    "dose_response_figure",
    "heatmap_figure",
    "line_figure",
    "sobol_figure",
    "time_course_figure",
    "tornado_figure",
]

LINE_WIDTH = 2
MARKER_SIZE = 8
BAR_CORNER_RADIUS = 4


def _finalise(figure: go.Figure, *, n_series: int, height: int = 420) -> go.Figure:
    """Apply the shared layout rules to a finished figure.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.
    n_series : int
        How many series it shows; a single series needs no legend because the title
        names it.
    height : int
        Figure height in pixels.

    Returns
    -------
    plotly.graph_objects.Figure
        The same figure.
    """
    figure.update_layout(showlegend=n_series > 1, height=height)
    return figure


def time_course_figure(
    times: np.ndarray,
    series: Mapping[str, np.ndarray],
    *,
    title: str = "",
    time_unit: str = "h",
    y_title: str = "",
    normalise: bool = False,
    height: int = 420,
) -> go.Figure:
    """Return a line chart of one or more trajectories against time.

    Parameters
    ----------
    times : numpy.ndarray
        Time points.
    series : mapping
        Label to values. Labels appear in the legend in insertion order.
    title : str
        Chart title.
    time_unit : str
        Unit for the x-axis label.
    y_title : str
        Label for the y-axis. When several series carry different units, pass a
        normalised view instead of mixing scales on one axis.
    normalise : bool
        Plot each series as a percentage of its own first value, which is how several
        quantities with different units can share one axis honestly.
    height : int
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    figure = go.Figure()
    for index, (label, values) in enumerate(series.items()):
        plotted = np.asarray(values, dtype=float)
        if normalise:
            reference = plotted[0] if plotted.size and plotted[0] != 0 else 1.0
            plotted = 100.0 * plotted / reference
        figure.add_trace(
            go.Scatter(
                x=times,
                y=plotted,
                mode="lines",
                name=label,
                line={"width": LINE_WIDTH, "color": series_colour(index)},
                hovertemplate=f"<b>{label}</b><br>%{{y:.4g}}<extra></extra>",
            )
        )
    figure.update_layout(
        title=title,
        xaxis_title=f"Time ({time_unit})",
        yaxis_title="% of starting value" if normalise else y_title,
        hovermode="x unified",
    )
    if normalise:
        figure.add_hline(y=100.0, line={"color": AXIS, "width": 1, "dash": "dot"})
    return _finalise(figure, n_series=len(series), height=height)


def line_figure(
    x: np.ndarray,
    series: Mapping[str, np.ndarray],
    *,
    title: str = "",
    x_title: str = "",
    y_title: str = "",
    log_x: bool = False,
    markers: Sequence[tuple[float, float, str]] = (),
    height: int = 420,
) -> go.Figure:
    """Return a general line chart, optionally on a logarithmic x-axis.

    Parameters
    ----------
    x : numpy.ndarray
        The x values.
    series : mapping
        Label to y values.
    title : str
        Chart title.
    x_title, y_title : str
        Axis labels.
    log_x : bool
        Whether the x-axis is logarithmic, as a dose-response curve needs.
    markers : sequence of tuple
        Points to annotate, each ``(x, y, label)``.
    height : int
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    figure = go.Figure()
    for index, (label, values) in enumerate(series.items()):
        figure.add_trace(
            go.Scatter(
                x=x,
                y=np.asarray(values, dtype=float),
                mode="lines",
                name=label,
                line={"width": LINE_WIDTH, "color": series_colour(index)},
                hovertemplate=f"<b>{label}</b><br>x %{{x:.4g}}<br>y %{{y:.4g}}<extra></extra>",
            )
        )
    for mx, my, label in markers:
        figure.add_trace(
            go.Scatter(
                x=[mx],
                y=[my],
                mode="markers+text",
                marker={
                    "size": MARKER_SIZE + 2,
                    "color": INK_SECONDARY,
                    "line": {"width": 2, "color": "#fcfcfb"},
                },
                text=[label],
                textposition="top center",
                textfont={"color": INK_SECONDARY},
                showlegend=False,
                hovertemplate=f"<b>{label}</b><br>%{{x:.4g}}<extra></extra>",
            )
        )
    figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
    )
    if log_x:
        figure.update_xaxes(type="log")
    return _finalise(figure, n_series=len(series), height=height)


def bar_change_figure(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str = "",
    x_title: str = "% change from baseline",
    units: Sequence[str] = (),
    height: int | None = None,
) -> go.Figure:
    """Return a horizontal bar chart of signed change, ranked by magnitude.

    Parameters
    ----------
    labels : sequence of str
        Node names, most affected first.
    values : sequence of float
        Signed changes.
    title : str
        Chart title.
    x_title : str
        Label for the value axis.
    units : sequence of str
        Optional unit per row, shown in the hover.
    height : int, optional
        Figure height; scaled to the number of rows when omitted.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    values = list(values)
    labels = list(labels)
    colours = [signed_colour(v) for v in values]
    hover_units = list(units) if units else [""] * len(labels)

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colours, "cornerradius": BAR_CORNER_RADIUS},
            customdata=hover_units,
            hovertemplate="<b>%{y}</b><br>%{x:+.3g}%<br>%{customdata}<extra></extra>",
            text=[f"{v:+.3g}%" for v in values],
            textposition="outside",
            textfont={"color": INK_SECONDARY},
            showlegend=False,
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis={"autorange": "reversed"},
        bargap=0.35,
    )
    figure.add_vline(x=0.0, line={"color": AXIS, "width": 1})
    return _finalise(figure, n_series=1, height=height or max(280, 34 * len(labels) + 140))


def tornado_figure(
    frame: pd.DataFrame,
    *,
    output: str,
    parameter_column: str = "parameter",
    value_column: str = "elasticity",
    height: int | None = None,
) -> go.Figure:
    """Return a tornado chart of elasticities.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows from :func:`hpa.analysis.local_sensitivity.tornado`.
    output : str
        The node the elasticities refer to, named in the title.
    parameter_column, value_column : str
        Column names.
    height : int, optional
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    labels = list(frame[parameter_column])
    values = [float(v) for v in frame[value_column]]
    descriptions = list(frame.get("description", [""] * len(labels)))

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": [signed_colour(v) for v in values], "cornerradius": BAR_CORNER_RADIUS},
            customdata=descriptions,
            hovertemplate=("<b>%{y}</b><br>elasticity %{x:+.3g}<br>%{customdata}<extra></extra>"),
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            textfont={"color": INK_SECONDARY},
            showlegend=False,
        )
    )
    figure.update_layout(
        title=f"What moves {output}",
        xaxis_title="Elasticity: % change in output per 1% change in parameter",
        yaxis={"autorange": "reversed"},
        bargap=0.35,
    )
    figure.add_vline(x=0.0, line={"color": AXIS, "width": 1})
    return _finalise(figure, n_series=1, height=height or max(280, 34 * len(labels) + 140))


def sobol_figure(frame: pd.DataFrame, *, output: str, height: int | None = None) -> go.Figure:
    """Return a grouped bar chart of first-order and total Sobol indices.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows from :func:`hpa.analysis.sobol.sobol_indices`.
    output : str
        The node analysed.
    height : int, optional
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    labels = list(frame["parameter"])
    figure = go.Figure()
    for index, (column, confidence, name) in enumerate(
        [("S1", "S1_conf", "First order (alone)"), ("ST", "ST_conf", "Total (with interactions)")]
    ):
        figure.add_trace(
            go.Bar(
                x=labels,
                y=frame[column],
                name=name,
                marker={"color": series_colour(index), "cornerradius": BAR_CORNER_RADIUS},
                error_y={
                    "type": "data",
                    "array": frame[confidence],
                    "color": INK_MUTED,
                    "thickness": 1,
                    "width": 4,
                },
                hovertemplate=f"<b>%{{x}}</b><br>{name}: %{{y:.3f}}<extra></extra>",
            )
        )
    figure.update_layout(
        title=f"Variance in {output} explained by each parameter",
        yaxis_title="Share of output variance",
        barmode="group",
        bargap=0.3,
        bargroupgap=0.08,
        hovermode="closest",
    )
    figure.update_xaxes(tickangle=-30)
    return _finalise(figure, n_series=2, height=height or 460)


def heatmap_figure(
    frame: pd.DataFrame,
    *,
    title: str = "",
    x_title: str = "",
    y_title: str = "",
    colourbar_title: str = "",
    diverging_around: float | None = None,
    height: int = 520,
) -> go.Figure:
    """Return a heatmap of a two-dimensional sweep.

    Parameters
    ----------
    frame : pandas.DataFrame
        Grid from :func:`hpa.analysis.sweeps.sweep_2d`: index is the y parameter,
        columns the x parameter.
    title : str
        Chart title.
    x_title, y_title : str
        Axis labels.
    colourbar_title : str
        Label for the colour bar.
    diverging_around : float, optional
        When given, use the diverging scale centred on this value, which suits a grid
        of change relative to a baseline. Otherwise a single-hue magnitude ramp.
    height : int
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    values = frame.to_numpy(dtype=float)
    if diverging_around is None:
        scale, midpoint, span = sequential_scale(), None, None
    else:
        scale = diverging_scale()
        reach = float(np.nanmax(np.abs(values - diverging_around))) or 1.0
        midpoint = diverging_around
        span = (diverging_around - reach, diverging_around + reach)

    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=[float(c) for c in frame.columns],
            y=[float(i) for i in frame.index],
            colorscale=scale,
            zmid=midpoint,
            zmin=span[0] if span else None,
            zmax=span[1] if span else None,
            colorbar={
                "title": {"text": colourbar_title, "font": {"color": INK_SECONDARY}},
                "tickfont": {"color": INK_MUTED},
                "outlinewidth": 0,
                "thickness": 14,
            },
            hovertemplate="%{x:.4g}, %{y:.4g}<br><b>%{z:.4g}</b><extra></extra>",
        )
    )
    figure.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title)
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(showgrid=False)
    return _finalise(figure, n_series=1, height=height)


def dose_response_figure(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    title: str = "",
    x_title: str = "Free ligand concentration",
    y_title: str = "Fraction of maximum",
    markers: Sequence[tuple[float, float, str]] = (),
    height: int = 440,
) -> go.Figure:
    """Return a dose-response chart on a logarithmic concentration axis.

    Parameters
    ----------
    curves : mapping
        Label to ``(x, y)`` arrays.
    title : str
        Chart title.
    x_title, y_title : str
        Axis labels.
    markers : sequence of tuple
        Points to annotate, each ``(x, y, label)``.
    height : int
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The chart.
    """
    figure = go.Figure()
    for index, (label, (x, y)) in enumerate(curves.items()):
        figure.add_trace(
            go.Scatter(
                x=np.asarray(x, dtype=float),
                y=np.asarray(y, dtype=float),
                mode="lines",
                name=label,
                line={"width": LINE_WIDTH, "color": series_colour(index)},
                hovertemplate=f"<b>{label}</b><br>%{{x:.4g}} -> %{{y:.3f}}<extra></extra>",
            )
        )
    for mx, my, label in markers:
        figure.add_trace(
            go.Scatter(
                x=[mx],
                y=[my],
                mode="markers+text",
                marker={
                    "size": MARKER_SIZE + 2,
                    "color": INK_SECONDARY,
                    "line": {"width": 2, "color": "#fcfcfb"},
                },
                text=[label],
                textposition="middle right",
                textfont={"color": INK_SECONDARY},
                showlegend=False,
                hovertemplate=f"<b>{label}</b><br>%{{x:.4g}}<extra></extra>",
            )
        )
    figure.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title, hovermode="x unified"
    )
    figure.update_xaxes(type="log")
    figure.update_yaxes(range=[-0.03, 1.03], gridcolor=GRID)
    return _finalise(figure, n_series=len(curves), height=height)


def change_colour_legend() -> str:
    """Return a one-line caption explaining the diverging colours.

    Returns
    -------
    str
        Markdown text naming what each pole means.
    """
    return (
        f"<span style='color:{DIVERGING_HIGH}'>&#9632;</span> increase &nbsp; "
        f"<span style='color:{DIVERGING_LOW}'>&#9632;</span> decrease"
    )
