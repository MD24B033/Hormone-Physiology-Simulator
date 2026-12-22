"""The endocrine network diagram.

Nodes are laid out by component in vertical lanes rather than by a force-directed
algorithm, because the graph is small, its structure is known, and a reproducible
layout is far easier to read than one that rearranges itself on every run.

Colour carries only three groups -- hormone, receptor, tissue effect -- because a
scatter-like form puts arbitrary pairs of colours side by side and only three slots of
the palette clear that stricter separation gate. The individual axes are distinguished
by their lane and their labels instead. Marker symbol repeats the group, so the
grouping survives greyscale printing and colour-vision deficiency.

Inhibitory edges are dashed and stimulatory edges solid, so the sign of an influence is
not carried by colour either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import networkx as nx
import plotly.graph_objects as go

from components.theme import AXIS, INK_MUTED, INK_PRIMARY, NETWORK_GROUPS, SURFACE

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from collections.abc import Iterable, Mapping

    from hpa.graph.build import EndocrineSystem

__all__ = ["lane_layout", "network_figure", "node_group"]

#: Left-to-right order of the lanes. Components not listed are appended.
LANE_ORDER = ("thyroid", "adrenal", "glucose", "tr", "gr", "ir")

HIGHLIGHT = "#0b0b0b"


def node_group(system: EndocrineSystem, node: str) -> str:
    """Return the colour group of a node.

    Parameters
    ----------
    system : EndocrineSystem
        The system.
    node : str
        Node name.

    Returns
    -------
    str
        One of ``"hormone"``, ``"receptor"`` or ``"effect"``.
    """
    component = node.split(".", 1)[0]
    if component in system.effects:
        return "effect"
    if component in {"tr", "gr", "ir", "tshr"}:
        return "receptor"
    return "hormone"


def lane_layout(system: EndocrineSystem) -> dict[str, tuple[float, float]]:
    """Return a reproducible position for every node.

    Each component gets a vertical lane, with its nodes stacked in declaration order so
    that a hormone sits above the quantities derived from it. Effects share a final
    lane.

    Parameters
    ----------
    system : EndocrineSystem
        The system.

    Returns
    -------
    dict of str to tuple of float
        Node name to ``(x, y)``.
    """
    lanes: dict[str, list[str]] = {}
    for node in system.node_names():
        lanes.setdefault(node.split(".", 1)[0], []).append(node)

    ordered = [key for key in LANE_ORDER if key in lanes]
    ordered += [key for key in lanes if key not in ordered and key not in system.effects]
    effect_lane = [key for key in lanes if key in system.effects]

    positions: dict[str, tuple[float, float]] = {}
    for column, key in enumerate(ordered):
        nodes = lanes[key]
        offset = (len(nodes) - 1) / 2.0
        for row, node in enumerate(nodes):
            positions[node] = (float(column), offset - row)

    column = float(len(ordered))
    effect_nodes = [node for key in effect_lane for node in lanes[key]]
    offset = (len(effect_nodes) - 1) / 2.0
    for row, node in enumerate(effect_nodes):
        positions[node] = (column, offset - row)
    return positions


def network_figure(
    system: EndocrineSystem,
    *,
    highlight_edges: Iterable[tuple[str, str]] = (),
    highlight_nodes: Iterable[str] = (),
    values: Mapping[str, float] | None = None,
    selected: str | None = None,
    height: int = 620,
) -> go.Figure:
    """Return the endocrine graph as a Plotly figure.

    Parameters
    ----------
    system : EndocrineSystem
        The system to draw.
    highlight_edges : iterable of tuple
        Edges to draw in ink rather than grey, for showing a propagation path.
    highlight_nodes : iterable of str
        Nodes to ring, usually those on a highlighted path.
    values : mapping, optional
        Node name to value, shown in the hover text.
    selected : str, optional
        A node to mark as currently selected.
    height : int
        Figure height.

    Returns
    -------
    plotly.graph_objects.Figure
        The diagram. Each node's ``customdata`` is its name, so a click selection can
        be mapped back to a node.
    """
    graph = system.graph()
    positions = lane_layout(system)
    units = system.node_units()
    highlighted = {tuple(edge) for edge in highlight_edges}
    ringed = set(highlight_nodes)

    figure = go.Figure()
    _add_edges(figure, graph, positions, highlighted)
    _add_nodes(figure, system, graph, positions, units, values, ringed, selected)

    figure.update_layout(
        height=height,
        showlegend=True,
        hovermode="closest",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        xaxis={
            "visible": False,
            "range": [-0.6, max(x for x, _ in positions.values()) + 0.8],
        },
        yaxis={"visible": False, "scaleanchor": None},
        plot_bgcolor=SURFACE,
    )
    return figure


def _add_edges(
    figure: go.Figure,
    graph: nx.DiGraph,
    positions: dict[str, tuple[float, float]],
    highlighted: set[tuple[str, str]],
) -> None:
    """Draw the edges, splitting them into four styled groups.

    Stimulatory edges are solid and inhibitory ones dashed, and each is drawn in a
    recessive grey unless it lies on a highlighted path.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure to add to.
    graph : networkx.DiGraph
        The influence graph.
    positions : dict
        Node positions.
    highlighted : set of tuple
        Edges to emphasise.
    """
    groups: dict[tuple[str, bool], list[tuple[float | None, float | None]]] = {
        ("+", False): [],
        ("-", False): [],
        ("+", True): [],
        ("-", True): [],
    }
    for source, target, data in graph.edges(data=True):
        if source not in positions or target not in positions:
            continue
        sign = data.get("sign", "+")
        key = (sign if sign in {"+", "-"} else "+", (source, target) in highlighted)
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        groups[key].extend([(x0, y0), (x1, y1), (None, None)])

    styles = {
        ("+", False): (AXIS, 1.0, "solid", "Stimulates"),
        ("-", False): (AXIS, 1.0, "dash", "Inhibits"),
        ("+", True): (HIGHLIGHT, 2.5, "solid", "On the path (stimulates)"),
        ("-", True): (HIGHLIGHT, 2.5, "dash", "On the path (inhibits)"),
    }
    for key, points in groups.items():
        if not points:
            continue
        colour, width, dash, name = styles[key]
        figure.add_trace(
            go.Scatter(
                x=[p[0] for p in points],
                y=[p[1] for p in points],
                mode="lines",
                line={"color": colour, "width": width, "dash": dash},
                name=name,
                hoverinfo="skip",
                showlegend=key[1] is False,
            )
        )


def _add_nodes(
    figure: go.Figure,
    system: EndocrineSystem,
    graph: nx.DiGraph,
    positions: dict[str, tuple[float, float]],
    units: dict[str, str],
    values: Mapping[str, float] | None,
    ringed: set[str],
    selected: str | None,
) -> None:
    """Draw the nodes, one trace per colour group.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure to add to.
    system : EndocrineSystem
        The system, for group lookup.
    graph : networkx.DiGraph
        The influence graph, for node metadata.
    positions : dict
        Node positions.
    units : dict
        Node units.
    values : mapping, optional
        Node values for the hover.
    ringed : set of str
        Nodes to ring.
    selected : str, optional
        The currently selected node.
    """
    grouped: dict[str, list[str]] = {}
    for node in positions:
        grouped.setdefault(node_group(system, node), []).append(node)

    for group, nodes in grouped.items():
        style = NETWORK_GROUPS[group]
        hover = []
        for node in nodes:
            unit = units.get(node, "")
            if values is not None and node in values:
                hover.append(f"{node}<br>{values[node]:.4g} {unit}".strip())
            else:
                hover.append(f"{node}<br>{unit}".strip())
        figure.add_trace(
            go.Scatter(
                x=[positions[n][0] for n in nodes],
                y=[positions[n][1] for n in nodes],
                mode="markers+text",
                name=style["label"],
                marker={
                    "size": [18 if n == selected else 14 for n in nodes],
                    "color": style["colour"],
                    "symbol": style["symbol"],
                    "line": {
                        "width": [3 if (n in ringed or n == selected) else 1.5 for n in nodes],
                        "color": [
                            HIGHLIGHT if (n in ringed or n == selected) else SURFACE for n in nodes
                        ],
                    },
                },
                text=[graph.nodes[n].get("label", n.split(".", 1)[-1]) for n in nodes],
                textposition="middle right",
                textfont={"size": 11, "color": INK_PRIMARY},
                customdata=nodes,
                hovertext=hover,
                hoverinfo="text",
            )
        )

    for column, label in _lane_labels(positions).items():
        figure.add_annotation(
            x=column,
            y=max(y for _, y in positions.values()) + 0.9,
            text=f"<b>{label}</b>",
            showarrow=False,
            font={"size": 12, "color": INK_MUTED},
            xanchor="left",
        )


def _lane_labels(positions: dict[str, tuple[float, float]]) -> dict[float, str]:
    """Return the heading for each lane.

    A lane normally holds one component and takes its name. The effects share a lane,
    so a column holding several components is headed "effects" rather than being
    labelled after whichever of them happens to come first.

    Parameters
    ----------
    positions : dict
        Node positions.

    Returns
    -------
    dict of float to str
        Column position to heading.
    """
    components: dict[float, list[str]] = {}
    for node, (x, _) in positions.items():
        component = node.split(".", 1)[0]
        if component not in components.setdefault(x, []):
            components[x].append(component)
    return {x: names[0] if len(names) == 1 else "effects" for x, names in components.items()}
