"""Overview page: the endocrine graph and the equations behind each node."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.downloads import download_row  # noqa: E402
from components.graph_view import network_figure  # noqa: E402
from components.state import baseline_nodes, get_system  # noqa: E402
from components.theme import apply_palette  # noqa: E402

st.set_page_config(page_title="Overview", page_icon="🕸️", layout="wide")
apply_palette()

st.title("Overview")
st.caption(
    "The whole system as one graph. Solid arrows stimulate, dashed arrows inhibit. "
    "Click a node — or pick one below — to read the equations that govern it. Colour "
    "marks the kind of node, not which axis it belongs to; the axes are the lanes."
)

system = get_system()
values = baseline_nodes()

selected = st.session_state.get("overview_selected")

figure = network_figure(system, values=values, selected=selected)
event = st.plotly_chart(
    figure,
    width="stretch",
    on_select="rerun",
    selection_mode="points",
    key="overview_graph",
)

points = (event.get("selection", {}) or {}).get("points", []) if event else []
if points:
    payload = points[0].get("customdata")
    if isinstance(payload, list):
        payload = payload[0] if payload else None
    if payload and payload != selected:
        st.session_state["overview_selected"] = payload
        st.rerun()

st.divider()

node_names = system.node_names()
default_index = node_names.index(selected) if selected in node_names else 0
chosen = st.selectbox(
    "Node",
    node_names,
    index=default_index,
    help="Clicking the diagram selects a node here too.",
)
if chosen != selected:
    st.session_state["overview_selected"] = chosen
    selected = chosen

component_key = selected.split(".", 1)[0]
units = system.node_units()

left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader(selected)
    st.metric(
        "Baseline value",
        f"{values[selected]:.5g}",
        help=f"Unit: {units.get(selected, 'dimensionless')}",
    )
    st.caption(f"Unit: **{units.get(selected, 'dimensionless')}**")

    graph = system.graph()
    inbound = [
        (source, graph[source][selected].get("sign", "+"), graph[source][selected].get("label", ""))
        for source in graph.predecessors(selected)
    ]
    outbound = [
        (target, graph[selected][target].get("sign", "+"), graph[selected][target].get("label", ""))
        for target in graph.successors(selected)
    ]

    if inbound:
        st.markdown("**Influenced by**")
        for source, sign, label in inbound:
            arrow = "→" if sign == "+" else "⊣"
            st.markdown(f"- `{source}` {arrow} *{label or 'influences it'}*")
    if outbound:
        st.markdown("**Influences**")
        for target, sign, label in outbound:
            arrow = "→" if sign == "+" else "⊣"
            st.markdown(f"- {arrow} `{target}` *{label or ''}*")
    if not inbound and not outbound:
        st.info("This node has no drawn edges; it is read directly from the state vector.")

with right:
    if component_key in system.components:
        component = system.components[component_key]
        st.subheader(f"Equations — {component_key}")
        st.caption(component.description or "")
        for equation in component.latex():
            st.latex(equation)

        st.markdown("**States**")
        st.dataframe(
            pd.DataFrame(
                {
                    "state": [s.name for s in component.states],
                    "unit": [s.unit for s in component.states],
                    "baseline": [s.initial for s in component.states],
                    "description": [s.description for s in component.states],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Time unit: **{component.time_unit}**")
    else:
        effect = system.effects[component_key]
        st.subheader(f"Effect — {effect.display_name}")
        st.latex(effect.latex())
        st.markdown(effect.description)
        st.warning(
            "This mapping is **phenomenological**: a curve shape with the right sign "
            "and roughly the right magnitude, fitted to clinical endpoints rather than "
            "derived from mechanism.",
            icon="📐",
        )
        st.caption(f"Source: {effect.source}")

st.divider()
st.subheader("Every node at baseline")
st.caption(
    "The table behind the diagram. Three of the chart colours sit below the contrast "
    "threshold on this surface, so the numbers are always available here as well."
)

table = pd.DataFrame(
    {
        "node": node_names,
        "value": [values[n] for n in node_names],
        "unit": [units.get(n, "") for n in node_names],
        "kind": ["state" if n in system.state_names else "derived" for n in node_names],
    }
)
st.dataframe(table, hide_index=True, width="stretch", height=360)
download_row(table, figure, "endocrine_graph_baseline", key="overview")
