"""Propagation page: change one parameter and follow it through the system."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.downloads import download_row  # noqa: E402
from components.figures import (
    bar_change_figure,
    change_colour_legend,
    time_course_figure,
)  # noqa: E402
from components.graph_view import network_figure  # noqa: E402
from components.state import get_system  # noqa: E402
from components.theme import apply_palette  # noqa: E402
from hpa.core.steady_state import SteadyStateError  # noqa: E402
from hpa.graph.propagate import Perturbation, propagate  # noqa: E402

st.set_page_config(page_title="Propagation", page_icon="🌊", layout="wide")
apply_palette()

st.title("Propagation")
st.caption(
    "Change one parameter; see everything downstream ranked by how far it moved, how "
    "long it took to get there, and which route it took through the graph. This is the "
    "question the whole package is built around."
)

system = get_system()


@st.cache_data(show_spinner="Propagating through the system...")
def run(component: str, parameter: str, multiplier: float, horizon: float | None) -> dict:
    """Propagate one multiplicative perturbation and return a picklable summary.

    Parameters
    ----------
    component, parameter : str
        What to change.
    multiplier : float
        Factor applied to the current value.
    horizon : float or None
        Time course length in hours; chosen automatically when None.

    Returns
    -------
    dict
        The ranked table, the trajectory arrays and the steady states.
    """
    result = propagate(
        system,
        Perturbation(component, parameter, multiplier=multiplier),
        horizon=horizon,
        n_points=400,
    )
    trajectory = result.trajectory
    return {
        "frame": result.to_frame(),
        "times": trajectory.t,
        "states": {name: trajectory.y[i] for i, name in enumerate(result.system.state_names)},
        "outputs": {
            k: np.broadcast_to(np.asarray(v, dtype=float), trajectory.t.shape).copy()
            for k, v in trajectory.outputs().items()
        },
        "horizon": float(trajectory.t[-1]),
    }


with st.sidebar:
    st.header("Perturbation")
    component_key = st.selectbox(
        "Component",
        list(system.components),
        help="Which part of the system to change.",
    )
    params = system.components[component_key].params
    parameter_name = st.selectbox(
        "Parameter",
        [p for p in params.metas() if f"{component_key}.{p}" in system.adjustable_parameters()],
        help="Parameters are described in the caption below the selector.",
    )
    meta = system.parameter_meta(f"{component_key}.{parameter_name}")
    st.caption(f"**{meta.description}**")
    if meta.source:
        st.caption(f"Source: {meta.source}")

    current = float(getattr(params, parameter_name))
    if current == 0.0:
        st.error(
            f"`{parameter_name}` is zero at baseline, so a multiplier cannot move it. "
            "Use the Simulator page to set it to an absolute value."
        )
        st.stop()

    multiplier = st.select_slider(
        "Multiply by",
        options=[0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0],
        value=0.5,
        help="Halving is the default because it is large enough to see and small "
        "enough to stay in a regime the loop can still balance.",
    )
    st.caption(f"{parameter_name}: {current:.4g} → **{current * multiplier:.4g}** {meta.unit}")

    auto_horizon = st.toggle(
        "Choose the time window automatically",
        value=True,
        help="Four times the slowest time constant of the perturbed system.",
    )
    horizon = None
    if not auto_horizon:
        horizon = st.slider("Time window (hours)", 1.0, 2000.0, 336.0, 1.0)

    threshold = st.slider(
        "Hide changes smaller than (%)",
        0.0,
        10.0,
        0.5,
        0.1,
        help="Most nodes do not move at all; this trims the tail.",
    )

try:
    result = run(component_key, parameter_name, float(multiplier), horizon)
except SteadyStateError as error:
    st.error(
        "The perturbed system has no steady state. The solver reports:\n\n"
        f"```\n{error}\n```\n\nTry a smaller multiplier."
    )
    st.stop()

frame = result["frame"]
visible = frame[(frame["percent_change"].abs() >= threshold) | frame["percent_change"].isna()]
moved = visible[visible["node"] != f"{component_key}.{parameter_name}"]

st.subheader(f"{component_key}.{parameter_name} × {multiplier:g}")
st.markdown(change_colour_legend(), unsafe_allow_html=True)

if moved.empty:
    st.info("Nothing moved by more than the threshold. Try a larger multiplier.")
    st.stop()

top = st.columns(4)
for column, (_, row) in zip(top, moved.head(4).iterrows(), strict=False):
    column.metric(
        row["node"],
        f"{row['perturbed']:.4g}",
        delta=f"{row['percent_change']:+.1f}%",
        delta_color="off",
        help=f"Baseline {row['baseline']:.4g} {row['unit']}",
    )

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Ranked change")
    chart_rows = moved.head(18)
    bar = bar_change_figure(
        list(chart_rows["node"]),
        list(chart_rows["percent_change"]),
        title=f"Change at each node, {component_key}.{parameter_name} × {multiplier:g}",
        units=list(chart_rows["unit"]),
    )
    st.plotly_chart(bar, width="stretch")
    download_row(frame, bar, f"propagation_{component_key}_{parameter_name}", key="prop_bar")

with right:
    st.subheader("Propagation path")
    destination = st.selectbox(
        "Show the route to",
        list(moved["node"]),
        help="Highlights every drawn edge on a path from the changed component to " "this node.",
    )
    propagation = propagate(
        system,
        Perturbation(component_key, parameter_name, multiplier=float(multiplier)),
        with_time_course=False,
    )
    edges = propagation.highlighted_edges(destination)
    path_nodes = {n for edge in edges for n in edge}
    if edges:
        paths = propagation.paths_to(destination)
        st.caption(f"Shortest route: {' → '.join(paths[0])}")
    else:
        st.caption(
            "No drawn route. The influence travels through a coupling that is not "
            "drawn as an edge, such as a parameter shared inside one component."
        )
    graph_figure = network_figure(
        system,
        highlight_edges=edges,
        highlight_nodes=path_nodes,
        values=dict(zip(frame["node"], frame["perturbed"], strict=True)),
        selected=destination,
        height=560,
    )
    st.plotly_chart(graph_figure, width="stretch")

st.divider()

st.subheader("Getting there")
st.caption(
    "The transition from the healthy steady state to the new one. Settling time is the "
    "point after which a node stays within 5% of its final excursion — a node whose "
    "own half-life is minutes can still take weeks if it sits downstream of thyroxine."
)

course_nodes = st.multiselect(
    "Series",
    list(moved["node"]),
    default=list(moved["node"].head(3)),
    key="prop_series",
)
if course_nodes:
    series = {}
    for node in course_nodes:
        if node in result["states"]:
            series[node] = result["states"][node]
        else:
            series[node] = result["outputs"][node]
    course = time_course_figure(
        result["times"],
        series,
        title="Transition to the new steady state",
        y_title="",
        normalise=True,
        height=420,
    )
    st.plotly_chart(course, width="stretch")
    course_frame = pd.DataFrame({"time_h": result["times"], **series})
    download_row(course_frame, course, "propagation_time_course", key="prop_course")

st.divider()
st.subheader("Every node")
st.dataframe(
    visible.style.format(
        {
            "baseline": "{:.5g}",
            "perturbed": "{:.5g}",
            "absolute_change": "{:+.5g}",
            "percent_change": "{:+.2f}",
            "settling_time": "{:.1f}",
        }
    ),
    hide_index=True,
    width="stretch",
    height=400,
)
st.caption(
    f"Time window: {result['horizon']:.0f} h. A node marked as not settled was still "
    "moving when the window closed."
)
