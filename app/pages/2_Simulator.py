"""Simulator page: adjust one axis and watch it over time."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.controls import parameter_controls, reset_button  # noqa: E402
from components.downloads import download_row  # noqa: E402
from components.figures import time_course_figure  # noqa: E402
from components.state import (  # noqa: E402
    as_key,
    axis_models,
    baseline_nodes,
    get_system,
    simulate_system,
    solve_nodes,
)
from components.theme import apply_palette  # noqa: E402
from hpa.core.registry import get_axis  # noqa: E402
from hpa.core.steady_state import SteadyStateError  # noqa: E402

st.set_page_config(page_title="Simulator", page_icon="🎛️", layout="wide")
apply_palette()

st.title("Simulator")
st.caption(
    "Pick an axis, move its parameters, and see the whole coupled system respond. The "
    "sliders are generated from each parameter's declared bounds and units, so nothing "
    "here is hard-coded. Hover any slider label for its source."
)

system = get_system()
axes = axis_models()

with st.sidebar:
    st.header("Axis")
    axis_key = st.selectbox(
        "Which axis", list(axes), format_func=lambda key: axes[key], key="sim_axis"
    )
    spec = get_axis(axis_key)

    st.header("Parameters")
    st.caption(
        "The scenario handles for this axis come first; expand below for everything "
        "else it declares."
    )

    handles = [f"{axis_key}.{name}" for name in spec.scenario_handles]
    overrides = parameter_controls(system, handles, key_prefix="sim_")

    all_names = [f"{axis_key}.{name}" for name in system.components[axis_key].params.metas()]
    others = [name for name in all_names if name not in handles]
    with st.expander(f"All {len(others)} other parameters"):
        overrides.update(parameter_controls(system, others, key_prefix="sim_"))

    st.divider()
    horizon = st.slider(
        "Simulated time (hours)",
        min_value=1.0,
        max_value=2000.0,
        value=float(spec.time_unit == "min" and 12.0 or 336.0),
        step=1.0,
        help=(
            "Thyroxine has a one-week half-life, so the thyroid axis needs hundreds of "
            "hours to settle. The glucose axis settles in a couple of them."
        ),
    )
    from_baseline = st.toggle(
        "Start from the healthy steady state",
        value=True,
        help=(
            "On: the trajectory shows the transition from health into the state your "
            "parameters describe. Off: it starts from the model's own initial state."
        ),
    )
    reset_button(all_names, key_prefix="sim_", label="Reset this axis")

if overrides:
    st.info(
        "Changed: " + ", ".join(f"`{k}` = {v:.4g}" for k, v in sorted(overrides.items())),
        icon="🎚️",
    )
else:
    st.info("Every parameter is at its reference value.", icon="✅")

baseline = baseline_nodes()
try:
    perturbed = solve_nodes(as_key(overrides))
except SteadyStateError as error:
    st.error(
        "No steady state could be found for these parameters. The solver reports:\n\n"
        f"```\n{error}\n```\n\n"
        "That usually means a parameter has been pushed somewhere the loop cannot "
        "balance. Reset the axis or move it back toward its reference value."
    )
    st.stop()

component = system.components[axis_key]
axis_nodes = [n for n in system.node_names() if n.startswith(f"{axis_key}.")]
units = system.node_units()

st.subheader("Steady state")
st.caption("Where this axis settles, against the healthy baseline.")

metrics = st.columns(min(len(component.state_names), 4))
for column, state in zip(metrics, component.state_names, strict=False):
    node = f"{axis_key}.{state}"
    before, after = baseline[node], perturbed[node]
    delta = (100.0 * (after - before) / before) if before else float("nan")
    column.metric(
        f"{state} ({units.get(node, '')})",
        f"{after:.4g}",
        delta=None if np.isnan(delta) or abs(delta) < 1e-9 else f"{delta:+.1f}%",
        delta_color="off",
    )

st.divider()

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Time course")
    chosen_nodes = st.multiselect(
        "Series",
        axis_nodes,
        default=[f"{axis_key}.{name}" for name in component.state_names],
        help="Mixing units on one axis is misleading, so use the normalised view below.",
    )
    distinct_units = {units.get(n, "") for n in chosen_nodes}
    normalise = st.toggle(
        "Normalise to % of starting value",
        value=len(distinct_units) > 1,
        help=(
            "On by default when the selected series have different units: two scales "
            "on one axis cannot be compared honestly, so each series is shown relative "
            "to where it started instead."
        ),
    )
    if len(distinct_units) > 1 and not normalise:
        st.warning(
            "These series have different units. Reading them against a single axis "
            "compares numbers that are not comparable.",
            icon="📏",
        )

    if chosen_nodes:
        solution = simulate_system(
            overrides,
            horizon,
            from_baseline=from_baseline,
            n_points=600,
            max_step=0.25 if axis_key == "adrenal" else None,
        )
        series: dict[str, np.ndarray] = {}
        state_index = {name: i for i, name in enumerate(system.state_names)}
        outputs = solution.outputs()
        for node in chosen_nodes:
            if node in state_index:
                series[node] = solution.y[state_index[node]]
            else:
                series[node] = np.broadcast_to(
                    np.asarray(outputs[node], dtype=float), solution.t.shape
                )

        y_title = next(iter(distinct_units)) if len(distinct_units) == 1 else ""
        figure = time_course_figure(
            solution.t,
            series,
            title=f"{axes[axis_key]} over {horizon:g} h",
            time_unit="h",
            y_title=y_title,
            normalise=normalise,
            height=460,
        )
        st.plotly_chart(figure, width="stretch")

        frame = pd.DataFrame({"time_h": solution.t, **series})
        download_row(frame, figure, f"{axis_key}_time_course", key="sim_course")
    else:
        st.info("Select at least one series.")

with right:
    st.subheader("All nodes")
    st.caption("Baseline against the current parameters, for this axis.")
    table = pd.DataFrame(
        {
            "node": axis_nodes,
            "baseline": [baseline[n] for n in axis_nodes],
            "current": [perturbed[n] for n in axis_nodes],
            "unit": [units.get(n, "") for n in axis_nodes],
        }
    )
    table["% change"] = np.where(
        table["baseline"] != 0,
        100.0 * (table["current"] - table["baseline"]) / table["baseline"],
        np.nan,
    )
    st.dataframe(table, hide_index=True, width="stretch", height=420)
    download_row(table, None, f"{axis_key}_steady_state", key="sim_table")

    if axis_key == "adrenal":
        st.info(
            "The adrenal axis has a circadian drive, switched off by default so that a "
            "steady state exists. Set `circadian_amplitude` to 1.0 in the sidebar and "
            "simulate 72 hours to see the daily rhythm.",
            icon="🌅",
        )

st.divider()
with st.expander("About this axis"):
    st.markdown(spec.description)
    st.markdown("**References**")
    for reference in spec.references:
        st.markdown(f"- {reference}")
