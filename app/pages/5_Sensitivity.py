"""Sensitivity page: which parameters actually matter, locally and globally."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.downloads import download_row  # noqa: E402
from components.figures import (
    heatmap_figure,
    line_figure,
    sobol_figure,
    tornado_figure,
)  # noqa: E402
from components.state import baseline_nodes, get_system  # noqa: E402
from components.theme import apply_palette  # noqa: E402
from hpa.analysis.local_sensitivity import tornado  # noqa: E402
from hpa.analysis.sobol import sobol_indices  # noqa: E402
from hpa.analysis.sweeps import sweep_1d, sweep_2d  # noqa: E402

st.set_page_config(page_title="Sensitivity", page_icon="📊", layout="wide")
apply_palette()

st.title("Sensitivity")
st.caption(
    "Which parameters move a given output, and by how much. Local analysis answers "
    "that at the healthy baseline; global analysis answers it across a whole range of "
    "parameter values, which matters because a feedback axis is nowhere near linear."
)

system = get_system()
baseline = baseline_nodes()
nodes = system.node_names()
parameters = system.adjustable_parameters()


@st.cache_data(show_spinner="Computing elasticities — two steady-state solves per parameter...")
def elasticities(output: str) -> pd.DataFrame:
    """Return the full ranked elasticity table for one output.

    Computed once per output and sliced by the callers. Asking for the top 12 and the
    top 6 separately would be two cache entries and twice the work, and the work is a
    pair of steady-state solves for every parameter in the system.

    Parameters
    ----------
    output : str
        Node name.

    Returns
    -------
    pandas.DataFrame
        Every parameter that moves this output, ranked.
    """
    return tornado(system, output, top=len(system.adjustable_parameters()))


@st.cache_data(show_spinner="Sampling the parameter space — this takes a while...")
def global_indices(
    output: str, chosen: tuple[str, ...], samples: int, span: float
) -> tuple[pd.DataFrame, int]:
    """Return Sobol indices and the diagnostics.

    Parameters
    ----------
    output : str
        Node name.
    chosen : tuple of str
        Parameters to vary.
    samples : int
        Base sample size.
    span : float
        Fractional half-width of the sampling range.

    Returns
    -------
    tuple
        Index table and evaluation count for a complete sampling design.
    """
    result = sobol_indices(system, output, list(chosen), n_samples=samples, span=span)
    return result.indices, result.n_evaluations


@st.cache_data(show_spinner="Sweeping...")
def sweep_one(parameter: str, output: str, points: int) -> pd.DataFrame:
    """Return a one-dimensional sweep.

    Parameters
    ----------
    parameter : str
        Fully qualified parameter name.
    output : str
        Node to record.
    points : int
        Number of points.

    Returns
    -------
    pandas.DataFrame
        The sweep.
    """
    return sweep_1d(system, parameter, outputs=[output], n=points)


@st.cache_data(show_spinner="Sweeping a grid — this takes a while...")
def sweep_two(x: str, y: str, output: str, points: int) -> pd.DataFrame:
    """Return a two-dimensional sweep.

    Parameters
    ----------
    x, y : str
        Fully qualified parameter names for the two axes.
    output : str
        Node to record.
    points : int
        Points per axis.

    Returns
    -------
    pandas.DataFrame
        The grid.
    """
    return sweep_2d(system, x, y, output, n=points)


default_output = nodes.index("metabolic_rate.value") if "metabolic_rate.value" in nodes else 0
output = st.selectbox("Output of interest", nodes, index=default_output)
st.caption(
    f"Baseline **{baseline[output]:.5g} {system.node_units().get(output, '')}**. "
    "Everything below describes how this quantity responds."
)

tab_local, tab_global, tab_sweep = st.tabs(
    ["Local (tornado)", "Global (Sobol)", "Parameter sweeps"]
)

with tab_local:
    st.caption(
        "Elasticity is the normalised derivative: the percentage change in the output "
        "per 1% change in the parameter. Normalising is what makes parameters in "
        "different units comparable, so the ranking means something. This is a local "
        "measure — it describes the system at the healthy baseline and not elsewhere."
    )
    top = st.slider("How many parameters", 5, 25, 12, 1)
    frame = elasticities(output).head(top)
    if frame.empty:
        st.info("No parameter moves this output measurably.")
    else:
        figure = tornado_figure(frame, output=output)
        st.plotly_chart(figure, width="stretch")
        st.dataframe(
            frame.style.format({"elasticity": "{:+.4f}", "baseline_output": "{:.5g}"}),
            hide_index=True,
            width="stretch",
        )
        download_row(frame, figure, f"tornado_{output}", key="sens_local")
        st.caption(
            "An elasticity of +1 means the output moves with the parameter one for "
            "one; 0 means this parameter does not reach the output at all."
        )

with tab_global:
    st.caption(
        "Sobol indices decompose the variance of the output across a whole range of "
        "parameter values. **First order** is what a parameter explains on its own; "
        "**total** adds what it explains through interactions. A small first order with "
        "a large total means the parameter only matters in combination with others, "
        "which in a feedback loop is the common case."
    )
    st.warning(
        "Every sample is a steady-state solve, so this is the slowest thing in the "
        "app: the sampler needs N × (parameters + 2) of them.",
        icon="⏳",
    )

    ranked = elasticities(output)
    suggested = list(ranked["parameter"]) if not ranked.empty else []
    chosen = st.multiselect(
        "Parameters to vary",
        parameters,
        default=suggested[:4],
        help="Pre-filled with the parameters the local analysis ranked highest.",
    )
    columns = st.columns(2)
    samples = columns[0].select_slider("Base sample size", [16, 32, 64, 128, 256], value=32)
    span = columns[1].slider(
        "Range around each value (±)",
        0.1,
        0.9,
        0.4,
        0.05,
        help="The full declared range of every parameter at once produces "
        "combinations the solver cannot balance, so sampling is centred on the "
        "current values.",
    )

    if len(chosen) < 2:
        st.info(
            "Pick at least two parameters: a variance decomposition over one is " "not meaningful."
        )
    else:
        st.caption(f"That is {samples * (len(chosen) + 2)} steady-state solves.")
        if st.button("Run Sobol analysis", type="primary"):
            try:
                indices, evaluations = global_indices(
                    output, tuple(chosen), int(samples), float(span)
                )
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            figure = sobol_figure(indices, output=output)
            st.plotly_chart(figure, width="stretch")
            st.success(f"All {evaluations} samples solved.")
            st.dataframe(
                indices.style.format(
                    {"S1": "{:.4f}", "S1_conf": "{:.4f}", "ST": "{:.4f}", "ST_conf": "{:.4f}"}
                ),
                hide_index=True,
                width="stretch",
            )
            download_row(indices, figure, f"sobol_{output}", key="sens_global")

with tab_sweep:
    st.caption(
        "Sweeps re-solve the steady state at every point, each starting from the "
        "previous solution so the solver stays on the same branch of the nonlinear "
        "system rather than jumping to a different fixed point partway along."
    )

    one, two = st.columns(2, gap="large")

    with one:
        st.subheader("One parameter")
        parameter = st.selectbox("Parameter", parameters, key="sweep_1d_param")
        points = st.slider("Points", 5, 60, 25, 1, key="sweep_1d_points")
        meta = system.parameter_meta(parameter)
        if meta.bounds is None:
            st.info("This parameter declares no bounds, so there is no range to sweep.")
        else:
            frame = sweep_one(parameter, output, points)
            figure = line_figure(
                frame[parameter].to_numpy(),
                {output: frame[output].to_numpy()},
                title=f"{output} against {parameter}",
                x_title=f"{parameter} ({meta.unit})",
                y_title=f"{output} ({system.node_units().get(output, '')})",
                log_x=meta.log_scale,
                height=400,
            )
            st.plotly_chart(figure, width="stretch")
            download_row(frame, figure, f"sweep_{parameter}_{output}", key="sens_sweep1")

    with two:
        st.subheader("Two parameters")
        x_parameter = st.selectbox("X axis", parameters, key="sweep_2d_x")
        y_parameter = st.selectbox(
            "Y axis",
            [p for p in parameters if p != x_parameter],
            key="sweep_2d_y",
        )
        grid_points = st.slider("Points per axis", 4, 20, 9, 1, key="sweep_2d_points")
        st.caption(f"That is {grid_points**2} steady-state solves.")
        if st.button("Compute heatmap"):
            grid = sweep_two(x_parameter, y_parameter, output, grid_points)
            figure = heatmap_figure(
                grid,
                title=f"{output} across both parameters",
                x_title=x_parameter,
                y_title=y_parameter,
                colourbar_title=system.node_units().get(output, ""),
                diverging_around=baseline[output],
            )
            st.plotly_chart(figure, width="stretch")
            st.caption(
                "Colour diverges around the healthy baseline: red is above it, blue "
                "below, grey at it."
            )
            download_row(grid, figure, f"heatmap_{output}", index=True, key="sens_sweep2")
