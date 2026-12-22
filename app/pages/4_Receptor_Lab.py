"""Receptor lab: occupancy, response, spare receptors and desensitisation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.downloads import download_row  # noqa: E402
from components.figures import dose_response_figure, line_figure, time_course_figure  # noqa: E402
from components.state import receptors  # noqa: E402
from components.theme import apply_palette  # noqa: E402
from hpa.analysis.dose_response import (  # noqa: E402
    dose_response_curve,
    dose_response_summary,
    receptor_reserve_series,
)
from hpa.core.registry import build_receptor_dynamics, get_hormone, get_receptor  # noqa: E402
from hpa.core.solve import simulate  # noqa: E402

st.set_page_config(page_title="Receptor lab", page_icon="🔑", layout="wide")
apply_palette()

st.title("Receptor lab")
st.caption(
    "How much hormone is bound, how much response that produces, and why those are not "
    "the same question. Receptor number and sensitivity are adjustable; the curves and "
    "the dynamics update together because both come from the same parameters."
)

available = receptors()

with st.sidebar:
    st.header("Receptor")
    key = st.selectbox("Which receptor", list(available), format_func=lambda k: available[k])
    spec = get_receptor(key)
    hormone = get_hormone(spec.ligand)
    st.caption(f"Ligand: **{hormone.display_name}** ({hormone.symbol})")

    st.header("Receptor state")
    density = st.slider(
        "Receptor density (× normal)",
        0.01,
        2.0,
        1.0,
        0.01,
        help="Scales the transducer ratio, which is proportional to receptor number.",
    )
    sensitivity = st.slider(
        "Receptor sensitivity (× normal)",
        0.0,
        2.0,
        1.0,
        0.01,
        help="Post-receptor coupling efficiency. Together with density it sets how "
        "much response a given occupancy produces.",
    )

scale = max(density * sensitivity, 1e-6)
reference = dose_response_summary(key)
current = dose_response_summary(key, tau_scale=scale)

st.subheader(f"{spec.display_name} — {available[key]}")
st.markdown(spec.notes or spec.source)

metrics = st.columns(5)
metrics[0].metric("Kd", f"{current.kd:.4g}", help=f"Dissociation constant, {spec.unit}")
metrics[1].metric("τ", f"{current.tau:.3g}", help="Transducer ratio: receptor number over K_E")
metrics[2].metric(
    "EC50",
    f"{current.ec50:.4g}",
    delta=f"{100 * (current.ec50 / reference.ec50 - 1):+.0f}%" if scale != 1 else None,
    delta_color="off",
    help=f"Half-maximal response, {spec.unit}",
)
metrics[3].metric(
    "Max response",
    f"{current.system_emax:.3f}",
    delta=(
        f"{100 * (current.system_emax / reference.system_emax - 1):+.0f}%" if scale != 1 else None
    ),
    delta_color="off",
    help="The plateau the system can actually reach, Emax·τⁿ/(1+τⁿ)",
)
metrics[4].metric(
    "Occupancy at EC50",
    f"{current.occupancy_at_ec50:.1%}",
    help="Well below 50% means a receptor reserve: maximal response without maximal " "occupancy.",
)

if current.has_reserve():
    st.success(
        f"**Spare receptors.** With τ = {current.tau:.3g}, the half-maximal response "
        f"needs only {current.occupancy_at_ec50:.1%} of receptors occupied, so "
        f"{current.spare_fraction:.0%} are spare at that point. Receptor number can "
        "fall a long way before the maximum response does — the EC50 moves first.",
        icon="🔑",
    )
else:
    st.info(
        f"**No meaningful reserve** at τ = {current.tau:.3g}. Nuclear receptors behave "
        "this way: transcriptional output tracks occupancy closely, so losing "
        "receptors costs maximal response almost immediately.",
        icon="🧬",
    )

tab_curves, tab_reserve, tab_dynamics = st.tabs(
    ["Occupancy and response", "Receptor reserve", "Desensitisation over time"]
)

with tab_curves:
    st.caption(
        "Occupancy is the Langmuir isotherm. Response is the operational model. The gap "
        "between them is the receptor reserve: where the response curve sits above the "
        "occupancy curve, the tissue is getting more response than occupancy alone "
        "would suggest."
    )
    curve = dose_response_curve(key, n_points=120, tau_scale=scale)
    figure = dose_response_figure(
        {
            "Occupancy": (curve["ligand"].to_numpy(), curve["occupancy"].to_numpy()),
            "Response (fraction of max)": (
                curve["ligand"].to_numpy(),
                curve["response_fraction"].to_numpy(),
            ),
        },
        title=f"{spec.display_name}: occupancy and response",
        x_title=f"Free {hormone.symbol} ({spec.unit}, log scale)",
        markers=[
            (current.ec50, 0.5, "EC50"),
            (current.kd, 0.5, "Kd"),
            (
                current.baseline_ligand,
                float(current.baseline_response / current.system_emax),
                "Healthy level",
            ),
        ],
        height=470,
    )
    st.plotly_chart(figure, width="stretch")
    download_row(curve, figure, f"{key}_dose_response", key="lab_curve")

with tab_reserve:
    st.caption(
        "What a reserve actually buys. Each row removes receptors and reports what "
        "happens to the EC50 and to the achievable maximum. With a large reserve the "
        "EC50 climbs steeply while the maximum barely moves; without one, both go "
        "together."
    )
    series = receptor_reserve_series(key)
    figure = line_figure(
        series["receptor_fraction"].to_numpy(),
        {
            "EC50 (× normal)": series["ec50_ratio"].to_numpy(),
            "Maximum response (× normal)": series["emax_ratio"].to_numpy(),
        },
        title="Losing receptors: what moves first",
        x_title="Receptor density (× normal)",
        y_title="× normal",
        height=430,
    )
    figure.add_hline(y=1.0, line={"color": "#c3c2b7", "width": 1, "dash": "dot"})
    st.plotly_chart(figure, width="stretch")
    st.dataframe(
        series.style.format(
            {
                "receptor_fraction": "{:.2f}",
                "tau": "{:.3g}",
                "ec50": "{:.4g}",
                "ec50_ratio": "{:.2f}",
                "system_emax": "{:.3f}",
                "emax_ratio": "{:.3f}",
                "baseline_response": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    download_row(series, figure, f"{key}_receptor_reserve", key="lab_reserve")

with tab_dynamics:
    st.caption(
        "Receptors are not a fixed quantity. Step the ligand up and three things happen "
        "on three timescales: binding equilibrates in minutes, coupling efficiency falls "
        "over hours as the receptor desensitises, and receptor number itself falls over "
        "a day or more as synthesis is turned down and occupied receptors are "
        "internalised."
    )
    model = build_receptor_dynamics(key)
    unit = "h" if model.time_unit == "h" else "min"

    columns = st.columns(2)
    step = columns[0].slider(
        f"Step the ligand to (× normal, {spec.unit})",
        0.1,
        20.0,
        5.0,
        0.1,
        help="A sustained rise, as in an endocrine excess state.",
    )
    duration = columns[1].slider(
        f"Simulate for ({unit})",
        1.0,
        500.0,
        200.0,
        1.0,
    )

    baseline_state = model.initial_state()
    stimulated = model.with_params(ligand=model.params.ligand * step)
    solution = simulate(stimulated, duration, y0=baseline_state, n_points=500)

    series_map = {
        "Surface receptors": (
            solution.state("surface") if "surface" in model.state_names else solution.y[0]
        ),
        "Coupling efficiency": solution.y[3],
        "Response": np.asarray(solution.outputs()[f"{model.prefix}response"], dtype=float),
    }
    figure = time_course_figure(
        solution.t,
        series_map,
        title=f"Response to a {step:g}× sustained ligand step",
        time_unit=unit,
        normalise=True,
        height=430,
    )
    st.plotly_chart(figure, width="stretch")

    final = solution.final()
    summary = st.columns(3)
    summary[0].metric(
        "Surface receptors",
        f"{final[0]:.3g}",
        delta=f"{100 * (final[0] / baseline_state[0] - 1):+.1f}%",
        delta_color="off",
    )
    summary[1].metric(
        "Coupling efficiency",
        f"{final[3]:.3f}",
        delta=f"{100 * (final[3] / baseline_state[3] - 1):+.1f}%",
        delta_color="off",
    )
    summary[2].metric(
        "Response",
        f"{series_map['Response'][-1]:.4f}",
        delta=f"{100 * (series_map['Response'][-1] / series_map['Response'][0] - 1):+.1f}%",
        delta_color="off",
    )
    st.caption(
        "The response still rises despite both receptor number and coupling falling: "
        "the extra ligand more than makes up for the receptors lost. That partial "
        "compensation is what desensitisation is for."
    )

    frame = pd.DataFrame({f"time_{unit}": solution.t, **series_map})
    download_row(frame, figure, f"{key}_desensitisation", key="lab_dynamics")

st.divider()
with st.expander("Parameters behind these curves"):
    response = spec.response
    st.dataframe(
        pd.DataFrame(
            {
                "quantity": ["k_on", "k_off", "Kd", "K_A", "τ (configured)", "Hill n", "Emax"],
                "value": [
                    spec.binding.k_on,
                    spec.binding.k_off,
                    spec.kd,
                    response.ka,
                    response.tau,
                    response.hill_n,
                    response.emax,
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(response.source)
