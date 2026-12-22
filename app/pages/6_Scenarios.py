"""Scenarios page: the classic endocrine diseases against the healthy baseline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from components.downloads import download_row  # noqa: E402
from components.figures import bar_change_figure, change_colour_legend  # noqa: E402
from components.state import (
    as_key,
    baseline_nodes,
    get_system,
    scenarios,
    solve_nodes,
)  # noqa: E402
from components.theme import apply_palette  # noqa: E402
from hpa.analysis.scenarios import get_scenario  # noqa: E402

st.set_page_config(page_title="Scenarios", page_icon="🩺", layout="wide")
apply_palette()

st.title("Clinical scenarios")
st.caption(
    "Each scenario is a set of parameter changes with an explanation of the mechanism. "
    "They are teaching illustrations, not diagnostic criteria: there is no patient "
    "variability here and the numbers are not reference ranges."
)

system = get_system()
baseline = baseline_nodes()
available = scenarios()
units = system.node_units()

#: The quantities a clinician would actually look at, in reading order.
HEADLINE_NODES = [
    "thyroid.TSH",
    "thyroid.T4",
    "thyroid.T3",
    "adrenal.ACTH",
    "adrenal.cortisol",
    "glucose.glucose",
    "glucose.insulin",
    "metabolic_rate.value",
    "heart_rate.value",
    "protein_catabolism.value",
]


def scenario_values(key: str) -> dict[str, float]:
    """Return the steady state under a named scenario.

    Parameters
    ----------
    key : str
        Scenario key.

    Returns
    -------
    dict of str to float
        Node name to value.
    """
    overrides = get_scenario(key).changed_parameters(system)
    return solve_nodes(as_key(overrides))


tab_single, tab_compare = st.tabs(["One scenario in detail", "Side by side"])

with tab_single:
    key = st.selectbox(
        "Scenario", list(available), format_func=lambda k: available[k], key="scenario_one"
    )
    scenario = get_scenario(key)
    values = scenario_values(key)

    st.subheader(scenario.display_name)
    st.markdown(f"**{scenario.summary.strip()}**")

    changed = scenario.changed_parameters(system)
    st.caption(
        "Parameters changed: "
        + ", ".join(f"`{name}` → {value:.4g}" for name, value in sorted(changed.items()))
    )

    st.markdown(scenario.explanation.strip())

    st.divider()
    st.subheader("What it looks like")

    headline = [n for n in HEADLINE_NODES if n in values]
    for start in range(0, len(headline), 5):
        row = st.columns(5)
        for column, node in zip(row, headline[start : start + 5], strict=False):
            before, after = baseline[node], values[node]
            delta = 100.0 * (after - before) / before if before else float("nan")
            column.metric(
                node.split(".", 1)[1],
                f"{after:.4g}",
                delta=None if np.isnan(delta) or abs(delta) < 0.5 else f"{delta:+.0f}%",
                delta_color="off",
                help=f"Baseline {before:.4g} {units.get(node, '')}",
            )

    moved = []
    for node in system.node_names():
        before, after = baseline[node], values[node]
        if before == 0:
            continue
        change = 100.0 * (after - before) / before
        if abs(change) >= 1.0:
            moved.append((node, before, after, change, units.get(node, "")))
    moved.sort(key=lambda row: -abs(row[3]))

    if moved:
        st.markdown(change_colour_legend(), unsafe_allow_html=True)
        chart_rows = moved[:16]
        figure = bar_change_figure(
            [row[0] for row in chart_rows],
            [row[3] for row in chart_rows],
            title=f"{scenario.display_name}: change from the healthy baseline",
            units=[row[4] for row in chart_rows],
        )
        st.plotly_chart(figure, width="stretch")

        frame = pd.DataFrame(
            moved, columns=["node", "baseline", "scenario", "percent_change", "unit"]
        )
        st.dataframe(
            frame.style.format(
                {"baseline": "{:.5g}", "scenario": "{:.5g}", "percent_change": "{:+.2f}"}
            ),
            hide_index=True,
            width="stretch",
            height=360,
        )
        download_row(frame, figure, f"scenario_{key}", key="scen_single")
    else:
        st.info("Nothing moved by more than 1%.")

    with st.expander("What the model is asserting, and what it is not"):
        st.markdown(f"""
The configuration for this scenario declares which direction each of
`{"`, `".join(scenario.expected)}` should move, and the test suite checks the model
against that claim on every run. So the directions above are not just plausible output
— they are asserted and verified.

The **magnitudes** carry much less weight. They depend on parameters chosen to be
literature-plausible rather than fitted, and on tissue-effect curves that are
phenomenological by construction. Read the direction and the rough order; do not read
the third significant figure.
            """)

with tab_compare:
    st.caption(
        "Several scenarios against the healthy baseline at once. Percentage change "
        "makes quantities with different units comparable; absolute values keep the "
        "clinical numbers."
    )
    chosen = st.multiselect(
        "Scenarios",
        list(available),
        default=[
            k
            for k in ("primary_hypothyroidism", "graves_disease", "cushings_syndrome")
            if k in available
        ],
        format_func=lambda k: available[k],
    )
    node_choice = st.multiselect(
        "Nodes",
        system.node_names(),
        default=[n for n in HEADLINE_NODES if n in baseline],
    )
    as_percent = st.toggle("Show percentage change instead of values", value=True)

    if not chosen or not node_choice:
        st.info("Pick at least one scenario and one node.")
    else:
        columns: dict[str, list[float]] = {}
        if not as_percent:
            columns["baseline"] = [baseline[n] for n in node_choice]
        for key in chosen:
            values = scenario_values(key)
            if as_percent:
                columns[available[key]] = [
                    100.0 * (values[n] - baseline[n]) / baseline[n] if baseline[n] else np.nan
                    for n in node_choice
                ]
            else:
                columns[available[key]] = [values[n] for n in node_choice]

        table = pd.DataFrame(columns, index=pd.Index(node_choice, name="node"))
        table.insert(0, "unit", [units.get(n, "") for n in node_choice])

        numeric = [c for c in table.columns if c != "unit"]
        styled = table.style.format(dict.fromkeys(numeric, "{:+.1f}" if as_percent else "{:.4g}"))
        if as_percent:
            limit = float(np.nanmax(np.abs(table[numeric].to_numpy()))) or 1.0
            styled = styled.background_gradient(
                cmap="RdBu_r", subset=numeric, vmin=-limit, vmax=limit
            )
        st.dataframe(styled, width="stretch", height=420)
        if as_percent:
            st.caption(
                "Red is an increase and blue a decrease, on a scale symmetric about "
                "zero so the colour means the same thing in both directions."
            )
        download_row(table, None, "scenario_comparison", index=True, key="scen_compare")

        with st.expander("Mechanisms"):
            for key in chosen:
                scenario = get_scenario(key)
                st.markdown(f"**{scenario.display_name}** — {scenario.summary.strip()}")
