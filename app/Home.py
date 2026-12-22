"""Landing page of the Hormone Physiology Analyser."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from components.state import baseline_nodes, get_system  # noqa: E402
from components.theme import apply_palette  # noqa: E402

st.set_page_config(
    page_title="Hormone Physiology Analyser",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_palette()

st.title("Hormone Physiology Analyser")
st.caption(
    "An interactive simulation of endocrine physiology: hormone kinetics, receptor "
    "binding and turnover, three feedback axes, and how a change in one parameter "
    "propagates through the rest of the body."
)

st.warning(
    "**Educational model. Not for clinical use.** The equations are simplified, the "
    "tissue-level effects are phenomenological curve fits rather than mechanisms, and "
    "nothing here is validated against patient data.",
    icon="⚠️",
)

system = get_system()
nodes = baseline_nodes()

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("What this does")
    st.markdown("""
Endocrine systems are hard to reason about because almost everything is a loop. Lower
the thyroid gland's output and thyroid hormone falls, but the pituitary notices and
pushes back, so what you finally measure is the result of the whole loop settling, not
of the first step alone. Change a receptor instead of a hormone and the blood test can
come back entirely normal while the tissue is starved.

This tool makes those loops explicit. Each axis is an ODE system with an explicit state
vector and literature-sourced parameters; receptors have their own turnover and
desensitisation; and the whole thing is composed into one system so a perturbation
anywhere can be followed everywhere.

**Start with the Propagation page** if you want the central idea in one screen: change
a parameter, see every downstream node ranked by how much it moved.
        """)

    st.subheader("The pages")
    st.markdown("""
| Page | What it answers |
| --- | --- |
| **Overview** | How is the system wired? Click a node to read its equations. |
| **Simulator** | What does one axis do over time when I change a parameter? |
| **Propagation** | I changed this. What else moved, by how much, and how fast? |
| **Receptor lab** | How do occupancy, response, spare receptors and desensitisation relate? |
| **Sensitivity** | Which parameters actually matter for a given output? |
| **Calibration** | Fit a Hill curve to concentration-response data and check held-out predictions. |
| **Scenarios** | What do the classic endocrine diseases look like side by side? |
        """)

with right:
    st.subheader("Healthy baseline")
    st.caption("Where the model sits with every parameter at its reference value.")

    rows = [
        ("TSH", "thyroid.TSH", "mU/L", "{:.2f}"),
        ("Free T4", "thyroid.T4_free", "pmol/L", "{:.1f}"),
        ("Free T3", "thyroid.T3_free", "pmol/L", "{:.1f}"),
        ("Cortisol", "adrenal.cortisol", "nmol/L", "{:.0f}"),
        ("ACTH", "adrenal.ACTH", "pmol/L", "{:.1f}"),
        ("Glucose", "glucose.glucose", "mmol/L", "{:.2f}"),
        ("Insulin", "glucose.insulin", "pmol/L", "{:.0f}"),
        ("Metabolic rate", "metabolic_rate.value", "kcal/day", "{:.0f}"),
        ("Heart rate", "heart_rate.value", "bpm", "{:.0f}"),
    ]
    for index in range(0, len(rows), 3):
        for column, (label, node, unit, fmt) in zip(
            st.columns(3), rows[index : index + 3], strict=False
        ):
            value = nodes[node]
            # Free hormone is carried in nmol/L and read in pmol/L.
            if unit == "pmol/L" and node.endswith("_free"):
                value *= 1000.0
            column.metric(label, fmt.format(value), help=f"{node} ({unit})")

    st.subheader("Model size")
    counts = st.columns(3)
    counts[0].metric("States", system.n_states)
    counts[1].metric("Nodes", len(system.node_names()))
    counts[2].metric("Parameters", len(system.parameter_names()))

st.divider()
st.subheader("How to read the numbers")
st.markdown("""
- **Steady state** means the solver found a point where every derivative is zero, not
  that the body would ever sit perfectly still there. Residuals are checked and a
  solve that does not converge raises rather than returning a plausible-looking wrong
  answer.
- **Percentage change** is always relative to the healthy baseline above.
- **Free hormone** is what tissues see. Total hormone is what an ordinary assay
  reports. For thyroxine they differ by a factor of five thousand, and several
  scenarios turn on exactly that distinction.
- **Tissue effects** — metabolic rate, heart rate, protein catabolism — are
  phenomenological. They have the right sign and roughly the right magnitude, and
  they are fitted to clinical endpoints rather than derived from mechanism.
    """)
