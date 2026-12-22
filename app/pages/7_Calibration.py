"""Fit and inspect concentration-response measurements."""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from components.theme import apply_palette
from hpa.analysis.calibration import calibrate, example_data, experiment_zip
from hpa.models.binding import hill

st.set_page_config(page_title="Calibration", layout="wide")
apply_palette()
st.title("Dose-response calibration")
st.caption(
    "Estimate coefficients of the existing Hill equation from baseline-corrected, "
    "increasing responses. Check the fit against measurements kept out of the optimisation."
)
st.latex(r"E(c)=E_{max}\frac{c^n}{EC_{50}^n+c^n}")
st.info("Exploratory analysis only. Use non-identifying numeric data. "
        "This fit does not modify the endocrine system or support clinical decisions.")
demo = example_data().to_csv(index=False).encode()
st.download_button("Download synthetic CSV template", demo, "hill_example.csv", "text/csv")
upload = st.file_uploader("Measurements (CSV, up to 5 MB)", type="csv", help=(
    "Required columns are concentration and response. Optional split is fit or check. "
    "Optional sigma is the positive response standard deviation for each row."
))
if upload is not None and upload.size > 5_000_000:
    st.error("Choose a CSV under 5 MB.")
    st.stop()
raw = demo if upload is None else upload.getvalue()
if upload is None:
    st.caption("Synthetic demonstration Â· Emax 80, EC50 3, Hill coefficient 1.4, with added noise.")
try:
    data = pd.read_csv(io.BytesIO(raw))
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError("Check column counts against the CSV header.")
except (ValueError, UnicodeError) as exc:
    st.error(f"Cannot read CSV. {exc}")
    st.stop()
with st.expander("Inspect measurements"):
    st.dataframe(data.head(100), hide_index=True)
    st.caption(f"{len(data)} rows. Use a single unit per column. No conversion is applied.")

left, right = st.columns(2)
cu = left.text_input("Concentration unit", "nM" if upload is None else "", max_chars=40)
ru = right.text_input("Response unit", "a.u." if upload is None else "", max_chars=40)
st.subheader("Coefficients")
st.caption("Uncheck Fit to fix a coefficient at its starting value. Bounds apply only to free coefficients.")
initial, bounds = {}, {}
for name, label, low, value, high in [
    ("emax", "Maximum response", 0.01, 100.0, 1000.0),
    ("ec50", "EC50", 0.001, 1.0, 1000.0),
    ("n", "Hill coefficient", 0.1, 1.0, 10.0),
]:
    cols = st.columns([1.4, 1, 1, 1])
    free = cols[0].checkbox(f"Fit {label}", True, key=f"fit_{name}")
    a, b, c = [
        col.number_input(f"{name} Â· {title}", value=v, format="%.8f",
                         disabled=not free and title != "start")
        for col, title, v in zip(cols[1:], ["min", "start", "max"], [low, value, high], strict=True)
    ]
    initial[name] = b
    if free:
        bounds[name] = (a, c)

if not cu.strip() or not ru.strip():
    st.info("Enter both measurement units to run the fit.")
    st.stop()
try:
    report, frame = calibrate(data, initial, bounds)
except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
    st.error(f"Unable to fit. {exc}")
    st.stop()

report.update(concentration_unit=cu, response_unit=ru, synthetic=upload is None)
for warning in report["warnings"]:
    st.warning(warning)
params = report["parameters"]
for col, (k, v), unit in zip(st.columns(3), params.items(), [ru, cu, ""], strict=True):
    col.metric(k if k != "n" else "Hill coefficient", f"{v:.5g} {unit}",
               help="Estimated" if k in bounds else "Fixed")
x = frame.concentration.to_numpy(dtype=float)
positive = x[x > 0]
grid = np.unique(np.r_[np.linspace(0, positive.max(), 300),
                       np.geomspace(positive.min(), positive.max(), 300)])
curve, residual = go.Figure(), go.Figure()
curve.add_scatter(x=grid, y=hill(grid, **params), mode="lines", name="Hill fit",
                  line_color="#008478")
for split, rows in frame.groupby("split"):
    for fig, field in [(curve, "response"), (residual, "residual")]:
        fig.add_scatter(x=rows.concentration, y=rows[field], mode="markers", name=split,
                        marker=dict(size=9, color="#ce6428" if split == "check" else "#4166bb",
                                    symbol="diamond" if split == "check" else "circle"))
residual.add_hline(y=0, line_dash="dot")
for col, fig, title in zip(st.columns(2), [curve, residual],
                           ["Response", "Observed minus predicted"], strict=True):
    fig.update_layout(xaxis_title=f"Concentration ({cu})", yaxis_title=f"{title} ({ru})",
                      height=350, margin=dict(t=20, b=40), legend_orientation="h")
    col.plotly_chart(fig, width="stretch")
st.dataframe(pd.DataFrame(report["metrics"]).T, width="stretch")
st.caption("RMSE and MAE are unweighted and use the response unit. "
           "Only fit rows affect the estimates. Check rows measure prediction error.")
with st.expander("Inspect diagnostics and predictions"):
    st.json(report)
    st.dataframe(frame, hide_index=True)
st.download_button("Download experiment including original data", experiment_zip(raw, report, frame),
                   "hill_experiment.zip", "application/zip")
