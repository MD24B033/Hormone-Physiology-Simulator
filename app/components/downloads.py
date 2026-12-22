"""Download buttons for tables and charts.

Every page offers the data behind its charts. That is partly a convenience and partly
an accessibility requirement: three of the palette's colours sit below 3:1 contrast
against the chart surface, so each chart also provides the underlying numbers.

Charts download as self-contained interactive HTML, which needs nothing beyond Plotly.
PNG export needs the optional ``kaleido`` package, so that button appears only when it
is installed rather than failing when pressed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import streamlit as st

from hpa.io.export import (
    dataframe_to_csv_bytes,
    figure_to_html_bytes,
    figure_to_png_bytes,
    png_export_available,
    safe_filename,
)

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    import pandas as pd

__all__ = ["chart_downloads", "download_row", "table_download"]


def table_download(
    frame: pd.DataFrame,
    stem: str,
    *,
    label: str = "Download CSV",
    index: bool = False,
    key: str | None = None,
) -> None:
    """Render a CSV download button for a table.

    Parameters
    ----------
    frame : pandas.DataFrame
        The data.
    stem : str
        Filename without extension; sanitised.
    label : str
        Button label.
    index : bool
        Whether to include the index, which matters when it carries node names or
        swept parameter values.
    key : str, optional
        Widget key, needed when several buttons share a page.
    """
    st.download_button(
        label,
        data=dataframe_to_csv_bytes(frame, index=index),
        file_name=safe_filename(stem, "csv"),
        mime="text/csv",
        key=key,
        width="stretch",
    )


def chart_downloads(figure: Any, stem: str, *, key: str | None = None) -> None:
    """Render download buttons for a chart.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The chart.
    stem : str
        Filename without extension.
    key : str, optional
        Widget key prefix.
    """
    prefix = key or stem
    columns = st.columns(2 if png_export_available() else 1)
    with columns[0]:
        st.download_button(
            "Download plot (HTML)",
            data=figure_to_html_bytes(figure),
            file_name=safe_filename(stem, "html"),
            mime="text/html",
            key=f"{prefix}__html",
            width="stretch",
            help="A self-contained interactive copy of this chart.",
        )
    if png_export_available():
        png = figure_to_png_bytes(figure)
        if png is not None:
            with columns[1]:
                st.download_button(
                    "Download plot (PNG)",
                    data=png,
                    file_name=safe_filename(stem, "png"),
                    mime="image/png",
                    key=f"{prefix}__png",
                    width="stretch",
                )


def download_row(
    frame: pd.DataFrame | None,
    figure: Any | None,
    stem: str,
    *,
    index: bool = False,
    key: str | None = None,
) -> None:
    """Render the table and chart downloads side by side.

    Parameters
    ----------
    frame : pandas.DataFrame or None
        The data behind the chart, if any.
    figure : plotly.graph_objects.Figure or None
        The chart, if any.
    stem : str
        Filename without extension.
    index : bool
        Whether the CSV includes the index.
    key : str, optional
        Widget key prefix.
    """
    prefix = key or stem
    has_png = figure is not None and png_export_available()
    widths = [1] * (int(frame is not None) + int(figure is not None) + int(has_png))
    if not widths:
        return
    columns = st.columns(widths)
    cursor = 0
    if frame is not None:
        with columns[cursor]:
            table_download(frame, stem, index=index, key=f"{prefix}__csv")
        cursor += 1
    if figure is not None:
        with columns[cursor]:
            st.download_button(
                "Download plot (HTML)",
                data=figure_to_html_bytes(figure),
                file_name=safe_filename(stem, "html"),
                mime="text/html",
                key=f"{prefix}__html",
                width="stretch",
            )
        cursor += 1
        if has_png:
            png = figure_to_png_bytes(figure)
            if png is not None:
                with columns[cursor]:
                    st.download_button(
                        "Download plot (PNG)",
                        data=png,
                        file_name=safe_filename(stem, "png"),
                        mime="image/png",
                        key=f"{prefix}__png",
                        width="stretch",
                    )
