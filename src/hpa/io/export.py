"""Turning results into downloadable files.

Streamlit's download button wants bytes, so these helpers do the encoding. CSV always
works. Plot export is offered in two formats: self-contained HTML, which needs nothing
beyond Plotly and keeps the chart interactive, and PNG, which needs the optional
``kaleido`` package and returns ``None`` when it is not installed, so that the interface
can hide the button rather than raise.
"""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    import pandas as pd

__all__ = [
    "dataframe_to_csv_bytes",
    "figure_to_html_bytes",
    "figure_to_png_bytes",
    "png_export_available",
    "safe_filename",
]

# Dots are replaced along with everything else: node names such as "thyroid.TSH" would
# otherwise produce "thyroid.TSH.csv", which reads as a double extension.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


def safe_filename(stem: str, extension: str) -> str:
    """Return a filename safe on every platform.

    Node names contain dots and effect names contain spaces, neither of which belongs in
    a download filename.

    Parameters
    ----------
    stem : str
        Proposed name, without extension.
    extension : str
        Extension, with or without a leading dot.

    Returns
    -------
    str
        A sanitised filename.
    """
    cleaned = _UNSAFE.sub("_", stem).strip("._-") or "export"
    suffix = extension if extension.startswith(".") else f".{extension}"
    return f"{cleaned}{suffix}"


def dataframe_to_csv_bytes(frame: pd.DataFrame, *, index: bool = False) -> bytes:
    """Encode a DataFrame as UTF-8 CSV bytes.

    Parameters
    ----------
    frame : pandas.DataFrame
        The data.
    index : bool
        Whether to write the index, which matters for the sweep and scenario tables
        where the index carries a parameter value or a node name.

    Returns
    -------
    bytes
        The encoded CSV.
    """
    buffer = io.StringIO()
    frame.to_csv(buffer, index=index)
    return buffer.getvalue().encode("utf-8")


def figure_to_html_bytes(figure: Any, *, full_html: bool = True) -> bytes:
    """Encode a Plotly figure as a self-contained interactive HTML page.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.
    full_html : bool
        Whether to emit a complete page rather than a fragment.

    Returns
    -------
    bytes
        The encoded HTML, with the Plotly library inlined so the file works offline.
    """
    html = figure.to_html(full_html=full_html, include_plotlyjs="inline")
    return html.encode("utf-8")


def png_export_available() -> bool:
    """Return whether static image export is available.

    Returns
    -------
    bool
        True when ``kaleido`` is installed.
    """
    try:
        import kaleido  # noqa: F401
    except ImportError:
        return False
    return True


def figure_to_png_bytes(figure: Any, *, width: int = 1000, height: int = 600) -> bytes | None:
    """Encode a Plotly figure as a PNG, if static export is available.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.
    width, height : int
        Image size in pixels.

    Returns
    -------
    bytes or None
        The PNG bytes, or ``None`` when ``kaleido`` is not installed or the export
        fails. Callers should fall back to HTML.
    """
    if not png_export_available():
        return None
    try:
        return figure.to_image(format="png", width=width, height=height)
    except Exception:  # noqa: BLE001 - any export failure falls back to HTML
        return None
