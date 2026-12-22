"""Bounded calibration of the existing zero-baseline Hill response."""

from __future__ import annotations

import hashlib
import io
import json
import platform
from importlib.metadata import version
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hpa import __version__
from hpa.models.binding import hill

NAMES = ("emax", "ec50", "n")


def example_data() -> pd.DataFrame:
    """Return synthetic observations with separate check concentrations."""
    x = np.array([0, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 50, 100])
    noise = np.array([0, 0.3, -0.5, 0.6, -0.2, 0.1, 0.7, -0.3, 0.2, -0.5, 0.4, -0.1])
    return pd.DataFrame({
        "concentration": x,
        "response": hill(x, 80, 3, 1.4) + noise,
        "split": np.where(np.isin(x, [0.5, 3, 20]), "check", "fit"),
    })


def calibrate(data: pd.DataFrame, initial: dict, bounds: dict) -> tuple[dict, pd.DataFrame]:
    """Fit coefficients listed in bounds, holding other initial values fixed.

    Rows tagged check are excluded from fitting. Optional sigma values are
    positive response standard deviations. The objective uses residual / sigma.
    """
    required = {"concentration", "response"}
    if not required <= set(data) or set(data) - required - {"split", "sigma"}:
        raise ValueError("Use concentration, response and optionally split and sigma only.")
    if not 1 <= len(data) <= 100000 or not data.columns.is_unique:
        raise ValueError("Provide 1 to 100,000 rows and unique column names.")
    frame = data.copy()
    if "split" not in frame:
        frame["split"] = "fit"
    if not frame["split"].isin(["fit", "check"]).all():
        raise ValueError("Each split must be fit or check.")
    mask = frame["split"].to_numpy() == "fit"
    x, y = (frame[c].to_numpy(dtype=float) for c in ("concentration", "response"))
    sigma = frame["sigma"].to_numpy(dtype=float) if "sigma" in frame else np.ones(len(x))
    if not np.isfinite([x, y, sigma]).all() or (x < 0).any() or (sigma <= 0).any():
        raise ValueError("Use finite data, nonnegative concentrations and positive sigma.")
    if set(initial) != set(NAMES) or not bounds or not set(bounds) <= set(NAMES):
        raise ValueError("Supply all three initial values and select coefficients to fit.")
    if any(not np.isfinite(v) or v <= 0 for v in initial.values()):
        raise ValueError("All initial and fixed coefficients must be finite and positive.")
    names = [name for name in NAMES if name in bounds]
    if np.unique(x[mask & (x > 0)]).size <= len(names):
        raise ValueError("Use more distinct positive fit concentrations than free coefficients.")
    if np.ptp(y[mask]) == 0:
        raise ValueError("Constant training responses cannot establish a curve.")
    start = np.array([initial[k] for k in names])
    lo, hi = np.array([bounds[k] for k in names], dtype=float).T
    if not (np.isfinite([lo, hi]).all() and np.all((0 < lo) & (lo < start) & (start < hi))):
        raise ValueError("Each free coefficient needs 0 < minimum < initial < maximum.")

    def coefficients(z):
        return initial | dict(zip(names, np.exp(z).tolist(), strict=True))

    def residual(z):
        return (hill(x[mask], **coefficients(z)) - y[mask]) / sigma[mask]

    result = least_squares(residual, np.log(start), bounds=(np.log(lo), np.log(hi)),
                           max_nfev=1000)
    if not result.success:
        raise ValueError(f"Fit did not converge. {result.message}")
    params = coefficients(result.x)
    frame["prediction"] = hill(x, **params)
    error = y - frame["prediction"].to_numpy()
    frame["residual"] = error
    warnings = []
    rank = int(np.linalg.matrix_rank(result.jac))
    condition = float(np.linalg.cond(result.jac))
    if rank < len(names) or condition > 1e6:
        warnings.append("Weak parameter separation. Fix a coefficient or expand the data range.")
    if np.any(result.active_mask) or np.any(
        np.minimum(result.x - np.log(lo), np.log(hi) - result.x) < 1e-4
    ):
        warnings.append("A fitted coefficient is at or near its bound.")
    if not x[mask].min() < params["ec50"] < x[mask].max():
        warnings.append("EC50 lies outside the interior of the fitted concentration range.")
    if not (~mask).any():
        warnings.append("No held-out observations. Only training error is available.")
    elif np.intersect1d(x[mask], x[~mask]).size:
        warnings.append("Some check concentrations also occur in the fit set.")
    metrics = {}
    for label, rows in (("fit", mask), ("check", ~mask)):
        if rows.any():
            metrics[label] = dict(count=int(rows.sum()),
                                  rmse=float(np.sqrt(np.mean(error[rows] ** 2))),
                                  mae=float(np.mean(np.abs(error[rows]))))
    return {
        "model": "hpa.models.binding.hill", "version": __version__,
        "python": platform.python_version(),
        "dependencies": {k: version(k) for k in ("numpy", "scipy", "pandas")},
        "initial": initial, "bounds": bounds, "parameters": params,
        "solver": "scipy least_squares, log parameters, trf, max_nfev=1000",
        "weighted": "sigma" in data, "evaluations": int(result.nfev),
        "jacobian_rank": rank, "condition": condition if np.isfinite(condition) else None,
        "metrics": metrics, "warnings": warnings,
    }, frame


def experiment_zip(raw: bytes, report: dict, frame: pd.DataFrame) -> bytes:
    """Bundle the unmodified input with its digest, model settings and results."""
    manifest = dict(report, input_sha256=hashlib.sha256(raw).hexdigest())
    bundle = io.BytesIO()
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("observations.csv", raw)
        archive.writestr("results.csv", frame.to_csv(index=False))
        archive.writestr("fit.json", json.dumps(manifest, indent=2, allow_nan=False))
    return bundle.getvalue()
