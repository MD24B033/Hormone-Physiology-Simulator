"""Replay a calibration archive without extracting its files."""

import hashlib
import io
import json
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from hpa.analysis.calibration import NAMES, calibrate


def replay(path):
    """Recompute predictions and verify archived numerical results."""
    with ZipFile(path) as archive:
        for name in ("observations.csv", "fit.json", "results.csv"):
            if archive.getinfo(name).file_size > 32_000_000:
                raise ValueError("Archive entry exceeds the size limit.")
        saved = json.loads(archive.read("fit.json"))
        raw = archive.read("observations.csv")
        previous = pd.read_csv(io.BytesIO(archive.read("results.csv")))
    if hashlib.sha256(raw).hexdigest() != saved["input_sha256"]:
        raise ValueError("Observations differ from the recorded input.")
    report, frame = calibrate(pd.read_csv(io.BytesIO(raw)), saved["initial"], saved["bounds"])
    for name in NAMES:
        np.testing.assert_allclose(report["parameters"][name], saved["parameters"][name],
                                   rtol=1e-6, atol=1e-10)
    for col in ["prediction", "residual"]:
        np.testing.assert_allclose(frame[col], previous[col], rtol=1e-6, atol=1e-10)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    replay(sys.argv[1])
