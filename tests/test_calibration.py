"""Numerical regression tests that also run with standard-library unittest."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hpa.analysis.calibration import calibrate, example_data
from hpa.analysis.sobol import _validate_design
from hpa.graph.build import build_system
from hpa.models.binding import hill

START = {"emax": 100.0, "ec50": 1.0, "n": 1.0}
BOUNDS = {"emax": (0.01, 1000), "ec50": (0.001, 1000), "n": (0.1, 10)}


class TestCalibration(unittest.TestCase):
    def test_recovery_and_replay(self):
        data = example_data()
        data["response"] = hill(data.concentration.to_numpy(), 80, 3, 1.4)
        report, frame = calibrate(data, START, BOUNDS)
        np.testing.assert_allclose(list(report["parameters"].values()), [80, 3, 1.4])
        self.assertLess(report["metrics"]["check"]["rmse"], 1e-6)
        saved = json.loads(json.dumps(report, allow_nan=False))
        replay, _ = calibrate(data, saved["initial"], saved["bounds"])
        self.assertEqual(replay["parameters"], report["parameters"])
        self.assertNotIn("prediction", data)
        self.assertIn("prediction", frame)

    def test_check_values_never_affect_fit(self):
        data = example_data()
        before, _ = calibrate(data, START, BOUNDS)
        data.loc[data.split == "check", "response"] += 100
        after, _ = calibrate(data, START, BOUNDS)
        self.assertEqual(before["parameters"], after["parameters"])
        self.assertGreater(after["metrics"]["check"]["rmse"], 90)

    def test_fixed_and_weighted(self):
        data = example_data()
        data["sigma"] = 1.0
        data.loc[5, "response"] = 10000.0
        data.loc[5, "sigma"] = 100000.0
        fit, _ = calibrate(data, dict(START, n=1.4), {k: BOUNDS[k] for k in ["emax", "ec50"]})
        self.assertEqual(fit["parameters"]["n"], 1.4)
        self.assertAlmostEqual(fit["parameters"]["ec50"], 3, delta=0.1)

    def test_bad_data(self):
        for key, value in [("concentration", -1), ("sigma", 0), ("response", np.nan),
                           ("split", "unknown"), ("response", 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                calibrate(example_data().assign(**{key: value}), START, BOUNDS)
        with self.assertRaises(ValueError):
            calibrate(example_data().head(4), START, BOUNDS)
        with self.assertRaises(ValueError):
            calibrate(example_data(), START, {"n": (1.5, 2)})

    def test_no_check_warning(self):
        fit, _ = calibrate(example_data().drop(columns="split"), START, BOUNDS)
        self.assertTrue(fit["warnings"])
        self.assertNotIn("check", fit["metrics"])


class TestDesign(unittest.TestCase):
    def test_failures_and_constant_samples_rejected(self):
        for values in ([2, np.nan], [1, np.inf], [3, 3], [1, 1 + 1e-14]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _validate_design(np.array(values))
        _validate_design(np.array([1e-9, 2e-9]))


class TestIsolation(unittest.TestCase):
    def test_inputs_are_private_and_driven_defaults_hidden(self):
        system = build_system()
        self.assertNotIn("glucose.cortisol", system.adjustable_parameters())
        self.assertIn("thyroid.thyroid_capacity", system.adjustable_parameters())
        clones = [system.with_parameters({"thyroid.thyroid_capacity": k}) for k in (0.5, 1.5)]
        self.assertIsNot(clones[0].components["glucose"], clones[1].components["glucose"])
        y = system.steady_state().y
        states = [y * 0.9, y * 1.1]
        expected = [c.rhs(0, v) for c, v in zip(clones, states, strict=True)]
        with ThreadPoolExecutor(2) as pool:
            results = pool.map(lambda i: clones[i].rhs(0, states[i]), [0, 1])
            for actual, ref in zip(results, expected, strict=True):
                np.testing.assert_allclose(actual, ref)
