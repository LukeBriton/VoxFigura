"""Deterministic, native-library-free tests for the optional sampling CLI."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import continuum_sampling as tool  # noqa: E402
from validation import TRACT19_JD2_MAX, TRACT19_JD2_MIN  # noqa: E402


class SyntheticTract:
    """Opposite signs in the two halves of the analysis band give arc length x²."""
    names = tool.TRACT19_JD2_NAMES
    minimum = TRACT19_JD2_MIN
    maximum = TRACT19_JD2_MAX
    sr = 48000

    def __init__(self):
        self.calls = 0

    def snapshot(self, pose, **kwargs):
        self.calls += 1
        hz = np.arange(1025) * 48000 / 4096
        db = np.where(hz < 2500, 1., -1.) * pose[0]**2 + 5 * pose[0]
        db[(hz < 100) | (hz >= 4900)] = 100
        return dict(manual_root=True, section_count=65, params=pose, limited=pose,
                    frequency=hz, transfer_db=db, tube_areas=np.ones(50))


class TestContinuumSampling(unittest.TestCase):
    def test_remeasure_positions_and_export(self):
        engine = SyntheticTract()
        data = tool.analyze(engine, [engine.minimum, engine.maximum], 5, True)
        r = json.loads(json.dumps(data, allow_nan=False))
        self.assertEqual(engine.calls, len(r["nodes"]))
        self.assertEqual(len(r["spectrum"]["frequency_hz"]), 410)
        self.assertEqual(r["parameters"]["units"][14:], ["cm", "cm", "ratio", "ratio", "ratio"])
        self.assertEqual(set(r["grids"]), {"17", "33", "65", "129"})
        self.assertAlmostEqual(r["grids"]["17"]["total_db"], 1)
        self.assertAlmostEqual(r["grids"]["129"]["growth_fraction"], 0)
        uniform = r["plans"]["uniform"]
        np.testing.assert_allclose(uniform["bands_db"]["chords"], np.arange(1, 8, 2) / 16)
        self.assertIsNone(uniform["area_cm2"]["cv"])
        for key in ("arc17", "arc33"):
            plan = r["plans"][key]
            x = [r["nodes"][i]["alpha"] for i in plan["node_ids"]]
            self.assertEqual((x[0], x[1], x[-1]), (0, .5, 1))
            np.testing.assert_allclose(plan["bands_db"]["chords"], np.diff(np.square(x)), atol=1e-12)
            self.assertLess(plan["bands_db"]["cv"], uniform["bands_db"]["cv"])

    def test_degenerate_and_reversing_curves(self):
        y = np.linspace(0., 1., 9)
        for ds, reason in (([0., 0.], "constant"), ([.0001, .0002], "below_resolution"),
                           ([1., 0., 1.], "plateau"), ([1., 1e-12, 1.], "plateau")):
            x, fallback = tool.inverse(np.array(ds), y)
            self.assertEqual(fallback, reason)
            np.testing.assert_array_equal(x, y)
        d = tool.chords([[0], [1], [.25], [0]])
        x, fallback = tool.inverse(d, y)
        reverse, _ = tool.inverse(d[::-1], y)
        self.assertIsNone(fallback)
        self.assertEqual(d.sum(), 2)
        np.testing.assert_allclose(x, 1 - reverse[::-1], atol=1e-12)
        self.assertTrue((np.diff(x) > 0).all())

    def test_invalid_steps_labels_and_controls(self):
        for steps in (True, 1, 3.5, 52):
            with self.assertRaises(ValueError):
                tool.run(("i", "a"), steps, False)
        row = dict(symbol="i", params=[0.] * 19)
        for bank in ([], [row, row]):
            with self.assertRaises(ValueError):
                tool.endpoints(("i", "i"), bank)
        engine = SyntheticTract()
        for bad in (False, -1e-10, float("nan"), float("inf")):
            pose = engine.minimum.tolist()
            pose[0] = bad
            with self.assertRaises(ValueError):
                tool.analyze(engine, [pose, engine.maximum], 9, False)
        self.assertEqual(engine.calls, 0)

    def test_incomplete_snapshot(self):
        engine = SyntheticTract()
        for field, bad in (("frequency", np.zeros(1025)), ("transfer_db", np.ones(1024)),
                           ("tube_areas", [np.nan] * 50), ("limited", None)):
            snap = engine.snapshot(engine.minimum)
            snap[field] = bad
            with patch.object(engine, "snapshot", return_value=snap), self.assertRaises(ValueError):
                tool.measure(engine, engine.minimum, 0.)

    def test_local_spike_and_resolution_warning(self):
        engine = SyntheticTract()
        original = engine.snapshot

        def spike(pose, **kwargs):
            snap = original(pose, **kwargs)
            if pose[0] == 59 / 128:
                snap["transfer_db"][10:30] += 12.
            return snap

        with patch.object(engine, "snapshot", side_effect=spike):
            data = tool.analyze(engine, [engine.minimum, engine.maximum], 9, True)
        fine = data["grids"]["129"]
        self.assertIn("length_sensitive", data["warnings"])
        self.assertIn(fine["max_chord_index"], (58, 59))
        self.assertGreater(fine["max_over_mean"], 4.)
        flat = tool.analyze(engine, [engine.minimum] * 2, 9, False)
        self.assertIn("short_chord_17", flat["warnings"])
        self.assertIsNone(flat["plans"]["arc33"]["bands_db"]["cv"])

    def test_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.json"
            path.write_bytes(b"existing")
            err = StringIO()
            with patch.object(sys, "argv", ["tool", "i", "a", "-o", str(path)]), redirect_stderr(err):
                self.assertEqual(tool.main(), 1)
            self.assertFalse(json.loads(err.getvalue())["ok"])
            self.assertEqual(path.read_bytes(), b"existing")
