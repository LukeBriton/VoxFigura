"""Only solved transfer bins can supply evidence for a resonance."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

VTL = Path(__file__).resolve().parents[1] / "vtl_native"
if str(VTL) not in sys.path:
    sys.path.insert(0, str(VTL))

from phonetic_core.vocal_tract.engine import Engine  # noqa: E402


class TransferBandTests(unittest.TestCase):
    def test_padding_is_not_a_right_slope(self) -> None:
        for sr in (48000, 44100):
            with self.subTest(sr=sr):
                bin_hz = sr / 4096
                stop = int(10000 / bin_hz)
                mag = np.ones(4096)
                mag[50] = 2
                mag[stop - 3:stop] = [2, 3, 4]
                mag[stop:2049] = 1e-9
                freq, db, peaks = Engine._transfer_peaks(SimpleNamespace(sr=sr), mag, full=True)
                self.assertEqual(peaks, [round(50 * bin_hz, 1)])
                np.testing.assert_array_equal(freq, np.arange(4096) * bin_hz)
                np.testing.assert_allclose(db, 20 * np.log10(mag), rtol=0, atol=1e-12)

    def test_padded_edge_must_not_suppress_an_interior_peak(self) -> None:
        # With distance=8, removing just the last peak after detection
        # would already have discarded the weaker, fully observed peak.
        mag = np.ones(4096)
        mag[848] = 2
        mag[852] = 3
        mag[853:2049] = 1e-9
        _, _, peaks = Engine._transfer_peaks(SimpleNamespace(sr=48000), mag, full=True)
        self.assertEqual(peaks, [9937.5])

    def test_an_unpadded_spectrum_keeps_high_peaks_and_deep_notches(self) -> None:
        mag = np.ones(4096)
        mag[852] = mag[960] = 2
        mag[853] = 1e-9
        _, _, peaks = Engine._transfer_peaks(SimpleNamespace(sr=48000), mag, full=True)
        self.assertEqual(peaks, [9984.4, 11250.0])

    def test_short_formant_path_is_unchanged(self) -> None:
        mag = np.ones(4096)
        mag[[10, 30, 60, 90, 120, 852]] = 2
        mag[853:2049] = 1e-9
        _, _, peaks = Engine._transfer_peaks(SimpleNamespace(sr=48000), mag)
        self.assertEqual(peaks, [117.2, 351.6, 703.1, 1054.7])
