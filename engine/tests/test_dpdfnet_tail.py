"""Offline DPDFNet channel coverage, independent of speech suppression or model files."""
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

ENGINE_DIR = Path(__file__).resolve().parents[1]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import dpdf_audio  # noqa: E402
import onnx_inference  # noqa: E402


class FourHopDelay:
    """Pass the spectrum through after four frames, using only the supplied state."""

    def __init__(self):
        self.calls = 0

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={
            "state_size": str(4 * 481 * 2), "erb_norm_init": "0", "spec_norm_init": "0",
        })

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in ("spec", "state_in")]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in ("spec_e", "state_out")]

    def run(self, names, feed):
        self.calls += 1
        fifo = feed["state_in"].reshape(4, 1, 1, 481, 2)
        state = np.concatenate([fifo[1:], feed["spec"][None]])
        return fifo[0], state.ravel()


class TestDpdfnetTail(unittest.TestCase):
    def setUp(self):
        self.core = onnx_inference._get_ptb_neural_module()

    def test_offline_wav_preserves_both_channel_ends_before_shared_gain(self):
        pcm = np.zeros((1439, 2), np.int16)
        pcm[0, 0], pcm[-1, 1] = -4096, 8192
        buf = io.BytesIO()
        sf.write(buf, pcm, 48000, format="WAV", subtype="PCM_16")
        for mode, scale in (("original", 1.), ("peak", .8 / .25)):
            graph = FourHopDelay()
            with patch.object(onnx_inference.LOCAL_MODEL_MANAGER, "require_session", return_value=(graph, None)):
                wav = dpdf_audio.denoise(buf.getvalue(), audio_gain=mode)
            result, rate = sf.read(io.BytesIO(wav), dtype="int16")
            self.assertEqual(rate, 48000)
            np.testing.assert_allclose(result, pcm * scale, atol=1, rtol=0)
            self.assertEqual(graph.calls, 2 * 8)

    def test_complete_and_reference_coverage(self):
        for n in (1, 479, 480, 481, 959, 960, 961, 1439, 1440, 1441, 24121):
            with self.subTest(n=n):
                x = np.linspace(-.25, .5, n, dtype=np.float32)
                graph = FourHopDelay()
                reference = self.core.dpdfnet(x, 48000, graph)
                self.assertEqual(graph.calls, n // 480 + 3)
                legacy = self.core.dpdfnet(x, 48000, graph, tail_mode="legacy")
                np.testing.assert_array_equal(reference, legacy)
                k = max(0, n // 480 - 2) * 480
                self.assertFalse(legacy[k:].any())
                graph = FourHopDelay()
                y = self.core.dpdfnet(x, 48000, graph, tail_mode="complete")
                self.assertEqual(graph.calls, (n + 479) // 480 + 5)
                np.testing.assert_array_equal(y[:k], legacy[:k])
                np.testing.assert_allclose(y, x, atol=2e-6, rtol=0)

    def test_complete_crops_on_model_clock_before_resampling(self):
        class WithResidual(FourHopDelay):
            # A nonzero continuation would leak through the resampling filter.
            def run(self, names, feed):
                spec, state = super().run(names, feed)
                out = spec.copy()
                out[..., 0, 0] += 12.
                return out, state

        for rate in (16000, 44100, 96000):
            x = np.linspace(-.25, .5, 1411, dtype=np.float32)
            model = self.core.resample(x, rate, 48000)
            padded = self.core.dpdfnet(np.pad(model, (0, 4 * 480)), 48000, WithResidual())
            expected = self.core.resample(padded[:len(model)], 48000, rate)[:len(x)]
            y = self.core.dpdfnet(x, rate, WithResidual(), tail_mode="complete")
            np.testing.assert_allclose(y, expected, atol=2e-6, rtol=0)

    def test_flush_frames_report_progress_and_honor_cancellation(self):
        x = np.zeros(47 * 480, dtype=np.float32)  # 50 legacy frames, 52 complete frames
        graph = FourHopDelay()
        progress = []
        y = self.core.dpdfnet(x, 48000, graph, tail_mode="complete", progress=progress.append)
        self.assertFalse(y.any())
        self.assertEqual(progress, [0., 50 / 52, 1.])

        graph = FourHopDelay()

        def cancel_at_flush():
            if graph.calls == 50:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            self.core.dpdfnet(x, 48000, graph, tail_mode="complete", check=cancel_at_flush)
        self.assertEqual(graph.calls, 50)

    def test_invalid_calls_do_not_run_inference(self):
        graph = FourHopDelay()
        for x in ([], [np.nan], [[1., 2.]]):
            with self.assertRaises(ValueError):
                self.core.dpdfnet(x, 48000, graph, tail_mode="complete")
        with self.assertRaises(ValueError):
            self.core.dpdfnet([1.], 48000, graph, tail_mode="unknown")
        self.assertEqual(graph.calls, 0)
