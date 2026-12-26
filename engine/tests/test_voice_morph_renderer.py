"""Exercise physical renderer reporting without requiring a VTL installation."""
from __future__ import annotations

import base64
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import voice_morph_bridge as vm
from m33_onnx_runtime import M33_NEUTRAL, normalize_m33


class VoiceMorphRendererTests(unittest.TestCase):
    def setUp(self):
        n = 10
        voiced = np.ones(n, dtype=np.float32)
        f0 = voiced * 140
        rows = np.tile(M33_NEUTRAL, (n, 1))
        self.native = Mock()
        self.wav = np.zeros(n * 960, dtype=np.float32)
        self.fallback = vm.pcm_float_to_wav_bytes(self.wav, 48_000)
        self.native._synthesize_vtl_from_m27.return_value = self.fallback
        self.bridge = vm.VoiceMorphBridge(self.native)
        self.clip = vm.AnalyzedClip(
            clip_id="test", name="test", wav_16k=np.zeros(n * 320, dtype=np.float32),
            m27_norm=np.zeros((n, 27), dtype=np.float32),
            m27_phys=self.bridge._m33_phys_to_legacy_m27_phys(rows, f0),
            f0_voiced=voiced, voiced_gate=voiced, speech_gate=voiced,
            spk_emb=np.zeros((1, 512), dtype=np.float32), dur_sec=n / 50, n_frames=n, invert_ms=0,
            m33_phys=rows, m33_norm=normalize_m33(rows), f0_hz_m33=f0, voiced_m33=voiced,
            spk_emb_v3=np.zeros(512, dtype=np.float32),
        )
        self.bridge.clips["test"] = self.clip
        self.request = dict(action="render_baseline", clip_id="test", synth="physical", audio_gain="original")

    def test_fallback_source_survives_cache_hit_and_gain_selects_a_new_entry(self):
        with patch.object(vm, "synthesize_vtl_m33_physical", side_effect=[None, (self.wav, 48_000)]) as render:
            cold = self.bridge.dispatch(self.request)
            changed = self.bridge.dispatch({**self.request, "audio_gain": "peak"})
            warm = self.bridge.dispatch(self.request)
        self.assertEqual(cold, warm)
        self.assertEqual(render.call_count, 2)
        self.native._synthesize_vtl_from_m27.assert_called_once()
        self.assertEqual(base64.b64decode(cold["baseline_audio_base64"]), self.fallback)
        self.assertEqual(cold["label"], vm.SYNTHESIZERS["physical"])
        self.assertEqual(cold["baseline_physical_renderers"], ["m27_fallback"])
        self.assertEqual(changed["label"], vm.SYNTHESIZERS_M33["physical"])
        self.assertEqual(changed["baseline_physical_renderers"], ["m33"])

    def test_direct_m27_is_not_a_fallback(self):
        self.clip.m33_phys = self.clip.m33_norm = None
        with patch.object(vm, "synthesize_vtl_m33_physical") as render:
            result = self.bridge.dispatch(self.request)
        render.assert_not_called()
        self.assertEqual(result["baseline_physical_renderers"], ["m27"])
        self.assertEqual(result["label"], vm.SYNTHESIZERS["physical"])

    def test_native_failure_propagates_and_does_not_poison_the_cache(self):
        with patch.object(vm, "synthesize_vtl_m33_physical", side_effect=[RuntimeError("reset failed"), None]):
            with self.assertRaisesRegex(RuntimeError, "reset failed"):
                self.bridge.dispatch(self.request)
            self.assertFalse(self.clip.baseline_cache)
            self.native._synthesize_vtl_from_m27.assert_not_called()
            self.assertEqual(self.bridge.dispatch(self.request)["baseline_physical_renderers"], ["m27_fallback"])

    def test_neural_baseline_has_no_physical_renderers(self):
        self.native._validate_requested_device.return_value = None
        with patch.object(self.bridge, "_synthesize_m33_neural_onnx", return_value=(self.wav, 24_000)):
            result = self.bridge.dispatch({**self.request, "synth": "neural"})
        self.assertEqual(result["label"], vm.SYNTHESIZERS_M33["neural"])
        self.assertEqual(result["baseline_rate_hz"], 24_000)
        self.assertNotIn("baseline_physical_renderers", result)

    def preset(self, secondary=False):
        n = self.clip.n_frames
        params = dict(m33_phys=self.clip.m33_phys, f0_hz=self.clip.f0_hz_m33,
                      w_eff=np.ones(n), applied_semitones=0, f0_target_hz=None)
        if secondary:
            params["diplophonia"] = dict(
                m33_secondary_phys=self.clip.m33_phys, f0_secondary_hz=self.clip.f0_hz_m33,
                mode="parallel", ratio=0.5, mix_curve_50hz=np.ones(n), f_b_50hz=np.full(n, 70),
                ratio_b_max=0.36, am_depth_max=0.0,
            )
        with patch.object(self.bridge, "_presets", return_value={"test": {"id": "test"}}), \
                patch.object(vm, "apply_m33_preset_phonation_morph", return_value=params):
            return self.bridge.dispatch({
                **self.request, "action": "render_preset", "preset_id": "test",
                "knots": [{"t": 0, "v": 1}, {"t": 1, "v": 1}], "include_baseline": True,
            })

    def test_preset_and_baseline_report_their_own_renderers(self):
        with patch.object(vm, "synthesize_vtl_m33_physical", side_effect=[None, (self.wav, 48_000)]):
            result = self.preset()
        self.assertEqual(result["engine_mode"], "m33")
        self.assertEqual(result["label"], vm.SYNTHESIZERS["physical"])
        self.assertEqual(result["physical_renderers"], ["m27_fallback"])
        self.assertEqual(result["baseline_physical_renderers"], ["m33"])
        self.assertEqual(base64.b64decode(result["audio_base64"]), self.fallback)

    def test_diplophonia_reports_both_sources_in_signal_order(self):
        native = (self.wav, 48_000)
        for a, b, sources in [(native, None, ["m33", "m27_fallback"]),
                              (None, native, ["m27_fallback", "m33"]),
                              (None, None, ["m27_fallback", "m27_fallback"]),
                              (native, native, ["m33", "m33"])]:
            with self.subTest(sources=sources):
                self.clip.baseline_cache.clear()
                with patch.object(vm, "synthesize_vtl_m33_physical", side_effect=[a, b, None]):
                    result = self.preset(secondary=True)
                self.assertEqual(result["physical_renderers"], sources)
                self.assertEqual(result["baseline_physical_renderers"], ["m27_fallback"])
                self.assertEqual(result["rate_hz"], 48_000)
                self.assertEqual("M33" in result["label"], "m33" in sources)
                self.assertEqual("2.4" in result["label"], "m27_fallback" in sources)


if __name__ == "__main__":
    unittest.main()
