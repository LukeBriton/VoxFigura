"""Short-pause coarticulation at exact 48 kHz sample boundaries."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import keyframe_lite  # noqa: E402
from m33_onnx_runtime import M33_NEUTRAL, M33_TO_VTL19  # noqa: E402
from model_registry_runtime import LOCAL_MODEL_MANAGER  # noqa: E402
from onnx_inference import ensure_pure_numpy_imports  # noqa: E402


def _utterance(start_smp: int, width_smp: int, *, frames_only: bool = False) -> dict:
    # a, silence, u. Round each boundary up to the next 200 Hz frame.
    n_frames = 96
    edges = [0, start_smp, start_smp + width_smp, n_frames * 240]
    spans = []
    pressure_pa = [800.0] * n_frames
    for ipa, start, end in zip(("a", "sil", "u"), edges[:-1], edges[1:]):
        a, b = (start + 239) // 240, (end + 239) // 240
        span = dict(ipa=ipa, start_frame=a, end_frame=b, voiced=ipa != "sil")
        if not frames_only:
            span.update(start_sample=start, end_sample=end)
        if ipa == "sil":
            span["phase"] = "silence"
            pressure_pa[a:b] = [0.0] * (b - a)
        spans.append(span)
    return dict(
        step_hz=200, synth_mode="neural", articulation_spans=spans,
        f0_hz=[150.0] * n_frames, pressure_pa=pressure_pa,
        tract_frames=[M33_NEUTRAL[M33_TO_VTL19].tolist()] * n_frames,
        glottis_frames=[[0.02, 0.02, 0.0, 1.5, 0.8, 0.0, 0.0, 0.0]] * n_frames,
    )


class PauseBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_pure_numpy_imports()
        from kf_ipa_synth.pose_bank import PoseBank

        assets = ENGINE / "model_bundle" / "packages" / "kf_ipa_synth" / "assets"
        bank = PoseBank(canonical_json=assets / "canonical_ipa_poses.json",
                        fallback_json=assets / "jd2_starter_fallback_poses.json")
        model = ENGINE / "model_bundle" / "models" / "IPA2Tract-Lite" / "ipa2tract_lite.onnx"
        cls.enterClassContext(patch.object(keyframe_lite, "default_pose_bank", return_value=bank))
        cls.enterClassContext(patch.object(LOCAL_MODEL_MANAGER, "active_path", return_value=model))
        cls.enterClassContext(patch.object(LOCAL_MODEL_MANAGER, "is_enabled", return_value=False))

    def _prior(self, payload: dict, dim: int) -> np.ndarray:
        # Capture the planner's own prior without loading weights or synthesizing audio.
        predictor = ("chunked_synthesis.predict_ipa2tract_m33_chunked" if dim in (104, 108)
                     else "onnx_inference.predict_ipa2tract")
        with patch("onnx_inference.active_ipa2tract_cond_dim", return_value=dim), \
                patch(predictor, side_effect=lambda cond, base, *args, **kwargs: base.copy()) as call:
            keyframe_lite.apply_annotation_trajectory(payload)
        call.assert_called_once()
        return call.call_args.args[1][:, :17]

    def test_last_sample_in_each_bridge_regime(self) -> None:
        # These one-sample moves keep both control grids unchanged. Subtracting
        # the two timestamps in seconds can make the exact limit look too long.
        for dim in (108, 104, 111, 121):
            limits = (4080, 6960) if dim in (108, 104) else (6960,)
            for width_smp in limits:
                with self.subTest(dim=dim, width_smp=width_smp):
                    below, at, above = (
                        self._prior(_utterance(8211, width_smp + delta), dim) for delta in (-1, 0, 1)
                    )
                    self.assertGreater(np.max(np.abs(below - above)), 1e-5)
                    np.testing.assert_array_equal(at, below)
                    np.testing.assert_array_equal(at, self._prior(_utterance(8210, width_smp), dim))

    def test_frame_only_annotations_use_the_same_limits(self) -> None:
        for width_smp in (4080, 6960):
            with self.subTest(width_smp=width_smp):
                frames = _utterance(8400, width_smp, frames_only=True)
                np.testing.assert_array_equal(self._prior(frames, 108),
                                              self._prior(_utterance(8400, width_smp - 1), 108))

    def test_reject_noninteger_pause_boundary(self) -> None:
        payload = _utterance(8211, 4080)
        payload["articulation_spans"][1]["end_sample"] -= 0.5
        with self.assertRaises(ValueError):
            self._prior(payload, 108)
