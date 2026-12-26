"""Regression checks for VTL geometry cache identity, without a native library."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import dense_channel as dense  # noqa: E402
from validation import TRACT19_JD2_MAX, TRACT19_JD2_MIN, TRACT19_JD2_NAMES  # noqa: E402


class PoseCacheKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pose = (TRACT19_JD2_MIN + TRACT19_JD2_MAX) / 2

    def test_small_control_changes_have_distinct_keys(self) -> None:
        args = dict(speaker="JD2", section_count=65, manual_root=False, tract19=self.pose,
                    lip_width=0.55, larynx_height=0.0, tongue_shape=[0.0] * 4, lip_shape=[0.0] * 4)
        reference = dense._make_pose_cache_key(**args)
        for name, value in (
            ("speaker", "W02"), ("section_count", 129), ("manual_root", True),
            ("lip_width", 0.550004), ("larynx_height", 4e-6),
            ("tongue_shape", [0.0, 4e-7, 0.0, 0.0]), ("lip_shape", [0.0, 0.0, 4e-7, 0.0]),
        ):
            with self.subTest(field=name):
                self.assertNotEqual(reference, dense._make_pose_cache_key(**{**args, name: value}))
        copied = self.pose.copy()
        self.assertEqual(reference, dense._make_pose_cache_key(**{**args, "tract19": copied}))
        copied[3] += 4e-7
        self.assertNotEqual(reference, dense._make_pose_cache_key(**{**args, "tract19": copied}))

    def test_single_and_batch_return_the_requested_width_in_either_order(self) -> None:
        # Return only the argument under test. No assumption about a particular
        # build's mesh intersection or tube areas is needed for this contract.
        engine = SimpleNamespace(
            names=TRACT19_JD2_NAMES, minimum=TRACT19_JD2_MIN, maximum=TRACT19_JD2_MAX,
            section_options=(65, 129, 257),
            snapshot=Mock(side_effect=lambda _p, **kwargs: {"lip_width": kwargs["lip_width"]}),
        )
        manager = dense.DenseEngineManager()
        args = dict(speaker="JD2", section_count=65, params=self.pose.tolist())
        for first, second in ((0.55, 0.550004), (0.550004, 0.55)):
            engine.snapshot.reset_mock()
            with (
                self.subTest(first=first),
                patch.object(dense, "_VTL_POSE_SNAPSHOT_CACHE", dense._BoundedObjLRU(max_entries=4)),
                patch.object(manager, "get_engine", return_value=(engine, None)),
                patch.object(manager, "lease", return_value=nullcontext(engine)),
            ):
                for width in (first, second, first):
                    result = manager.pose_snapshot({**args, "lip_width": width})
                    self.assertEqual(result["lip_width"], width)
                batch = manager.pose_snapshots_batch({
                    "speaker": "JD2", "section_count": 65, "lip_width": second, "poses": [args["params"]] * 2,
                })
                self.assertEqual(batch["cache_hits"], 2)
                self.assertEqual([item["lip_width"] for item in batch["items"]], [second, second])
                invalid = manager.pose_snapshot({**args, "lip_width": 0.54})
                self.assertEqual(invalid["error"]["code"], "out_of_range")
                self.assertEqual(engine.snapshot.call_count, 2)
