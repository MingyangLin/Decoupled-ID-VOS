"""Checks for annotation time, compressed-mask alignment, and split isolation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from decoupled_id import data
from decoupled_id import features


class DataTests(unittest.TestCase):
    @unittest.skipIf(features.ndimage is None, "requires optional SciPy fast path")
    def test_morphology_and_pooled_descriptors_equal_pillow_at_edges(self):
        rng = np.random.default_rng(147)
        feature_map = rng.normal(size=(8, 8, 19)).astype(np.float32)
        corner = np.zeros((32, 32), dtype=bool)
        corner[0, 0] = corner[-1, -1] = True
        thin = np.zeros_like(corner)
        thin[:31, 0] = thin[-1, 1:16] = True
        masks = (corner, thin, np.ones_like(corner), np.zeros_like(corner), rng.random(corner.shape) > 0.5)
        content = np.ones_like(corner)
        content[:, -2:] = False
        for mask in masks:
            occupied = mask | thin
            fast_pixels = features._morphology(mask)
            fast_vectors = features.descriptors(feature_map, mask, occupied, content)
            with patch.object(features, "ndimage", None):
                pil_pixels = features._morphology(mask)
                pil_vectors = features.descriptors(feature_map, mask, occupied, content)
            for actual, expected in zip(fast_pixels, pil_pixels):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(fast_vectors, pil_vectors):
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    np.testing.assert_array_equal(actual, expected)

    def test_compressed_coco_runs_use_column_major_order(self):
        # Decodes to runs 5, 2, 2, 2, 5 (last two encoded as deltas).
        actual = data._dense({"counts": "52203", "size": [4, 4]}, 4, 4)
        expected = np.zeros((4, 4), dtype=bool)
        expected[1:3, 1:3] = True
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(data.mask_iou(actual, data._packed_mask(expected)), 1)
        # Signed -2 delta for the fourth count.
        np.testing.assert_array_equal(data._counts("141N2"), [1, 4, 1, 2, 3])

    def test_compact_iou_matches_pixel_intersection(self):
        rng = np.random.default_rng(8)
        for scale in (0.05, 0.4, 0.98):
            a, b = rng.random((2, 37, 61)) < scale
            self.assertAlmostEqual(data.mask_iou(a, b), (a & b).sum() / (a | b).sum())
        self.assertEqual(data.mask_iou(a, np.zeros_like(a)), 0.0)

    def test_timestamp_mapping_requires_known_units(self):
        self.assertIsNone(data._seconds({"fps": 30}, 0, 2))
        self.assertAlmostEqual(data._seconds({"source_fps": 25, "frame_indices": [1, 6, 11]}, 0, 2), 0.4)

    def test_seeded_plan_and_frozen_cache(self):
        from decoupled_id.fixture import make_fixture
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            annotations = make_fixture(base / "clips", videos=4, length=18)
            kwargs = dict(seed=42, gaps=[1, 5, 15], split_sizes={"dev": 1, "cal": 1, "test": 2},
                          per_stratum=3, min_cal_new=1, min_test_competing=2)
            p = data.plan(annotations, **kwargs)
            self.assertEqual(p, data.plan(annotations, **kwargs))
            self.assertEqual(p["screened_by_gap"]["30"]["videos"], 0)
            self.assertEqual(len(set().union(*p["splits"].values())), 4)
            self.assertGreaterEqual(p["counts"]["cal"]["after_sampling"]["new_candidates"], 1)
            self.assertTrue(all(e["gap_seconds"] is None for e in p["events"]))
            output = base / "cached.pt"
            data.cache(annotations, base / "clips" / "frames", p, output,
                       encoder="rgb-smoke", device="cpu", batch_size=3, workers=1)
            cached = data.load_cache(output)
            self.assertEqual(cached["metadata"]["plan_digest"], data.plan_digest(p))
            self.assertEqual(cached["metadata"]["encoder"], "rgb-smoke")
            for vid, frames in cached["videos"].items():
                events = [e for e in p["events"] if e["video_id"] == vid]
                required = set(range(max(e["t0"] for e in events) + 1)) | {e["tq"] for e in events}
                self.assertEqual(set(frames), required)
            parallel_output = base / "parallel.pt"
            data.cache(annotations, base / "clips" / "frames", p, parallel_output,
                       encoder="rgb-smoke", device="cpu", batch_size=3, workers=2)
            import torch
            serial = torch.load(output, weights_only=True)
            parallel = torch.load(parallel_output, weights_only=True)
            self.assertEqual(serial["videos"], parallel["videos"])
            self.assertEqual(serial["metadata"]["workers"], 1)
            self.assertEqual(parallel["metadata"]["workers"], 2)
            self.assertEqual(parallel["metadata"]["batch_size"], 3)
            for key in ("decode_seconds", "encode_seconds", "mask_pooling_seconds"):
                self.assertGreater(parallel["metadata"]["stats"][key], 0)
            kwargs["min_test_competing"] = 3
            with self.assertRaisesRegex(ValueError, "competing test"):
                data.plan(annotations, **kwargs)

