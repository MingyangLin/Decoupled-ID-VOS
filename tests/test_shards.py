"""Regression checks for the ready-video scheduler and its resume validation."""

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from decoupled_id import data
from decoupled_id.fixture import make_fixture
from tools import cache_as_ready


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        annotation = make_fixture(self.root / "source", videos=2, length=4)
        self.plan = data.plan(annotation, gaps=(1,), per_stratum=4, seed=8,
                              split_sizes={"dev": 0, "cal": 1, "test": 1},
                              min_cal_new=0, min_test_competing=0)
        plan_path = self.root / "events.json"
        plan_path.write_text(json.dumps(self.plan), encoding="utf-8")
        # All fixture frames have already been closed; the CLI's production
        # stability interval is unnecessary in this synchronous test.
        self.args = Namespace(annotations=annotation, frames=annotation.parent / "frames",
                              plan=plan_path, out=self.root / "merged.pt",
                              parts_dir=self.root / "parts", encoder="rgb-smoke", device="cpu",
                              weights=None, batch_size=2, workers=1, shard_videos=1,
                              stable_seconds=0, poll_seconds=.001, idle_timeout=3,
                              frames_ready=None, evaluate_out=None)
        cache_as_ready.execute(self.args)
        self.parts = sorted(self.args.parts_dir.rglob("part-*.pt"))
        self.assertEqual(len(self.parts), 2)

    def test_merge_equals_single_cache(self):
        single = self.root / "single.pt"
        data.cache(self.args.annotations, self.args.frames, self.plan, single,
                   encoder="rgb-smoke", device="cpu", batch_size=2, workers=1)
        merged = cache_as_ready.read_raw(self.args.out)
        reference = cache_as_ready.read_raw(single)
        self.assertEqual(merged["videos"], reference["videos"])
        self.assertEqual(merged["metadata"]["plan_digest"], data.plan_digest(self.plan))
        for key in cache_as_ready.COUNTS:
            self.assertEqual(merged["metadata"]["stats"][key], reference["metadata"]["stats"][key])

    def test_resume_rejects_wrong_manifest(self):
        shard = cache_as_ready.read_raw(self.parts[0])
        shard["metadata"]["plan_digest"] = data.plan_digest({"events": []})
        torch.save(shard, self.parts[0])
        with self.assertRaisesRegex(ValueError, "plan/annotation mismatch"):
            cache_as_ready.execute(self.args)

    def test_resume_rejects_missing_frame(self):
        shard = cache_as_ready.read_raw(self.parts[0])
        frames = next(iter(shard["videos"].values()))
        del frames[max(frames)]
        torch.save(shard, self.parts[0])
        with self.assertRaisesRegex(ValueError, "omits or adds frames"):
            cache_as_ready.execute(self.args)
