"""Guard against silently combining abstentions, false claims and wrong bindings."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from decoupled_id import evaluation as ev
from decoupled_id.matching import Prepared


def prepared(truth, scores):
    matrix = np.asarray(scores, dtype=float).reshape(len(truth), 1)
    return Prepared(group="last", old_ids=(7,), truth=tuple(truth), scores=matrix,
                    history_counts={7: 2}, prototype_counts={7: 1},
                    geometry_scores=matrix, geometry_ages={7: 1}, environment_ages={},
                    displacements=matrix, ious=matrix,
                    candidate_valid=np.ones(len(truth), dtype=bool))


class EvaluationTests(unittest.TestCase):
    def test_separate_new_gate_and_missing_calibration_denominator(self):
        pair = prepared((7, 90), [0.96, 0.1])
        result = ev.calibrate([pair])
        self.assertEqual(result["thresholds"], dict(tau_rec=0.96, margin=0.10, tau_new=0.15))
        self.assertEqual(result["counts"]["C"], 1)
        self.assertEqual(result["counts"]["new_correct"], 1)
        absent = ev.calibrate([prepared((7,), [1])])
        self.assertEqual(absent["status"], "insufficient_calibration")
        self.assertIsNone(absent["thresholds"])
        self.assertEqual(absent["n_new"], 0)

    def test_bootstrap_clusters_and_pools_counts_on_each_draw(self):
        # Different clip sizes distinguish ratio of counts from mean of clip rates.
        a = np.repeat([[8, 0, 0, 2, 0, 0, 0, 1]], len(ev.GROUPS), axis=0)
        b = np.repeat([[0, 0, 0, 1, 0, 0, 0, 1]], len(ev.GROUPS), axis=0)
        rows, pairs = ev._tables({"all": {17: a, 18: b}}, set(ev.GROUPS), 100, 19)
        by_key = {(r["group"], r["metric"]): r for r in rows}
        recovered = by_key["fifo", "recovery"]
        self.assertEqual((recovered["numerator"], recovered["denominator"]), (8, 11))
        self.assertAlmostEqual(recovered["estimate"], 8/11)
        self.assertAlmostEqual(recovered["ci_low"], 0)
        self.assertAlmostEqual(recovered["ci_high"], 0.8)
        self.assertIsNone(by_key["fifo", "new_claim"]["estimate"])
        delta = next(p for p in pairs if p["metric"] == "recovery")
        self.assertEqual((delta["difference"], delta["ci_low"], delta["ci_high"]), (0, 0, 0))

    def test_no_empty_gallery_negatives_and_no_abstention_as_wrong_binding(self):
        self.assertIsNone(ev._bin(88, "new", set()))
        self.assertEqual(ev._bin(7, "defer", {7}), ev.BINS.index("U"))
        self.assertEqual(ev._bin(7, "new", {7}), ev.BINS.index("F"))
        self.assertEqual(ev._bin(7, 8, {7, 8}), ev.BINS.index("W"))
        self.assertEqual(ev._bin(9, 8, {7, 8}), ev.BINS.index("new_claimed"))

    def test_refuse_video_leak_between_splits(self):
        base = dict(video_id=1, category_id=2, t0=0, tq=1, gap=1)
        plan = {"events": [dict(base, split="cal"), dict(base, t0=2, tq=3, split="test")]}
        with self.assertRaisesRegex(ValueError, "overlapping split"):
            ev._events_by_split(plan)

    def test_report_without_negatives_and_independent_seeds(self):
        events = [dict(video_id=vid, category_id=2, t0=0, tq=1, gap=1, split=split)
                  for vid, split in ((1, "cal"), (2, "test"))]
        batch = {group: prepared((7,), [1.0]) for group in ev.GROUPS}
        for stored_seed in (19, None):
            plan = {"events": events}
            if stored_seed is not None:
                plan["seed"] = stored_seed
            expected = stored_seed if stored_seed is not None else 37
            with tempfile.TemporaryDirectory() as temp, patch.object(ev.matching, "prepare_many") as replay:
                replay.side_effect = lambda cache, batch_events, shuffle: [(e, batch) for e in batch_events]
                out = Path(temp) / "report"
                report = ev.run_evaluation(plan, {}, out, seed=37, bootstrap=4)
                config = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
                self.assertEqual([call.args[-1] for call in replay.call_args_list], [expected, expected])
                for artifact in (report, config):
                    self.assertEqual((artifact["candidate_seed"], artifact["bootstrap_seed"]), (expected, 37))
                self.assertEqual(set(report["status"].values()), {"insufficient_calibration"})
                self.assertEqual(config["groups"]["iou"]["n_new"], 0)
                self.assertEqual(report["overall"], [])
                self.assertIn("unavailable", report["evaluation_note"])
                self.assertTrue((out / "recovery.svg").is_file())


if __name__ == "__main__":
    unittest.main()
