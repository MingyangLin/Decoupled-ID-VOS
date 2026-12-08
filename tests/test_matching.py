import unittest

import numpy as np

from decoupled_id.matching import GROUPS, STRUCTURE_DEFAULTS, decide, prepare, prepare_many, self_check


def entry(track, appearance, environment=None, x=1, category=1):
    mask = np.zeros((6, 12), dtype=bool)
    mask[1:3, x:x + 2] = True
    return {
        "track_id": track, "category_id": category, "appearance": appearance,
        "environment": environment, "mask": mask,
        "box": [(x + 1) / 12, 2 / 6, 2 / 12, 2 / 6],
    }


def event(t0, tq):
    return {"video_id": 1, "category_id": 1, "t0": t0, "tq": tq}


class MatchingTests(unittest.TestCase):
    def test_full_diversity_bucket_merges_before_inserting(self):
        vectors = np.zeros((7, 8), dtype=np.float32)
        vectors[:, 0] = np.sqrt(0.35)
        for i in range(7):
            vectors[i, i + 1] = np.sqrt(0.65)
        frames = {i: [entry(4, vector)] for i, vector in enumerate(vectors)}
        frames[7] = [entry(4, vectors[6])]
        frame_cache = {"videos": {1: frames}}
        arm = prepare(frame_cache, event(6, 7), 0)["diversity"]
        self.assertEqual(arm.prototype_counts[4], 6)
        self.assertAlmostEqual(arm.scores[0, 0], 1)
        frames[7] = [entry(4, vectors[0])]
        arm = prepare(frame_cache, event(6, 7), 0)["diversity"]
        self.assertLess(arm.scores[0, 0], 0.99)  # Earliest pair was merged.

    def test_runner_up_below_recovery_cut_still_counts_against_margin(self):
        # With unit query [1,0], mapped cosine scores are 0.8 and 0.79.
        def with_similarity(s):
            dot = 2 * s - 1
            return [dot, np.sqrt(1 - dot**2)]
        prior = [entry(7, with_similarity(.8)), entry(9, with_similarity(.79))]
        cache = {"videos": {1: {0: prior, 1: [entry(7, [1, 0])]}}}
        arm = prepare(cache, event(0, 1), 0)["last"]
        self.assertEqual(decide(arm, tau_rec=.795, margin=.02, tau_new=.2), ["defer"])
        self.assertEqual(decide(arm, tau_rec=.795, margin=.005, tau_new=.2), [7])

    def test_controlled_cases(self):
        self.assertTrue(all(self_check().values()))

    def test_missing_scores_do_not_open_new_histories(self):
        prior = [entry(3, [1, 0]), entry(5, None, x=4)]
        query = [entry(8, [-1, 0], x=8)]
        cache = {"videos": {1: {0: prior, 1: query}}}
        for arm in ("last", "fifo", "diversity", "fixed", "decay"):
            prepared = prepare(cache, event(0, 1), 12)[arm]
            self.assertTrue(np.isnan(prepared.scores[0, 1]))
            self.assertEqual(decide(prepared, 0.9, 0.05, 0.5), ["defer"])

    def test_empty_registry_still_requires_valid_appearance(self):
        query = [entry(5, None), entry(8, [1, 0])]
        cache = {"videos": {1: {0: [], 1: query}}}
        arms = prepare(cache, event(0, 1), 42)
        self.assertEqual(decide(arms["iou"], 0.6, 0.05, 0.3), ["new", "new"])
        for name in GROUPS[1:]:
            arm = arms[name]
            self.assertEqual(dict(zip(arm.truth, decide(arm, 0.6, 0.05, 0.3))),
                             {5: "defer", 8: "new"})

    def test_fifo_and_diversity_retain_different_views(self):
        alternate = [np.cos(np.deg2rad(80)), np.sin(np.deg2rad(80))]
        frames = {0: [entry(4, [1, 0])], 9: [entry(4, [1, 0])]}
        frames.update({t: [entry(4, alternate)] for t in range(1, 8)})
        arms = prepare({"videos": {1: frames}}, event(7, 9), 7)
        self.assertEqual(arms["diversity"].history_counts, {4: 8})
        self.assertEqual(arms["fifo"].prototype_counts, {4: 6})
        self.assertEqual(arms["diversity"].prototype_counts, {4: 2})
        self.assertLess(arms["fifo"].scores[0, 0], 0.6)
        self.assertAlmostEqual(arms["diversity"].scores[0, 0], 1)

    def test_independent_ages_and_normalized_fusion(self):
        frames = {0: [entry(4, [1, 0], [1, 0])], 1: [entry(4, [1, 0])],
                  3: [entry(4, [1, 0], [-1, 0], x=8)]}
        arms = prepare({"videos": {1: frames}}, event(1, 3), 7)
        decay = arms["decay"]
        self.assertEqual(decay.geometry_ages, {4: 2})
        self.assertEqual(decay.environment_ages, {4: 3})
        self.assertAlmostEqual(decay.displacements[0, 0], 7 / np.sqrt(8))
        cfg = STRUCTURE_DEFAULTS
        geo = cfg["weight_geo"] * np.exp(-2 / cfg["decay_geo_steps"])
        env = cfg["weight_env"] * np.exp(-3 / cfg["decay_env_steps"])
        expected = (cfg["weight_id"] + geo * decay.geometry_scores[0, 0]) / (cfg["weight_id"] + geo + env)
        self.assertAlmostEqual(decay.scores[0, 0], expected)
        self.assertGreater(decay.scores[0, 0], arms["fixed"].scores[0, 0])

    def test_no_gap_or_query_identity_leakage(self):
        frames = {0: [entry(4, [1, 0])], 1: [entry(99, [-1, 0])], 2: [entry(4, [1, 0])]}
        cache = {"videos": {1: frames}}
        earlier, later = event(0, 2), event(1, 2)
        sequence = list(prepare_many(cache, [later, earlier], 8))
        earlier_arms = sequence[0][1]
        for arm in earlier_arms.values():
            self.assertEqual(arm.old_ids, (4,))
            self.assertEqual(arm.history_counts, {4: 1})
        self.assertEqual(sequence[1][1]["last"].old_ids, (4, 99))
        frames[2][0]["track_id"] = 526
        renamed = prepare(cache, earlier, 8)
        for name in GROUPS:
            np.testing.assert_equal(renamed[name].scores, earlier_arms[name].scores)
            self.assertEqual(decide(renamed[name], 0.8, 0.05, 0.2), [4])
