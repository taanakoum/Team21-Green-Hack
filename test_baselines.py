"""Checks for leakage prevention and deterministic grouped partitioning."""
import unittest

import numpy as np

from train_baselines import group_prompts, make_split


class SplitTests(unittest.TestCase):
    def test_duplicates_and_near_duplicates_share_group(self):
        base = "this is a fairly long example containing enough shared words to identify near duplicates reliably "
        texts = ["Ａ Question\nabout flags", "a question about flags", base * 2, base * 2 + "extra", "an unrelated sentence"]
        groups, _ = group_prompts(texts)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], groups[3])
        self.assertNotEqual(groups[0], groups[4])

    def test_partition_is_disjoint_complete_and_reproducible(self):
        groups = np.repeat(np.arange(100), 2)
        labels = np.tile([0, 1], 100)
        first, second = make_split(labels, groups), make_split(labels, groups)
        self.assertEqual(sorted(np.concatenate(list(first.values())).tolist()), list(range(200)))
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        keys = list(first)
        for i, a in enumerate(keys):
            for b in keys[i+1:]:
                self.assertFalse(set(groups[first[a]]) & set(groups[first[b]]))


if __name__ == "__main__":
    unittest.main()
