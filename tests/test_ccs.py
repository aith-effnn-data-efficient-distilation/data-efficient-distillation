import json
import unittest

from methods.ccs import select_positions
from scripts.build_ccs_notebook import DESTINATION, build_ccs


class CoverageCentricSelectionTests(unittest.TestCase):
    def test_equal_width_quotas_and_tail_removal(self):
        scores = [0] * 8 + [5] * 2 + [10, 11]
        selected, details = select_positions(scores, 6, 42, 0, 3)
        self.assertEqual(details["stratum_sizes"], [8, 2, 2])
        self.assertEqual(details["stratum_quotas"], [2, 2, 2])
        self.assertEqual(len(set(selected)), 6)
        self.assertEqual((selected, details), select_positions(scores, 6, 42, 0, 3))
        trimmed, meta = select_positions(scores, 6, 42, 0.2, 3)
        self.assertTrue(set(trimmed).isdisjoint({10, 11}))
        self.assertEqual(meta["removed"], 2)

    def test_tied_scores_and_impossible_budget(self):
        self.assertEqual(len(set(select_positions([0] * 12, 4, 42, 0.1, 10)[0])), 4)
        with self.assertRaises(ValueError):
            select_positions([1, 2], 2, 42, 0.5, 1)

    def test_generated_notebook_matches_source(self):
        self.assertEqual(json.loads(DESTINATION.read_text(encoding="utf-8")), build_ccs())
