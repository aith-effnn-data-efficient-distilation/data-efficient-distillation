"""Guards for the SST fragment set and the comparison planned in docs/fragments.md."""
import csv
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from scripts import analyze_fragments as fragments
from scripts.analyze_test_eval import intervals
from scripts.build_sst_fragments import collect, phrases
from scripts.report_analysis import read


class FragmentTest(unittest.TestCase):
    def test_collect_follows_glue_rules(self):
        first = "(3 (4 (2 A) (4 (3 Fine) (2 film))) (1 (2 -LRB-) (1 bad)))"
        self.assertEqual(phrases(first)[-1], (3, "a fine film ( bad"))
        second = "(1 (3 Fine) (1 (2 and) (0 seen)))"
        rows = collect([first, second], {"seen"})
        self.assertEqual([(r["sentence"], r["label"], r["group"]) for r in rows],
                         [("fine", 1, 0), ("fine film", 1, 0), ("a fine film", 1, 0), ("bad", 0, 0),
                          ("( bad", 0, 0), ("and seen", 0, 1)])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            collect([first, "(3 (0 fine) (3 x))"], set())

    def test_intervals_use_group_sizes(self):
        diff = np.random.default_rng(1).normal(1, 1, (8, 30))
        self.assertEqual(intervals(diff, draws=50), intervals(diff, np.ones(30), draws=50))
        sizes = np.array([1, 9])
        t, boot = intervals(np.tile(2. * sizes, (8, 1)), sizes, draws=50)
        np.testing.assert_allclose([*t, *boot], 2)

    def test_pack_rejects_runs_on_other_texts(self):
        with self.assertRaisesRegex(ValueError, "other texts"):
            fragments.pack(Path("results/test-eval"), fragments.ROOT)

    def test_archive_reproduces_the_primary_comparison(self):
        rows, correct = read(fragments.ROOT / "fragments.json"), fragments.unpack()
        self.assertEqual(correct.shape, (8, 4, 2, len(rows)))
        self.assertEqual((len(rows), len({r["group"] for r in rows})), (17455, 2135))
        with (fragments.ROOT / "contrasts.csv").open() as f:
            saved = [r for r in csv.DictReader(f) if r["words"] == "all"]
        with mock.patch.object(fragments, "LENGTHS", {"all": (1, 10**6)}):
            fresh = fragments.analyze(correct, rows)[1]
        for old, new in zip(saved, fresh, strict=True):
            self.assertEqual((old["method"], old["control"]), (new["method"], new["control"]))
            for name in ("acc_pp", "low", "high", "wins", "primary"):
                self.assertAlmostEqual(float(old[name]), float(new[name]), places=9)
        self.assertEqual([(r["method"], r["control"]) for r in fresh if r["primary"]], [fragments.PRIMARY])


if __name__ == "__main__":
    unittest.main()
