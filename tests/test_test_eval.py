"""Guards for the repeated factorial series and its evaluation on the labelled test split."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_test_eval import CONTRASTS, ROOT, contrasts, intervals, load
from scripts.build_sst_test import attach
from scripts.prepare_test_eval import prepare


class LabelTest(unittest.TestCase):
    def test_attach_matches_formatting_and_spelling_once(self):
        source = [dict(text="A film , with humour and a great deal of style .", label=1),
                  dict(text="(bad)", label=0), dict(text="fine", label=1)]
        glue = ["-lrb- bad -rrb-", "a film , with humor and a great deal of style .", "fine"]
        self.assertEqual(attach(glue, source), [0, 1, 1])
        with self.assertRaisesRegex(ValueError, "No label"):
            attach(["fine", "something else entirely"], source)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            attach(["fine"], [dict(text="fine", label=0), dict(text="Fine", label=1)])


class ResultTest(unittest.TestCase):
    def test_intervals(self):
        low, high = intervals(np.full((8, 5), 2.), draws=20)[0]
        self.assertEqual((low, high), (2., 2.))
        t, boot = intervals(np.random.default_rng(1).normal(3, 1, (8, 200)), draws=200)
        self.assertTrue(t[0] < 3.2 and t[1] > 2.8 and boot[0] < 3.2 and boot[1] > 2.8)

    def test_archive_reproduces_published_runs_and_tables(self):
        rows, correct = load()
        self.assertEqual(len(rows), 128)
        self.assertEqual({r["n"] for r in rows if r["split"] == "test"}, {1819})
        with (ROOT / "contrasts.csv").open() as f:
            saved = list(csv.DictReader(f))
        fresh = contrasts(correct)
        self.assertEqual(len(saved), 4 * len(CONTRASTS))
        for old, new in zip(saved, fresh, strict=True):
            self.assertEqual((old["split"], old["method"], old["control"]),
                             (new["split"], new["method"], new["control"]))
            for name in ("acc_pp", "low", "high", "wins"):
                self.assertAlmostEqual(float(old[name]), float(new[name]), places=9)

    def test_prepared_folder_uses_the_published_code(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "run"
            prepare(out)
            self.assertEqual((out / "factorial.py").read_text(), Path("methods/sst_series_factorial.py").read_text())
            self.assertEqual((out / "lock.txt").read_text(), Path("env/kaggle.lock.txt").read_text())
            for name in ("kcenter.py", "selection_followup.py", "distillation_random.py", "test_eval.py"):
                self.assertEqual((out / name).read_text(), Path("methods", name).read_text())
            configs = [json.loads((out / f"config-{i}.json").read_text()) for i in range(4)]
            runs = [json.loads(p.read_text())["config"] for p in sorted(ROOT.glob("run-*.json"))]
            self.assertEqual(configs, runs)


if __name__ == "__main__":
    unittest.main()
