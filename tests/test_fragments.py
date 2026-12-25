"""Guards for the SST fragment set and the comparison planned in docs/fragments.md."""
import csv
import json
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from scripts import analyze_fragments as fragments
from scripts.analyze_test_eval import intervals
from scripts.build_sst_fragments import collect, phrases, verify_train
from scripts.report_encode import sha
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

    def test_train_coverage_is_independent_of_label_agreement(self):
        train = {"sentence": ["Good ", "Bad"], "label": [1, 0]}
        for known in ({}, {"unknown": {1}}, {"good": {1}}):
            with self.subTest(known=known), self.assertRaisesRegex(ValueError, "cover too few"):
                verify_train(train, known)
        with self.assertRaisesRegex(ValueError, "cover too few"):
            verify_train({"sentence": [], "label": []}, {"a": {1}})
        with self.assertRaisesRegex(ValueError, "labels"):
            verify_train(train, {"good": {1}, "bad": {1}})
        self.assertEqual(verify_train(train, {"good": {1, None}, "bad": {0}, "other": {1}}),
                         {"good", "bad", "other"})

    def test_conflicting_glue_duplicates_never_count_as_agreement(self):
        for labels in ([0, 1], [1, 0]):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "labels"):
                verify_train({"sentence": ["Word", "word "], "label": labels}, {"word": {1}})

    def test_intervals_use_group_sizes(self):
        diff = np.random.default_rng(1).normal(1, 1, (8, 30))
        self.assertEqual(intervals(diff, draws=50), intervals(diff, np.ones(30), draws=50))
        sizes = np.array([1, 9])
        t, boot = intervals(np.tile(2. * sizes, (8, 1)), sizes, draws=50)
        np.testing.assert_allclose([*t, *boot], 2)

    def test_pack_rejects_runs_on_other_texts(self):
        with self.assertRaisesRegex(ValueError, "other texts"):
            fragments.pack(Path("results/test-eval"), fragments.ROOT)

    def test_shard_manifest_binds_actual_text_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "full").mkdir()
            arm = root / "full/42-random.json"
            arm.write_text("{}")
            report = root / "run-0.json"
            report.write_text(json.dumps({"completed": [{"phase": "full", "seed": 42, "method": "random"}]}))
            inputs = root / "test.json"
            rows = [{"idx": 0, "sentence": "good", "label": 1}]
            inputs.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "Missing evaluation checksums"):
                fragments.verify_shards(root)

            manifest = root / "run-0.sha256"
            manifest.write_text(f"{sha(inputs)}  test.json\n{sha(report)}  run.json\n{sha(arm)}  full/{arm.name}\n")
            fragments.verify_shards(root)
            for path in (arm, report):
                original = path.read_text()
                path.write_text(original + " ")
                with self.assertRaisesRegex(ValueError, "outputs differ"):
                    fragments.verify_shards(root)
                path.write_text(original)

            # Mimic a local copy of the reference in both locations, with unchanged IDs and labels.
            rows[0]["sentence"] += " "
            for name in ("test.json", "fragments.json"):
                (root / name).write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "input or outputs differ"):
                fragments.pack(root, root)
            self.assertFalse((root / "correct.npz").exists())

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
