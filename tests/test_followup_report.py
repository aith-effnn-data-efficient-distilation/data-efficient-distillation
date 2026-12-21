"""Guards for the paired follow-up and the text-grouped OOF split."""
import ast
import csv
import hashlib
from pathlib import Path
import unittest

import numpy as np

from methods.grouped_oof import components, fold_hash, make_folds
from scripts.analyze_followup import ROOT, STUDIES, check_pairing, check_run, contrasts, read
from scripts.build_kd_followup import build


class GroupingTest(unittest.TestCase):
    def test_transitive_windows_fragments_and_normalization(self):
        texts = ["ONE two three four", "one two three four five",
                 "one two three four five six seven eight nine",
                 "two three four five six seven eight nine ten",
                 "one two three", "one two three four x y", "-LRB- Yes", "(  yes"]
        groups = components(texts, 8, 4, .75)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], groups[3])
        self.assertEqual(groups[6], groups[7])
        self.assertEqual(len(set(groups)), 5)
        chain = ["a b c d", "a b c d e", "b c d e"]
        self.assertEqual(len(set(components(chain, 8, 4, .75))), 1)

    def test_folds_cover_each_row_once(self):
        texts = ["a", "b", "a", "c", "b", "d", "e"]
        folds, groups = make_folds(texts, 2026, STUDIES["grouped"]["grouping"])
        self.assertEqual(sorted(np.concatenate(folds)), list(range(len(texts))))
        self.assertFalse(set(groups[folds[0]]) & set(groups[folds[1]]))
        self.assertEqual(fold_hash(folds), fold_hash(make_folds(texts, 2026, STUDIES["grouped"]["grouping"])[0]))


class FollowupTest(unittest.TestCase):
    def test_check_order_and_joint_histogram(self):
        def arm(ids):
            return dict(selected_ids=ids, init_sha256="init", validation_ids=[0], labels=[1])
        arms = {"random": arm([0, 1]), "sentence": arm([0, 1]),
                "matched": arm([2, 3]), "matched-kd": arm([2, 3])}
        check_pairing(arms, np.array([4, 7, 7, 4]))
        with self.assertRaisesRegex(ValueError, "histogram"):
            check_pairing(arms, np.array([4, 7, 5, 6]))
        arms["matched-kd"] = arm([3, 2])
        with self.assertRaisesRegex(ValueError, "KD selection"):
            check_pairing(arms, np.array([4, 7, 7, 4]))

    def test_archived_inputs_and_notebooks(self):
        for study, name in (("pilot", "matched-ccs-kd"), ("matched", "matched-confirm"),
                            ("grouped", "grouped-oof")):
            folder = ROOT / study
            check_run(study, folder)
            path = Path("notebooks") / f"kaggle-{name}.ipynb"
            if study != "pilot":
                self.assertEqual(path.read_bytes(), build(STUDIES[study]).encode())
            run = read(folder / "run.json")
            code = ast.parse("".join(read(path)["cells"][-1]["source"]))
            inputs = {x.targets[0].id: ast.literal_eval(x.value) for x in code.body[:3]}
            for key, value in (("runner_sha256", inputs["RUNNER"]),
                               ("saved_selections_sha256", inputs["SUPPORT_FILES"]["saved-selections.json"])):
                self.assertEqual(hashlib.sha256(value.encode()).hexdigest(), run[key])

    def test_no_pooling_of_partial_arms(self):
        with (ROOT / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 120)
        self.assertEqual(sum(row["source"].startswith(str(ROOT)) for row in rows), 44)
        for row in rows:
            for key in ("seed", "epoch", "acc", "f1", "recall_pos", "recall_neg"):
                row[key] = float(row[key])
        effects = contrasts(rows)
        self.assertEqual({r["sample"] for r in effects if r["method"].startswith(("ccs", "grouped"))},
                         {"pilot"})
        self.assertEqual({r["n"] for r in effects if r["method"] == "sentence-kd"
                          and r["control"] == "matched-kd"}, {3, 5, 8})
