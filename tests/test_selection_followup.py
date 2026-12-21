import ast
import hashlib
import json
import unittest

from methods.selection_followup import ids_hash, proportional_counts, select_ids, stratified_positions
from scripts.build_selection_followup_notebook import DESTINATION, ROOT, build_followup


class StratificationTests(unittest.TestCase):
    def test_proportional_budget_and_stable_remainder(self):
        self.assertEqual(proportional_counts([7, 3], 3), [2, 1])
        self.assertEqual(proportional_counts([1, 1, 1, 0], 2), [1, 1, 0, 0])
        self.assertEqual(proportional_counts([1, 4], 5), [1, 4])
        with self.assertRaises(ValueError):
            proportional_counts([1, 4], 6)

    def test_tfidf_preserves_class_budget_and_is_deterministic(self):
        labels = [0] * 7 + [1] * 3
        sentences = ["great movie", "great film", "a great actor", "an excellent film", "a wonderful plot",
                     "charming cast", "amusing story", "bad movie", "bad film", "a terrible ending"]
        class_only = stratified_positions(labels, 5, 42)
        lexical = stratified_positions(labels, 5, 42, sentences=sentences)
        self.assertEqual(lexical, stratified_positions(labels, 5, 42, sentences=sentences))
        for positions in (class_only, lexical):
            self.assertEqual(len(set(positions)), 5)
            self.assertEqual(sum(labels[i] == 0 for i in positions), 4)
        self.assertEqual(set(stratified_positions(labels, 10, 42, sentences=sentences)), set(range(10)))

    def test_saved_random_mismatch_stops_the_arm(self):
        train = {"idx": [100, 8, 12, 4]}
        result = select_ids(train, {}, 42, "random", 2, {})
        reference = {"42": {"random_sha256": ids_hash(result), "kcenter_ids": [8, 4]}}
        self.assertEqual(select_ids(train, {}, 42, "random", 2, reference), result)
        self.assertEqual(select_ids(train, {}, 42, "kcenter-saved", 2, reference), [8, 4])
        reference["42"]["random_sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "differs from"):
            select_ids(train, {}, 42, "random", 2, reference)


class FollowupNotebookTests(unittest.TestCase):
    def test_generated_notebook_includes_pinned_inputs_and_launch_arguments(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        archived_runtime = ast.parse("".join(book["cells"][1]["source"]))
        archived_runner = ast.literal_eval(archived_runtime.body[1].value)
        historical = json.loads((ROOT / "results/selection-followup/full/run.json").read_text())
        self.assertEqual(hashlib.sha256(archived_runner.encode()).hexdigest(), historical["runner_sha256"])
        book = build_followup()
        self.assertEqual([cell["id"] for cell in book["cells"]], ["config", "run"])
        config, source = ["".join(cell["source"]) for cell in book["cells"]]
        settings = ast.literal_eval(ast.parse(config).body[0].value)
        self.assertEqual(settings["phase"], "full")
        self.assertEqual(settings["report_epochs"], [1, 3])
        self.assertEqual(settings["seeds"], [42, 43, 44])
        support = ast.literal_eval(ast.parse(source).body[2].value)
        saved = json.loads(support["saved-selections.json"])
        self.assertEqual(saved["dataset_revision"], settings["dataset_revision"])
        for seed, reference in saved["by_seed"].items():
            path = ROOT / "results/kcenter/full" / f"{seed}-kcenter.json"
            self.assertEqual(reference["kcenter_ids"], json.loads(path.read_text())["selected_ids"])
        self.assertIn("str(OUTPUT), str(BOOT / 'saved-selections.json')", source)
        self.assertIn('script = BOOT / "selection_followup.py"', source)
