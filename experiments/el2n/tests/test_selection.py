from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

import numpy as np

from experiments.el2n.scoring import el2n_scores, top_ids
from experiments.el2n.run import DEFAULT_CONFIG, cohort_positions, select, subset_size
from experiments.el2n.series import summarize_pair


class SelectionTest(unittest.TestCase):
    def setUp(self):
        # SST-2 idx is an identifier, including when rows are shuffled or sliced.
        self.train = {"idx": [81, 12, 53, 4, 25], "label": [1, 0, 1, 0, 0]}
        self.config = {"fraction": 0.4, "el2n": {}}

    def test_binary_l2_distance_uses_the_gold_label(self):
        scores = el2n_scores([[0.8, 0.2], [0.8, 0.2], [0, 1]], [0, 1, 1])
        np.testing.assert_allclose(scores, np.sqrt(2) * np.array([0.2, 0.8, 0]))

    def test_invalid_predictions_and_hidden_labels(self):
        for probs, labels in [([[np.nan, 0]], [0]), ([[2, -1]], [0]), ([[1, 0]], [-1])]:
            with self.subTest(probs=probs, labels=labels), self.assertRaises(ValueError):
                el2n_scores(probs, labels)

    def test_score_order_and_ties_use_original_ids(self):
        scores = {25: 0.5, 4: 0.1, 53: 1.1, 12: 0.5, 81: 0.2}
        with patch("experiments.el2n.run.score_train", return_value=scores):
            result = select(self.train, "el2n", self.config, 42)
        self.assertEqual(result["selected_ids"], [53, 12])
        self.assertEqual(result["selected_label_counts"], {1: 1, 0: 1})
        with self.assertRaises(ValueError):
            top_ids(self.train["idx"], {**scores, 99: 1}, 2)

    def test_baseline_follows_team_rng_and_budget(self):
        ids = self.train["idx"]
        for seed in [42, 43, 42]:
            result = select(self.train, "random", self.config, seed)
            expected = np.random.default_rng(seed).choice(ids, size=2, replace=False)
            self.assertEqual(result["selected_ids"], expected.tolist())
        self.assertEqual(subset_size(67349, 0.1), 6734)
        with self.assertRaises(ValueError):
            subset_size(9, 0.1)
        with self.assertRaises(ValueError):
            select({"idx": [1, 1]}, "random", self.config, 42)

    def test_seeded_cohort_has_same_order_for_every_variant(self):
        positions = cohort_positions(5, 4, 2026)
        self.assertEqual(positions, sorted(np.random.default_rng(2026).choice(5, size=4, replace=False)))
        self.assertEqual(list(cohort_positions(5, 2, None)), [0, 1])
        self.assertIsNone(cohort_positions(5, None, None))
        with self.assertRaises(ValueError):
            cohort_positions(5, None, 2026)
        cohort = {key: [values[i] for i in positions] for key, values in self.train.items()}
        scores = dict.fromkeys(cohort["idx"], 0.25)
        hashes = set()
        with patch("experiments.el2n.run.score_train", return_value=scores):
            for seed in (42, 43):
                for method in ("random", "el2n"):
                    report = json.loads(json.dumps(select(cohort, method, self.config, seed)))
                    hashes.add(report["input_ids_sha256"])
                    self.assertEqual(set(report["selected_ids"]) - set(cohort["idx"]), set())
                    self.assertEqual(sum(report["input_label_counts"].values()), 4)
                    self.assertEqual(report["k"], 1)
        self.assertEqual(len(hashes), 1)

    def test_class_matched_random_follows_reference_quotas(self):
        for quotas in ({1: 1, 0: 1}, {0: 2}):
            rng = np.random.default_rng(42)
            expected = []
            for label, ids in ((0, [12, 4, 25]), (1, [81, 53])):
                if label in quotas:
                    expected.extend(rng.choice(ids, size=quotas[label], replace=False).tolist())
            report = select(self.train, "matched-random", self.config, 42, matched_counts=quotas)
            self.assertEqual(report["selected_label_counts"], quotas)
            self.assertEqual(report["selected_ids"], expected)
            self.assertEqual(len(set(report["selected_ids"])), report["k"])
        with self.assertRaisesRegex(ValueError, "selection budget"):
            select(self.train, "matched-random", self.config, 42, matched_counts={0: 1})

    def test_ensemble_averages_scores_by_original_id(self):
        ids = self.train["idx"]
        by_seed = {
            42: dict(zip(ids, [1.2, 0, 0.25, 0.12, 0])),
            43: dict(zip(reversed(ids), [0, 0.12, 0.25, 0.9, 0])),
            44: dict(zip(ids, [0, 0, 0.25, 0.12, 0.5])),
        }
        config = self.config | {"el2n": {"proxy_seeds": list(by_seed)}}

        def score(train, proxy, seed, *, device, timings):
            timings["proxy_train_s"] = 2.0
            return by_seed[seed]

        with patch("experiments.el2n.run.score_train", side_effect=score) as mocked_score:
            result = select(self.train, "el2n", config, 99)
            self.assertEqual([call.args[2] for call in mocked_score.call_args_list], [42, 43, 44])
            self.assertEqual(result["selected_ids"], [81, 12])
            self.assertEqual(result["score_timing"]["proxy_train_s"], 6.0)
            self.assertEqual([run["seed"] for run in result["proxy_runs"]], [42, 43, 44])
            by_seed[43].pop(12)
            with self.assertRaisesRegex(ValueError, "proxy seed 43"):
                select(self.train, "el2n", config, 99)
        with self.assertRaisesRegex(ValueError, "distinct"):
            select(self.train, "el2n", self.config | {"el2n": {"proxy_seeds": [42, 42]}}, 99)

    def test_score_report_keeps_old_fields_and_class_diagnostics(self):
        scores = {81: 0.2, 12: 0.5, 53: 1.1, 4: 0.1, 25: 0.5}
        with patch("experiments.el2n.run.score_train", return_value=scores):
            report = json.loads(json.dumps(select(self.train, "el2n", self.config, 42)))
        self.assertEqual(report["selected_ids"], [53, 12])
        self.assertEqual(report["selected_label_counts"], {"0": 1, "1": 1})
        self.assertGreaterEqual(report["score_s"], 0)
        self.assertGreaterEqual(report["select_s"], 0)
        self.assertEqual(report["score_by_label"]["0"]["top_ids"], [12, 25, 4])
        self.assertAlmostEqual(report["score_by_label"]["1"]["median"], 0.65)
        self.assertAlmostEqual(report["score_by_label"]["1"]["p90"], 1.01)

    def test_pair_summary_checks_same_inputs(self):
        scores = dict.fromkeys(self.train["idx"], 0.25)
        with TemporaryDirectory() as tmp, patch("experiments.el2n.run.score_train", return_value=scores):
            path = Path(tmp)
            for method in ("random", "el2n"):
                report = select(self.train, method, self.config, 42)
                report.update(config={"fraction": 0.4, "el2n": {"batch_size": 16}},
                              limit=None, cohort_seed=None,
                              source_commit="test", source_sha256="test", gpu="T4", gpu_memory_bytes=1024,
                              peak_allocated_bytes=512)
                (path / method).mkdir()
                (path / method / "selection.json").write_text(json.dumps(report))
            with patch("builtins.print"):
                summarize_pair(path, self.train)
            summary = json.loads((path / "pair.json").read_text())
            self.assertEqual(summary["overlap"], len(set(report["selected_ids"]) & set(
                select(self.train, "random", self.config, 42)["selected_ids"])))
            self.assertEqual(summary["batch_size"], 16)
            self.assertEqual(summary["source_commit"], "test")
            for overrides, error in (
                ({"input_ids_sha256": "different"}, "input_ids_sha256"),
                ({"selected_ids": [12, 12]}, "duplicate IDs"),
                ({"selected_ids": [12, 999]}, "do not belong"),
                ({"selected_label_counts": {"0": 999}}, "class counts are invalid"),
            ):
                with self.subTest(overrides=overrides):
                    (path / "pair.json").unlink(missing_ok=True)
                    (path / "el2n/selection.json").write_text(json.dumps(report | overrides))
                    with self.assertRaisesRegex(ValueError, error):
                        summarize_pair(path, self.train)
                    self.assertFalse((path / "pair.json").exists())

    def test_pilot_uses_revisions_verified_in_smoke(self):
        report = Path(__file__).resolve().parents[3] / "docs/kaggle-smoke/smoke.json"
        smoke = json.loads(report.read_text())["config"]
        config = json.loads(DEFAULT_CONFIG.read_text())
        for key in ["dataset", "dataset_revision", "subset"]:
            self.assertEqual(config[key], smoke[key])
        self.assertEqual(config["el2n"]["model"], smoke["model"])
        self.assertEqual(config["el2n"]["revision"], smoke["model_revision"])
