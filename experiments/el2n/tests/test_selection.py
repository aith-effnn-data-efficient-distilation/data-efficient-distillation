from pathlib import Path
import unittest
from unittest.mock import patch
import json

import numpy as np

from experiments.el2n.scoring import el2n_scores, top_ids
from experiments.el2n.run import DEFAULT_CONFIG, select, subset_size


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

    def test_pilot_uses_revisions_verified_in_smoke(self):
        report = Path(__file__).resolve().parents[3] / "docs/kaggle-smoke/smoke.json"
        smoke = json.loads(report.read_text())["config"]
        config = json.loads(DEFAULT_CONFIG.read_text())
        for key in ["dataset", "dataset_revision", "subset"]:
            self.assertEqual(config[key], smoke[key])
        self.assertEqual(config["el2n"]["model"], smoke["model"])
        self.assertEqual(config["el2n"]["revision"], smoke["model_revision"])
