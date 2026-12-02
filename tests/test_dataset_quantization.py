import ast
import hashlib
import json
import unittest

import torch

from methods.dataset_quantization import graphcut_bins, sample_bins, schedule
from scripts.build_dq_notebook import DESTINATION, ROOT, build_dq


class DatasetQuantizationTests(unittest.TestCase):
    def test_bins_match_direct_graphcut_and_break_ties_in_train_order(self):
        x = torch.tensor([[0., 0.], [1., 0.], [1., 0.], [2., 2.], [-3., 0.], [4., 2.], [8., 4.]])
        distances = (x[:, None] - x[None, :]).square().sum(dim=2)
        remaining = list(range(len(x)))
        expected = []
        for size in (3, 2):
            chosen = []
            for _ in range(size):
                winner = max(remaining, key=lambda i:
                             distances[i, chosen].sum().item() - distances[i, remaining].sum().item())
                chosen.append(winner)
                remaining.remove(winner)
            expected.append(chosen)
        self.assertEqual(graphcut_bins(x, 3), [*expected, remaining])
        self.assertEqual(graphcut_bins(torch.zeros(5, 2), 2), [[0, 1, 2], [3, 4]])

    def test_seeded_sampling_respects_exact_budget_and_partition(self):
        bins = graphcut_bins(torch.arange(46, dtype=torch.float32).reshape(23, 2), 10)
        self.assertEqual(sorted(i for group in bins for i in group), list(range(23)))
        ids, counts = sample_bins(bins, 7, 42)
        self.assertEqual(sample_bins(bins, 7, 42), (ids, counts))
        self.assertEqual(len(set(ids)), 7)
        self.assertEqual([len(set(ids).intersection(group)) for group in bins], counts)
        self.assertEqual(graphcut_bins(torch.zeros(4, 2), 1), [[0, 1, 2, 3]])
        with self.assertRaises(ValueError):
            graphcut_bins(torch.zeros(4, 2), 5)
        with self.assertRaises(ValueError):
            graphcut_bins(torch.tensor([[float("nan")]]), 1)

    def test_notebook_embeds_dq_and_reuses_the_supervised_protocol(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        old_payload = ast.literal_eval(ast.parse("".join(book["cells"][1]["source"])).body[2].value)
        report = json.loads((ROOT / "results/dataset-quantization/full/run.json").read_text())
        self.assertEqual(hashlib.sha256(old_payload["selection_followup.py"].encode()).hexdigest(),
                         report["training_runner_sha256"])
        book = build_dq()
        config, runtime = [ast.parse("".join(cell["source"])) for cell in book["cells"]]
        cfg = ast.literal_eval(config.body[0].value)
        baseline = json.loads((ROOT / "results/facility-location/full/run.json").read_text())["config"]
        self.assertTrue(all(cfg[key] == baseline[key] for key in cfg.keys() & baseline.keys()))
        self.assertEqual(cfg["dq_bins"], 10)
        self.assertEqual(schedule(cfg), [
            ("smoke", 42, ["random", "dq"]), ("full", 42, ["random", "dq"]),
            ("full", 43, ["dq", "random"]), ("full", 44, ["random", "dq"]),
        ])
        source = ast.literal_eval(runtime.body[1].value)
        self.assertEqual(source, (ROOT / "methods/dataset_quantization.py").read_text(encoding="utf-8"))
