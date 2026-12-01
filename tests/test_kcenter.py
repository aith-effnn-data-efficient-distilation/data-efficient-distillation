import ast
import hashlib
import json
from pathlib import Path
import unittest

import torch

from methods.kcenter import coverage, greedy_positions, random_ids
from scripts.build_kcenter_notebook import DESTINATION, ROOT, build


class KCenterTests(unittest.TestCase):
    def test_matches_direct_reference_with_duplicate_rows_and_ties(self):
        x = torch.tensor([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0], [1.0, 1.0], [0.0, 0.0]])
        expected = [0]
        while len(expected) < len(x):
            remaining = [row for row in range(len(x)) if row not in expected]
            expected.append(max(remaining, key=lambda row: min(
                (x[row] - x[center]).square().sum().item() for center in expected
            )))
        for k in range(1, len(x) + 1):
            self.assertEqual(greedy_positions(x, k, start=0), expected[:k])
        self.assertEqual(greedy_positions(torch.zeros(4, 2), 4, start=2), [2, 0, 1, 3])

    def test_invalid_inputs(self):
        for x, k, start in (
            (torch.empty(0, 2), 1, 0),
            (torch.ones(2, 2), 0, 0),
            (torch.ones(2, 2), 3, 0),
            (torch.ones(2, 2), 1, -1),
            (torch.tensor([[float("nan")]]), 1, 0),
            (torch.tensor([[float("inf")]]), 1, 0),
        ):
            with self.subTest(x=x, k=k, start=start), self.assertRaises(ValueError):
                greedy_positions(x, k, start)

    def test_coverage_agrees_with_direct_distances(self):
        x = torch.tensor([[0.0], [1.0], [4.0], [6.0]])
        expected = torch.tensor([0.0, 1.0, 2.0, 0.0])
        stats = coverage(x, [0, 3], block_size=2)
        self.assertAlmostEqual(stats["mean"], expected.mean().item())
        self.assertAlmostEqual(stats["median"], expected.quantile(0.5).item())
        self.assertAlmostEqual(stats["p95"], expected.quantile(0.95).item())
        self.assertEqual(stats["max"], 2.0)

    def test_random_returns_reproducible_source_ids(self):
        ids = [100, 4, 42, 812, 19]
        chosen = random_ids(ids, 3, 42)
        self.assertEqual(chosen, random_ids(ids, 3, 42))
        self.assertEqual(len(set(chosen)), 3)
        self.assertTrue(set(chosen).issubset(ids))


class KCenterNotebookTests(unittest.TestCase):
    def test_generated_notebook_embeds_exact_runner_and_verified_lock(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        self.assertEqual(book, build())
        self.assertEqual([cell["id"] for cell in book["cells"]], ["config", "run"])
        config, runtime = [ast.parse("".join(cell["source"])) for cell in book["cells"]]
        settings = ast.literal_eval(config.body[0].value)
        payload = {node.targets[0].id: ast.literal_eval(node.value) for node in runtime.body[:2]}
        lock_hash = hashlib.sha256(payload["LOCK_TEXT"].encode()).hexdigest()
        baseline_env = json.loads((ROOT / Path("docs/kaggle-smoke/env.json")).read_text(encoding="utf-8"))
        self.assertEqual(lock_hash, baseline_env["lock_sha256"])
        self.assertEqual(payload["RUNNER"], (ROOT / "methods/kcenter.py").read_text(encoding="utf-8"))
        self.assertEqual(settings["phase"], "smoke")
        self.assertEqual(settings["pair_seeds"], [42, 43])
