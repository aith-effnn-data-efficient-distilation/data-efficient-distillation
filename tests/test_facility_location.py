import ast
import hashlib
import json
import unittest

import torch

from methods.facility_location import facility_positions, schedule
from scripts.build_facility_notebook import DESTINATION, ROOT, build_facility


class FacilityLocationTests(unittest.TestCase):
    def test_all_candidate_mode_matches_direct_greedy(self):
        x = torch.nn.functional.normalize(torch.tensor([
            [1., 0.], [1., 0.], [4., 1.], [-1., 0.], [-1., 1.],
        ]))
        sims = (x @ x.T).clamp(0, 1)
        expected = []
        for _ in range(3):
            available = [i for i in range(len(x)) if i not in expected]
            expected.append(max(available, key=lambda i: sims[:, expected + [i]].amax(dim=1).sum().item()))
        actual, size = facility_positions(x, 3, 42, epsilon=0.01)
        self.assertEqual(size, len(x))
        self.assertEqual(actual, expected)

    def test_sampling_is_reproducible_and_unique(self):
        x = torch.nn.functional.normalize(torch.randn(128, 8, generator=torch.Generator().manual_seed(11)))
        first, size = facility_positions(x, 24, 43, 0.1)
        self.assertLess(size, len(x))
        self.assertEqual(len(set(first)), 24)
        self.assertEqual(facility_positions(x, 24, 43, 0.1)[0], first)
        self.assertEqual(set(facility_positions(x[:4], 4, 43, 0.9)[0]), set(range(4)))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            facility_positions(torch.tensor([[float("nan")]]), 1, 42, 0.1)
        with self.assertRaises(ValueError):
            facility_positions(torch.ones(3, 2), 4, 42, 0.1)

    def test_notebook_starts_with_smoke_and_keeps_historical_config(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        old_payload = ast.literal_eval(ast.parse("".join(book["cells"][1]["source"])).body[2].value)
        report = json.loads((ROOT / "results/facility-location/full/run.json").read_text())
        self.assertEqual(hashlib.sha256(old_payload["selection_followup.py"].encode()).hexdigest(),
                         report["training_runner_sha256"])
        book = build_facility()
        config, runtime = [ast.parse("".join(cell["source"])) for cell in book["cells"]]
        cfg = ast.literal_eval(config.body[0].value)
        historical = json.loads((ROOT / "results/selection-followup/full/run.json").read_text())["config"]
        self.assertTrue(all(cfg[key] == historical[key] for key in cfg.keys() & historical.keys()))
        self.assertEqual(schedule(cfg), [
            ("smoke", 42, ["random", "facility"]),
            ("full", 42, ["random", "facility"]),
            ("full", 43, ["facility", "random"]),
            ("full", 44, ["random", "facility"]),
        ])
        payload = ast.literal_eval(runtime.body[2].value)
        self.assertEqual(set(json.loads(payload["saved-selections.json"])["by_seed"]), {"42", "43", "44"})
        self.assertEqual(payload["selection_followup.py"],
                         (ROOT / "methods/selection_followup.py").read_text(encoding="utf-8"))
