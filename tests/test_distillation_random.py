import ast
import hashlib
import json
import unittest

import torch
from torch.nn import functional as F

from methods.distillation_random import distillation_loss, schedule
from scripts.build_distillation_notebook import DESTINATION, build_distillation


class DistillationTests(unittest.TestCase):
    def test_loss_endpoints_and_student_gradient(self):
        logits = torch.tensor([[0.3, -0.2], [0.5, 1.3]], requires_grad=True)
        targets = torch.tensor([[0.0, 1.2, -0.1], [1.0, 0.3, 0.6]])
        torch.testing.assert_close(distillation_loss(logits, targets, 2, 0),
                                   F.cross_entropy(logits, targets[:, 0].long()))
        soft = F.kl_div(F.log_softmax(logits / 2, dim=-1),
                        F.softmax(targets[:, 1:] / 2, dim=-1), reduction="batchmean")
        torch.testing.assert_close(distillation_loss(logits, targets, 2, 1), 4 * soft)
        distillation_loss(logits, targets, 2, 0.5).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_notebook_uses_one_fixed_protocol_and_alternates_pairs(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        from scripts.build_distillation_notebook import ROOT

        payload = ast.literal_eval(ast.parse("".join(book["cells"][1]["source"])).body[2].value)
        report = json.loads((ROOT / "results/distillation-random/full/run.json").read_text())
        self.assertEqual(hashlib.sha256(payload["selection_followup.py"].encode()).hexdigest(),
                         report["training_runner_sha256"])
        book = build_distillation()
        config, runtime = [ast.parse("".join(cell["source"])) for cell in book["cells"]]
        cfg = ast.literal_eval(config.body[0].value)
        self.assertEqual((cfg["fraction"], cfg["report_epochs"], cfg["teacher_epochs"]), (0.1, [1, 3], 1))
        self.assertEqual(schedule(cfg), [
            ("smoke", 42, ["random", "kd"]), ("full", 42, ["random", "kd"]),
            ("full", 43, ["kd", "random"]), ("full", 44, ["random", "kd"]),
        ])
        payload = ast.literal_eval(runtime.body[2].value)
        self.assertEqual(set(json.loads(payload["saved-selections.json"])["by_seed"]), {"42", "43", "44"})
