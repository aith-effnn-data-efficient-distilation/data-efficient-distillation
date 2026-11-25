import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "transformers", "datasets")),
                     "Student training checks need the ML dependencies")
class StudentTest(unittest.TestCase):
    def test_different_selection_orders_use_same_rows(self):
        from experiments.el2n.run import input_ids_sha256
        from experiments.el2n.student import selected_positions

        ids = [30, 10, 20, 70]
        config = {"dataset": "test", "subset": "sst2", "dataset_revision": "revision", "fraction": 0.5}
        report = {"config": config, "method": "el2n", "seed": 43, "k": 2, "split": "train",
                  "fraction": 0.5, "train_size": 4, "input_ids_sha256": input_ids_sha256(ids)}
        for selection in ([10, 70], [70, 10]):
            result = selected_positions(ids, report | {"selected_ids": selection}, config, "el2n", 43,
                                        saved=True)
            self.assertEqual(result, [1, 3])
        for report_override in ({"selected_ids": [70, 70]}, {"selected_ids": [70, 71]},
                                {"selected_ids": [True, 70]}, {"input_ids_sha256": "different"},
                                {"config": config | {"dataset_revision": "old"}}, {"seed": 42}):
            with self.subTest(report_override=report_override), self.assertRaises(ValueError):
                selected_positions(ids, report | {"selected_ids": [10, 70]} | report_override,
                                   config, "el2n", 43, saved=True)

    def test_losses_metrics_and_teacher_logit_order(self):
        import torch
        from torch.nn import functional as F

        from experiments.el2n.training import classification_metrics, loss_for, teacher_batch

        config = {"temperature": 2.0, "distillation_weight": 0.5}
        logits = torch.tensor([[0.1, 0.9], [0.5, 0.5]], requires_grad=True)
        labels = torch.tensor([1, 0])
        pairs = {10: torch.tensor([0.0, 0.7]), 20: torch.tensor([0.7, 0.0])}
        teacher = teacher_batch(pairs, [20, 10], "cpu")
        torch.testing.assert_close(teacher[0], pairs[20])
        torch.testing.assert_close(teacher[1], pairs[10])
        hard = F.cross_entropy(logits, labels)
        q = F.softmax(teacher / 2, dim=-1)
        p = F.softmax(logits / 2, dim=-1)
        kl = (q * (q.log() - p.log())).sum(dim=1).mean()
        torch.testing.assert_close(loss_for(logits, labels, config), hard)
        joint = loss_for(logits, labels, config, teacher)
        torch.testing.assert_close(joint, 0.5 * hard + 2 * kl)
        joint.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(classification_metrics([0, 0, 1, 1], [0, 0, 0, 0]),
                         {"accuracy": 0.5, "macro_f1": 1 / 3})

    def test_saved_pilot_uses_same_initial_state_for_both_methods(self):
        import random

        import numpy as np
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import ModernBertConfig, ModernBertForMaskedLM, PreTrainedTokenizerFast

        from experiments.el2n.run import input_ids_sha256
        from experiments.el2n.student import prepare_teacher, run_student, verify_teacher
        from experiments.el2n.study import summarize
        from experiments.el2n.training import load_model

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "base"
            vocab = {"[PAD]": 0, "[UNK]": 1, "good": 2, "bad": 3, "[CLS]": 4, "[SEP]": 5}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
                pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
            )
            tokenizer.save_pretrained(source)
            architecture = ModernBertConfig(
                vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=2, pad_token_id=0,
                bos_token_id=4, cls_token_id=4, eos_token_id=5, sep_token_id=5,
            )
            base_model = ModernBertForMaskedLM(architecture)
            base_model.save_pretrained(source)
            config = {"model": str(source), "revision": "local", "student_layers": 1,
                      "teacher_seed": 2026, "epochs": 1, "batch_size": 2, "max_length": 8,
                      "learning_rate": 2e-5, "weight_decay": 0.01, "temperature": 2.0,
                      "distillation_weight": 0.5}
            student = load_model(config, device, student=True)
            self.assertEqual(len(student.model.layers), 1)
            for name, weight in student.model.layers[0].state_dict().items():
                torch.testing.assert_close(weight.cpu(), base_model.model.layers[0].state_dict()[name])
            del student

            ids = [30, 10, 20, 70]
            train = Dataset.from_dict({"idx": ids, "label": [1, 0, 1, 0],
                                       "sentence": ["good", "bad", "good", "bad"]})
            dataset = {"dataset": "test", "subset": "sst2", "dataset_revision": "revision"}
            selection_config = dataset | {"fraction": 0.5, "el2n": config}
            teacher = root / "teacher"
            teacher.mkdir()
            with (patch("experiments.el2n.student.FULL_TRAIN_SIZE", len(train)),
                  patch("experiments.el2n.student.VALIDATION_SIZE", len(train)),
                  patch("builtins.print")):
                prepare_teacher(train, dataset, config, device, teacher)
                self.assertEqual(verify_teacher(teacher, ids, dataset, config)["train_size"], 4)
                with self.assertRaisesRegex(ValueError, "Teacher provenance"):
                    verify_teacher(teacher, ids[::-1], dataset, config)
                for mode in ("supervised", "distillation"):
                    pair = root / mode
                    reports = []
                    for method, selection in (("random", [10, 70]), ("el2n", [70, 10])):
                        selected = root / f"{method}.json"
                        selected.write_text(json.dumps({
                            "config": selection_config, "method": method, "seed": 43, "k": 2,
                            "split": "train", "fraction": 0.5, "train_size": 4,
                            "input_ids_sha256": input_ids_sha256(ids), "selected_ids": selection,
                            "selected_label_counts": {"0": 2},
                        }))
                        output = pair / method
                        output.mkdir(parents=True)
                        if method == "el2n":
                            random.random()
                            np.random.random()
                            torch.rand(1)
                            if device.type == "cuda":
                                torch.rand(1, device=device)
                        args = SimpleNamespace(mode=mode, seed=43, method=method, output=output,
                                               selection=selected, max_steps=1,
                                               teacher=teacher if mode == "distillation" else None)
                        run_student(train, train, selection_config, config, device, args)
                        reports.append(json.loads((output / "metrics.json").read_text()))
                    self.assertEqual(reports[0]["first_batch"], reports[1]["first_batch"])
                    self.assertEqual(reports[0]["initial_weights_sha256"], reports[1]["initial_weights_sha256"])
                    self.assertTrue(all(report["steps"] == 1 and report["validation_rows"] == 4
                                        for report in reports))
                    summarize(pair)
                    comparison = json.loads((pair / "comparison.json").read_text())
                    self.assertIsNone(comparison["T_el2n_over_random"])
                    self.assertEqual(comparison["delta_macro_f1"], 0.0)
                pair = root / "inline"
                for method in ("random", "el2n"):
                    output = pair / method
                    output.mkdir(parents=True)
                    args = SimpleNamespace(mode="supervised", seed=43, method=method, output=output,
                                           selection=None, max_steps=None, teacher=None)
                    run_student(train, train, selection_config, config, device, args)
                    report = json.loads((output / "metrics.json").read_text())
                    self.assertEqual(report["steps"], 1)
                    self.assertGreater(report["time"]["T_s"], 0)
                    self.assertGreaterEqual(report["time"]["T_s"], report["time"]["train_s"])
                summarize(pair)
                comparison = json.loads((pair / "comparison.json").read_text())
                self.assertGreater(comparison["T_el2n_over_random"], 0)
