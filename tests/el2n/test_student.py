import json
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class StudyTest(unittest.TestCase):
    def test_epoch_and_thread_options_reach_both_students(self):
        from methods.el2n.study import main

        with TemporaryDirectory() as tmp:
            argv = ["study", "--mode", "supervised", "--output", str(Path(tmp) / "output"),
                    "--seed", "42", "--epochs", "3", "--cpu-threads", "2"]
            with (patch("sys.argv", argv), patch("methods.el2n.study.prefetch"),
                  patch("methods.el2n.study.subprocess.run") as run,
                  patch("methods.el2n.study.summarize")):
                main()
            for call in run.call_args_list:
                command = call.args[0]
                self.assertEqual(command[command.index("--epochs") + 1], "3")
                self.assertEqual(command[command.index("--cpu-threads") + 1], "2")

    def test_proxy_seeds_apply_only_to_inline_el2n(self):
        from methods.el2n.study import main

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            argv = ["study", "--mode", "supervised", "--output", str(output),
                    "--seed", "42", "--proxy-seeds", "42", "43", "44"]
            with (patch("sys.argv", argv), patch("methods.el2n.study.prefetch"),
                  patch("methods.el2n.study.subprocess.run") as run,
                  patch("methods.el2n.study.summarize")):
                main()
            random, el2n = (call.args[0] for call in run.call_args_list)
            self.assertNotIn("--proxy-seeds", random)
            self.assertEqual(el2n[el2n.index("--proxy-seeds") + 1:], ["42", "43", "44"])

    def test_saved_selections_allow_all_training_steps(self):
        from methods.el2n.study import main

        with TemporaryDirectory() as tmp:
            pair = Path(tmp) / "pair"
            output = Path(tmp) / "output"
            report = {"seed": 42, "split": "train", "train_size": 4, "k": 2, "fraction": 0.5,
                      "config": {"fraction": 0.5}, "limit": None, "cohort_seed": None,
                      "source_commit": "original", "source_sha256": "selector", "input_ids_sha256": "train",
                      "input_label_counts": {"0": 2, "1": 2}, "selected_ids": [0, 2]}
            for method in ("random", "el2n"):
                selection = pair / method / "selection.json"
                selection.parent.mkdir(parents=True)
                selection.write_text(json.dumps(report | {"method": method}), encoding="utf-8")
            argv = ["study", "--mode", "supervised", "--output", str(output),
                    "--seed", "42", "--selection-pair", str(pair)]
            el2n_report = pair / "el2n" / "selection.json"
            el2n_report.write_text(json.dumps(report | {"method": "el2n", "source_commit": "other"}),
                                   encoding="utf-8")
            with (patch("sys.argv", argv), patch("methods.el2n.study.prefetch") as prefetch,
                  redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error):
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("Pair differs in source_commit", stderr.getvalue())
            prefetch.assert_not_called()
            el2n_report.write_text(json.dumps(report | {"method": "el2n"}), encoding="utf-8")
            with (patch("sys.argv", argv), patch("methods.el2n.study.FULL_TRAIN_SIZE", report["train_size"]),
                  patch("methods.el2n.study.prefetch"),
                  patch("methods.el2n.study.subprocess.run") as run,
                  patch("methods.el2n.study.summarize") as summarize):
                main()
            self.assertEqual(run.call_count, 2)
            for method, call in zip(("random", "el2n"), run.call_args_list):
                command = call.args[0]
                self.assertEqual(command[command.index("--selection") + 1],
                                 str(pair / method / "selection.json"))
                self.assertNotIn("--max-steps", command)
            summarize.assert_called_once_with(output)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "transformers", "datasets")),
                     "Student training checks need the ML dependencies")
class StudentTest(unittest.TestCase):
    def test_epoch_evaluation_keeps_training_trajectory(self):
        import torch
        from types import SimpleNamespace
        from methods.el2n.training import train_model, reset_rng

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 2)
                self.dropout = torch.nn.Dropout(0.3)

            def forward(self, input_ids, labels=None):
                return SimpleNamespace(logits=self.layer(self.dropout(input_ids.float())))

        class Tokenizer:
            def pad(self, inputs, return_tensors):
                from transformers import BatchEncoding
                return BatchEncoding({"input_ids": torch.tensor([row["input_ids"] for row in inputs])})

        rows = [{"idx": i, "label": i % 2, "input_ids": [i]} for i in range(4)]
        config = {"epochs": 3, "batch_size": 2, "learning_rate": 0.001, "weight_decay": 0.01}
        device = torch.device("cpu")
        states, checkpoints = [], []
        for with_callback in (False, True):
            reset_rng(42, device)
            model = Model()

            def callback(epoch, steps):
                model.eval()
                with torch.no_grad():
                    model(torch.ones((1, 1)))
                checkpoints.append((epoch, steps))

            train_model(model, rows, Tokenizer(), config, device, 42,
                        epoch_end=callback if with_callback else None)
            states.append(model.state_dict())
        self.assertEqual(checkpoints, [(1, 2), (2, 4), (3, 6)])
        for name in states[0]:
            torch.testing.assert_close(states[0][name], states[1][name])

    def test_different_selection_orders_use_same_rows(self):
        from methods.el2n.run import input_ids_sha256
        from methods.el2n.student import selected_positions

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

        from methods.el2n.training import class_diagnostics, classification_metrics, loss_for, teacher_batch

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
        self.assertEqual(class_diagnostics([0, 0, 1, 1], [0, 0, 0, 0]), {
            "confusion_matrix": [[2, 0], [2, 0]],
            "recall_by_label": {"0": 1.0, "1": 0.0},
        })

    def test_saved_selections_use_same_initial_state_for_both_methods(self):
        import random

        import numpy as np
        import torch
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import ModernBertConfig, ModernBertForMaskedLM, PreTrainedTokenizerFast

        from methods.el2n.run import input_ids_sha256
        from methods.el2n.student import prepare_teacher, run_student, verify_teacher
        from methods.el2n.study import summarize
        from methods.el2n.training import load_model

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
                      "teacher_seed": 2026, "epochs": 1, "batch_size": 1, "max_length": 8,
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
            with (patch("methods.el2n.student.FULL_TRAIN_SIZE", len(train)),
                  patch("methods.el2n.student.VALIDATION_SIZE", len(train)),
                  patch("builtins.print")):
                prepare_teacher(train, dataset, config, device, teacher)
                self.assertEqual(verify_teacher(teacher, ids, dataset, config)["train_size"], 4)
                with self.assertRaisesRegex(ValueError, "Teacher provenance"):
                    verify_teacher(teacher, ids[::-1], dataset, config)
                for mode in ("supervised", "distillation"):
                    pair = root / mode
                    max_steps = None if mode == "supervised" else 1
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
                                               selection=selected, max_steps=max_steps,
                                               teacher=teacher if mode == "distillation" else None)
                        run_student(train, train, selection_config, config, device, args)
                        reports.append(json.loads((output / "metrics.json").read_text()))
                    self.assertEqual(reports[0]["first_batch"], reports[1]["first_batch"])
                    self.assertEqual(reports[0]["initial_weights_sha256"], reports[1]["initial_weights_sha256"])
                    expected_steps = 2 if max_steps is None else max_steps
                    self.assertTrue(all(report["steps"] == expected_steps and report["validation_rows"] == 4
                                        for report in reports))
                    summarize(pair)
                    comparison = json.loads((pair / "comparison.json").read_text())
                    self.assertIsNone(comparison["T_el2n_over_random"])
                    self.assertEqual(comparison["delta_macro_f1"], 0.0)
                    for method, report in zip(("random", "el2n"), reports):
                        self.assertEqual(comparison[method]["confusion_matrix"], report["confusion_matrix"])
                        self.assertEqual(comparison[method]["recall_by_label"], report["recall_by_label"])
                    if mode == "supervised":
                        output = pair / "matched-random"
                        output.mkdir()
                        args = SimpleNamespace(mode=mode, seed=43, method="matched-random", output=output,
                                               selection=root / "el2n.json", max_steps=None, teacher=None)
                        run_student(train, train, selection_config, config, device, args)
                        summarize(pair)
                        comparison = json.loads((pair / "comparison.json").read_text())
                        self.assertEqual(comparison["matched-random"]["selected_label_counts"], {"0": 2, "1": 0})
                        self.assertEqual(comparison["delta_macro_f1_vs_matched_random"], 0.0)
                        control_selection = json.loads((output / "selection.json").read_text())
                        self.assertEqual(set(control_selection["selected_ids"]), {10, 70})
                pair = root / "inline"
                for method in ("random", "el2n"):
                    output = pair / method
                    output.mkdir(parents=True)
                    args = SimpleNamespace(mode="supervised", seed=43, method=method, output=output,
                                           selection=None, max_steps=None, teacher=None)
                    run_student(train, train, selection_config, config, device, args)
                    report = json.loads((output / "metrics.json").read_text())
                    self.assertEqual(report["steps"], 2)
                    self.assertGreater(report["time"]["T_s"], 0)
                    self.assertGreaterEqual(report["time"]["T_s"], report["time"]["train_s"])
                summarize(pair)
                comparison = json.loads((pair / "comparison.json").read_text())
                self.assertGreater(comparison["T_el2n_over_random"], 0)
