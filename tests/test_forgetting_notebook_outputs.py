import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def notebook_cells(name):
    book = json.loads((ROOT / "notebooks" / name).read_text())
    return {cell["id"]: "".join(cell["source"]) for cell in book["cells"]}


class ForgettingNotebookOutputTests(unittest.TestCase):
    def test_preflight_failure_removes_only_results_owned_by_each_notebook(self):
        cases = {
            "kaggle-forgetting.ipynb": {"scores.csv", "selected_ids.json", "scores.csv.tmp", "selected_ids.json.tmp"},
            "kaggle-forgetting-quality.ipynb": {"42-forgetting.json", "42-random.json", "43-forgetting.json",
                                                "43-random.json", "777-random.json"},
        }
        all_files = set.union(*cases.values(), {"notes.json", "my-random.json", "kaggle.lock.txt"})
        for notebook, stale in cases.items():
            with self.subTest(notebook=notebook), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                for name in all_files:
                    (output / name).write_text("old")
                bootstrap = notebook_cells(notebook)["run"].replace(
                    'Path("/kaggle/working")', f"Path({tmp!r})")
                scope = dict(CONFIG={"visible_device": "0", "python": "3.13"}, LOCK_TEXT="locked", RUNNER="")
                with patch("platform.system", return_value="test"), self.assertRaisesRegex(RuntimeError, "Expected Linux"):
                    exec(bootstrap, scope)
                result = json.loads((output / "run.json").read_text())
                self.assertEqual((result["status"], result["stage"]), ("failed", "preflight"))
                for name in stale:
                    self.assertFalse((output / name).exists(), name)
                for name in all_files - stale:
                    self.assertEqual((output / name).read_text(), "old")

    def test_quality_runner_checks_exported_id_bytes_before_training(self):
        cells = notebook_cells("kaggle-forgetting-quality.ipynb")
        scope = {"__name__": "test"}
        exec(cells["config"], scope)
        exec(cells["forgetting-runner"], scope)
        exec(scope["RUNNER"], scope)
        cfg = scope["CONFIG"]
        source = (ROOT / "results/forgetting-score/seed-42/selected_ids.json").read_bytes()
        self.assertEqual(cfg["fixed_ids"], json.loads(source))
        self.assertEqual(cfg["ids_file_sha256"], hashlib.sha256(source).hexdigest())
        train = Mock()
        scope["train_arm"] = train
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps(cfg))
            argv = ["runner", str(config), tmp, "model", "train", "dev", "42", "forgetting"]
            with patch.object(sys, "argv", argv):
                scope["main"]()
            train.assert_called_once()
            keep = set(cfg["fixed_ids"])
            cfg["fixed_ids"][0] = next(i for i in range(cfg["expected_train_size"]) if i not in keep)
            config.write_text(json.dumps(cfg))
            for args in (argv[:3], argv):
                with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "fixed_ids SHA-256"):
                    scope["main"]()
            train.assert_called_once()
