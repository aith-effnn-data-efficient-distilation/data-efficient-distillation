import errno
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
                                                "43-random.json", "44-forgetting.json"},
        }
        all_files = set.union(*cases.values(), {"notes.json", "my-random.json", "kaggle.lock.txt", "777-random.json"})
        for notebook, stale in cases.items():
            with self.subTest(notebook=notebook), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                for name in all_files:
                    (output / name).write_text("old")
                original = {name: (output / name).read_bytes() for name in all_files}
                if notebook == "kaggle-forgetting-quality.ipynb":
                    published = ROOT / "results/forgetting-score/paired-validation"
                    for artifact in published.glob("*.json"):
                        (output / artifact.name).write_bytes(artifact.read_bytes())
                    # A new-format prediction from an interrupted run has no completed report.
                    (output / "44-forgetting.json").write_text(json.dumps({
                        "experiment": "sst2-forgetting-quality", "arm": "forgetting", "seed": 44,
                    }))
                    original["777-random.json"] = b'{"experiment":"independent-baseline","seed":777,"arm":"random"}'
                    (output / "777-random.json").write_bytes(original["777-random.json"])
                cells = notebook_cells(notebook)
                bootstrap = cells["run"].replace(
                    'Path("/kaggle/working")', f"Path({tmp!r})")
                scope = dict(LOCK_TEXT="locked", RUNNER="")
                exec(cells["config"], scope)
                scope["CONFIG"]["pair_seeds"] = [51, 52]
                with patch("platform.system", return_value="test"), self.assertRaisesRegex(RuntimeError, "Expected Linux"):
                    exec(bootstrap, scope)
                result = json.loads((output / "run.json").read_text())
                self.assertEqual((result["status"], result["stage"]), ("failed", "preflight"))
                for name in stale:
                    self.assertFalse((output / name).exists(), name)
                for name in all_files - stale:
                    self.assertEqual((output / name).read_bytes(), original[name])

    def test_cleanup_failure_replaces_previous_success(self):
        src = notebook_cells("kaggle-forgetting-quality.ipynb")["run"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = out / "run.json"
            report.write_text('{"status":"ok","stage":"complete"}')
            owned = out / "42-random.json"
            owned.write_text('{"experiment":"sst2-forgetting-quality","seed":42,"arm":"random"}')
            scope = dict(CONFIG={"visible_device": "0", "pair_seeds": [42]}, LOCK_TEXT="locked", RUNNER="")
            unlink = Path.unlink

            def deny_cleanup(path, *args, **kwargs):
                if path == owned:
                    current = json.loads(report.read_text())
                    self.assertEqual((current["status"], current["stage"]), ("running", "cleanup"))
                    raise PermissionError("cannot remove owned prediction")
                return unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", deny_cleanup), self.assertRaises(PermissionError):
                exec(src.replace('Path("/kaggle/working")', f"Path({tmp!r})"), scope)
            current = json.loads(report.read_text())
            self.assertEqual((current["status"], current["stage"]), ("failed", "cleanup"))
            self.assertIn("cannot remove owned prediction", current["error"])
            self.assertFalse(scope["BOOT"].exists())

    def test_selector_partial_cleanup_replaces_previous_success(self):
        cells = notebook_cells("kaggle-forgetting.ipynb")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = out / "run.json"
            report.write_text('{"status":"ok","stage":"complete"}')
            scores = out / "scores.csv"
            scores.touch()
            # A directory at the second output path makes unlink fail after scores is removed.
            (out / "selected_ids.json").mkdir()
            scope = dict(LOCK_TEXT="locked", RUNNER="")
            exec(cells["config"], scope)
            with self.assertRaises(OSError) as failure:
                exec(cells["run"].replace('Path("/kaggle/working")', f"Path({tmp!r})"), scope)
            current = json.loads(report.read_text())
            self.assertEqual((current["status"], current["stage"]), ("failed", "cleanup"))
            self.assertEqual(current["error"], str(failure.exception))
            self.assertIn("selected_ids.json", current["error"])
            self.assertFalse(scores.exists())
            self.assertFalse(scope["BOOT"].exists())

    def test_unreadable_prediction_is_preserved_and_only_blocks_requested_seed(self):
        src = notebook_cells("kaggle-forgetting-quality.ipynb")["run"]
        read_bytes = Path.read_bytes
        with tempfile.TemporaryDirectory() as tmp:
            foreign = Path(tmp) / "56-random.json"
            foreign.write_text("another experiment")

            def deny_read(path):
                if path == foreign:
                    raise PermissionError("unreadable prediction")
                return read_bytes(path)

            for seeds, error, message in [([42, 43], RuntimeError, "Expected Linux"),
                                          ([56], FileExistsError, "56-random.json")]:
                cfg = dict(visible_device="0", pair_seeds=seeds, python="3.13")
                with (self.subTest(seeds=seeds), patch.object(Path, "read_bytes", deny_read),
                      patch("platform.system", return_value="test"), self.assertRaisesRegex(error, message)):
                    exec(src.replace('Path("/kaggle/working")', f"Path({tmp!r})"),
                         dict(CONFIG=cfg, LOCK_TEXT="locked", RUNNER=""))
                self.assertEqual(foreign.read_text(), "another experiment")

    def test_foreign_prediction_for_requested_seed_stops_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            foreign = output / "51-random.json"
            foreign.write_text('{"seed":51,"arm":"random","experiment":"elsewhere"}')
            src = notebook_cells("kaggle-forgetting-quality.ipynb")["run"]
            scope = dict(CONFIG={"visible_device": "0", "pair_seeds": [51]}, LOCK_TEXT="locked", RUNNER="")
            with self.assertRaisesRegex(FileExistsError, "51-random.json"):
                exec(src.replace('Path("/kaggle/working")', f"Path({tmp!r})"), scope)
            report = json.loads((output / "run.json").read_text())
            self.assertEqual((report["status"], report["stage"]), ("failed", "preflight"))
            self.assertEqual(json.loads(foreign.read_text())["experiment"], "elsewhere")

    def test_legacy_metrics_collision_preserves_unowned_file(self):
        cells = notebook_cells("kaggle-forgetting-quality.ipynb")
        scope = dict(LOCK_TEXT="locked", RUNNER="")
        exec(cells["config"], scope)
        archived = ROOT / "results/forgetting-score/paired-validation"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            previous = (archived / "run.json").read_bytes()
            (output / "run.json").write_bytes(previous)
            pair = json.loads(previous)["pairs"][0]
            notes = json.dumps(dict(seed=pair["seed"], arm="random", **pair["random"],
                                    analyst_notes="independent comparison")).encode()
            target = output / "42-random.json"
            target.write_bytes(notes)
            with self.assertRaisesRegex(FileExistsError, target.name):
                exec(cells["run"].replace('Path("/kaggle/working")', f"Path({tmp!r})"), scope)
            self.assertEqual(target.read_bytes(), notes)

    def test_prediction_publish_retries_after_disk_full_and_preserves_existing_file(self):
        cells = notebook_cells("kaggle-forgetting-quality.ipynb")
        scope = {"__name__": "test"}
        exec(cells["forgetting-runner"], scope)
        exec(scope["RUNNER"], scope)
        write_text = Path.write_text

        def disk_full(path, text, **kwargs):
            write_text(path, text[:5], **kwargs)
            raise OSError(errno.ENOSPC, "disk full")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "42-random.json"
            prediction = {"predictions": [0, 1]}
            with patch.object(Path, "write_text", disk_full), self.assertRaises(OSError) as error:
                scope["dump"](target, prediction, exclusive=True)
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            scope["dump"](target, prediction, exclusive=True)
            before = target.read_bytes()
            self.assertEqual(json.loads(before), prediction)
            with self.assertRaises(FileExistsError):
                scope["dump"](target, {"other": True}, exclusive=True)
            self.assertEqual(target.read_bytes(), before)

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
