"""Integration checks for the portable Kaggle notebook and the pinned controls."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from methods import scdp
from scripts.compare_scdp import selection_diagnostics, verify_files
from scripts.build_scdp_notebook import ARCHIVED, ZERO_DESTINATION, ROOT, notebook, read_json


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.settings = read_json(ROOT / "configs/scdp.json")

    def unpack(self, book):
        _, config, code = book["cells"]
        cfg = ast.literal_eval(ast.parse("".join(config["source"])).body[0].value)
        statements = ast.parse("".join(code["source"])).body
        packed = {node.targets[0].id: ast.literal_eval(node.value) for node in statements
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in {"RUNNER", "SUPPORT_FILES"}}
        self.assertEqual(packed["RUNNER"], (ROOT / "methods/scdp.py").read_text())
        return cfg, packed["SUPPORT_FILES"]

    def test_frozen_book_and_teacher(self):
        settings = read_json(ROOT / "configs/scdp-zero.json")
        book = notebook(settings)
        self.assertEqual(book, json.loads(ZERO_DESTINATION.read_text()))
        self.assertEqual(read_json(ARCHIVED)["cells"][1], notebook(self.settings)["cells"][1])
        cfg, files = self.unpack(book)
        runs = scdp.schedule(cfg)
        self.assertEqual(runs[0], ("smoke", 42, ["scdp", "scdp-kd"]))
        self.assertEqual([(s, m) for phase, s, arms in runs if phase == "full" for m in sorted(arms)],
                         [(s, m) for s in range(42, 50) for m in ("scdp", "scdp-kd")])
        with TemporaryDirectory() as tmp:
            for name, contents in files.items():
                (Path(tmp) / name).write_bytes(contents.encode())
            path = Path(tmp) / "saved-selections.json"
            logits, _ = scdp.cached_teacher(path, cfg)
            self.assertEqual(len(logits), cfg["expected_train_size"])
            (path.parent / "features.txt").write_bytes(b"wrong features")
            with self.assertRaisesRegex(ValueError, "checksum"):
                scdp.cached_teacher(path, cfg)

    def test_gold_only_and_smoke(self):
        cfg, files = self.unpack(notebook(dict(self.settings, arms=["scdp"], phase="smoke")))
        self.assertNotIn("teacher-logits.txt", files)
        self.assertEqual(scdp.schedule(cfg), [("smoke", 42, ["scdp"])])
        with self.assertRaises(ValueError):
            scdp.schedule(dict(cfg, arms=["scdp-kd"]))
        with self.assertRaises(ValueError):
            notebook(dict(self.settings, seeds=[-1]))

    def test_selection_is_label_blind_and_identical_for_kd(self):
        train = dict(idx=list(range(20)), sentence=["small text"] * 20)
        distances = [1 / (i + 1) for i in train["idx"]]
        features = dict(full=[2, 3], lengths=[3] * 20)

        def arm(method):
            return scdp.select(train, self.settings, 44, method, 8, {}, None, None,
                               distances=distances, features=features)

        gold, info, coverage = arm("scdp")
        self.assertEqual(len(set(gold)), 8)
        self.assertEqual(info["selected_sha256"], scdp.training.ids_hash(gold))
        self.assertEqual(coverage()["words_le_3"], 8)
        self.assertEqual(arm("scdp-kd")[0], gold)
        train["idx"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            arm("scdp")

    def test_selection_manifest_and_overlaps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = root / "full"
            full.mkdir()
            paths = self.settings["split_sha256"]
            cfg = dict(self.settings, seeds=[42, 43], arms=["scdp"], report_epochs=[1, 3])
            scdp.core.write_json(root / "env.json", dict(lock_sha256=scdp.digest(ROOT / "env/kaggle.lock.txt")))
            completed = []
            cache = full / "distances.npy"
            cache.write_bytes(b"fixture")
            scdp.core.write_json(full / "selection.json", dict(
                selector_sha256=scdp.digest(ROOT / "methods/scdp_selector.py"),
                train_sha256=paths["train"], settings=cfg["scdp"], diagnostics=dict(converged=True),
                distances_sha256=scdp.digest(cache)))
            for seed, ids in ((42, [0, 1]), (43, [0, 2])):
                counts = [2, 1] + [0] * 98
                quotas = [1, 1] + [0] * 98
                record = dict(phase="full", seed=seed, method="scdp", k=2,
                              checkpoints={str(e): dict(accuracy=.5, macro_f1=.5, steps=e, T_s=float(e))
                                           for e in cfg["report_epochs"]})
                completed.append(record)
                scdp.core.write_json(full / f"{seed}-scdp.json", dict(**record,
                    status="ok", selected_ids=ids, train_size=3,
                    selected_sha256=scdp.training.ids_hash(ids), full_sentences=1,
                    bins=dict(counts=counts, quotas=quotas), selected_label_counts={"1": 1}, coverage={}))
            scdp.core.write_json(root / "run.json", dict(config=cfg, status="ok", stage="complete",
                                 completed=completed, runner_sha256=scdp.digest(ROOT / "methods/scdp.py")))
            verify_files(root)
            self.assertEqual(selection_diagnostics(root, cfg["seeds"])["mean_overlap"], 1)
            cache.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "cache"):
                verify_files(root)
