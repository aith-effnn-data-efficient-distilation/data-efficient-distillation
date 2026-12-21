import ast
import base64
import csv
import hashlib
import json
import statistics as st
import unittest
import zlib
from pathlib import Path

import numpy as np

from methods.selection_followup import ids_hash
from methods.sst_series import select
from scripts.build_sst_final_notebooks import (
    BUILDERS, DESTINATIONS, INPUTS, RESULTS, confirm_features, saved_selections,
)


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_HASHES = {
    "confirm": "b00362717654f2a8c2792229209e9a3904f2a4fe361b6a7b33dce8a6f188912e",
    "compact": "dbc78f131e83e6665e3e418ad663efcb3a737a673ce80f22ecadc11d1159f14d",
    "confirm_kd": "7bda68c7ec330ed8281d0cfc8b4b690cd2bb24a22c6c266eba9c03d3abeda866",
}
EXPECTED_COUNTS = {
    "1-sentenced": 15,
    "2-hybrids": 18,
    "3-signals": 15,
    "4-confirm": 15,
    "5-sentence-kd": 12,
    "6-sentence-kd-confirm": 20,
}


def notebook(path):
    book = json.loads(path.read_text(encoding="utf-8"))
    cells = {cell["id"]: cell for cell in book["cells"]}
    return book, cells


def assignments(source, names):
    values = {}
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def embedded(path):
    _, cells = notebook(path)
    config = assignments("".join(cells["config"]["source"]), {"CONFIG"})["CONFIG"]
    values = assignments("".join(cells["run"]["source"]), {"LOCK_TEXT", "RUNNER", "SUPPORT_FILES"})
    return config, values


def compact_data():
    data = json.loads(zlib.decompress(base64.b64decode((INPUTS / "features.txt").read_bytes())))
    return data


class SstNotebookTests(unittest.TestCase):
    def test_successful_notebooks_size_format_and_compile(self):
        for key, path in DESTINATIONS.items():
            with self.subTest(notebook=key):
                raw = path.read_bytes()
                self.assertLess(len(raw), 1_000_000)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), NOTEBOOK_HASHES[key])
                book, cells = notebook(path)
                self.assertEqual(book["nbformat"], 4)
                self.assertEqual(book["nbformat_minor"], 5)
                self.assertEqual([cell["id"] for cell in book["cells"]], ["overview", "config", "run"])
                for cell in book["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertIsNone(cell["execution_count"])
                        self.assertEqual(cell["outputs"], [])
                        compile("".join(cell["source"]), cell["id"], "exec")
                config, values = embedded(path)
                compile(values["RUNNER"], "embedded_runner", "exec")
                self.assertTrue(config["study"])
                self.assertTrue(values["LOCK_TEXT"])

    def test_generator_reproduces_handoff_notebooks_byte_for_byte(self):
        for key, builder in BUILDERS.items():
            with self.subTest(notebook=key):
                self.assertEqual(DESTINATIONS[key].read_bytes(), builder().encode("utf-8"))

    def test_configs_parameters_and_locks_match_completed_runs(self):
        common = {
            "dataset": "nyu-mll/glue", "subset": "sst2", "model": "answerdotai/ModernBERT-base",
            "max_length": 128, "learning_rate": 2e-05, "expected_train_size": 67349,
            "validation_size": 872, "fraction": 0.1, "student_layers": 6, "batch_size": 16,
            "weight_decay": 0.01, "phase": "full", "report_epochs": [1, 3],
            "embedding_batch_size": 32, "teacher_seed": 2026, "teacher_epochs": 1,
            "temperature": 2.0, "distillation_weight": 0.5,
        }
        expected = {
            "confirm": ("4-confirm", [45, 46, 47, 48, 49], "confirm"),
            "compact": ("5-sentence-kd", [42, 43, 44], "sentence-kd"),
            "confirm_kd": ("6-sentence-kd-confirm", [45, 46, 47, 48, 49], "sentence-kd"),
        }
        lock = (ROOT / "env/kaggle.lock.txt").read_text(encoding="utf-8")
        lock_hash = hashlib.sha256(lock.encode()).hexdigest()
        for key, (series, seeds, group) in expected.items():
            with self.subTest(notebook=key):
                config, values = embedded(DESTINATIONS[key])
                run = json.loads((RESULTS / series / "full/run.json").read_text(encoding="utf-8"))
                self.assertEqual(config, run["config"])
                for name, value in common.items():
                    self.assertEqual(config[name], value)
                self.assertEqual(config["seeds"], seeds)
                self.assertEqual(config["group"], group)
                self.assertEqual(values["LOCK_TEXT"], lock)
                self.assertEqual(hashlib.sha256(values["LOCK_TEXT"].encode()).hexdigest(), lock_hash)
                self.assertEqual(hashlib.sha256(values["RUNNER"].encode()).hexdigest(),
                                 run["runner_sha256"])
                for name in ("kcenter.py", "selection_followup.py", "ccs.py",
                             "distillation_random.py"):
                    self.assertEqual(values["SUPPORT_FILES"][name],
                                     (ROOT / "methods" / name).read_text(encoding="utf-8"))
        c5 = json.loads((RESULTS / "5-sentence-kd/full/run.json").read_text(encoding="utf-8"))["config"]
        c6 = json.loads((RESULTS / "6-sentence-kd-confirm/full/run.json").read_text(encoding="utf-8"))["config"]
        self.assertEqual({k: v for k, v in c5.items() if k != "seeds"},
                         {k: v for k, v in c6.items() if k != "seeds"})

    def test_no_inputs_and_shared_teacher_cache(self):
        config, confirm = embedded(DESTINATIONS["confirm"])
        self.assertIn('Path(__file__).with_name("confirm-provenance.json")', confirm["RUNNER"])
        self.assertNotIn("rglob", confirm["RUNNER"])
        self.assertIn("confirm-provenance.json", confirm["SUPPORT_FILES"])
        self.assertEqual(
            json.loads(confirm["SUPPORT_FILES"]["confirm-provenance.json"]),
            json.loads((RESULTS / "4-confirm/full/confirm-provenance.json").read_text(encoding="utf-8")),
        )
        self.assertEqual(json.loads(confirm["SUPPORT_FILES"]["saved-selections.json"]),
                         json.loads(saved_selections(config)))
        support_keys = {"kcenter.py", "selection_followup.py", "ccs.py",
                        "distillation_random.py", "saved-selections.json", "features.txt"}
        for key, series in (("compact", "5-sentence-kd"), ("confirm_kd", "6-sentence-kd-confirm")):
            with self.subTest(notebook=key):
                config, values = embedded(DESTINATIONS[key])
                runner = values["RUNNER"]
                self.assertIn("def cached_teacher(saved_path, cfg):", runner)
                self.assertNotIn("def crossfit(", runner)
                self.assertIn("teacher-logits.txt", runner)
                self.assertIn("teacher_binary_sha256", runner)
                self.assertNotIn("/kaggle/input", runner)
                self.assertEqual(set(values["SUPPORT_FILES"]),
                                 support_keys | {"teacher-provenance.json", "teacher-logits.txt"})
                self.assertEqual(json.loads(values["SUPPORT_FILES"]["teacher-provenance.json"]),
                                 json.loads((RESULTS / series / "full/teacher-provenance.json")
                                            .read_text(encoding="utf-8")))
                self.assertNotIn("signals.json", values["SUPPORT_FILES"])
        compact_config, compact = embedded(DESTINATIONS["compact"])
        _, confirm_kd = embedded(DESTINATIONS["confirm_kd"])
        for name in ("features.txt", "teacher-logits.txt", "teacher-provenance.json",
                     "saved-selections.json"):
            self.assertEqual(compact["SUPPORT_FILES"][name],
                             confirm_kd["SUPPORT_FILES"][name])
        confirm_kd_config = embedded(DESTINATIONS["confirm_kd"])[0]
        self.assertEqual({k: v for k, v in compact_config.items() if k != "seeds"},
                         {k: v for k, v in confirm_kd_config.items() if k != "seeds"})

    def test_feature_and_teacher_cache_hashes(self):
        feature_bytes = (INPUTS / "features.txt").read_bytes()
        self.assertEqual(len(feature_bytes), 112220)
        self.assertEqual(hashlib.sha256(feature_bytes).hexdigest(),
                         "69da705b97e282bb78d9cfde72d13b476c3812094f907a3788eaf5b4407c60fc")
        data = compact_data()
        self.assertEqual(set(data), {"full", "lengths", "labels"})
        self.assertEqual(len(data["full"]), 6801)
        self.assertEqual(len(set(data["full"])), 6801)
        self.assertTrue(all(0 <= i < 67349 for i in data["full"]))
        self.assertEqual(len(data["lengths"]), 67349)
        self.assertEqual(len(data["labels"]), 67349)
        self.assertTrue(set(data["labels"]) <= {0, 1})

        confirm = confirm_features()
        self.assertEqual(hashlib.sha256(confirm.encode()).hexdigest(),
                         "bf8f47c2bcd7ee3ab5886854a90d2fdc36294ed33c0db7976363023f0bb7dfca")
        rebuilt = json.loads(zlib.decompress(base64.b64decode(confirm)))
        self.assertEqual(rebuilt["full"], data["full"])
        self.assertEqual(rebuilt["lengths"], data["lengths"])
        self.assertEqual(rebuilt["labels"], data["labels"])
        self.assertEqual(len(rebuilt["scores"]), 67349)

        logit_bytes = (INPUTS / "teacher-logits.txt").read_bytes()
        self.assertEqual(len(logit_bytes), 659464)
        self.assertEqual(hashlib.sha256(logit_bytes).hexdigest(),
                         "b467607a1a545441043b0e2a99c4745b82835ac44f75c3d50824e0253be9e235")
        binary = zlib.decompress(base64.b64decode(logit_bytes))
        self.assertEqual(hashlib.sha256(binary).hexdigest(),
                         "158262ae123eafb6da28b834bdbdba0fe12474882faba251fdf01c35cd767d88")
        logits = np.frombuffer(binary, dtype="<f4").reshape(67349, 2)
        self.assertTrue(np.isfinite(logits).all())
        raw = json.dumps(logits.tolist(), separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "a6f1af88bb3b759ceaab574538fb786027a7073a1f4e5907e3090d289ddcd149")
        for key in ("compact", "confirm_kd"):
            support = embedded(DESTINATIONS[key])[1]["SUPPORT_FILES"]
            self.assertEqual(support["features.txt"].encode("utf-8"), feature_bytes)
            self.assertEqual(support["teacher-logits.txt"].encode("utf-8"), logit_bytes)

    def test_smoke_and_full_train_ids(self):
        data = compact_data()
        scorer = json.loads((ROOT / "results/ccs/full/scorer.json").read_text(encoding="utf-8"))
        data["scores"] = scorer["difficulty"]
        confirm_config = json.loads(
            (RESULTS / "4-confirm/full/run.json").read_text(encoding="utf-8"))["config"]
        selections = json.loads(saved_selections(confirm_config))

        smoke_train = {"idx": list(range(128)), "label": data["labels"][:128]}
        smoke = {}
        for method in ("random", "sentence", "random-kd", "sentence-kd", "ccs"):
            ids, details, _ = select(smoke_train, confirm_config, 45, method, 12, {}, "", "",
                                     data=data)
            self.assertEqual(len(ids), len(set(ids)), method)
            self.assertEqual(len(ids), 12)
            self.assertTrue(all(0 <= i < 128 for i in ids))
            self.assertEqual(details["supervision"], "kd" if method.endswith("-kd") else "gold")
            self.assertEqual(details["nonpad_tokens"], sum(data["lengths"][i] for i in ids))
            smoke[method] = ids
        self.assertEqual(smoke["random-kd"], smoke["random"])
        self.assertEqual(smoke["sentence-kd"], smoke["sentence"])

        full_train = {"idx": list(range(67349)), "label": data["labels"]}
        for seed in (42, 43, 44):
            ids, _, _ = select(full_train, confirm_config, seed, "random", 6734, selections, "", "",
                               data=data)
            reference = json.loads(
                (ROOT / f"results/ccs/full/{seed}-random.json").read_text(encoding="utf-8"))
            self.assertEqual(ids, reference["selected_ids"])
            self.assertEqual(ids_hash(ids), selections["by_seed"][str(seed)]["random_sha256"])
        full = {}
        for method in ("random", "sentence", "random-kd", "sentence-kd", "ccs"):
            ids, details, _ = select(full_train, confirm_config, 45, method, 6734, {}, "", "",
                                     data=data)
            self.assertEqual(len(ids), len(set(ids)), method)
            self.assertEqual(len(ids), 6734)
            self.assertTrue(all(0 <= i < 67349 for i in ids))
            self.assertEqual(details["nonpad_tokens"], sum(data["lengths"][i] for i in ids))
            full[method] = ids
        self.assertEqual(full["random-kd"], full["random"])
        self.assertEqual(full["sentence-kd"], full["sentence"])
        self.assertEqual(len(full["sentence"]), 6734)
        self.assertTrue(set(full["sentence"]) <= set(data["full"]))


class SstResultsTests(unittest.TestCase):
    def test_extracted_series_counts_metrics_and_pairing(self):
        total = 0
        for folder, expected in EXPECTED_COUNTS.items():
            full = RESULTS / folder / "full"
            report = json.loads((full / "run.json").read_text(encoding="utf-8"))
            self.assertEqual((report["status"], report["stage"]), ("ok", "complete"))
            rows = {}
            for path in sorted(full.glob("*.json")):
                if not path.name[0].isdigit():
                    continue
                arm = json.loads(path.read_text(encoding="utf-8"))
                rows[arm["seed"], arm["method"]] = arm
                self.assertEqual(arm["status"], "ok")
                self.assertEqual(arm["k"], 6734)
                self.assertEqual(len(arm["selected_ids"]), 6734)
                self.assertEqual(len(set(arm["selected_ids"])), 6734)
                self.assertTrue(all(0 <= i < 67349 for i in arm["selected_ids"]))
                self.assertEqual(len(arm["validation_ids"]), 872)
                self.assertEqual(len(set(arm["validation_ids"])), 872)
                labels = arm["labels"]
                self.assertEqual(len(labels), 872)
                for epoch, checkpoint in arm["checkpoints"].items():
                    predictions = checkpoint["predictions"]
                    self.assertEqual(checkpoint["steps"], 421 * int(epoch))
                    accuracy = sum(a == b for a, b in zip(labels, predictions)) / 872
                    f1 = st.mean(
                        2 * sum(a == b == value for a, b in zip(labels, predictions))
                        / (labels.count(value) + predictions.count(value))
                        for value in (0, 1)
                    )
                    self.assertAlmostEqual(accuracy, checkpoint["accuracy"], places=10)
                    self.assertAlmostEqual(f1, checkpoint["macro_f1"], places=10)
            self.assertEqual(len(rows), expected, folder)
            total += len(rows)
            for (seed, method), arm in rows.items():
                base = rows[seed, "random"]
                for key in ("init_sha256", "validation_ids", "labels"):
                    self.assertEqual(arm[key], base[key])
                if method.endswith("-kd"):
                    self.assertEqual(arm["selected_ids"], rows[seed, method[:-3]]["selected_ids"])
        self.assertEqual(total, 95)

    def test_repeated_controls_and_factorial_summaries(self):
        all_rows = {}
        for folder in EXPECTED_COUNTS:
            all_rows[folder] = {
                (arm["seed"], arm["method"]): arm
                for path in sorted((RESULTS / folder / "full").glob("*.json"))
                if path.name[0].isdigit()
                for arm in [json.loads(path.read_text(encoding="utf-8"))]
            }
        for key, folder_a, folder_b in [
            ((42, "random"), "1-sentenced", "2-hybrids"),
            ((42, "sentence"), "1-sentenced", "5-sentence-kd"),
            ((42, "random-kd"), "3-signals", "5-sentence-kd"),
            ((45, "random"), "4-confirm", "6-sentence-kd-confirm"),
            ((49, "sentence"), "4-confirm", "6-sentence-kd-confirm"),
        ]:
            first = all_rows[folder_a][key]
            second = all_rows[folder_b][key]
            self.assertEqual(first["selected_ids"], second["selected_ids"])
            self.assertEqual(first["init_sha256"], second["init_sha256"])
            for epoch in ("1", "3"):
                self.assertEqual(first["checkpoints"][epoch]["predictions"],
                                 second["checkpoints"][epoch]["predictions"])
        for folder in ("5-sentence-kd", "6-sentence-kd-confirm"):
            summary = json.loads((RESULTS / folder / "full/factorial-summary.json")
                                 .read_text(encoding="utf-8"))
            for row in summary:
                if row["phase"] != "full":
                    continue
                seed, epoch = row["seed"], str(row["epoch"])
                accuracy = {method: all_rows[folder][seed, method]["checkpoints"][epoch]["accuracy"]
                            for method in ("random", "sentence", "random-kd", "sentence-kd")}
                for method, value in accuracy.items():
                    self.assertAlmostEqual(value, row["accuracy"][method], places=12)
                interaction = (accuracy["sentence-kd"] - accuracy["sentence"]
                               - accuracy["random-kd"] + accuracy["random"])
                self.assertAlmostEqual(interaction, row["interaction"], places=12)
        teacher5 = json.loads((RESULTS / "5-sentence-kd/full/teacher-provenance.json")
                              .read_text(encoding="utf-8"))
        teacher6 = json.loads((RESULTS / "6-sentence-kd-confirm/full/teacher-provenance.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(teacher5, teacher6)
        confirm = json.loads((RESULTS / "4-confirm/full/confirm-provenance.json")
                             .read_text(encoding="utf-8"))
        ranking = json.loads((RESULTS / "4-confirm/full/ranking.json").read_text(encoding="utf-8"))
        self.assertEqual(confirm["ranking"], ranking)
        self.assertEqual([method for _, method in ranking[:2]], ["sentence", "ccs"])
        self.assertEqual(confirm["pilot_seeds"], [42, 43, 44])

    def test_csv_and_handoff_artifacts(self):
        csv_path = RESULTS / "sst-series-per-seed.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 190)
        self.assertEqual(list(rows[0]), [
            "archive", "seed", "method", "epoch", "accuracy_pct", "macro_f1_pct",
            "delta_vs_random_pp", "T_s", "selection_s", "nonpad_tokens", "full_sentences",
            "init_sha256",
        ])
        provenance = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(set(provenance), set(EXPECTED_COUNTS))
        for meta in provenance.values():
            self.assertEqual(len(meta["archive_sha256"]), 64)
        self.assertFalse(list(RESULTS.rglob("signals.json")))
        self.assertFalse(list(RESULTS.rglob("pilot-signals.json")))
        self.assertFalse(list((ROOT / "results").rglob("*.zip")))


if __name__ == "__main__":
    unittest.main()
