import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from methods.forgetting_score import (
    finish_epoch, main, predictions_from_batch, rank_rows, record_batch, summarize, verify_export,
)
from scripts.build_forgetting_notebook import build


class ForgettingScoreTests(unittest.TestCase):
    def test_transition_counts(self):
        self.assertEqual(summarize("000"), (0, False, 3))
        self.assertEqual(summarize("011"), (0, True, 0))
        self.assertEqual(summarize("1010"), (2, True, 2))

    def test_shuffled_epochs_and_partial_batch(self):
        ids = list(range(1029))
        histories = dict.fromkeys(ids, "")
        for order in (ids, ids[::-1]):
            seen = {}
            for start in range(0, len(order), 16):
                batch = order[start:start + 16]
                record_batch(seen, batch, [i % 2 for i in batch], [1] * len(batch), histories)
            self.assertEqual(len(batch), 5)
            finish_epoch(histories, seen)
        self.assertEqual(set(histories.values()), {"00", "11"})
        self.assertEqual(histories[1], "11")
        with self.assertRaises(ValueError):
            finish_epoch(histories, dict.fromkeys(ids[:-5], "1"))
        with self.assertRaises(ValueError):
            record_batch({1: "1"}, [1], [0], [1], histories)
        with self.assertRaises(ValueError):
            record_batch({}, [-1], [0], [1], histories)

    def test_boundary_ties_and_csv_replay(self):
        histories = ["000"] + ["101"] * 13 + ["111"] * 6
        rows = []
        for pos, history in enumerate(histories):
            events, learned, score = summarize(history)
            rows.append(dict(idx=100-pos, history=history, events=events, ever_learned=int(learned), score=score))
        ids, stats = rank_rows(rows, 0.25, 42)
        self.assertEqual((len(set(ids)), ids[0]), (5, 100))
        self.assertEqual(stats, dict(boundary_score=1, boundary_selected=4, boundary_total=13))
        self.assertEqual(ids, rank_rows(rows, 0.25, 42)[0])
        self.assertNotEqual(ids, rank_rows(rows, 0.25, 43)[0])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            with p.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            cfg = dict(epochs=3, fraction=0.25, seed=42)
            source = [r["idx"] for r in rows]
            verify_export(p, ids, cfg, source)
            with self.assertRaises(ValueError):
                verify_export(p, ids[::-1], cfg, source)
        self.assertEqual(len(rank_rows([dict(idx=i, score=0) for i in range(67349)], .1, 42)[0]), 6734)

    def test_invalid_predictions(self):
        logits = np.array([[1., 0.]])
        self.assertEqual(predictions_from_batch(logits, 0.5).tolist(), [0])
        for v in (np.nan, np.inf, -np.inf):
            with self.assertRaises(FloatingPointError):
                predictions_from_batch(logits, v)
            with self.assertRaises(FloatingPointError):
                predictions_from_batch(np.array([[v, 0.]]), 0.)

    def test_cli_gpu_and_environment_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            config = out / "config.json"
            config.write_text(json.dumps({"visible_device": "1", "limit": None}))
            env_path = out / "env.json"
            bootstrap = {"lock_sha256": "a" * 64, "nvidia_smi": ["GPU from bootstrap"]}
            env_path.write_text(json.dumps(bootstrap))
            argv = ["forgetting_score.py", str(config), str(out)]

            def check_before_imports(cfg, output, report, env):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")

            for options, expected in [(["--bootstrap-env", str(env_path)], bootstrap), ([], {})]:
                with (self.subTest(options=options),
                      patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"),
                      patch("sys.argv", argv + options),
                      patch("methods.forgetting_score.run", side_effect=check_before_imports)):
                    main()
                    report = json.loads((out / "run.json").read_text())
                    self.assertEqual(report["status"], "ok")
                    self.assertEqual(report["lock_sha256"], expected.get("lock_sha256"))
                    self.assertEqual(json.loads(env_path.read_text()), expected)

    def test_notebook_matches_repo(self):
        root = Path(__file__).resolve().parents[1]
        n = json.loads((root / "notebooks/kaggle-forgetting.ipynb").read_text())
        self.assertEqual(n, build())
        scope = {}
        for c in n["cells"]:
            if c["cell_type"] == "code":
                code = compile("".join(c["source"]), c["id"], "exec")
                if c["id"] != "run":
                    exec(code, scope)
        self.assertEqual(scope["RUNNER"].encode(), (root / "methods/forgetting_score.py").read_bytes())
        self.assertEqual(scope["LOCK_TEXT"].encode(), (root / "env/kaggle.lock.txt").read_bytes())
        self.assertIsNone(scope["CONFIG"]["limit"])
