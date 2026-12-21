"""Small analytic checks and end-to-end invariants of the published report."""
import csv
import hashlib
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.report_analysis import (MAIN, TEAM, associations, historical_sources, pinned_tree,
                                     verify_checkpoint, verify_pinned_files)
from scripts.report_features import lexicon, nearest


class ReportTest(unittest.TestCase):
    def test_historical_inventory_includes_controls_and_replicas(self):
        tree = pinned_tree(TEAM)
        files = historical_sources(Path.cwd(), tree)
        self.assertEqual(len(files), 194)
        self.assertIn("results/selection-followup/full/42-full-train.json", files)
        # Epoch 1 for all files; epoch 3 except the four early kcenter files.
        self.assertEqual(sum(1 if "/kcenter/" in f else 2 for f in files), 384)
        with Path("results/report/runs.csv").open() as file:
            rows = [r for r in csv.DictReader(file) if r["series"] == "student"]
        self.assertEqual(len(rows), 384)
        self.assertEqual(sum(int(r["repeat"]) for r in rows), 112)
        self.assertEqual(list(dict.fromkeys(r["source"] for r in rows)), files)

    def test_missing_historical_control_and_unexpected_arm(self):
        names = ("results/selection-followup/full/42-full-train.json",
                 "results/selection-followup/full/42-random.json",
                 "results/sst-series/5-sentence-kd/full/42-random.json")
        tree = dict.fromkeys(names, "unused")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (*names, "results/followup/new/full/42-random.json",
                         "results/next-study/full/42-random.json",
                         "results/sst-series/7-next/full/42-random.json"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            self.assertEqual(historical_sources(root, tree), sorted(names, reverse=True))
            (root / names[0]).unlink()
            with self.assertRaisesRegex(ValueError, "missing=.*42-full-train"):
                historical_sources(root, tree)
            (root / names[0]).write_text("{}")
            (root / names[0]).with_name("43-full-train.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unexpected=.*43-full-train"):
                historical_sources(root, tree)

    def test_provenance_drift(self):
        name = "results/control.json"
        original = b'{"seed":42}\n'
        oid = hashlib.sha1(b"blob " + str(len(original)).encode() + b"\0" + original).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / name
            path.parent.mkdir()
            path.write_bytes(original)
            for revision in (TEAM, MAIN):
                verify_pinned_files(root, [name], {name: oid}, revision)
            path.write_bytes(original + b" ")  # Valid JSON, but no longer the pinned evidence.
            for revision in (TEAM, MAIN):
                with self.assertRaisesRegex(ValueError, "Provenance drift"):
                    verify_pinned_files(root, [name], {name: oid}, revision)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing pinned source"):
                verify_pinned_files(root, [name], {name: oid}, TEAM)

    def test_exact_neighbors_across_blocks(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((23, 6)).astype("float32")
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        x[0] = x[7]
        ids = [7, 13, 4, 0, 22, 16]
        d = 1 - x @ x[ids].T
        cover, internal = nearest(torch.from_numpy(x), ids, block=5)
        np.testing.assert_allclose(cover, d.min(1), atol=1e-6)
        d[ids, range(len(ids))] = np.inf
        np.testing.assert_allclose(sorted(internal), sorted(d[ids].min(1)), atol=1e-6)

    def test_rarefaction(self):
        # aa, ab, ab are equiprobable when taking two positions from aab.
        self.assertAlmostEqual(lexicon(Counter("aab"), 2), 5/3)

    def test_bad_prediction(self):
        labels = [0, 1] * 436
        cp = dict(steps=421, predictions=labels.copy(), accuracy=1., macro_f1=1.)
        self.assertEqual(verify_checkpoint(cp, labels, 421), (100, 100))
        cp["predictions"][0] = 1
        with self.assertRaises(AssertionError):
            verify_checkpoint(cp, labels, 421)

    def test_report_panels_and_ties(self):
        with Path("results/report/pairs.csv").open() as file:
            pairs = list(csv.DictReader(file))
        for r in pairs:
            r.update(epoch=int(r["epoch"]), seed=int(r["seed"]))
            for k in ("delta_acc", "delta_f1", "margin"):
                if r[k]:
                    r[k] = float(r[k])
        points, stats = associations(pairs, ["margin"])
        pilot = {r["method"]:r for r in points if r["panel"]=="pilot"}
        self.assertNotIn("random", pilot)
        self.assertNotIn("kcenter-saved", pilot)
        self.assertEqual(pilot["d2"]["delta_acc"], pilot["scdp"]["delta_acc"])
        self.assertEqual(len(pilot), 22)
        self.assertEqual([s["n"] for s in stats[:3]], [22, 4, 4])
        self.assertAlmostEqual(stats[0]["delta_acc"], .66949, places=4)

    def test_factorial_identities(self):
        with Path("results/report/factorial.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        for row in rows:
            for prefix in ("acc_", "f1_"):
                v = {k[len(prefix):]:float(x) for k,x in row.items() if k.startswith(prefix)}
                self.assertAlmostEqual(v["combined"], v["kd_random"] + v["selection_kd"])
                self.assertAlmostEqual(v["combined"], v["selection"] + v["kd_sentence"])
                self.assertAlmostEqual(v["interaction"], v["kd_sentence"] - v["kd_random"])
