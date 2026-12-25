"""Synthetic guards for the optional trailing-space rerun; never train a model."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import check_trailing_space as space


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class TrailingSpaceTest(unittest.TestCase):
    fragments = [dict(idx=8, sentence="fine", label=1), dict(idx=11, sentence="bad", label=0)]
    test = [dict(idx=8, sentence="a fine film", label=1)]

    def fixture(self, out):
        rows, blocks = space.combined_input(self.fragments, self.test)
        cfg = dict(seeds=[42, 43, 44], report_epochs=[3], expected_train_size=10,
                   fraction=0.2, batch_size=2, validation_size=2)
        write(out / "config.json", cfg)
        write(out / "input.json", dict(fragments=self.fragments, test=self.test, blocks=blocks))
        write(out / "prepared/test.json", rows)
        for seed in cfg["seeds"]:
            for method in space.METHODS:
                cp = dict(test_ids=list(range(6)), test_labels=[1, 0, 1, 0, 1, 1],
                          test_predictions=[1, 0, 0, 0, 1, 0], predictions=[1, 0], steps=3)
                write(out / "full" / f"{seed}-{method}.json",
                      dict(status="ok", phase="full", seed=seed, method=method, k=2,
                           selected_ids=[0, 1], validation_ids=[0, 1], labels=[1, 0], checkpoints={"3": cp}))

    def test_aggregate_matches_csv_format_order_and_per_block_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.fixture(out)
            rows = space.aggregate(out)
            self.assertEqual(len(rows), 24)
            self.assertEqual([(r["texts"], r["trailing_space"], r["n"], r["correct"], r["acc"])
                              for r in rows[:4]],
                             [("fragments", 0, 2, 2, 100), ("fragments", 1, 2, 1, 50),
                              ("test", 0, 1, 1, 100), ("test", 1, 1, 0, 0)])
            self.assertEqual([(r["seed"], r["method"]) for r in rows[::4]],
                             [(s, m) for s in (42, 43, 44) for m in space.METHODS])
            with (out / "trailing-space.csv").open() as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, list(space.FIELDS))
                self.assertEqual(len(list(reader)), 24)

    def test_rejects_mismatched_predictions_ids_labels_and_epoch(self):
        for key, value in (("test_predictions", [1]), ("test_predictions", [1, 0, 1, 0, 1, 3]),
                           ("test_ids", [1, 0, 2, 3, 4, 5]), ("test_labels", [0]*6),
                           ("steps", 2), ("predictions", [1])):
            with self.subTest(key=key, value=value), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                self.fixture(out)
                path = out / "full/42-random-kd.json"
                arm = space.read(path)
                arm["checkpoints"]["3"][key] = value
                write(path, arm)
                with self.assertRaises(ValueError):
                    space.aggregate(out)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.fixture(out)
            path = out / "full/42-random-kd.json"
            arm = space.read(path)
            arm["checkpoints"]["1"] = arm["checkpoints"]["3"]
            write(path, arm)
            with self.assertRaisesRegex(ValueError, "epoch 3"):
                space.aggregate(out)

    def test_input_has_four_ordered_blocks_unique_ids_and_exactly_one_added_space(self):
        rows, blocks = space.combined_input(self.fragments, self.test)
        self.assertEqual([r["idx"] for r in rows], list(range(6)))
        self.assertEqual([r["sentence"] for r in rows],
                         ["fine", "bad", "fine ", "bad ", "a fine film", "a fine film "])
        self.assertEqual([b["start"] for b in blocks], [0, 2, 4, 5])
        for source in ([], self.fragments * 2, [dict(idx=1, sentence="bad ", label=0)],
                       [dict(idx=1, sentence="bad", label=-1)]):
            with self.assertRaises(ValueError):
                space.combined_input(source, self.test)

    def test_dry_run_prepares_published_support_and_six_single_arm_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "fragments.json", self.fragments)
            write(root / "test.json", self.test)
            out = (root / "run").resolve()
            args = space.parser().parse_args([str(out), "--fragments", str(root / "fragments.json"),
                                             "--test", str(root / "test.json"), "--device", "mps", "--dry-run"])
            with mock.patch.object(space.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
                space.main(args)
            run.assert_not_called()
            cfg = space.read(out / "config.json")
            self.assertEqual((cfg["report_epochs"], cfg["seeds"], cfg["device"]), ([3], [42, 43, 44], "mps"))
            self.assertEqual((out / "prepared/test_eval.py").read_text(), Path("methods/test_eval.py").read_text())
            self.assertEqual((out / "prepared/factorial.py").read_text(), Path("methods/sst_series_factorial.py").read_text())
            self.assertTrue((out / "prepared/saved-selections.json").is_file())
            launch = space.read(out / "commands.json")
            self.assertEqual(len(launch), 6)
            self.assertEqual([c[7:10] for c in launch],
                             [["full", str(s), m] for s in (42, 43, 44) for m in space.METHODS])
            self.assertTrue(all(c[4] == str(out / "config.json") for c in launch))
            self.assertEqual(len(space.read(out / "prepared/test.json")), 6)

    def test_launch_uses_local_assets_sequentially_and_collects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "fragments.json", self.fragments)
            write(root / "test.json", self.test)
            (root / "model").mkdir()
            for name in ("train", "validation"):
                (root / name).touch()
            out = root / "run"
            argv = [str(out), "--fragments", str(root / "fragments.json"), "--test", str(root / "test.json")]
            for name in ("model", "train", "validation"):
                argv += [f"--{name}-path", str(root / name)]
            with mock.patch.object(space.subprocess, "run") as run, mock.patch.object(space, "aggregate") as collect:
                space.main(space.parser().parse_args(argv))
            self.assertEqual(run.call_count, 6)
            for call in run.call_args_list:
                self.assertEqual(call.kwargs, {"check": True})
                self.assertEqual(call.args[0][10:], [str((root / n).resolve()) for n in ("model", "train", "validation")])
            self.assertTrue((out / "full").is_dir())
            collect.assert_called_once_with(out.resolve())


if __name__ == "__main__":
    unittest.main()
