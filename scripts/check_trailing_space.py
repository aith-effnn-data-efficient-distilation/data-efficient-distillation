"""Rerun the post-hoc trailing-space check; run from the repository root.

A new output folder retains prepared notebook support, a single four-block test
input, the config, six arm JSON files, and trailing-space.csv. --dry-run prepares
and prints the commands without downloading or training; --collect only checks
and aggregates a completed folder. This rerun does not authenticate the historic
CSV or promise identical predictions on another device.
"""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.prepare_test_eval import prepare

METHODS = ("random-kd", "sentence-kd")
FIELDS = ("seed", "method", "texts", "trailing_space", "n", "correct", "acc")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def combined_input(fragments, test):
    """Use unique combined IDs; keep the source text order in each block."""
    rows, blocks = [], []
    for name, source in (("fragments", fragments), ("test", test)):
        require(bool(source), f"Empty {name} input")
        require(all(type(r.get("idx")) is int for r in source), f"Invalid {name} IDs")
        require(len({r["idx"] for r in source}) == len(source), f"Duplicate {name} IDs")
        require(all(type(r.get("label")) is int and r["label"] in (0, 1) for r in source),
                f"Invalid {name} labels")
        require(all(isinstance(r.get("sentence"), str) and r["sentence"]
                    and r["sentence"] == r["sentence"].rstrip() for r in source),
                f"Expected nonempty {name} texts without trailing whitespace")
        for space in (0, 1):
            start = len(rows)
            rows.extend(dict(idx=start+i, sentence=r["sentence"] + " " * space, label=r["label"])
                        for i, r in enumerate(source))
            blocks.append(dict(texts=name, trailing_space=space, start=start, n=len(source)))
    return rows, blocks


def aggregate(out):
    """Reject incomplete, differently ordered, or differently labelled arm data."""
    cfg, manifest = read(out / "config.json"), read(out / "input.json")
    test = read(out / "prepared/test.json")
    blocks = manifest["blocks"]
    require(cfg["report_epochs"] == [3], "Expected only epoch 3")
    expected, expected_blocks = combined_input(manifest["fragments"], manifest["test"])
    require(test == expected, "Test input changed")
    require(blocks == expected_blocks, "Blocks changed")
    ids, labels = [r["idx"] for r in test], [r["label"] for r in test]
    rows = []
    for seed in cfg["seeds"]:
        for method in METHODS:
            arm = read(out / "full" / f"{seed}-{method}.json")
            require((arm.get("status"), arm.get("phase"), arm.get("seed"), arm.get("method"))
                    == ("ok", "full", seed, method), "Wrong or unfinished arm")
            require(set(arm["checkpoints"]) == {"3"}, "Expected only epoch 3 predictions")
            cp = arm["checkpoints"]["3"]
            require(cp["test_ids"] == ids and cp["test_labels"] == labels, "Test IDs or labels changed")
            predicted = cp["test_predictions"]
            require(len(predicted) == len(test) and all(type(p) is int and p in (0, 1) for p in predicted),
                    "Invalid test prediction length or labels")
            require(len(arm["validation_ids"]) == len(arm["labels"]) == len(cp["predictions"])
                    == cfg["validation_size"], "Invalid validation prediction length")
            require(len(set(arm["validation_ids"])) == cfg["validation_size"]
                    and all(type(y) is int and y in (0, 1) for y in arm["labels"] + cp["predictions"]),
                    "Invalid validation IDs or labels")
            budget = int(cfg["fraction"] * cfg["expected_train_size"])
            require(arm["k"] == budget and len(arm["selected_ids"]) == len(set(arm["selected_ids"])) == budget,
                    "Invalid selection size or IDs")
            require(cp["steps"] == 3 * ((budget + cfg["batch_size"] - 1) // cfg["batch_size"]),
                    "Incomplete epoch 3")
            for block in blocks:
                start, n = block["start"], block["n"]
                correct = sum(a == b for a, b in zip(labels[start:start+n], predicted[start:start+n], strict=True))
                rows.append(dict(seed=seed, method=method, texts=block["texts"],
                                 trailing_space=block["trailing_space"], n=n, correct=correct, acc=100*correct/n))
    with (out / "trailing-space.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def commands(out, cfg, model, train, validation):
    return [[sys.executable, "-I", "-u", str(out / "prepared/test_eval.py"), str(out / "config.json"),
             str(out), str(out / "prepared/saved-selections.json"), "full", str(seed), method,
             str(model), str(train), str(validation)] for seed in cfg["seeds"] for method in METHODS]


def main(args):
    out = args.out.resolve()
    if args.collect:
        aggregate(out)
        return
    require(args.seeds and len(set(args.seeds)) == len(args.seeds), "Expected unique seeds")
    fragments, test = read(args.fragments), read(args.test)
    rows, blocks = combined_input(fragments, test)
    out.mkdir(parents=True)  # Never overwrite an earlier run.
    (out / "input.json").write_text(json.dumps(dict(fragments=fragments, test=test, blocks=blocks)), encoding="utf-8")
    test_path = out / "test-input.json"
    test_path.write_text(json.dumps(rows), encoding="utf-8")
    prepare(out / "prepared", test_path)
    test_path.unlink()  # prepare copied the one shared input into prepared/test.json.
    cfg = read(out / "prepared/config-0.json")
    cfg.update(seeds=args.seeds, report_epochs=[3], phase="full")
    if args.device:
        cfg["device"] = args.device
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    assets = [args.model_path, args.train_path, args.validation_path]
    if not args.dry_run and not all(assets):
        from huggingface_hub import hf_hub_download, snapshot_download
        if assets[0] is None:
            assets[0] = snapshot_download(cfg["model"], revision=cfg["model_revision"],
                                          allow_patterns=["*.json", "model.safetensors"])
        for i, key in ((1, "train_file"), (2, "validation_file")):
            if assets[i] is None:
                assets[i] = hf_hub_download(cfg["dataset"], cfg[key], repo_type="dataset", revision=cfg["dataset_revision"])
    assets = [str(Path(p).resolve()) if p else f"<pinned-{name}>"
              for p, name in zip(assets, ("model", "train", "validation"), strict=True)]
    launch = commands(out, cfg, *assets)
    (out / "commands.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        for command in launch:
            print(shlex.join(command))
        return
    for i, asset in enumerate(assets):
        require(Path(asset).is_dir() if i == 0 else Path(asset).is_file(), f"Missing local asset: {asset}")
    (out / "full").mkdir()
    for command in launch:
        subprocess.run(command, check=True)
    aggregate(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new output folder; existing folder with --collect")
    p.add_argument("--fragments", type=Path, default=Path("results/fragment-eval/fragments.json"))
    p.add_argument("--test", type=Path, default=Path("results/test-eval/test.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--device", help="defaults to the pinned notebook config (cuda:0); e.g. mps")
    for name in ("model", "train", "validation"):
        p.add_argument(f"--{name}-path", type=Path, help="local asset from the pinned revision; otherwise download")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--collect", action="store_true")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
