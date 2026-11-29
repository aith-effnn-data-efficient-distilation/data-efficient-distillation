"""Prepare the Kaggle cache or summarize a completed EL2N pair."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.el2n.run import DEFAULT_CONFIG, cohort_positions, input_ids_sha256, subset_size


FULL_TRAIN_SIZE = 67349


def prefetch(train_path, validation_path=None):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    config = json.loads(DEFAULT_CONFIG.read_text())
    train = load_dataset(config["dataset"], config["subset"], revision=config["dataset_revision"], split="train")
    if len(train) != FULL_TRAIN_SIZE:
        raise ValueError(f"Expected {FULL_TRAIN_SIZE} train rows, got {len(train)}")
    train.save_to_disk(str(train_path))
    if validation_path is not None:
        validation = load_dataset(config["dataset"], config["subset"],
                                  revision=config["dataset_revision"], split="validation")
        validation.save_to_disk(str(validation_path))
    model = config["el2n"]
    snapshot_download(model["model"], revision=model["revision"],
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])


def load_selection_pair(path):
    random, el2n = [json.loads((path / method / "selection.json").read_text())
                    for method in ("random", "el2n")]
    for key in ("seed", "train_size", "k", "fraction", "config", "limit", "cohort_seed",
                "source_commit", "source_sha256", "input_ids_sha256", "input_label_counts"):
        if random[key] != el2n[key]:
            raise ValueError(f"Pair differs in {key}: {path}")
    for method, result in zip(("random", "el2n"), (random, el2n)):
        ids = result["selected_ids"]
        if result["method"] != method or result["split"] != "train":
            raise ValueError(f"Unexpected method or split in {path / method}")
        if len(ids) != result["k"] or any(type(idx) is not int for idx in ids) or len(set(ids)) != result["k"]:
            raise ValueError(f"Invalid selection size, non-integer IDs or duplicate IDs in {path / method}")
    return random, el2n


def summarize_pair(path, train=None):
    random, el2n = load_selection_pair(path)
    if train is not None:
        positions = cohort_positions(len(train), el2n["limit"], el2n["cohort_seed"])
        if positions is not None:
            train = train.select(positions)
        train_ids = list(train["idx"])
        labels = dict(zip(train_ids, train["label"]))
        if (el2n["train_size"] != len(train_ids)
                or el2n["input_ids_sha256"] != input_ids_sha256(train_ids)
                or el2n["k"] != subset_size(len(train_ids), el2n["config"]["fraction"])):
            raise ValueError(f"Input or budget does not match cached train: {path}")
        counts = dict(Counter(str(label) for label in labels.values()))
        if el2n["input_label_counts"] != counts:
            raise ValueError(f"Input class counts do not match cached train: {path}")
        for result in (random, el2n):
            ids = result["selected_ids"]
            if not set(ids).issubset(labels):
                raise ValueError(f"Selected IDs do not belong to cached train: {path / result['method']}")
            counts = dict(Counter(str(labels[idx]) for idx in ids))
            if result["selected_label_counts"] != counts:
                raise ValueError(f"Selected class counts are invalid: {path / result['method']}")
    report = {
        "seed": el2n["seed"], "train_size": el2n["train_size"], "k": el2n["k"],
        "source_commit": el2n["source_commit"], "source_sha256": el2n["source_sha256"],
        "input_ids_sha256": el2n["input_ids_sha256"],
        "input_label_counts": el2n["input_label_counts"],
        "overlap": len(set(random["selected_ids"]) & set(el2n["selected_ids"])),
        "gpu": el2n["gpu"], "gpu_memory_bytes": el2n["gpu_memory_bytes"],
        "peak_allocated_bytes": el2n["peak_allocated_bytes"],
        "batch_size": el2n["config"]["el2n"]["batch_size"],
    }
    for result in (random, el2n):
        report[result["method"]] = {
            key: result[key] for key in ("selected_label_counts", "score_s", "select_s",
                                         "score_timing", "score_by_label", "proxy_runs") if key in result
        }
    summary = json.dumps(report, indent=2) + "\n"
    pending = path / "pair.tmp"
    pending.write_text(summary, encoding="utf-8")
    pending.replace(path / "pair.json")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prefetch", type=Path, metavar="TRAIN_CACHE")
    actions.add_argument("--pair", type=Path)
    parser.add_argument("--train-cache", type=Path, help="Validate a pair against the prefetched train")
    args = parser.parse_args()
    if args.prefetch:
        prefetch(args.prefetch)
    else:
        train = None
        if args.train_cache is not None:
            from datasets import load_from_disk

            train = load_from_disk(str(args.train_cache))
        summarize_pair(args.pair, train)
