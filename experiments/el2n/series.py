"""Prepare the Kaggle cache or summarize a completed EL2N pair."""

import argparse
import json
from pathlib import Path

from experiments.el2n.run import DEFAULT_CONFIG


def prefetch(train_path):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    config = json.loads(DEFAULT_CONFIG.read_text())
    train = load_dataset(config["dataset"], config["subset"], revision=config["dataset_revision"], split="train")
    train.save_to_disk(str(train_path))
    model = config["el2n"]
    snapshot_download(model["model"], revision=model["revision"],
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])


def summarize_pair(path):
    random, el2n = [json.loads((path / method / "selection.json").read_text())
                    for method in ("random", "el2n")]
    for key in ("seed", "train_size", "k", "config", "limit", "cohort_seed", "source_commit", "source_sha256",
                "input_ids_sha256", "input_label_counts"):
        if random[key] != el2n[key]:
            raise ValueError(f"Pair differs in {key}: {path}")
    report = {
        "seed": el2n["seed"], "train_size": el2n["train_size"], "k": el2n["k"],
        "input_label_counts": el2n["input_label_counts"],
        "overlap": len(set(random["selected_ids"]) & set(el2n["selected_ids"])),
        "gpu": el2n["gpu"], "gpu_memory_bytes": el2n["gpu_memory_bytes"],
        "peak_allocated_bytes": el2n["peak_allocated_bytes"],
        "batch_size": el2n["config"]["el2n"]["batch_size"],
    }
    for result in (random, el2n):
        report[result["method"]] = {
            key: result[key] for key in ("selected_label_counts", "score_s", "select_s",
                                         "score_timing", "score_by_label") if key in result
        }
    summary = json.dumps(report, indent=2) + "\n"
    (path / "pair.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prefetch", type=Path, metavar="TRAIN_CACHE")
    actions.add_argument("--pair", type=Path)
    args = parser.parse_args()
    if args.prefetch:
        prefetch(args.prefetch)
    else:
        summarize_pair(args.pair)
