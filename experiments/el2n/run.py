"""Prepare a selection artifact. Run from the repository root with -m."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.el2n.scoring import score_train, top_ids


DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def subset_size(size, fraction):
    fraction = Decimal(str(fraction))
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    k = int(size * fraction)
    if k == 0:
        raise ValueError("Too few train rows for this fraction")
    return k


def select(train, method, config, seed):
    ids = list(train["idx"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate idx in train")
    k = subset_size(len(ids), config["fraction"])
    start = perf_counter()
    if method == "el2n":
        scores = score_train(train, config["el2n"], seed)
        scored = perf_counter()
        selected = top_ids(ids, scores, k)
    elif method == "random":
        scored = start
        selected = np.random.default_rng(seed).choice(ids, size=k, replace=False).tolist()
    else:
        raise ValueError(f"Unknown method: {method}")
    finished = perf_counter()
    if len(selected) != k or len(set(selected)) != k or not set(selected).issubset(ids):
        raise ValueError("Selection must contain k distinct train IDs")
    labels = dict(zip(ids, train["label"]))
    return {
        "method": method, "seed": seed, "split": "train", "train_size": len(ids), "k": k,
        "fraction": config["fraction"], "selected_ids": selected,
        "selected_label_counts": dict(Counter(labels[idx] for idx in selected)),
        "score_s": scored - start, "select_s": finished - scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", required=True, choices=["random", "el2n"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--limit", type=int, help="Use the first N train rows for a pilot")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())

    from datasets import load_dataset

    train = load_dataset(config["dataset"], config["subset"], revision=config["dataset_revision"],
                         split="train")
    if args.limit is not None:
        if not 0 < args.limit <= len(train):
            parser.error("--limit must be between 1 and the train size")
        train = train.select(range(args.limit))
    args.output.mkdir(parents=True, exist_ok=False)
    result = select(train, args.method, config, args.seed)
    result.update(config=config, limit=args.limit)
    if args.method == "el2n":
        import torch

        result.update(gpu=torch.cuda.get_device_name(0),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(0))
    dest = args.output / "selection.json"
    pending = dest.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(dest)
    print(f"{args.method}: selected {result['k']} of {len(train)} train IDs -> {dest}")


if __name__ == "__main__":
    main()
