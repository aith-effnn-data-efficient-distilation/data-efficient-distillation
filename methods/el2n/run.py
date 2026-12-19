"""Prepare a selection artifact. Run from the repository root with -m."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from methods.el2n.scoring import score_train, top_ids


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/el2n/config.json"


def cohort_positions(size, limit, cohort_seed):
    if limit is None:
        if cohort_seed is not None:
            raise ValueError("--cohort-seed requires --limit")
        return None
    if not 0 < limit <= size:
        raise ValueError("--limit must be between 1 and the train size")
    if cohort_seed is None:
        return range(limit)
    positions = np.random.default_rng(cohort_seed).choice(size, size=limit, replace=False)
    return np.sort(positions).tolist()


def score_diagnostics(ids, labels, scores):
    by_label = {label: [] for label in sorted(set(labels.values()))}
    for idx in ids:
        by_label[labels[idx]].append(idx)
    return {
        label: {
            "median": float(np.median([scores[idx] for idx in members])),
            "p90": float(np.percentile([scores[idx] for idx in members], 90)),
            "top_ids": top_ids(members, {idx: scores[idx] for idx in members}, 10),
        }
        for label, members in by_label.items()
    }


def source_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=DEFAULT_CONFIG.parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_sha256():
    paths = (ROOT / "scripts/el2n/pilot.sh", *(Path(__file__).with_name(name)
             for name in ("run.py", "scoring.py", "series.py")))
    checksums = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    return hashlib.sha256("".join(checksums).encode()).hexdigest()


def subset_size(size, fraction):
    fraction = Decimal(str(fraction))
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    k = int(size * fraction)
    if k == 0:
        raise ValueError("Too few train rows for this fraction")
    return k


def input_ids_sha256(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def validate_proxy_seeds(seeds):
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(seed) is not int or not 0 <= seed <= np.iinfo(np.uint32).max for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("An EL2N ensemble requires at least two distinct unsigned 32-bit proxy seeds")


def score_ensemble(train, ids, config, device, timings):
    seeds = config["proxy_seeds"]
    validate_proxy_seeds(seeds)
    expected_ids = set(ids)
    total = np.zeros(len(ids))
    runs = []
    for seed in seeds:
        timing = {}
        scores = score_train(train, config, seed, device=device, timings=timing)
        if scores.keys() != expected_ids or not all(np.isfinite(score) for score in scores.values()):
            raise ValueError(f"Invalid EL2N scores for proxy seed {seed}")
        total += np.fromiter((scores[idx] for idx in ids), dtype=float, count=len(ids))
        runs.append({"seed": seed, **timing})
        for stage, elapsed in timing.items():
            timings[stage] = timings.get(stage, 0) + elapsed
    return dict(zip(ids, total / len(seeds))), runs


def select(train, method, config, seed, *, device="cuda:0", matched_counts=None):
    ids = list(train["idx"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate idx in train")
    k = subset_size(len(ids), config["fraction"])
    timings = {}
    start = perf_counter()
    if method == "el2n":
        proxy = config["el2n"]
        proxy_runs = None
        if "proxy_seeds" in proxy:
            scores, proxy_runs = score_ensemble(train, ids, proxy, device, timings)
        else:
            scores = score_train(train, proxy, seed, device=device, timings=timings)
        scored = perf_counter()
        selected = top_ids(ids, scores, k)
    elif method == "random":
        scored = start
        selected = np.random.default_rng(seed).choice(ids, size=k, replace=False).tolist()
    elif method == "matched-random":
        if matched_counts is None or sum(matched_counts.values()) != k:
            raise ValueError("Matched class counts must sum to the selection budget")
        scored = start
        rng = np.random.default_rng(seed)
        train_ids = np.asarray(ids)
        labels = np.asarray(train["label"])
        selected = []
        for label, count in sorted(matched_counts.items()):
            selected.extend(rng.choice(train_ids[labels == label], size=count, replace=False).tolist())
    else:
        raise ValueError(f"Unknown method: {method}")
    finished = perf_counter()
    if len(selected) != k or len(set(selected)) != k or not set(selected).issubset(ids):
        raise ValueError("Selection must contain k distinct train IDs")
    labels = dict(zip(ids, train["label"]))
    report = {
        "method": method, "seed": seed, "split": "train", "train_size": len(ids), "k": k,
        "fraction": config["fraction"], "selected_ids": selected,
        "selected_label_counts": dict(Counter(labels[idx] for idx in selected)),
        "input_label_counts": dict(Counter(labels.values())),
        "input_ids_sha256": input_ids_sha256(ids),
        "score_s": scored - start, "select_s": finished - scored,
    }
    if method == "el2n":
        report.update(score_timing=timings, score_by_label=score_diagnostics(ids, labels, scores))
        if proxy_runs is not None:
            report["proxy_runs"] = proxy_runs
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--method", required=True, choices=["random", "el2n"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--limit", type=int, help="Use N train rows for a pilot (prefix by default)")
    parser.add_argument("--cohort-seed", type=int, help="Sample --limit train rows instead of taking a prefix")
    parser.add_argument("--batch-size", type=int, help="Override the EL2N batch size")
    parser.add_argument("--cached-train", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    args = parser.parse_args()
    if args.cohort_seed is not None and (args.limit is None or args.cohort_seed < 0):
        parser.error("--cohort-seed must be non-negative and requires --limit")
    config = json.loads(args.config.read_text())
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        config["el2n"]["batch_size"] = args.batch_size

    from datasets import load_dataset, load_from_disk

    if args.cached_train is None:
        train = load_dataset(config["dataset"], config["subset"], revision=config["dataset_revision"],
                             split="train")
    else:
        train = load_from_disk(str(args.cached_train))
    try:
        positions = cohort_positions(len(train), args.limit, args.cohort_seed)
    except ValueError as error:
        parser.error(str(error))
    if positions is not None:
        train = train.select(positions)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.method == "el2n":
        import torch

        try:
            result = select(train, args.method, config, args.seed)
        except torch.cuda.OutOfMemoryError as error:
            parser.exit(75, f"CUDA out of memory: {error}\n")
        result.update(gpu=torch.cuda.get_device_name(0),
                      gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(0))
    else:
        result = select(train, args.method, config, args.seed)
    result.update(config=config, limit=args.limit, cohort_seed=args.cohort_seed,
                  source_commit=source_commit(), source_sha256=source_sha256())
    dest = args.output / "selection.json"
    pending = dest.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(dest)
    print(f"{args.method}: selected {result['k']} of {len(train)} train IDs -> {dest}")


if __name__ == "__main__":
    main()
