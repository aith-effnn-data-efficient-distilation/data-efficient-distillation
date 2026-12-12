"""Class-matched random removal control for a saved EL2N hybrid."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from methods.el2n.run import DEFAULT_CONFIG, input_ids_sha256, subset_size


def control_ids(train_ids, labels, ranked, hybrid, seed):
    train_ids, labels, ranked, hybrid = map(list, (train_ids, labels, ranked, hybrid))
    if len(train_ids) != len(labels) or len(set(train_ids)) != len(train_ids):
        raise ValueError("Invalid train IDs or labels")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Expected binary labels")
    universe, original, target = set(train_ids), set(ranked), set(hybrid)
    if (not ranked or len(original) != len(ranked) or len(target) != len(hybrid)
            or len(ranked) != len(hybrid) or not original <= universe or not target <= universe):
        raise ValueError("Selections must contain equal numbers of unique train IDs")
    removed = [idx for idx in ranked if idx not in target]
    added = [idx for idx in hybrid if idx not in original]
    n = len(removed)
    if not n or n >= len(ranked) or removed != ranked[:n] or len(added) != n:
        raise ValueError("Hybrid must replace the highest-ranked EL2N examples")
    by_id = dict(zip(train_ids, labels))
    counts = Counter(by_id[idx] for idx in removed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2026]))
    selected_for_removal = set()
    for label in (0, 1):
        candidates = [idx for idx in ranked if by_id[idx] == label]
        selected_for_removal.update(rng.choice(candidates, size=counts[label], replace=False).tolist())
    control = [idx for idx in ranked if idx not in selected_for_removal] + added
    return control, [idx for idx in ranked if idx in selected_for_removal], added


def make_control(train, original, hybrid, seed, original_hash, hybrid_hash, config):
    start = perf_counter()
    ids, labels = list(train["idx"]), list(train["label"])
    expected = {"seed": seed, "split": "train", "train_size": len(ids),
                "k": subset_size(len(ids), config["fraction"]), "fraction": config["fraction"],
                "input_ids_sha256": input_ids_sha256(ids), "limit": None, "cohort_seed": None}
    for report, method in ((original, "el2n"), (hybrid, "el2n-trimmed-random")):
        if report.get("method") != method or any(report.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Invalid {method} report")
        if any(report["config"].get(k) != config[k] for k in ("dataset", "subset", "dataset_revision")):
            raise ValueError("Dataset revision mismatch")
        if len(report["selected_ids"]) != expected["k"]:
            raise ValueError("Invalid selection budget")
    if hybrid.get("reference_sha256") != original_hash:
        raise ValueError("Hybrid does not reference the given EL2N report")
    selected, removed, added = control_ids(ids, labels, original["selected_ids"], hybrid["selected_ids"], seed)
    if hybrid.get("removed_count") != len(removed):
        raise ValueError("Hybrid removed count mismatch")
    by_id = dict(zip(ids, labels))
    counts = {str(label): sum(by_id[idx] == label for idx in selected) for label in (0, 1)}
    if counts != {str(k): v for k, v in hybrid["selected_label_counts"].items()}:
        raise ValueError("Class counts differ from hybrid")
    return {**expected, "method": "el2n-random-removal-control", "config": config,
            "selected_ids": selected, "selected_label_counts": counts,
            "input_label_counts": dict(Counter(labels)), "removed_ids": removed, "added_ids": added,
            "removed_count": len(removed), "removed_fraction": hybrid["removed_fraction"],
            "removal_rng_seed_sequence": [seed, 2026], "original_sha256": original_hash,
            "hybrid_sha256": hybrid_hash, "reference_score_s": original["score_s"],
            "score_s": 0.0, "select_s": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--el2n", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_from_disk

    original_bytes, hybrid_bytes = args.el2n.read_bytes(), args.hybrid.read_bytes()
    report = make_control(load_from_disk(str(args.train)), json.loads(original_bytes),
                          json.loads(hybrid_bytes), args.seed, sha256(original_bytes).hexdigest(),
                          sha256(hybrid_bytes).hexdigest(), json.loads(DEFAULT_CONFIG.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
