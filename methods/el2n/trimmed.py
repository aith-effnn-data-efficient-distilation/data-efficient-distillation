"""Replace the highest-ranked EL2N examples with random train examples."""

from decimal import Decimal
from time import perf_counter

import numpy as np


def trimmed_random(train_ids, ranked_ids, seed, fraction):
    """Drop a fraction of the selected EL2N set and fill from outside that set."""
    fraction = Decimal(str(fraction))
    if not fraction.is_finite() or not 0 < fraction < 1:
        raise ValueError("The removed fraction must be between 0 and 1")
    train_ids, ranked_ids = list(train_ids), list(ranked_ids)
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Train IDs must be unique")
    selected = set(ranked_ids)
    if not ranked_ids or len(selected) != len(ranked_ids) or not selected.issubset(train_ids):
        raise ValueError("EL2N IDs must be unique train IDs")
    removed = int(len(ranked_ids) * fraction)
    if not 0 < removed < len(ranked_ids):
        raise ValueError("The fraction must remove at least one and retain at least one example")
    candidates = [idx for idx in train_ids if idx not in selected]
    if removed > len(candidates):
        raise ValueError("Not enough train examples outside the EL2N selection")
    replacement = np.random.default_rng(seed).choice(candidates, size=removed, replace=False).tolist()
    return ranked_ids[removed:] + replacement


def make_selection(train, reference, seed, fraction, reference_sha256):
    start = perf_counter()
    ids = list(train["idx"])
    selected = trimmed_random(ids, reference["selected_ids"], seed, fraction)
    labels = dict(zip(ids, train["label"]))
    counts = {str(label): sum(labels[idx] == label for idx in selected) for label in (0, 1)}
    return {
        **{key: reference[key] for key in ("split", "train_size", "k", "fraction",
                                           "input_ids_sha256", "input_label_counts", "config",
                                           "limit", "cohort_seed")},
        "method": "el2n-trimmed-random", "seed": seed, "selected_ids": selected,
        "selected_label_counts": counts, "removed_fraction": float(fraction),
        "removed_count": int(len(reference["selected_ids"]) * Decimal(str(fraction))),
        "reference_sha256": reference_sha256, "reference_score_s": reference["score_s"],
        "score_s": 0.0, "select_s": perf_counter() - start,
    }
