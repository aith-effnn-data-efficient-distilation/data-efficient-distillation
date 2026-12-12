"""Summarize SST-2 selection composition from a train parquet file."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import pyarrow.parquet as pq


def input_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def summarize(rows, selection):
    by_id = {row["idx"]: row for row in rows}
    ids = list(by_id)
    selected = selection["selected_ids"]
    if (len(by_id) != len(rows) or len(selected) != selection["k"]
            or len(set(selected)) != selection["k"]):
        raise ValueError("Duplicate train or selected IDs, or incorrect budget")
    if not set(selected).issubset(by_id):
        raise ValueError("Selection contains IDs outside train")
    if selection["input_ids_sha256"] != input_hash(ids):
        raise ValueError("Train ID hash differs from the selection report")
    input_counts = dict(Counter(str(row["label"]) for row in rows))
    if input_counts != selection["input_label_counts"]:
        raise ValueError("Train labels differ from the selection report")
    counts = Counter(str(by_id[idx]["label"]) for idx in selected)
    if dict(counts) != selection["selected_label_counts"]:
        raise ValueError("Selected labels differ from the selection report")

    labels_by_text = defaultdict(set)
    for row in rows:
        labels_by_text[row["sentence"]].add(row["label"])

    def composition(sample):
        lengths = [len(row["sentence"].split()) for row in sample]
        return {
            "rows": len(sample),
            "label_counts": dict(Counter(str(row["label"]) for row in sample)),
            "words_median": median(lengths),
            "words_mean": mean(lengths),
            "at_most_3_words": sum(length <= 3 for length in lengths),
            "at_most_5_words": sum(length <= 5 for length in lengths),
            "distinct_texts": len({row["sentence"] for row in sample}),
            "rows_with_text_in_both_classes": sum(
                len(labels_by_text[row["sentence"]]) > 1 for row in sample
            ),
        }

    result = {"train": composition(rows), "selected": composition([by_id[idx] for idx in selected])}
    if selection["method"] == "random":
        result["matches_random_rule"] = selected == np.random.default_rng(selection["seed"]).choice(
            ids, size=selection["k"], replace=False
        ).tolist()
    if selection["method"] == "el2n":
        for label, values in selection["score_by_label"].items():
            if any(idx not in by_id or str(by_id[idx]["label"]) != label
                   for idx in values["top_ids"]):
                raise ValueError("Top-scoring IDs do not match their reported class")
        result["top_by_class"] = {
            label: [{"idx": idx, "label": by_id[idx]["label"], "sentence": by_id[idx]["sentence"]}
                    for idx in values["top_ids"]]
            for label, values in selection["score_by_label"].items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    args = parser.parse_args()
    rows = pq.read_table(args.train_parquet).to_pylist()
    selection = json.loads(args.selection.read_text())
    print(json.dumps(summarize(rows, selection), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
