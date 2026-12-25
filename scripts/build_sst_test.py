"""Attach public SetFit labels to the unlabelled GLUE SST-2 test rows."""
import argparse
import difflib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

OUT = Path("results/test-eval/test.json")


def normalize(text):
    return " ".join(text.lower().replace("-lrb-", "(").replace("-rrb-", ")").split())


def key(text):
    return re.sub(r"[^a-z0-9]", "", normalize(text))


def similarity(a, b):
    return difflib.SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def attach(sentences, source, threshold=0.95):
    """Match one to one by letters and digits, then resolve spelling variants such as humor/humour."""
    pool = {}
    for row in source:
        pool.setdefault(key(row["text"]), []).append(row)
    labels, missing = [None] * len(sentences), []
    for i, text in enumerate(sentences):
        rows = pool.get(key(text))
        if not rows:
            missing.append(i)
            continue
        if len({row["label"] for row in rows}) != 1:
            raise ValueError(f"Ambiguous label: {text}")
        labels[i] = rows.pop()["label"]
    left = [row for rows in pool.values() for row in rows]
    for i in missing:
        best = max(left, key=lambda row: similarity(row["text"], sentences[i]), default=None)
        if best is None or similarity(best["text"], sentences[i]) < threshold:
            raise ValueError(f"No label found: {sentences[i]}")
        left.remove(best)
        labels[i] = best["label"]
    return labels


def main(args):
    def glue(split):
        return pq.read_table(args.data / f"{split}.parquet").to_pydict()

    def setfit(split):
        lines = (args.data / f"setfit-{split}.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    validation, test = glue("validation"), glue("test")
    if attach(validation["sentence"], setfit("dev")) != validation["label"]:
        raise ValueError("The matching does not reproduce the known validation labels")
    seen = {normalize(text) for text in glue("train")["sentence"]}
    rows = [dict(idx=i, sentence=text, label=label) for i, text, label in
            zip(test["idx"], test["sentence"], attach(test["sentence"], setfit("test")))
            if normalize(text) not in seen]
    print(f"{len(rows)} of {len(test['idx'])} test rows, the rest occur verbatim in train")
    args.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    main(p.parse_args())
