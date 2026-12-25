"""Collect labelled phrases of SST test sentences that never occur in GLUE SST-2 train."""
import argparse
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from .build_sst_test import normalize

OUT = Path("results/fragment-eval/fragments.json")


def phrases(tree):
    """Return (score, text) for every constituent. The whole sentence comes last."""
    stack, found = [], []
    tokens = iter(re.findall(r"[()]|[^\s()]+", tree))
    for token in tokens:
        if token == "(":
            stack.append((int(next(tokens)), []))
        elif token == ")":
            score, words = stack.pop()
            found.append((score, glue_style(" ".join(words))))
            if stack:
                stack[-1][1].extend(words)
        else:
            stack[-1][1].append(token)
    if stack:
        raise ValueError("Unbalanced tree")
    return found


def glue_style(text):
    """GLUE lowercases the treebank text and undoes its escapes."""
    return text.lower().replace("-lrb-", "(").replace("-rrb-", ")").replace("\\/", "/")


def binary(score):
    return None if score == 2 else int(score > 2)


def known_labels(trees):
    known = {}
    for tree in trees:
        for score, text in phrases(tree):
            known.setdefault(normalize(text), set()).add(binary(score))
    return known


def collect(trees, seen):
    """Keep each new non-neutral phrase once. Whole sentences are excluded.

    Unlike GLUE train, phrases of neutral sentences stay in. docs/fragments.md reports the result without them.
    """
    parsed = [phrases(tree) for tree in trees]
    whole = {normalize(sentence[-1][1]) for sentence in parsed}
    rows = {}
    for group, sentence in enumerate(parsed):
        for score, text in sentence[:-1]:
            key, label = normalize(text), binary(score)
            if label is None or key in whole or key in seen:
                continue
            if rows.setdefault(key, dict(sentence=text, label=label, group=group))["label"] != label:
                raise ValueError(f"Conflicting labels: {text}")
    return [dict(idx=i, **row) for i, row in enumerate(rows.values())]


def verify_train(train, known):
    """Check coverage and unambiguous agreement separately, ignoring row order."""
    glue = {}
    for text, label in zip(train["sentence"], train["label"], strict=True):
        glue.setdefault(normalize(text), set()).add(label)
    matched = glue.keys() & known.keys()
    agreed = sum(len(glue[k]) == 1 and known[k] - {None} == glue[k] for k in matched)
    print(f"GLUE train: {len(matched)} of {len(glue)} texts found in the trees, {agreed} labels agree")
    if not matched or len(matched) < .99 * len(glue):
        raise ValueError("The trees cover too few GLUE train texts")
    if agreed < .999 * len(matched):
        raise ValueError("The trees do not reproduce the GLUE labels")
    return set(glue) | set(known)


def main(args):
    def trees(split):
        return pq.read_table(args.data / f"ptb-{split}.parquet")["ptb_tree"].to_pylist()

    train = pq.read_table(args.data / "train.parquet").to_pydict()
    known = known_labels(trees("train"))
    seen = verify_train(train, known)
    rows = collect(trees("test"), seen)
    print(f"{len(rows)} fragments of {len({row['group'] for row in rows})} test sentences")
    args.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    main(p.parse_args())
