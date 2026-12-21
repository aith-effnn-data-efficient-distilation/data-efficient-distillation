"""Subset diagnostics shared by all protocols. All distances use the same train."""
import base64
import csv
import json
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, gammaln

from .report_encode import MODEL, REV, load_split, sha


def nearest(x, ids, block=2048):
    """Exact cosine distances to a selection and within it, masking self by ID."""
    ids = np.asarray(ids)
    index = torch.as_tensor(ids, device=x.device, dtype=torch.long)
    centers = x.index_select(0, index)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Need at least two distinct IDs")
    coverage, internal = [], []
    for start in range(0, len(x), block):
        stop = min(start + block, len(x))
        similarities = x[start:stop] @ centers.T
        col = np.flatnonzero((ids >= start) & (ids < stop))
        row = ids[col] - start
        if len(col):
            similarities[row, col] = 1.
        coverage.append(similarities.amax(dim=1))
        if len(col):
            similarities[row, col] = -torch.inf
            internal.append(similarities.amax(dim=1)[row])
    return tuple((1 - torch.cat(v)).clamp_min(0).cpu().numpy() for v in (coverage, internal))


def check_nearest(device):
    x = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [-1., 0.], [.6, .8]], device=device)
    ids = [3, 0, 2]
    a, b = nearest(x, ids, block=2)
    np.testing.assert_allclose(a, [0, 1, 0, 0, .4], atol=1e-6)
    np.testing.assert_allclose(sorted(b), [0, 0, 2], atol=1e-6)


def lexicon(counts, draws=10000):
    """Expected number of different words in draws tokens without replacement."""
    n = sum(counts.values())
    if n < draws:
        raise ValueError("Lexical budget exceeds token count")
    k = np.array(list(counts.values()))
    log_miss = (gammaln(n-k+1) - gammaln(n-k-draws+1)
                - gammaln(n+1) + gammaln(n-draws+1))
    return float((-np.expm1(np.minimum(log_miss, 0))).sum())


class Features:
    def __init__(self, data, matrix, device):
        check_nearest(device)
        train = load_split(data, "train")
        self.info = json.loads(matrix.with_suffix(".json").read_text())
        if (self.info["train_sha256"] != sha(data / "train.parquet")
                or self.info["npy_sha256"] != sha(matrix)
                or (self.info["model"], self.info["revision"]) != (MODEL, REV)):
            raise ValueError("Wrong embedding cache")
        x = np.load(matrix)
        if x.shape != (len(train["idx"]), 384):
            raise ValueError("Wrong shape")
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        self.x = torch.from_numpy(x).to(device)
        self.text = train["sentence"]
        self.words = [re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower()) for s in self.text]
        folder = Path("results/sst-series/inputs")
        meta = json.loads((folder / "provenance.json").read_text())

        def decode(name):
            path = folder / name
            if sha(path) != meta[name]["sha256"]:
                raise ValueError(name)
            return zlib.decompress(base64.b64decode(path.read_bytes()))

        base = json.loads(decode("features.txt"))
        np.testing.assert_array_equal(base["labels"], train["label"])
        logits = np.frombuffer(decode("teacher-logits.txt"), dtype="<f4").reshape(-1, 2)
        with open("results/forgetting-score/seed-42/scores.csv") as f:
            trace = list(csv.DictReader(f))
        np.testing.assert_array_equal([int(r["idx"]) for r in trace], train["idx"])
        self.values = dict(positive=np.array(base["labels"]), length=np.array(base["lengths"]),
                           full=np.isin(train["idx"], base["full"]),
                           mismatch=logits.argmax(1) != train["label"],
                           margin=np.abs(2 * expit(logits[:, 1] - logits[:, 0]) - 1),
                           forgotten=np.array([int(r["events"]) > 0 for r in trace]),
                           never=np.array([int(r["ever_learned"]) == 0 for r in trace]))

    def measure(self, ids):
        ids = np.sort(ids)
        cover, inside = nearest(self.x, ids)
        words = Counter(w for i in ids for w in self.words[i])
        return dict(**{k: float(v[ids].mean(dtype=float)) for k, v in self.values.items()},
                    duplicates=1 - len({self.text[i] for i in ids}) / len(ids),
                    vocabulary=lexicon(words), coverage=float(cover.mean(dtype=float)),
                    p95=float(np.quantile(cover, .95)), internal=float(inside.mean(dtype=float)))
