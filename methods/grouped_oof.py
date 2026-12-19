"""Text-grouped, train-only two-fold Teacher. No validation data or proxy fit."""
from collections import defaultdict
import hashlib
import json
import math
import time

import numpy as np


def words(text):
    return tuple(text.lower().replace("-lrb-", "(").replace("-rrb-", ")").split())


def components(sentences, window, min_fragment, min_fraction):
    """Join duplicates, common windows and near-full contiguous subphrases."""
    if not (1 <= min_fragment <= window and 0 < min_fraction <= 1):
        raise ValueError("Invalid grouping parameters")
    parent = list(range(len(sentences)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    texts = {}
    windows = {}
    for i, sentence in enumerate(sentences):
        tokens = words(sentence)
        union(i, texts.setdefault(tokens, i))
        for start in range(len(tokens)-window+1):
            part = tokens[start:start+window]
            union(i, windows.setdefault(part, i))
    for tokens, i in texts.items():
        minimum = max(min_fragment, math.ceil(min_fraction * len(tokens)))
        # Longer shared substrings have already been handled by the window index.
        for size in range(minimum, min(window, len(tokens))):
            for start in range(len(tokens)-size+1):
                other = texts.get(tokens[start:start+size])
                if other is not None:
                    union(i, other)
    return np.array([find(i) for i in range(len(sentences))])


def make_folds(sentences, seed, grouping):
    groups = components(sentences, **grouping)
    members = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(members))
    blocks = list(members.values())
    folds = [[], []]
    for j in sorted(indices, key=lambda j: -len(blocks[j])):
        folds[int(len(folds[0]) > len(folds[1]))].extend(blocks[j])
    folds = [rng.permutation(f) for f in folds]
    if (not np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(groups)))
            or set(groups[folds[0]]) & set(groups[folds[1]])
            or abs(len(folds[0]) - len(folds[1])) > 1):
        raise ValueError("Incomplete, overlapping or unbalanced folds")
    return folds, groups

def fold_hash(folds):
    return hashlib.sha256(np.asarray(np.concatenate(folds), dtype="<i4").tobytes()).hexdigest()


def fit(cfg, model_path, train, section):
    """Same Teacher initialization, optimizer, step, epoch and prediction order as sst_series."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import kcenter as core

    n = len(train["idx"])
    if train["idx"] != list(range(n)) or cfg["teacher_epochs"] != 1:
        raise ValueError("Unexpected train order or Teacher protocol")
    seed = cfg["teacher_seed"]
    start = time.perf_counter()
    folds, groups = make_folds(train["sentence"], seed, cfg["grouping"])
    if n == cfg["expected_train_size"] and fold_hash(folds) != cfg["folds_sha256"]:
        raise ValueError("Unexpected full fold assignment")
    np.save(section/"folds.npy", np.concatenate(folds).astype("<i4"))
    y = np.array(train["label"])
    meta = dict(teacher_seed=seed, teacher_epochs=cfg["teacher_epochs"], grouping=cfg["grouping"],
                rows=n, components=len(set(groups)), largest=int(np.bincount(groups).max()),
                folds_sha256=fold_hash(folds), sizes=[len(f) for f in folds],
                positives=[int(y[f].sum()) for f in folds], grouping_s=time.perf_counter()-start)
    core.write_json(section/"teacher-provenance.json", meta)
    device = torch.device(cfg["device"])
    torch.set_num_threads(cfg["cpu_threads"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    started = core.boundary(device)
    logits = np.full((n, 2), np.nan, dtype="<f4")
    for i, held_out in enumerate(folds):
        core.reset_seed(seed+i, device)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float32,
            attn_implementation="sdpa", num_labels=2)
        model.to(device).train()
        optimizer = core.optimizer_for(cfg, model)
        tokens, labels = core.tokenize(train, folds[1-i], tokenizer, cfg["max_length"])
        for step, (batch, targets) in enumerate(core.loader(
                tokens, labels, tokenizer, cfg["batch_size"], seed+i, shuffle=True)):
            core.train_step(model, optimizer, batch, targets, device)
            if step % 500 == 0:
                print("grouped teacher", i, step, flush=True)
        model.eval()
        tokens, _ = core.tokenize(train, held_out, tokenizer, cfg["max_length"])
        with torch.inference_mode():
            for batch, positions in core.loader(tokens, held_out.tolist(), tokenizer,
                                                cfg["batch_size"], seed, shuffle=False):
                logits[positions.numpy()] = model(**batch.to(device)).logits.cpu().numpy()
        del model, optimizer
    if not np.isfinite(logits).all():
        raise ValueError("Incomplete Teacher predictions")
    meta.update(teacher_s=core.boundary(device)-started,
                teacher_binary_sha256=hashlib.sha256(logits.tobytes()).hexdigest())
    np.save(section/"teacher.npy", logits)
    core.write_json(section/"teacher-provenance.json", meta)


def load_teacher(section):
    meta = json.loads((section/"teacher-provenance.json").read_text())
    logits = np.load(section/"teacher.npy", allow_pickle=False)
    if (logits.shape != (meta["rows"], 2) or not np.isfinite(logits).all()
            or hashlib.sha256(logits.tobytes()).hexdigest() != meta["teacher_binary_sha256"]):
        raise ValueError("Invalid grouped Teacher cache")
    return logits.tolist()
