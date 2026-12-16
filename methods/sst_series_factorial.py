"""Paired SST-2 studies with a shared, train-only selection protocol."""
import base64
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import ccs
import distillation_random as kd
import kcenter as core
import selection_followup as training

GROUPS = {
    "sentences": ["random", "sentence", "longest", "matched", "sentence-random"],
    "hybrids": ["random", "ccs", "ccs25", "ccs50", "ccs75", "sentence-ccs"],
    "signals": ["random", "random-kd", "disagreement", "disagreement-kd", "rho"],
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def select(train, cfg, seed, method, budget, saved, model_path, device, *, data):
    n = len(train["idx"])
    if train["idx"] != list(range(n)) or train["label"] != data["labels"][:n]:
        raise ValueError("Train order or labels changed")
    lengths = np.array(data["lengths"][:n])
    full = np.array([i for i in data["full"] if i < n])
    rng = np.random.default_rng(seed)
    name = method.removesuffix("-kd")
    if name == "random":
        ids = training.select_ids(train, cfg, seed, name, budget, saved)
    elif name == "longest":
        order = rng.permutation(n)
        ids = order[np.argsort(-lengths[order], kind="stable")[:budget]].tolist()
    elif name in ("sentence", "matched", "sentence-random", "sentence-ccs"):
        count = budget if name in ("sentence", "matched") else budget // 2
        ids = rng.choice(full, count, replace=False).tolist()
        if name == "matched":
            bins = 2 * lengths + train["label"]
            ids = [idx for key, size in Counter(bins[ids]).items()
                   for idx in rng.choice(np.flatnonzero(bins == key), size, replace=False).tolist()]
        elif count < budget:
            rest = np.setdiff1d(np.arange(n), ids)
            if name == "sentence-random":
                ids.extend(rng.choice(rest, budget-count, replace=False).tolist())
            else:
                positions, _ = ccs.select_positions(np.array(data["scores"])[rest], budget-count,
                                                    seed, 0.1, 10)
                ids.extend(rest[positions].tolist())
    elif name.startswith("ccs"):
        count = round(budget * int(name[3:] or 100) / 100)
        ids, _ = ccs.select_positions(data["scores"][:n], count, seed, 0.1, 10)
        if count < budget:
            rest = np.setdiff1d(np.arange(n), ids)
            ids.extend(np.random.default_rng([seed, 1]).choice(rest, budget-count, replace=False).tolist())
    elif name in ("disagreement", "rho"):
        teacher, proxy = (np.array(data[key], dtype=float) for key in ("teacher", "proxy"))
        gold = np.array(train["label"])
        def log_probs(x):
            return x - np.logaddexp(x[:, 0], x[:, 1])[:, None]
        t, p = log_probs(teacher), log_probs(proxy)
        if name == "disagreement":
            scores = (np.exp(t) * (t-p)).sum(axis=1)
            scores[t.argmax(axis=1) != gold] = -np.inf
        else:
            scores = (t-p)[np.arange(n), gold]
        if np.isfinite(scores).sum() < budget:
            raise ValueError("Insufficient eligible examples")
        ids = np.argsort(-scores, kind="stable")[:budget].tolist()
    else:
        raise ValueError(method)
    return ids, dict(full_sentences=int(np.isin(ids, full).sum()),
                     nonpad_tokens=int(lengths[ids].sum()), supervision="kd" if method.endswith("-kd") else "gold"), None


def cached_teacher(saved_path, cfg):
    import hashlib
    meta = read(saved_path.with_name("teacher-provenance.json"))
    for key in ("study", "dataset_revision", "model_revision", "teacher_seed", "teacher_epochs"):
        if meta[key] != cfg[key]:
            raise ValueError(f"Cached teacher disagrees with {key}")
    binary = zlib.decompress(base64.b64decode(saved_path.with_name("teacher-logits.txt").read_bytes()))
    if hashlib.sha256(binary).hexdigest() != meta["teacher_binary_sha256"]:
        raise ValueError("Cached teacher binary checksum mismatch")
    if len(binary) != cfg["expected_train_size"] * 2 * 4:
        raise ValueError("Cached teacher binary length mismatch")
    logits = np.frombuffer(binary, dtype="<f4").reshape(-1, 2).tolist()
    raw = json.dumps(logits, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != meta["teacher_logits_sha256"]:
        raise ValueError("Cached teacher logits checksum mismatch")
    if hashlib.sha256(saved_path.with_name("features.txt").read_bytes()).hexdigest() != meta["features_sha256"]:
        raise ValueError("Feature cache checksum mismatch")
    arr = np.asarray(logits, dtype=float)
    if arr.shape != (cfg["expected_train_size"], 2) or not np.isfinite(arr).all():
        raise ValueError("Invalid cached teacher logits")
    return logits, meta


def main():
    config, output, saved_path = map(Path, sys.argv[1:4])
    cfg = read(config)
    arms = ["random", "sentence", "random-kd", "sentence-kd"]
    if cfg["group"] != "sentence-kd":
        raise ValueError("Wrong experiment group")
    if len(sys.argv) == 4:
        _, meta = cached_teacher(saved_path, cfg)
        core.write_json(output / "teacher-provenance.json", meta)
        def schedule(cfg):
            runs = [("smoke", cfg["seeds"][0], arms)]
            if cfg["phase"] == "full":
                for i, seed in enumerate(cfg["seeds"]):
                    j = i % len(arms)
                    runs.append(("full", seed, arms[j:]+arms[:j]))
            return runs
        training.run_study(config, cfg, output, saved_path, entry_path=__file__, schedule_for=schedule,
                           supervision="per_arm")
        summary = []
        for phase, seed, _ in schedule(cfg):
            results = {m: read(output / phase / f"{seed}-{m}.json") for m in arms}
            for m in ("random", "sentence"):
                if results[m]["selected_ids"] != results[m+"-kd"]["selected_ids"]:
                    raise ValueError(f"Unpaired KD selection: {phase}/{seed}/{m}")
            for epoch in results["random"]["checkpoints"]:
                acc = {m: results[m]["checkpoints"][epoch]["accuracy"] for m in arms}
                summary.append(dict(phase=phase, seed=seed, epoch=int(epoch), accuracy=acc,
                    sentence_vs_random=acc["sentence"]-acc["random"],
                    kd_on_random=acc["random-kd"]-acc["random"],
                    kd_on_sentence=acc["sentence-kd"]-acc["sentence"],
                    sentence_kd_vs_random_kd=acc["sentence-kd"]-acc["random-kd"],
                    sentence_kd_vs_random=acc["sentence-kd"]-acc["random"],
                    interaction=(acc["sentence-kd"]-acc["sentence"])-(acc["random-kd"]-acc["random"])))
        core.write_json(output / "factorial-summary.json", summary)
        return
    phase, seed, method, model, train, val = sys.argv[4:]
    section = output / phase
    data = json.loads(zlib.decompress(base64.b64decode(saved_path.with_name("features.txt").read_bytes())))
    options = {}
    if method.endswith("-kd"):
        data["teacher"], _ = cached_teacher(saved_path, cfg)
        options.update(training_targets=lambda ids, labels: [[y, *data["teacher"][i]] for i,y in zip(ids, labels)],
                       optimization_step=partial(kd.distillation_step, temperature=cfg["temperature"],
                                                 weight=cfg["distillation_weight"]))
    saved = training.read_saved(saved_path, cfg) if phase == "full" else {}
    training.run_arm(cfg, phase, int(seed), method, model, train, val, saved, section,
                     selector=partial(select, data=data), **options)


if __name__ == "__main__":
    main()
