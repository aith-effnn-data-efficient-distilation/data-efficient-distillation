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


def crossfit(cfg, model_path, train):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = torch.device(cfg["device"])
    torch.set_num_threads(cfg["cpu_threads"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    n = len(train["idx"])
    seed = cfg["teacher_seed"]
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    result = {"folds": folds[0].tolist()}
    for key in ("teacher", "proxy"):
        start = core.boundary(device)
        logits = np.full((n, 2), np.nan)
        for i, test in enumerate(folds):
            core.reset_seed(seed+i, device)
            model = (core.load_student(cfg, model_path) if key == "proxy" else
                     AutoModelForSequenceClassification.from_pretrained(
                         model_path, local_files_only=True, dtype=torch.float32,
                         attn_implementation="sdpa", num_labels=2))
            model.to(device).train()
            optimizer = core.optimizer_for(cfg, model)
            tokens, labels = core.tokenize(train, folds[1-i], tokenizer, cfg["max_length"])
            for step, (batch, targets) in enumerate(core.loader(
                    tokens, labels, tokenizer, cfg["batch_size"], seed+i, shuffle=True)):
                core.train_step(model, optimizer, batch, targets, device)
                if step % 500 == 0:
                    print(key, i, step, flush=True)
            model.eval()
            tokens, _ = core.tokenize(train, test, tokenizer, cfg["max_length"])
            with torch.inference_mode():
                for batch, positions in core.loader(tokens, test.tolist(), tokenizer,
                                                    cfg["batch_size"], seed, shuffle=False):
                    logits[positions.numpy()] = model(**batch.to(device)).logits.cpu().numpy()
            del model, optimizer
        if not np.isfinite(logits).all():
            raise ValueError("Incomplete cross-fitting")
        result[key] = logits.tolist()
        result[key+"_s"] = core.boundary(device)-start
    return result


def finalists(folder, cfg):
    candidates = []
    for group, methods in GROUPS.items():
        paths = list(folder.rglob(f"pilot-{group}.json"))
        if len(paths) != 1:
            raise ValueError(f"Attach exactly one output for {group}, found {len(paths)}")
        pilot = read(paths[0])
        if pilot["study"] != cfg["study"] or pilot["group"] != group:
            raise ValueError("Incompatible pilot")
        scores = pilot["accuracy"]
        for method in methods:
            if method.startswith("random"):
                continue
            control = "random-kd" if method.endswith("-kd") else "random"
            delta = np.mean([scores[str(seed)][method]-scores[str(seed)][control] for seed in (42,43,44)])
            candidates.append((float(delta), method))
    ranking = sorted(candidates, reverse=True)
    arms = ["random"] + [name for _, name in ranking[:2]]
    if any(name.endswith("-kd") for name in arms):
        arms.append("random-kd")
    return arms, ranking


def main():
    config, output, saved_path = map(Path, sys.argv[1:4])
    cfg = read(config)
    group = cfg["group"]
    signals = output / "signals.json"
    if len(sys.argv) == 4:
        if group == "confirm":
            folder = Path("/kaggle/input")
            arms, ranking = finalists(folder, cfg)
            core.write_json(output / "ranking.json", ranking)
            if set(arms).intersection(GROUPS["signals"][1:]):
                core.write_json(signals, read(next(folder.rglob("pilot-signals.json")))["signals"])
        else:
            arms = GROUPS[group]
        def schedule(cfg):
            runs = [("smoke", cfg["seeds"][0], arms)]
            if cfg["phase"] == "full":
                for i, seed in enumerate(cfg["seeds"]):
                    j = i % len(arms)
                    runs.append(("full", seed, arms[j:]+arms[:j]))
            return runs

        def prepare(phase, model, train, val, section):
            if group == "signals" or (phase == "smoke" and signals.exists()):
                rows = core.read_split(train, cfg["expected_train_size"],
                                       cfg["smoke_train_size"] if phase == "smoke" else None)
                core.write_json(section / "signals.json", crossfit(cfg, model, rows))

        training.run_study(config, cfg, output, saved_path, entry_path=__file__, schedule_for=schedule,
                           prepare_phase=prepare, prepare_stage="preparation", supervision="per_arm")
        if group != "confirm" and cfg["phase"] == "full":
            accuracy = {str(seed): {m: read(output / "full" / f"{seed}-{m}.json")
                                    ["checkpoints"]["3"]["accuracy"] for m in arms} for seed in cfg["seeds"]}
            pilot = dict(study=cfg["study"], group=group, accuracy=accuracy)
            if group == "signals":
                pilot["signals"] = read(output / "full/signals.json")
            core.write_json(output / f"pilot-{group}.json", pilot)
        return
    phase, seed, method, model, train, val = sys.argv[4:]
    section = output / phase
    data = json.loads(zlib.decompress(base64.b64decode(saved_path.with_name("features.txt").read_bytes())))
    if method in GROUPS["signals"][1:]:
        data.update(read(signals if phase == "full" and group == "confirm" else section / "signals.json"))
    options = {}
    if method.endswith("-kd"):
        options.update(training_targets=lambda ids, labels: [[y, *data["teacher"][i]] for i,y in zip(ids, labels)],
                       optimization_step=partial(kd.distillation_step, temperature=cfg["temperature"],
                                                 weight=cfg["distillation_weight"]))
    saved = training.read_saved(saved_path, cfg) if phase == "full" else {}
    training.run_arm(cfg, phase, int(seed), method, model, train, val, saved, section,
                     selector=partial(select, data=data), **options)


if __name__ == "__main__":
    main()
