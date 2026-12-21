"""Coverage-centric coreset selection and component controls for SST-2."""

import json
import math
from pathlib import Path
import subprocess
import sys
from functools import partial

if __package__:
    from . import selection_followup as training
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import selection_followup as training

from kcenter import boundary, loader, load_student, optimizer_for, read_split, reset_seed, tokenize, write_json


def select_positions(scores, budget, seed, cutoff, strata):
    """Drop the hardest tail, then apply Algorithm 1 to equal-width score strata."""
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or not 1 <= budget <= len(scores)
            or not 0 <= cutoff < 1 or strata < 1):
        raise ValueError("Invalid scores, budget, cutoff, or stratum count")
    drop = math.floor(len(scores) * cutoff)
    rng = np.random.default_rng(seed)
    # Shuffle before stable sorting so a tied cutoff cannot favor original row order.
    order = rng.permutation(len(scores))
    order = order[np.argsort(-scores[order], kind="stable")]
    pool = np.sort(order[drop:])
    if budget > len(pool):
        raise ValueError("Too few candidates after the hard cutoff")
    low, high = scores[pool].min(), scores[pool].max()
    boundaries = np.linspace(low, high, strata + 1)[1:-1] if low < high else []
    membership = np.searchsorted(boundaries, scores[pool], side="right")
    groups = [pool[membership == i] for i in range(len(boundaries) + 1)]
    sizes = [len(g) for g in groups]
    counts = [0] * len(groups)
    available = sorted((i for i in range(len(groups)) if sizes[i]), key=lambda i: (sizes[i], i))
    selected = []
    for remaining, i in zip(range(len(available), 0, -1), available, strict=True):
        take = min(sizes[i], (budget - len(selected)) // remaining)
        counts[i] = take
        selected.extend(rng.choice(groups[i], take, replace=False).tolist())
    return selected, {"removed": drop, "stratum_sizes": sizes, "stratum_quotas": counts,
                      "score_boundaries": list(boundaries)}


def score_train(cfg, phase, model_path, train_path, out):
    import torch
    from transformers import AutoTokenizer

    device = torch.device(cfg["device"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    seed = cfg["scorer_seed"]
    reset_seed(seed, device)
    limit = cfg["smoke_train_size"] if phase == "smoke" else None
    train = read_split(train_path, cfg["expected_train_size"], limit)
    started = boundary(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = load_student(cfg, model_path).to(device).train()
    tokens, labels = tokenize(train, range(len(train["idx"])), tokenizer, cfg["max_length"])
    batches = loader(tokens, list(zip(labels, range(len(labels)), strict=True)), tokenizer,
                     cfg["batch_size"], seed, shuffle=True)
    optimizer = optimizer_for(cfg, model)
    epochs = 1 if phase == "smoke" else cfg["scorer_epochs"]
    scores = torch.zeros(len(labels), dtype=torch.float64)
    for epoch in range(epochs):
        visits = torch.zeros(len(labels), dtype=torch.int64)
        for inputs, targets in batches:
            gold = targets[:, 0].to(device)
            positions = targets[:, 1]
            optimizer.zero_grad(set_to_none=True)
            output = model(**inputs.to(device), labels=gold)
            logits = output.logits.detach()
            margin = (logits.gather(1, (1 - gold)[:, None]) - logits.gather(1, gold[:, None])).flatten().cpu()
            if not torch.isfinite(margin).all() or not torch.isfinite(output.loss):
                raise ValueError("Non-finite scorer loss or margin")
            scores.index_add_(0, positions, margin.double())
            visits.index_add_(0, positions, torch.ones_like(positions))
            output.loss.backward()
            optimizer.step()
        if not (visits == 1).all():
            raise RuntimeError("Scorer did not visit every train example exactly once")
        print(f"Scorer completed epoch {epoch + 1}/{epochs}", flush=True)
    elapsed = boundary(device) - started
    write_json(out / "scorer.json", {"status": "ok", "seed": seed, "epochs": epochs, "scorer_s": elapsed,
                                     "train_ids_sha256": training.ids_hash(train["idx"]),
                                     "difficulty": (scores / epochs).tolist()})


def select(train, cfg, seed, method, budget, saved, model_path, device, *, section):
    if method == "random":
        return training.select_ids(train, cfg, seed, method, budget, saved), {}, None
    if method not in {"ccs", "strata-only", "cutoff-only"}:
        raise ValueError(f"Unknown method: {method}")
    scored = json.loads((section / "scorer.json").read_text(encoding="utf-8"))
    ids = train["idx"]
    scores = scored["difficulty"]
    if (scored["status"] != "ok" or scored["train_ids_sha256"] != training.ids_hash(ids)
            or len(scores) != len(ids)):
        raise ValueError("Scorer output does not match the ordered train IDs")
    cutoff = 0 if method == "strata-only" else cfg["ccs_cutoff"]
    strata = 1 if method == "cutoff-only" else cfg["ccs_strata"]
    positions, details = select_positions(scores, budget, seed, cutoff, strata)
    return [ids[i] for i in positions], dict(details, scorer_s=scored["scorer_s"]), None


def schedule(cfg):
    methods = ["random", "ccs", "strata-only", "cutoff-only"]
    runs = [("smoke", cfg["seeds"][0], methods)]
    if cfg["phase"] == "full":
        for i, seed in enumerate(cfg["seeds"]):
            i %= len(methods)
            runs.append(("full", seed, methods[i:] + methods[:i]))
    return runs


def main():
    config_path, output, saved_path = (Path(arg).resolve() for arg in sys.argv[1:4])
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 4:
        def prepare(phase, model, train, validation, section):
            subprocess.run([sys.executable, "-I", "-B", __file__, str(config_path), str(output),
                            str(saved_path), phase, "score", model, train], check=True)

        training.run_study(config_path, cfg, output, saved_path, entry_path=__file__, schedule_for=schedule,
                           prepare_phase=prepare, prepare_stage="scorer")
        return
    phase, *args = sys.argv[4:]
    section = output / phase
    if args[0] == "score":
        score_train(cfg, phase, *args[1:], section)
        return
    seed, method, model, train, validation = args
    saved = training.read_saved(saved_path, cfg) if phase == "full" else {}
    training.run_arm(cfg, phase, int(seed), method, model, train, validation, saved, section,
                     selector=partial(select, section=section))


if __name__ == "__main__":
    main()
