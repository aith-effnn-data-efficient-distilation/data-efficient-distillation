"""Run a paired SST-2 study of cosine Facility Location versus Random."""

import json
import math
from pathlib import Path
import sys

if __package__:
    from . import selection_followup as training
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import selection_followup as training

from kcenter import boundary, coverage, encode, random_ids


def facility_positions(embeddings, budget, seed, epsilon):
    """Stochastic greedy on unit vectors using clipped cosine similarity."""
    import numpy as np
    import torch

    if embeddings.ndim != 2 or not embeddings.shape[1] or not 1 <= budget <= len(embeddings):
        raise ValueError("Expected a nonempty embedding matrix and a valid budget")
    if not 0 < epsilon < 1 or not torch.isfinite(embeddings).all():
        raise ValueError("Expected finite embeddings and epsilon in (0, 1)")
    x = embeddings.float()
    remaining = np.arange(len(x), dtype=np.int64)
    rng = np.random.default_rng(seed)
    sample_size = min(len(x), 64, math.ceil(len(x) * math.log(1 / epsilon) / budget))
    represented = x.new_zeros(len(x))
    selected = []
    for step in range(budget):
        available = len(x) - step
        slots = rng.choice(available, min(sample_size, available), replace=False)
        candidate_ids = remaining[slots]
        slots = slots[candidate_ids.argsort()]
        candidates = torch.as_tensor(remaining[slots], device=x.device)
        similarities = (x @ x.index_select(0, candidates).T).clamp_(0, 1)
        gains = (similarities - represented[:, None]).clamp_min_(0).sum(dim=0)
        winner = gains.argmax().item()
        slot = slots[winner]
        selected.append(int(remaining[slot]))
        remaining[slot] = remaining[available - 1]
        torch.maximum(represented, similarities[:, winner], out=represented)
    return selected, sample_size


def select(train, cfg, seed, method, budget, saved, model_path, device, *, encoder=encode):
    if method == "random":
        return training.select_ids(train, cfg, seed, method, budget, saved), {}, None
    if method != "facility":
        raise ValueError(f"Unknown method: {method}")
    from transformers import AutoTokenizer

    print("Extracting train embeddings", flush=True)
    start = boundary(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    embeddings = encoder(train["sentence"], tokenizer, model_path, cfg, device)
    encoded = boundary(device)
    print(f"Selecting {budget} Facility Location centers", flush=True)
    positions, sampled = facility_positions(embeddings, budget, seed, cfg["facility_epsilon"])
    selected = boundary(device)
    ids = train["idx"]

    def diagnose():
        by_id = {idx: pos for pos, idx in enumerate(ids)}
        random = [by_id[idx] for idx in random_ids(ids, budget, seed)]
        return {"facility": coverage(embeddings, positions), "random": coverage(embeddings, random)}

    return [ids[i] for i in positions], {
        "embedding_s": encoded - start, "facility_greedy_s": selected - encoded,
        "facility_candidate_count": sampled,
    }, diagnose


def schedule(cfg):
    methods = ["random", "facility"]
    arms = [("smoke", cfg["seeds"][0], methods)]
    if cfg["phase"] == "full":
        arms.extend(("full", seed, methods if i % 2 == 0 else methods[::-1])
                    for i, seed in enumerate(cfg["seeds"]))
    return arms


if __name__ == "__main__":
    config_path, output, saved_path = (Path(arg).resolve() for arg in sys.argv[1:4])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 4:
        training.run_study(config_path, config, output, saved_path, entry_path=__file__, schedule_for=schedule)
    else:
        phase, seed, method, model, train, validation = sys.argv[4:]
        saved = training.read_saved(saved_path, config) if phase == "full" else {}
        training.run_arm(config, phase, int(seed), method, model, train, validation, saved, output / phase,
                         selector=select)
