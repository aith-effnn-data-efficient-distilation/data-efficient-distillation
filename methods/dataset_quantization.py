"""Compare text-level Dataset Quantization with Random on SST-2."""

import json
from pathlib import Path
import sys

if __package__:
    from . import selection_followup as training
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import selection_followup as training

from kcenter import boundary, coverage, encode, random_ids


def graphcut_bins(embeddings, bin_count):
    """Compute the paper's squared-Euclidean GraphCut gains without a distance matrix."""
    import torch

    if (embeddings.ndim != 2 or not embeddings.shape[1] or not 1 <= bin_count <= len(embeddings)
            or not torch.isfinite(embeddings).all()):
        raise ValueError("Expected a finite nonempty embedding matrix and a valid bin count")
    x = embeddings.float()
    remaining = torch.arange(len(x), device=x.device)
    size, extra = divmod(len(x), bin_count)
    bins = []
    for i in range(bin_count - 1):
        bin_size = size + int(i < extra)
        active = x.index_select(0, remaining)
        norms = active.square().sum(dim=1)
        direction = active.sum(dim=0)
        eligible = torch.ones(len(active), dtype=torch.bool, device=x.device)
        selected = torch.empty(bin_size, dtype=torch.long, device=x.device)
        for step in range(bin_size):
            # Drop the constant shared by candidates in 2*d(x, selected) - d(x, active).
            gain = (2 * step - len(active)) * norms + 2 * (active @ direction)
            center = gain.masked_fill_(~eligible, float("-inf")).argmax().view(1)
            selected[step:step + 1].copy_(center)
            eligible.index_fill_(0, center, False)
            direction.sub_(2 * active.index_select(0, center).squeeze(0))
        bins.append(remaining.index_select(0, selected).tolist())
        remaining = remaining[eligible]
    bins.append(remaining.tolist())
    return bins


def sample_bins(bins, budget, seed):
    import numpy as np

    counts = training.proportional_counts([len(group) for group in bins], budget)
    rng = np.random.default_rng(seed)
    positions = [i for group, count in zip(bins, counts, strict=True)
                 for i in rng.choice(group, count, replace=False).tolist()]
    return positions, counts


def select(train, cfg, seed, method, budget, saved, model_path, device):
    if method == "random":
        return training.select_ids(train, cfg, seed, method, budget, saved), {}, None
    if method != "dq":
        raise ValueError(f"Unknown method: {method}")
    from transformers import AutoTokenizer

    print("Extracting train embeddings", flush=True)
    start = boundary(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    embeddings = encode(train["sentence"], tokenizer, model_path, cfg, device)
    encoded = boundary(device)
    print(f"Partitioning {len(embeddings)} embeddings into {cfg['dq_bins']} bins", flush=True)
    bins = graphcut_bins(embeddings, cfg["dq_bins"])
    partitioned = boundary(device)
    positions, counts = sample_bins(bins, budget, seed)
    ids = train["idx"]

    def diagnose():
        by_id = {idx: pos for pos, idx in enumerate(ids)}
        random = [by_id[idx] for idx in random_ids(ids, budget, seed)]
        return {"dq": coverage(embeddings, positions), "random": coverage(embeddings, random)}

    return [ids[i] for i in positions], {
        "embedding_s": encoded - start, "dq_partition_s": partitioned - encoded,
        "dq_bin_sizes": [len(group) for group in bins], "dq_bin_sample_counts": counts,
    }, diagnose


def schedule(cfg):
    methods = ["random", "dq"]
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
