"""SST-2 adaptations of Moderate Coreset and D² Pruning."""

from functools import partial
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import ccs, facility_proxy
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ccs
    import facility_proxy

from kcenter import boundary, read_split, write_json

training = ccs.training


def moderate_positions(embeddings, labels, budget):
    import numpy as np

    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
    quotas = training.proportional_counts([len(group) for group in groups], budget)
    selected = []
    for group, quota in zip(groups, quotas, strict=True):
        x = embeddings[group]
        distances = np.linalg.norm(x - np.median(x, axis=0), axis=1)
        order = np.argsort(distances, kind="stable")
        start = (len(group) - quota) // 2
        selected.extend(group[order[start:start + quota]].tolist())
    return selected, quotas


def neighbor_graph(embeddings, k, block_size):
    import numpy as np
    import torch
    from scipy.sparse import csr_matrix

    n = len(embeddings)
    if not 1 <= k < n or block_size < 1:
        raise ValueError("Invalid graph size or block size")
    norms = embeddings.square().sum(dim=1)
    columns = np.empty((n, k), dtype=np.int32)
    weights = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, block_size):
        block = embeddings[start:start + block_size]
        stop = start + len(block)
        d2 = (norms[start:stop, None] + norms - 2 * (block @ embeddings.T)).clamp_min_(0)
        j = torch.arange(len(block), device=embeddings.device)
        d2[j, start + j] = float("inf")
        values, neighbors = torch.topk(d2, k, dim=1, largest=False)
        columns[start:stop] = neighbors.cpu().numpy()
        weights[start:stop] = (-values).exp().cpu().numpy()
    graph = csr_matrix((weights.ravel(), columns.ravel(), np.arange(0, (n + 1) * k, k)), shape=(n, n))
    return graph.maximum(graph.T).tocsr()


def d2_positions(graph, scores, budget):
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 1 or graph.shape != (len(scores), len(scores))
            or not np.isfinite(scores).all() or not 1 <= budget <= len(scores)):
        raise ValueError("Invalid D2 scores, graph or budget")
    span = scores.max() - scores.min()
    scores = (scores - scores.min()) / span if span > 0 else np.ones_like(scores)
    priorities = scores + graph @ scores
    selected = []
    for _ in range(budget):
        center = int(priorities.argmax())
        start, stop = graph.indptr[center:center + 2]
        priorities[graph.indices[start:stop]] -= graph.data[start:stop] * priorities[center]
        priorities[center] = -np.inf
        selected.append(center)
    return selected


def prepare_selections(cfg, phase, model, train_path, out):
    import torch
    from transformers import AutoTokenizer

    device = torch.device(cfg["device"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    limit = cfg["smoke_train_size"] if phase == "smoke" else None
    train = read_split(train_path, cfg["expected_train_size"], limit)
    ids = train["idx"]
    fingerprint = training.ids_hash(ids)
    budget = math.floor(len(ids) * cfg["fraction"])

    print("Preparing shared frozen encoder embeddings", flush=True)
    start = boundary(device)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    embeddings = facility_proxy.encode_proxy(train["sentence"], tokenizer, model, cfg, device)
    if not torch.isfinite(embeddings).all():
        raise ValueError("Non-finite train embeddings")
    encoded = boundary(device)

    moderate, quotas = moderate_positions(embeddings.cpu().numpy(), train["label"], budget)
    moderate_done = boundary(device)
    write_json(out / "moderate-selection.json", dict(
        train_ids_sha256=fingerprint, selected_ids=[ids[i] for i in moderate],
        embedding_s=encoded - start, moderate_s=moderate_done - encoded, class_quotas=quotas,
    ))

    # Release the embeddings before fitting the scorer.
    print("Building the sparse D2 graph", flush=True)
    graph_start = boundary(device)
    k = min(cfg["d2_neighbors"], len(ids) - 1)
    graph = neighbor_graph(embeddings, k, cfg["d2_block_size"])
    graph_done = boundary(device)
    del embeddings
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ccs.score_train(cfg, phase, model, train_path, out)
    report = json.loads((out / "scorer.json").read_text(encoding="utf-8"))
    if report["train_ids_sha256"] != fingerprint:
        raise ValueError("Scorer and graph train IDs differ")
    started = boundary(device)
    d2 = d2_positions(graph, report["difficulty"], budget)
    elapsed = boundary(device) - started
    write_json(out / "d2-selection.json", dict(
        train_ids_sha256=fingerprint, selected_ids=[ids[i] for i in d2],
        embedding_s=encoded - start, graph_s=graph_done - graph_start,
        d2_s=elapsed, scorer_s=report["scorer_s"], neighbors=k, edges=int(graph.nnz // 2),
    ))


def select(train, cfg, seed, method, budget, saved, model_path, device, *, section):
    if method in {"random", "random-by-label"}:
        return training.select_ids(train, cfg, seed, method, budget, saved), {}, None
    if method not in {"moderate", "d2"}:
        raise ValueError(f"Unknown method: {method}")
    cached = json.loads((section / f"{method}-selection.json").read_text(encoding="utf-8"))
    if cached.pop("train_ids_sha256") != training.ids_hash(train["idx"]):
        raise ValueError("Selected IDs refer to a different train split")
    return cached.pop("selected_ids"), cached, None


def schedule(cfg):
    methods = ["random", "moderate", "d2", "random-by-label"]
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
                            str(saved_path), phase, "prepare", model, train], check=True)

        training.run_study(config_path, cfg, output, saved_path, entry_path=__file__, schedule_for=schedule,
                           prepare_phase=prepare, prepare_stage="selection")
        return
    phase, *args = sys.argv[4:]
    section = output / phase
    if args[0] == "prepare":
        prepare_selections(cfg, phase, *args[1:], section)
        return
    seed, method, model, train, validation = args
    saved = training.read_saved(saved_path, cfg) if phase == "full" else {}
    training.run_arm(cfg, phase, int(seed), method, model, train, validation, saved, section,
                     selector=partial(select, section=section))


if __name__ == "__main__":
    main()
