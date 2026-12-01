"""Run paired K-Center Greedy and Random experiments on pinned GLUE SST-2."""

import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def greedy_positions(embeddings, k, start):
    """Select farthest-first positions, breaking ties by original row order."""
    import torch

    if embeddings.ndim != 2 or not embeddings.shape[1]:
        raise ValueError("Expected an N by D embedding matrix")
    n = len(embeddings)
    if not 1 <= k <= n or not 0 <= start < n:
        raise ValueError("Invalid number of centers or starting position")
    x = embeddings.float()
    if not torch.isfinite(x).all():
        raise ValueError("Embeddings must be finite")
    norms = x.square().sum(dim=1)
    nearest = x.new_full((n,), float("inf"))
    center = torch.tensor([start], device=x.device)
    selected = []
    for step in range(k):
        selected.append(center)
        if step + 1 == k:
            break
        point = x.index_select(0, center).squeeze(0)
        distance = (norms + norms.index_select(0, center) - 2 * (x @ point)).clamp_min_(0)
        torch.minimum(nearest, distance, out=nearest)
        # A chosen row stays ineligible even if all remaining rows are its duplicates.
        nearest.index_fill_(0, center, float("-inf"))
        center = nearest.argmax().reshape(1)
    return torch.cat(selected).tolist()


def coverage(x, positions, block_size=1024):
    """Measure Euclidean distances to the nearest center in bounded blocks."""
    import torch

    centers = x[positions]
    center_norms = centers.square().sum(dim=1)
    nearest = []
    for block in x.split(block_size):
        d2 = block.square().sum(dim=1, keepdim=True) + center_norms - 2 * (block @ centers.T)
        nearest.append(d2.clamp_min_(0).amin(dim=1).sqrt_())
    distances = torch.cat(nearest)
    return {
        "mean": distances.mean().item(),
        "median": distances.quantile(0.5).item(),
        "p95": distances.quantile(0.95).item(),
        "max": distances.max().item(),
    }


def write_json(path, obj):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def random_ids(train_ids, k, seed):
    import numpy as np

    return np.random.default_rng(seed).choice(train_ids, k, replace=False).tolist()


def reset_seed(seed, device):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def boundary(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def read_split(filename, expected_size, limit):
    import pyarrow.parquet as pq

    rows = pq.read_table(filename, columns=["idx", "sentence", "label"])
    if len(rows) != expected_size:
        raise ValueError(f"{filename} has {len(rows)} rows, expected {expected_size}")
    data = rows.slice(0, limit).to_pydict() if limit is not None else rows.to_pydict()
    if len(set(data["idx"])) != len(data["idx"]) or set(data["label"]) - {0, 1}:
        raise ValueError(f"Invalid IDs or labels in {filename}")
    return data


def load_student(cfg, model_path):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(model_path, local_files_only=True, num_labels=2)
    layers = cfg["student_layers"]
    if not 0 < layers < config.num_hidden_layers:
        raise ValueError("Student must have fewer encoder layers than the base model")
    config.num_hidden_layers = layers
    config.layer_types = config.layer_types[:layers]
    return AutoModelForSequenceClassification.from_pretrained(
        model_path, config=config, local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa",
    )


def tokenize(data, positions, tokenizer, max_length):
    tokens = tokenizer([data["sentence"][i] for i in positions], truncation=True, max_length=max_length)
    return tokens, [data["label"][i] for i in positions]


def loader(tokens, labels, tokenizer, batch_size, seed, shuffle):
    import torch
    from torch.utils.data import DataLoader

    def collate(indices):
        items = [{name: values[i] for name, values in tokens.items()} for i in indices]
        return tokenizer.pad(items, padding=True, return_tensors="pt"), torch.tensor([labels[i] for i in indices])

    return DataLoader(range(len(labels)), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def encode(sentences, tokenizer, model_path, cfg, device):
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.float32,
                                        attn_implementation="sdpa").to(device).eval()
    size = cfg["embedding_batch_size"]
    embeddings = torch.empty((len(sentences), encoder.config.hidden_size), device=device)
    with torch.inference_mode():
        for offset in range(0, len(sentences), size):
            batch = tokenizer(sentences[offset:offset + size], truncation=True, padding=True,
                              max_length=cfg["max_length"], return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embeddings[offset:offset + len(hidden)] = normalize(pooled.float())
    return embeddings


def train_step(model, optimizer, batch, labels, device):
    import torch

    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch.to(device), labels=labels.to(device)).loss
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite training loss")
    loss.backward()
    optimizer.step()


def optimizer_for(cfg, model):
    import torch

    return torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                             weight_decay=cfg["weight_decay"])


def evaluate(model, batches, labels, device):
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    predictions = []
    model.eval()
    with torch.inference_mode():
        for batch, _ in batches:
            logits = model(**batch.to(device)).logits
            if not torch.isfinite(logits).all().item():
                raise ValueError("Non-finite validation logits")
            predictions.extend(logits.argmax(dim=1).tolist())
    return {
        "predictions": predictions,
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0),
    }


def run_arm(cfg, out, model_path, train_file, validation_file, seed, method):
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    device = torch.device(cfg["device"])
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA GPU. Enable the T4 accelerator in Kaggle.")
        torch.cuda.set_device(device)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    smoke = cfg["phase"] == "smoke"
    train = read_split(train_file, cfg["expected_train_size"], cfg["smoke_train_size"] if smoke else None)
    val = read_split(validation_file, cfg["validation_size"], cfg["smoke_validation_size"] if smoke else None)
    train_ids = train["idx"]
    k = math.floor(cfg["fraction"] * len(train_ids))
    if not 0 < k <= len(train_ids):
        raise ValueError("Expected a nonempty selection within the train budget")
    positions_by_id = {idx: i for i, idx in enumerate(train_ids)}

    if device.type == "cuda":
        print(f"{seed} {method}: warming up", flush=True)
        reset_seed(seed, device)
        warm_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        warm_model = load_student(cfg, model_path).to(device).train()
        warm_inputs = warm_tokenizer(["warm up"], return_tensors="pt")
        train_step(warm_model, optimizer_for(cfg, warm_model), warm_inputs, torch.tensor([0]), device)
        boundary(device)
        del warm_model, warm_tokenizer
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    reset_seed(seed, device)
    start = boundary(device)
    embeddings = None
    if method == "kcenter":
        print(f"{seed} {method}: extracting embeddings", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        embeddings = encode(train["sentence"], tokenizer, model_path, cfg, device)
        scored = boundary(device)
        print(f"{seed} {method}: selecting {k} centers", flush=True)
        first = int(np.random.default_rng(seed).integers(len(train_ids)))
        centers = greedy_positions(embeddings, k, first)
        if smoke and centers != greedy_positions(embeddings, k, first):
            raise RuntimeError("K-Center failed to reproduce its smoke selection")
        selected = [train_ids[i] for i in centers]
    else:
        scored = start
        selected = random_ids(train_ids, k, seed)
    chosen = boundary(device)
    if len(selected) != k or len(set(selected)) != k or not set(selected).issubset(positions_by_id):
        raise ValueError("Selection must consist of exactly k unique train IDs")
    positions = sorted(positions_by_id[idx] for idx in selected)
    reset_seed(seed, device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    train_tokens, train_labels = tokenize(train, positions, tokenizer, cfg["max_length"])
    model = load_student(cfg, model_path)
    weights = hashlib.sha256()
    for name, parameter in model.named_parameters():
        weights.update(name.encode())
        weights.update(parameter.detach().contiguous().numpy().tobytes())
    model.to(device).train()
    optimizer = optimizer_for(cfg, model)
    prepared = boundary(device)

    print(f"{seed} {method}: training on {k} rows", flush=True)
    training = loader(train_tokens, train_labels, tokenizer, cfg["batch_size"], seed, shuffle=True)
    steps = 0
    for _ in range(1 if smoke else cfg["epochs"]):
        for batch, labels in training:
            train_step(model, optimizer, batch, labels, device)
            steps += 1
    trained = boundary(device)
    val_tokens, val_labels = tokenize(val, range(len(val["idx"])), tokenizer, cfg["max_length"])
    validation = loader(val_tokens, val_labels, tokenizer, cfg["batch_size"], seed, shuffle=False)
    metrics = evaluate(model, validation, val["label"], device)
    evaluated = boundary(device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    del model, optimizer
    result = dict(
        seed=seed, method=method, k=k, steps=steps, train_size=len(train_ids),
        selected_ids=selected, selected_label_counts={
            str(label): sum(train["label"][i] == label for i in positions) for label in (0, 1)
        }, validation_ids=val["idx"], labels=val["label"], init_sha256=weights.hexdigest(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        peak_memory_bytes=peak, score_s=scored - start, select_s=chosen - scored,
        prep_s=prepared - chosen, train_s=trained - prepared, eval_s=evaluated - trained,
        T_s=trained - start, **metrics,
    )
    if embeddings is not None:
        baseline = [positions_by_id[idx] for idx in random_ids(train_ids, k, seed)]
        result["coverage"] = {
            "kcenter": coverage(embeddings, centers),
            "random": coverage(embeddings, baseline),
        }
        result["coverage_s"] = boundary(device) - evaluated
    write_json(out / f"{seed}-{method}.json", result)


def run_pairs(cfg_path, cfg, out):
    from huggingface_hub import hf_hub_download, snapshot_download

    report = dict(status="running", stage="download", phase=cfg["phase"], supervision="gold_labels",
                  config=cfg, pairs=[], runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = out / "run.json"
    write_json(path, report)
    try:
        if cfg["phase"] not in {"smoke", "full"}:
            raise ValueError('phase must be "smoke" or "full"')
        download = perf_counter()
        model = snapshot_download(cfg["model"], revision=cfg["model_revision"],
                                  allow_patterns=["*.json", "model.safetensors"])
        train, validation = (
            hf_hub_download(cfg["dataset"], cfg[key], repo_type="dataset", revision=cfg["dataset_revision"])
            for key in ("train_file", "validation_file")
        )
        report["download_s"] = perf_counter() - download
        seeds = cfg["pair_seeds"][:1] if cfg["phase"] == "smoke" else cfg["pair_seeds"]
        for i, seed in enumerate(seeds):
            methods = ("kcenter", "random") if i % 2 == 0 else ("random", "kcenter")
            for method in methods:
                report["stage"] = f"{seed}-{method}"
                write_json(path, report)
                with TemporaryDirectory() as work:
                    subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(cfg_path),
                                    str(out), model, train, validation, str(seed), method], check=True, cwd=work)
            pair = {m: json.loads((out / f"{seed}-{m}.json").read_text(encoding="utf-8")) for m in methods}
            for key in ("k", "steps", "validation_ids", "labels", "init_sha256", "gpu"):
                if pair["kcenter"][key] != pair["random"][key]:
                    raise RuntimeError(f"Pair {seed} does not agree on {key}")
            summary = {m: {key: result[key] for key in ("accuracy", "macro_f1", "T_s")}
                       for m, result in pair.items()}
            report["pairs"].append(dict(seed=seed, **summary, coverage=pair["kcenter"]["coverage"]))
        report.update(status="ok", stage="complete")
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by user")
        raise
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(path, report)


if __name__ == "__main__":
    config_path, output = (Path(arg).resolve() for arg in sys.argv[1:3])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 3:
        run_pairs(config_path, config, output)
    else:
        model_path, train_file, validation_file, seed, method = sys.argv[3:]
        run_arm(config, output, model_path, train_file, validation_file, int(seed), method)
