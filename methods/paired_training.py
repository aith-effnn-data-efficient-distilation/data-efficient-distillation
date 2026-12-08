import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_io import load_baseline, mapped_baseline, sha256, verify_predictions



def dump(path, obj, *, exclusive=False):
    with TemporaryDirectory(dir=path.parent, prefix=".quality-") as staging:
        pending = Path(staging) / path.name
        pending.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
        if exclusive:
            # A hard link publishes the complete file and fails if the name is already in use.
            os.link(pending, path)
        else:
            pending.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline_path(cfg, out, seed):
    if "baselines" in cfg:
        spec = cfg["baselines"][str(seed)]
        return Path(spec["root"]) / spec["result"]
    mode = cfg.get("baseline_mode", "archived")
    if mode not in ("archived", "fresh"):
        raise ValueError("baseline_mode must be archived or fresh")
    return (out if mode == "fresh" else Path(cfg["baseline_dir"])) / f"{seed}-random.json"


def read_baseline(cfg, out, seed):
    if "baselines" in cfg:
        return mapped_baseline(cfg, seed)
    path = baseline_path(cfg, out, seed)
    if cfg.get("baseline_mode", "archived") == "archived":
        return load_baseline(cfg["baseline_dir"], cfg, seed)
    result = json.loads(path.read_text())
    k = int(cfg["fraction"] * cfg["expected_train_size"])
    if result["arm"] != "random" or result["seed"] != seed or len(result["selected"]) != k or len(set(result["selected"])) != k:
        raise ValueError("Invalid fresh random baseline")
    verify_predictions(result, cfg)
    return result


def align_weights(train_ids, selected, weights):
    import math
    if len(selected) != len(weights) or len(set(selected)) != len(selected):
        raise ValueError("Invalid weight IDs")
    if not set(selected).issubset(train_ids) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Weights must be finite, positive and mapped to train IDs")
    mapping = dict(zip(selected, weights, strict=True))
    return [mapping[idx] for idx in train_ids if idx in mapping]


def weighted_ce(logits, labels, weights):
    import torch
    if weights.shape != labels.shape or not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Invalid batch weights")
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    return torch.dot(losses, weights / weights.sum())


def train_arm(cfg, out, model_path, train_file, val_file, seed, arm):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(cfg["device"])
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(device) == cfg["expected_gpu"]
    train = pq.read_table(train_file).to_pydict()
    technical = cfg.get("technical_batches", 0)
    val = pq.read_table(val_file).to_pydict() if not technical else None
    train_ids = train["idx"]
    assert len(train_ids) == len(set(train_ids)) == cfg["expected_train_size"]
    k = int(cfg["fraction"] * len(train_ids))
    random_ids = np.random.default_rng(seed).choice(train_ids, k, replace=False).tolist()
    baseline = None
    selection_path = None
    sample_weights = None
    if arm == "random":
        if cfg.get("baseline_mode", "archived") != "fresh":
            raise ValueError("Random training requires baseline_mode=fresh")
        selected = random_ids
    elif arm in cfg.get("arms", {"semdedup": {}}):
        baseline = read_baseline(cfg, out, seed)
        selection_path = Path(cfg["selected_ids_path"].format(seed=seed, selection_dir=cfg["selection_dir"]))
        selected = json.loads(selection_path.read_text())
        if not technical and (val["idx"] != baseline["ids"] or val[cfg["label_column"]] != baseline["labels"]):
            raise ValueError("Validation data differ from baseline")
        if random_ids != baseline["selected"]:
            raise ValueError("Random IDs differ from baseline")
    else:
        raise ValueError("Unknown training arm")
    if technical:
        limit = cfg["selection_limit"]
        train = {key: values[:limit] for key, values in train.items()}
        train_ids = train["idx"]
        k = int(cfg["fraction"] * len(train_ids))
    arm_config = cfg.get("arms", {}).get(arm, {})
    weight_path = None
    if arm_config.get("weighted"):
        weight_path = Path(cfg["weights_path"].format(seed=seed, selection_dir=cfg["selection_dir"]))
        raw = json.loads(weight_path.read_text())
        if raw["ids"] != selected:
            raise ValueError("Selection/weight ID order mismatch")
        sample_weights = align_weights(train_ids, selected, raw["weights"])
    keep = set(selected)
    assert len(selected) == len(keep) == k and keep.issubset(train_ids)
    positions = [i for i, idx in enumerate(train_ids) if idx in keep]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    def loader(data, pos, shuffle):
        tokens = tok([data[cfg["text_column"]][i] for i in pos], truncation=True, max_length=cfg["max_length"])
        labels = [data[cfg["label_column"]][i] for i in pos]
        def collate(batch):
            enc = tok.pad([{key: values[j] for key, values in tokens.items()} for j in batch], padding=True, return_tensors="pt")
            if shuffle and sample_weights is not None:
                enc["_sample_weights"] = torch.tensor([sample_weights[j] for j in batch], dtype=torch.float32)
            return enc, torch.tensor([labels[j] for j in batch])
        return DataLoader(range(len(pos)), batch_size=cfg["batch_size"], shuffle=shuffle, collate_fn=collate,
                          generator=torch.Generator().manual_seed(seed))
    training = loader(train, positions, True)
    validation = loader(val, list(range(len(val["idx"]))), False) if not technical else None
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True,
        num_labels=cfg["num_labels"], dtype=getattr(torch, cfg["dtype"]), attn_implementation=cfg["attention"])
    weights = hashlib.sha256()
    for name, param in model.named_parameters():
        weights.update(name.encode())
        weights.update(param.detach().contiguous().numpy().data)
    if baseline is not None and weights.hexdigest() != baseline["init_sha256"]:
        raise ValueError("Initial weights differ from archived baseline")
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = 0
    train_s = 0.0
    checkpoints = []
    evaluation_s = 0.0
    classes = list(range(cfg["num_labels"]))
    eval_epochs = cfg["eval_epochs"]
    assert sorted(set(eval_epochs)) == eval_epochs and 1 <= eval_epochs[0] and eval_epochs[-1] == cfg["epochs"]
    labels_val = val[cfg["label_column"]] if not technical else []
    if not technical:
        assert len(labels_val) == len(set(val["idx"])) == cfg["validation_size"]
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        start = time.monotonic()
        for batch, labels in training:
            optim.zero_grad(set_to_none=True)
            batch_weights = batch.pop("_sample_weights", None)
            if batch_weights is None:
                loss = model(**batch.to(device), labels=labels.to(device)).loss
            else:
                logits = model(**batch.to(device)).logits
                loss = weighted_ce(logits, labels.to(device), batch_weights.to(device))
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss")
            loss.backward()
            optim.step()
            steps += 1
            if technical and steps >= technical:
                break
        torch.cuda.synchronize(device)
        train_s += time.monotonic() - start
        if technical:
            break
        if epoch not in eval_epochs:
            continue
        evaluation_start = time.monotonic()
        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch, _ in validation:
                logits = model(**batch.to(device)).logits
                if not torch.isfinite(logits).all().item():
                    raise ValueError("Non-finite validation logits")
                predictions.extend(logits.argmax(-1).cpu().tolist())
        torch.cuda.synchronize(device)
        evaluation_s += time.monotonic() - evaluation_start
        assert len(predictions) == len(labels_val) and steps == epoch * len(training)
        checkpoints.append(dict(epoch=epoch, steps=steps, train_s=train_s, predictions=predictions,
                                accuracy=accuracy_score(labels_val, predictions),
                                macro_f1=f1_score(labels_val, predictions, labels=classes, average="macro"),
                                recall=recall_score(labels_val, predictions, labels=classes, average=None).tolist()))
    dump(out / f"{seed}-{arm}.json", dict(experiment=cfg["experiment"], seed=seed, arm=arm,
         selected=selected, steps=steps, init_sha256=weights.hexdigest(), gpu=torch.cuda.get_device_name(device),
         ids=val["idx"] if not technical else [], labels=labels_val, technical=bool(technical), train_s=train_s,
         weights_sha256=sha256(weight_path) if weight_path else None, checkpoints=checkpoints, evaluation_s=evaluation_s,
         selected_ids_sha256=sha256(selection_path) if selection_path else None,
         baseline_sha256=sha256(baseline_path(cfg, out, seed)) if baseline is not None else None), exclusive=True)



def main():
    cfg_path, out = map(Path, sys.argv[1:3])
    cfg = json.loads(cfg_path.read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg["visible_device"]
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3:
        model, train, val, seed, arm = sys.argv[3:]
        train_arm(cfg, out, model, train, val, int(seed), arm)
        return
    from huggingface_hub import hf_hub_download, snapshot_download
    if not cfg["pair_seeds"] or len(set(cfg["pair_seeds"])) != len(cfg["pair_seeds"]):
        raise ValueError("pair_seeds must be nonempty and unique")
    mode = cfg.get("baseline_mode", "archived")
    for seed in cfg["pair_seeds"]:
        baseline_path(cfg, out, seed)  # Validate the configured mode before downloads.
        if mode == "archived":
            read_baseline(cfg, out, seed)
    start = time.monotonic()
    model = snapshot_download(cfg["model"], revision=cfg["model_revision"], allow_patterns=["*.json", "model.safetensors"])
    def data_file(key):
        return hf_hub_download(cfg["dataset"], cfg[key], repo_type="dataset", revision=cfg["dataset_revision"])
    train, val = data_file("train_file"), data_file("validation_file")
    download_s = time.monotonic() - start
    pairs = []
    for seed in cfg["pair_seeds"]:
        for arm in (["random", "semdedup"] if mode == "fresh" else ["semdedup"]):
            print(f"training seed={seed} arm={arm}", flush=True)
            with TemporaryDirectory() as work:
                subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(cfg_path), str(out),
                                model, train, val, str(seed), arm], check=True, cwd=work)
        a = json.loads((out / f"{seed}-semdedup.json").read_text())
        b = read_baseline(cfg, out, seed)
        verify_predictions(a, cfg)
        if not all(a[k] == b[k] for k in ("init_sha256", "steps", "ids", "labels", "gpu")):
            raise ValueError("Pair metadata differ")
        for left, right in zip(a["checkpoints"], b["checkpoints"], strict=True):
            pairs.append(dict(seed=seed, epoch=left["epoch"], steps=left["steps"],
                semdedup={k:left[k] for k in ("accuracy","macro_f1","recall")},
                random={k:right[k] for k in ("accuracy","macro_f1","recall")},
                delta_pp={k:100*(left[k]-right[k]) for k in ("accuracy","macro_f1")},
                baseline_sha256=a["baseline_sha256"]))
    means = {str(epoch): {key:sum(p["delta_pp"][key] for p in pairs if p["epoch"]==epoch)/len(cfg["pair_seeds"])
                          for key in ("accuracy","macro_f1")} for epoch in cfg["eval_epochs"]}
    dump(out / "comparison.json", dict(status="ok", config=cfg, pairs=pairs, mean_delta_pp=means,
        primary_epoch=cfg["epochs"], download_s=download_s, runner_sha256=sha256(__file__)))


if __name__ == "__main__":
    main()
