import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time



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
    val = pq.read_table(val_file).to_pydict()
    train_ids = train["idx"]
    assert len(train_ids) == len(set(train_ids)) == cfg["expected_train_size"]
    k = int(cfg["fraction"] * len(train_ids))
    if arm == "random":
        selected = np.random.default_rng(seed).choice(train_ids, k, replace=False).tolist()
    else:
        selected = cfg["fixed_ids"]
    keep = set(selected)
    assert len(selected) == len(keep) == k and keep.issubset(train_ids)
    positions = [i for i, idx in enumerate(train_ids) if idx in keep]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    def loader(data, pos, shuffle):
        tokens = tok([data[cfg["text_column"]][i] for i in pos], truncation=True, max_length=cfg["max_length"])
        labels = [data[cfg["label_column"]][i] for i in pos]
        def collate(batch):
            enc = tok.pad([{key: values[j] for key, values in tokens.items()} for j in batch], padding=True, return_tensors="pt")
            return enc, torch.tensor([labels[j] for j in batch])
        return DataLoader(range(len(pos)), batch_size=cfg["batch_size"], shuffle=shuffle, collate_fn=collate,
                          generator=torch.Generator().manual_seed(seed))
    training = loader(train, positions, True)
    validation = loader(val, list(range(len(val["idx"]))), False)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True,
        num_labels=cfg["num_labels"], dtype=getattr(torch, cfg["dtype"]), attn_implementation=cfg["attention"])
    weights = hashlib.sha256()
    for name, param in model.named_parameters():
        weights.update(name.encode())
        weights.update(param.detach().contiguous().numpy().data)
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps = 0
    train_s = 0.0
    checkpoints = []
    classes = list(range(cfg["num_labels"]))
    eval_epochs = cfg["eval_epochs"]
    assert sorted(set(eval_epochs)) == eval_epochs and 1 <= eval_epochs[0] and eval_epochs[-1] == cfg["epochs"]
    labels_val = val[cfg["label_column"]]
    assert len(labels_val) == len(set(val["idx"])) == cfg["validation_size"]
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        start = time.monotonic()
        for batch, labels in training:
            optim.zero_grad(set_to_none=True)
            loss = model(**batch.to(device), labels=labels.to(device)).loss
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss")
            loss.backward()
            optim.step()
            steps += 1
        torch.cuda.synchronize(device)
        train_s += time.monotonic() - start
        if epoch not in eval_epochs:
            continue
        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch, _ in validation:
                logits = model(**batch.to(device)).logits
                if not torch.isfinite(logits).all().item():
                    raise ValueError("Non-finite validation logits")
                predictions.extend(logits.argmax(-1).cpu().tolist())
        assert len(predictions) == len(labels_val) and steps == epoch * len(training)
        checkpoints.append(dict(epoch=epoch, steps=steps, train_s=train_s, predictions=predictions,
                                accuracy=accuracy_score(labels_val, predictions),
                                macro_f1=f1_score(labels_val, predictions, labels=classes, average="macro"),
                                recall=recall_score(labels_val, predictions, labels=classes, average=None).tolist()))
    dump(out / f"{seed}-{arm}.json", dict(experiment="sst2-forgetting-epoch-study", seed=seed, arm=arm,
         selected=selected, steps=steps, init_sha256=weights.hexdigest(), gpu=torch.cuda.get_device_name(device),
         ids=val["idx"], labels=labels_val, checkpoints=checkpoints), exclusive=True)


def main():
    cfg_path, out = map(Path, sys.argv[1:3])
    cfg = json.loads(cfg_path.read_text())
    # Match selected_ids.json as written by the selector, including its final newline.
    ids_bytes = (json.dumps(cfg["fixed_ids"], indent=2, allow_nan=False) + "\n").encode("utf-8")
    ids_sha256 = digest(ids_bytes)
    if ids_sha256 != cfg["ids_file_sha256"]:
        raise ValueError("fixed_ids SHA-256 differs from ids_file_sha256")
    if len(sys.argv) > 3:
        model, train, val, seed, arm = sys.argv[3:]
        train_arm(cfg, out, model, train, val, int(seed), arm)
        return
    from huggingface_hub import hf_hub_download, snapshot_download

    model = snapshot_download(cfg["model"], revision=cfg["model_revision"], allow_patterns=["*.json","model.safetensors"])
    def data_file(key):
        return hf_hub_download(cfg["dataset"], cfg[key], repo_type="dataset", revision=cfg["dataset_revision"])
    train, val = data_file("train_file"), data_file("validation_file")
    pairs = []
    for i, seed in enumerate(cfg["pair_seeds"]):
        arms = ["forgetting", "random"] if i % 2 == 0 else ["random", "forgetting"]
        result = {}
        for arm in arms:
            with TemporaryDirectory() as work:
                subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(cfg_path), str(out),
                                model, train, val, str(seed), arm], check=True, cwd=work)
            result[arm] = json.loads((out / f"{seed}-{arm}.json").read_text())
        a, b = result["forgetting"], result["random"]
        assert all(a[k] == b[k] for k in ("init_sha256","steps","ids","labels","gpu"))
        for left, right in zip(a["checkpoints"], b["checkpoints"], strict=True):
            assert (left["epoch"], left["steps"]) == (right["epoch"], right["steps"])
            metrics = ("accuracy", "macro_f1", "recall")
            pairs.append(dict(seed=seed, epoch=left["epoch"], steps=left["steps"],
                              forgetting={key:left[key] for key in metrics}, random={key:right[key] for key in metrics},
                              delta_pp={key:100*(left[key]-right[key]) for key in ("accuracy", "macro_f1")}))
    report = dict(status="ok", stage="complete", pairs=pairs, runner_sha256=digest(Path(__file__).read_bytes()),
                  config={k:v for k,v in cfg.items() if k!="fixed_ids"}, ids_sha256=ids_sha256)
    dump(out / "run.json", report)


if __name__ == "__main__":
    main()
