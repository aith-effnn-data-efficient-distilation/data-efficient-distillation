"""Select SST-2 train rows using per-presentation forgetting histories."""
import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np


def write_json(path, value):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def summarize(history):
    if not history or set(history) - {"0", "1"}:
        raise ValueError(f"Invalid history: {history!r}")
    events = history.count("10")
    learned = "1" in history
    return events, learned, events if learned else len(history)


def rank_rows(rows, fraction, seed):
    """Rows must be in the original split order, as in the exported CSV."""
    if not 0 < fraction <= 1 or not rows:
        raise ValueError("Expected nonempty train split and fraction in (0, 1]")
    size = math.floor(fraction * len(rows))
    if size == 0:
        raise ValueError("Selection is empty")
    tie_order = np.random.default_rng(seed).permutation(len(rows))
    # Stable sort keeps shuffled order within each integer score.
    ranked = sorted(tie_order, key=lambda i: -rows[i]["score"])
    boundary = rows[ranked[size - 1]]["score"]
    selected = [rows[i]["idx"] for i in ranked[:size]]
    stats = dict(boundary_score=boundary,
                 boundary_selected=sum(rows[i]["score"] == boundary for i in ranked[:size]),
                 boundary_total=sum(r["score"] == boundary for r in rows))
    return selected, stats


def record_batch(epoch_results, ids, predictions, labels, expected):
    for idx, pred, label in zip(ids, predictions, labels, strict=True):
        if idx not in expected or idx in epoch_results:
            raise ValueError(f"Unexpected or repeated train ID {idx}")
        epoch_results[idx] = "1" if pred == label else "0"


def finish_epoch(histories, epoch_results):
    if histories.keys() != epoch_results.keys():
        raise ValueError(f"Incomplete epoch: {len(epoch_results)} of {len(histories)} IDs")
    for idx, correct in epoch_results.items():
        histories[idx] += correct


def predictions_from_batch(logits, loss):
    if not math.isfinite(loss) or not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits or loss")
    return logits.argmax(axis=1)


def verify_export(csv_path, selected, cfg, expected_ids):
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["idx"]) for row in rows] != expected_ids:
        raise ValueError("CSV IDs differ from source split order")
    for row in rows:
        history = row["history"]
        events, learned, score = summarize(history)
        if (len(history) != cfg["epochs"] or int(row["events"]) != events
                or int(row["ever_learned"]) != int(learned) or int(row["score"]) != score):
            raise ValueError(f"Invalid exported score for {row['idx']}")
        row.update(idx=int(row["idx"]), score=score)
    reproduced, _ = rank_rows(rows, cfg["fraction"], cfg["seed"])
    if selected != reproduced or len(set(selected)) != len(selected):
        raise ValueError("Selected IDs differ from CSV replay")


def run(cfg, out, report, env):
    def stage(name):
        report["stage"] = name
        write_json(out / "run.json", report)

    stage("imports")
    prefix = Path(sys.prefix).resolve()
    env.update(python=sys.version, prefix=str(prefix), sys_path=sys.path)
    hook = importlib.util.find_spec("sitecustomize")
    env["sitecustomize"] = hook.origin if hook else None
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use the locked venv")
    env["modules"] = {}
    for name in ("torch", "transformers", "datasets", "cleanlab", "sklearn", "numpy",
                 "scipy", "tokenizers", "huggingface_hub"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(prefix):
            raise RuntimeError(f"{name} imported outside venv: {path}")
        env["modules"][name] = {"version": module.__version__, "path": str(path)}

    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    stage("cuda")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device")
    device = torch.device(cfg["device"])
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_properties(device)
    report.update(gpu=gpu.name, cuda=torch.version.cuda, gpu_bytes=gpu.total_memory,
                  nvidia_smi=env.get("nvidia_smi"))
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator().manual_seed(seed)

    stage("download")
    clock = time.monotonic
    start = clock()
    model_path = snapshot_download(cfg["model"], revision=cfg["model_revision"],
                                   allow_patterns=["*.json", "model.safetensors"])
    train_file = hf_hub_download(cfg["dataset"], cfg["train_file"], repo_type="dataset",
                                 revision=cfg["dataset_revision"])
    report["download_s"] = clock() - start
    stage("prep")
    torch.cuda.synchronize(device)
    begin = clock()
    with tempfile.TemporaryDirectory(prefix="forgetting-data-") as cache:
        data = load_dataset("parquet", data_files={"train": train_file}, split="train", cache_dir=cache)
        if len(data) != cfg["expected_train_size"]:
            raise ValueError(f"Unexpected train split size {len(data)}")
        if cfg["limit"] is not None:
            data = data.select(range(cfg["limit"]))
        ids = list(data["idx"])
        histories = dict.fromkeys(ids, "")
        if len(histories) != len(ids):
            raise ValueError("Duplicate IDs in source train split")
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        encoded = tokenizer(list(data[cfg["text_column"]]), truncation=True, max_length=cfg["max_length"])
        labels = list(data[cfg["label_column"]])

    def collate(positions):
        tokens = [{key: values[i] for key, values in encoded.items()} for i in positions]
        batch = tokenizer.pad(tokens, padding=True, return_tensors="pt")
        return [ids[i] for i in positions], [labels[i] for i in positions], batch

    scoring_start = clock()
    report["prep_s"] = scoring_start - begin
    stage("score")
    loader = torch.utils.data.DataLoader(range(len(ids)), batch_size=cfg["batch_size"],
                                         shuffle=True, generator=generator, collate_fn=collate,
                                         drop_last=False, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, num_labels=cfg["num_labels"],
        dtype=getattr(torch, cfg["dtype"]), attn_implementation=cfg["attention"]).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    report["epoch_stats"] = []
    steady_steps = 0
    steady_s = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        report.update(epoch=epoch, batch=0)
        write_json(out / "run.json", report)
        epoch_results = {}
        torch.cuda.synchronize(device)
        epoch_start = clock()
        for step, (batch_ids, batch_labels, batch) in enumerate(loader, 1):
            report["batch"] = step
            y = torch.tensor(batch_labels, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(**batch.to(device), labels=y)
            classes = predictions_from_batch(pred.logits.detach().float().cpu().numpy(), pred.loss.item())
            record_batch(epoch_results, batch_ids, classes, batch_labels, histories)
            pred.loss.backward()
            optimizer.step()
            if step == 3:
                torch.cuda.synchronize(device)
                steady_start = clock()
        torch.cuda.synchronize(device)
        epoch_end = clock()
        if len(loader) > 3:
            steady_steps += len(loader) - 3
            steady_s += epoch_end - steady_start
        finish_epoch(histories, epoch_results)
        report["epoch_stats"].append(dict(epoch=epoch, rows=len(epoch_results), batches=len(loader),
                                          last_batch=len(batch_ids), elapsed_s=epoch_end-epoch_start))
        print(f"Epoch {epoch}: {len(epoch_results)} rows, {epoch_end-epoch_start:.1f}s", flush=True)
    ranking_start = clock()
    report.update(score_s=ranking_start-scoring_start,
                  steady_step_s=steady_s/steady_steps if steady_steps else None,
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device))
    stage("select")
    rows = []
    for idx, history in histories.items():
        events, learned, score = summarize(history)
        rows.append(dict(idx=idx, history=history, events=events, ever_learned=int(learned), score=score))
    selected, boundary = rank_rows(rows, cfg["fraction"], seed)
    finish = clock()
    report.update(select_s=finish-ranking_start, selection_total_s=finish-begin, **boundary)
    report.update(rows=len(rows), selected=len(selected),
                  never_learned=sum(not r["ever_learned"] for r in rows),
                  score_distribution={s: sum(r["score"] == s for r in rows)
                                      for s in sorted({r["score"] for r in rows})})
    stage("verify")
    pending = out / "scores.csv.tmp"
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    verify_export(pending, selected, cfg, ids)
    pending.replace(out / "scores.csv")
    write_json(out / "selected_ids.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap-env", type=Path,
                        help="Environment report from this notebook installation")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    env_file = out / "env.json"
    env = {}
    report = dict(status="running", stage="startup", config=cfg, lock_sha256=None,
                  scope="full" if cfg["limit"] is None else "pilot",
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        if args.bootstrap_env is not None:
            env = json.loads(args.bootstrap_env.read_text())
            report["lock_sha256"] = env["lock_sha256"]
        if "visible_device" in cfg:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["visible_device"])
        for name in ("selected_ids.json", "scores.csv"):
            (out / name).unlink(missing_ok=True)
        run(cfg, out, report, env)
        report.update(status="ok", stage="complete")
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(env_file, env)
        write_json(out / "run.json", report)


if __name__ == "__main__":
    main()
