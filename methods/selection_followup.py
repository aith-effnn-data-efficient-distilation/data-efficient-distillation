"""Compare SST-2 subsets and a full-train control at matched epoch checkpoints."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

# The notebook writes the sibling module in its private bootstrap directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kcenter import (boundary, evaluate, load_student, loader, optimizer_for, random_ids,
                     read_split, reset_seed, tokenize, train_step, write_json)


def proportional_counts(sizes, budget):
    total = sum(sizes)
    if not 0 <= budget <= total or not total or any(size < 0 for size in sizes):
        raise ValueError("Invalid strata or selection budget")
    quotas = [divmod(budget * size, total) for size in sizes]
    counts = [whole for whole, _ in quotas]
    order = sorted(range(len(sizes)), key=lambda i: -quotas[i][1])
    for i in order[:budget - sum(counts)]:
        counts[i] += 1
    return counts


def stratified_positions(labels, budget, seed, *, sentences=None, n_strata=5):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
    if len(groups) != 2 or n_strata < 1 or (sentences is not None and len(sentences) != len(labels)):
        raise ValueError("Expected aligned binary SST-2 labels and at least one stratum")
    class_counts = proportional_counts([len(group) for group in groups], budget)
    rng = np.random.default_rng(seed)
    features = TfidfVectorizer(dtype=np.float32).fit_transform(sentences) if sentences is not None else None
    chosen = []
    for group, count in zip(groups, class_counts, strict=True):
        strata = [group]
        if features is not None:
            rows = features[group]
            mean = np.asarray(rows.mean(axis=0)).ravel()
            # The squared norm of the class centroid is constant within the class.
            distances = np.asarray(rows.multiply(rows).sum(axis=1)).ravel() - 2 * (rows @ mean)
            sorted_group = group[np.argsort(distances, kind="stable")]
            strata = np.array_split(sorted_group, n_strata)
        quotas = proportional_counts([len(stratum) for stratum in strata], count)
        for stratum, quota in zip(strata, quotas, strict=True):
            if quota:
                chosen.extend(rng.choice(stratum, quota, replace=False).tolist())
    return chosen


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def select_ids(train, cfg, seed, method, budget, saved):
    ids = train["idx"]
    if method == "full-train":
        return ids
    if method == "kcenter-saved":
        return saved[str(seed)]["kcenter_ids"]
    if method == "random":
        result = random_ids(ids, budget, seed)
        if str(seed) in saved and ids_hash(result) != saved[str(seed)]["random_sha256"]:
            raise ValueError(f"Random selection differs from the published seed {seed} selection")
        return result
    if method not in {"random-by-label", "tfidf-stratified"}:
        raise ValueError(f"Unknown method: {method}")
    sentences = train["sentence"] if method == "tfidf-stratified" else None
    positions = stratified_positions(train["label"], budget, seed, sentences=sentences,
                                    n_strata=cfg["tfidf_strata"])
    return [ids[i] for i in positions]


def read_saved(path, cfg):
    reference = json.loads(path.read_text(encoding="utf-8"))
    for key in ("dataset_revision", "model_revision", "fraction"):
        if reference[key] != cfg[key]:
            raise ValueError(f"Saved K-Center selection disagrees with {key}")
    return reference["by_seed"]


def run_arm(cfg, phase, seed, method, model_path, train_path, val_path, saved, out, *,
            selector=None, training_targets=None, optimization_step=train_step):
    import torch
    from transformers import AutoTokenizer

    device = torch.device(cfg["device"])
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA GPU. Enable the T4 accelerator in Kaggle.")
        torch.cuda.set_device(device)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    smoke = phase == "smoke"
    train = read_split(train_path, cfg["expected_train_size"], cfg["smoke_train_size"] if smoke else None)
    val = read_split(val_path, cfg["validation_size"], cfg["smoke_validation_size"] if smoke else None)
    by_id = {idx: pos for pos, idx in enumerate(train["idx"])}
    budget = len(by_id) if method == "full-train" else math.floor(cfg["fraction"] * len(by_id))
    if not 0 < budget <= len(by_id):
        raise ValueError("Selection budget is empty or exceeds the train split")
    batch_size = cfg["batch_size"]
    epochs = [1] if smoke else cfg["report_epochs"]
    if device.type == "cuda":
        reset_seed(seed, device)
        warm_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        warm_model = load_student(cfg, model_path).to(device).train()
        train_step(warm_model, optimizer_for(cfg, warm_model),
                   warm_tokenizer(["warm up"], return_tensors="pt"), torch.tensor([0]), device)
        boundary(device)
        del warm_model, warm_tokenizer
        torch.cuda.empty_cache()

    reset_seed(seed, device)
    start = boundary(device)
    details, diagnose = {}, None
    if selector is None:
        selected = select_ids(train, cfg, seed, method, budget, saved)
    else:
        selected, details, diagnose = selector(train, cfg, seed, method, budget, saved, model_path, device)
    chosen = boundary(device)
    if len(selected) != budget or len(set(selected)) != budget or not set(selected).issubset(by_id):
        raise ValueError("Selection must consist of exactly k unique train IDs")

    if diagnose is not None:
        details["coverage"] = diagnose()
        del diagnose
        diagnostics_s = boundary(device) - chosen
        details["coverage_s"] = diagnostics_s
    else:
        diagnostics_s = 0.0
    positions = sorted(by_id[idx] for idx in selected)
    reset_seed(seed, device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    train_tokens, train_labels = tokenize(train, positions, tokenizer, cfg["max_length"])
    targets = train_labels if training_targets is None else training_targets(
        [train["idx"][i] for i in positions], train_labels,
    )
    model = load_student(cfg, model_path)
    weights = hashlib.sha256()
    for name, param in model.named_parameters():
        weights.update(name.encode())
        weights.update(param.detach().contiguous().numpy().tobytes())
    model.to(device)
    optimizer = optimizer_for(cfg, model)
    prepared = boundary(device)
    training = loader(train_tokens, targets, tokenizer, batch_size, seed, shuffle=True)
    loader_ready = boundary(device)
    val_tokens, val_labels = tokenize(val, range(len(val["idx"])), tokenizer, cfg["max_length"])
    validation = loader(val_tokens, val_labels, tokenizer, batch_size, seed, shuffle=False)
    validation_prep_s = boundary(device) - loader_ready
    steps, optimization_s = 0, loader_ready - prepared
    result = dict(
        status="running", method=method, seed=seed, phase=phase, k=budget, train_size=len(by_id),
        init_sha256=weights.hexdigest(), selected_ids=selected, validation_ids=val["idx"],
        labels=val["label"], gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        selected_label_counts={str(label): train_labels.count(label) for label in (0, 1)},
        selection_s=chosen - start, prep_s=prepared - chosen - diagnostics_s,
        validation_prep_s=validation_prep_s, checkpoints={}, **details,
    )
    if method == "kcenter-saved":
        result["historical_selection_s"] = saved[str(seed)]["kcenter_selection_s"]

    path = out / f"{seed}-{method}.json"
    for epoch in range(1, max(epochs) + 1):
        started = boundary(device)
        model.train()
        for batch, labels in training:
            optimization_step(model, optimizer, batch, labels, device)
            steps += 1
        finished = boundary(device)
        optimization_s += finished - started
        if steps != math.ceil(budget / batch_size) * epoch:
            raise RuntimeError(f"Incomplete epoch {epoch}")
        if epoch in epochs:
            metrics = evaluate(model, validation, val["label"], device)
            evaluated = boundary(device)
            result["checkpoints"][str(epoch)] = dict(
                steps=steps, train_s=optimization_s, eval_s=evaluated - finished,
                T_s=prepared - start - diagnostics_s + optimization_s, **metrics,
            )
            result["status"] = "ok" if epoch == max(epochs) else "running"
            write_json(path, result)
            print(f"{phase} {seed} {method} epoch {epoch}: accuracy={metrics['accuracy']:.4f} "
                  f"macro_f1={metrics['macro_f1']:.4f}", flush=True)


def run_study(config_path, cfg, out, saved_path, *, entry_path=None, schedule_for=None,
              prepare_phase=None, prepare_stage="teacher", supervision="gold_labels"):
    from huggingface_hub import hf_hub_download, snapshot_download

    entry = Path(entry_path or __file__).resolve()
    report = dict(status="running", stage="download", config=cfg, supervision=supervision,
                  runner_sha256=hashlib.sha256(entry.read_bytes()).hexdigest(),
                  shared_runner_sha256=hashlib.sha256(Path(__file__).with_name("kcenter.py").read_bytes()).hexdigest(),
                  saved_selections_sha256=hashlib.sha256(saved_path.read_bytes()).hexdigest(), completed=[])
    if entry != Path(__file__).resolve():
        report["training_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = out / "run.json"
    write_json(path, report)
    try:
        epochs = cfg["report_epochs"]
        seeds = cfg["seeds"]
        if (cfg["phase"] not in {"smoke", "full"} or not epochs or epochs[0] != 1
                or sorted(set(epochs)) != epochs or not seeds or len(seeds) != len(set(seeds))
                or (schedule_for is None and cfg["full_train_seed"] not in seeds)):
            raise ValueError("Expected a valid phase, increasing report epochs and unique seeds")
        saved = read_saved(saved_path, cfg)
        started = perf_counter()
        model = snapshot_download(cfg["model"], revision=cfg["model_revision"],
                                  allow_patterns=["*.json", "model.safetensors"])
        train, val = [hf_hub_download(cfg["dataset"], cfg[key], repo_type="dataset",
                                     revision=cfg["dataset_revision"]) for key in ("train_file", "validation_file")]
        report["download_s"] = perf_counter() - started
        if schedule_for is None:
            methods = ["random", "random-by-label", "tfidf-stratified"]
            schedule = [("smoke", seeds[0], methods + ["full-train"])]
            if cfg["phase"] == "full":
                for i, seed in enumerate(seeds):
                    arms = methods + (["kcenter-saved"] if str(seed) in saved else [])
                    if i % 2:
                        arms.reverse()
                    schedule.append(("full", seed, arms))
                schedule.append(("full", cfg["full_train_seed"], ["full-train"]))
        else:
            schedule = schedule_for(cfg)
        identities = {}
        prepared_phases = set()
        for phase, seed, arms in schedule:
            section = out / phase
            section.mkdir(exist_ok=True)
            if prepare_phase is not None and phase not in prepared_phases:
                report["stage"] = f"{phase}/{prepare_stage}"
                write_json(path, report)
                prepare_phase(phase, model, train, val, section)
                prepared_phases.add(phase)
            for method in arms:
                report["stage"] = f"{phase}/{seed}-{method}"
                write_json(path, report)
                print(report["stage"], flush=True)
                with TemporaryDirectory() as work:
                    subprocess.run([sys.executable, "-I", "-B", str(entry), str(config_path),
                                    str(out), str(saved_path), phase, str(seed), method, model, train, val],
                                   check=True, cwd=work)
                result = json.loads((section / f"{seed}-{method}.json").read_text(encoding="utf-8"))
                identity = [result[key] for key in ("init_sha256", "validation_ids", "labels", "gpu")]
                if supervision == "paired_gold_labels_and_kd":
                    identity.append(result["selected_ids"])
                if identity != identities.setdefault((phase, seed), identity):
                    raise RuntimeError(f"Comparison disagrees on initialization or evaluation at {report['stage']}")
                report["completed"].append(dict(
                    phase=phase, seed=seed, method=method, k=result["k"],
                    checkpoints={epoch: {k: metrics[k] for k in ("accuracy", "macro_f1", "steps", "T_s")}
                                 for epoch, metrics in result["checkpoints"].items()},
                ))
                write_json(path, report)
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
    config_path, output, saved_path = (Path(arg).resolve() for arg in sys.argv[1:4])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 4:
        run_study(config_path, config, output, saved_path)
    else:
        phase, seed, method, model_path, train_path, val_path = sys.argv[4:]
        saved = read_saved(saved_path, config) if phase == "full" else {}
        run_arm(config, phase, int(seed), method, model_path, train_path, val_path, saved, output / phase)
