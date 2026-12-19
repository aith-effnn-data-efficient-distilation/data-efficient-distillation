"""Train a full-train teacher or a student on one SST-2 selection."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from methods.el2n.run import (DEFAULT_CONFIG, input_ids_sha256, select, source_commit,
                                  source_sha256, subset_size, validate_proxy_seeds)
from methods.el2n.series import FULL_TRAIN_SIZE
from methods.el2n.trimmed import make_selection
from methods.el2n.training import (boundary, evaluate, load_model, load_tokenizer, reset_rng,
                                       teacher_predictions, tokenize, train_model, weights_sha256)


TRAIN_CONFIG = Path(__file__).resolve().parents[2] / "configs/el2n/training.json"
VALIDATION_SIZE = 872


def write_json(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_spec(config):
    return {key: config[key] for key in ("dataset", "subset", "dataset_revision")}


def selected_positions(train_ids, report, config, method, seed, *, saved):
    positions = {idx: pos for pos, idx in enumerate(train_ids)}
    if len(positions) != len(train_ids):
        raise ValueError("Duplicate idx in train")
    expected = {
        "method": method, "seed": seed, "split": "train", "train_size": len(train_ids),
        "k": subset_size(len(train_ids), config["fraction"]), "fraction": config["fraction"],
        "input_ids_sha256": input_ids_sha256(train_ids),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Selection does not match {key}")
    if saved and (dataset_spec(report["config"]) != dataset_spec(config)
                  or report.get("limit") is not None or report.get("cohort_seed") is not None):
        raise ValueError("Selection does not refer to the pinned full train")
    ids = report["selected_ids"]
    if (len(ids) != expected["k"] or any(type(idx) is not int for idx in ids)
            or len(set(ids)) != len(ids) or not set(ids).issubset(positions)):
        raise ValueError("Selection must contain exactly k unique train IDs")
    return sorted(positions[idx] for idx in ids)


def execution_metadata(device):
    info = {"device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(gpu=properties.name, gpu_memory_bytes=properties.total_memory,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    return info


def first_batch_audit(ids, device):
    states = {
        "python": pickle.dumps(random.getstate()),
        "numpy": pickle.dumps(np.random.get_state()),
        "torch_cpu": torch.get_rng_state().numpy().tobytes(),
    }
    audit = {"ids": ids}
    if device.type == "cuda":
        states["torch_cuda"] = torch.cuda.get_rng_state(device).cpu().numpy().tobytes()
        audit["cuda_seed"] = torch.cuda.initial_seed()
    audit["rng_sha256"] = {name: hashlib.sha256(value).hexdigest() for name, value in states.items()}
    return audit


def prepare_teacher(train, dataset, config, device, output):
    if len(train) != FULL_TRAIN_SIZE:
        raise ValueError(f"Teacher requires {FULL_TRAIN_SIZE} train rows")
    seed = config["teacher_seed"]
    reset_rng(seed, device)
    started = boundary(device)
    tokenizer = load_tokenizer(config)
    model = load_model(config, device)
    rows = tokenize(train, tokenizer, config["max_length"])
    prepared = boundary(device)
    result = train_model(model, rows, tokenizer, config, device, seed)
    finished = boundary(device)
    path = output / "checkpoint"
    model.save_pretrained(path)
    report = result | {
        "config": config, "dataset": dataset, "seed": seed, "train_size": len(train),
        "input_ids_sha256": input_ids_sha256(list(train["idx"])), "source_commit": source_commit(),
        "parameters": sum(p.numel() for p in model.parameters()), "prep_s": prepared - started,
        "train_s": finished - prepared, "total_s": finished - started,
        "checkpoint": {name: file_sha256(path / name) for name in ("config.json", "model.safetensors")},
        "hardware": execution_metadata(device),
    }
    write_json(output / "teacher.json", report)
    print(json.dumps(report, indent=2), flush=True)


def verify_teacher(path, train_ids, dataset, config):
    teacher = json.loads((path / "teacher.json").read_text())
    if (teacher["dataset"] != dataset or teacher["config"] != config
            or teacher["seed"] != config["teacher_seed"] or teacher["train_size"] != len(train_ids)
            or teacher["input_ids_sha256"] != input_ids_sha256(train_ids)):
        raise ValueError("Teacher provenance does not match training configuration or full train")
    for name in ("config.json", "model.safetensors"):
        if teacher["checkpoint"][name] != file_sha256(path / "checkpoint" / name):
            raise ValueError(f"Teacher checkpoint failed verification: {name}")
    return teacher


def run_student(train, validation, selection_config, config, device, args):
    if len(train) != FULL_TRAIN_SIZE or len(validation) != VALIDATION_SIZE:
        raise ValueError(f"Expected SST-2 splits of {FULL_TRAIN_SIZE} train and {VALIDATION_SIZE} validation")
    train_ids = list(train["idx"])
    dataset = dataset_spec(selection_config)
    teacher_report = None
    if args.teacher is not None:
        teacher_report = verify_teacher(args.teacher, train_ids, dataset, config)

    # Warm up CUDA on a disposable student with synthetic input.
    if device.type == "cuda":
        reset_rng(args.seed, device)
        warm_tokenizer = load_tokenizer(config)
        warm_model = load_model(config, device, student=True)
        warm_input = {"idx": [0], "label": [0], "sentence": ["warm up"]}
        train_model(warm_model, tokenize(warm_input, warm_tokenizer, config["max_length"]),
                    warm_tokenizer, config, device, args.seed, max_steps=1)
        boundary(device)
        del warm_model, warm_tokenizer
        torch.cuda.reset_peak_memory_stats(device)

    reset_rng(args.seed, device)
    started = boundary(device)
    if args.selection is None:
        selection = select(train, args.method, selection_config, args.seed, device=device)
        selection.update(config=selection_config, source_commit=source_commit(), source_sha256=source_sha256(),
                         limit=None, cohort_seed=None)
    else:
        selection = json.loads(args.selection.read_text())
        if args.method == "matched-random":
            reference = selected_positions(train_ids, selection, selection_config, "el2n", args.seed, saved=True)
            labels = list(train["label"])
            matched_counts = Counter(labels[pos] for pos in reference)
            selection = select(train, args.method, selection_config, args.seed, matched_counts=matched_counts)
            selection.update(config=selection_config, source_commit=source_commit(), source_sha256=source_sha256(),
                             limit=None, cohort_seed=None, reference_sha256=file_sha256(args.selection))
        elif args.method == "el2n-trimmed-random":
            selected_positions(train_ids, selection, selection_config, "el2n", args.seed, saved=True)
            selection = make_selection(train, selection, args.seed, args.removed_fraction,
                                       file_sha256(args.selection))
            selection.update(source_commit=source_commit(), source_sha256=source_sha256())
    selected = boundary(device)
    positions = selected_positions(train_ids, selection, selection_config, args.method, args.seed,
                                   saved=args.selection is not None)
    selected_train = train.select(positions)
    label_counts = Counter(selected_train["label"])
    selected_label_counts = {str(label): label_counts[label] for label in (0, 1)}
    tokenizer = load_tokenizer(config)
    rows = tokenize(selected_train, tokenizer, config["max_length"])
    logits_by_id = None
    if teacher_report is not None:
        teacher = load_model(config, device, checkpoint=args.teacher / "checkpoint")
        logits_by_id = teacher_predictions(teacher, rows, tokenizer, config, device, args.seed)
        del teacher
    reset_rng(args.seed, device)
    model = load_model(config, device, student=True)
    initial_weights = weights_sha256(model)
    validation_tokens = tokenize(validation, tokenizer, config["max_length"])
    prepared = boundary(device)
    audit = {}

    def audit_first_batch(ids):
        audit.update(first_batch_audit(ids, device))
        if device.type == "cuda" and audit["cuda_seed"] != args.seed:
            raise RuntimeError("CUDA initial seed does not match the pair seed")

    epoch_metrics = []
    evaluation_s = 0.0

    def evaluate_epoch(epoch, steps):
        nonlocal evaluation_s
        before = boundary(device)
        train_s = before - prepared - evaluation_s
        metrics = evaluate(model, validation_tokens, tokenizer, config, device, args.seed)
        evaluation_s += boundary(device) - before
        epoch_metrics.append({"epoch": epoch, "steps": steps,
                              "train_s": train_s, "eval_s": evaluation_s, **metrics})

    training = train_model(model, rows, tokenizer, config, device, args.seed,
                           teacher_logits=logits_by_id, max_steps=args.max_steps,
                           first_batch=audit_first_batch, epoch_end=evaluate_epoch)
    finished = boundary(device)
    if epoch_metrics and epoch_metrics[-1]["steps"] == training["steps"]:
        metrics = {k: v for k, v in epoch_metrics[-1].items()
                   if k not in ("epoch", "steps", "train_s", "eval_s")}
    else:
        metrics = evaluate(model, validation_tokens, tokenizer, config, device, args.seed)
    evaluated = boundary(device)
    report = training | metrics | {
        "method": args.method, "mode": args.mode, "seed": args.seed, "max_steps": args.max_steps,
        "selection_source": "saved" if args.selection else "inline", "config": config, "dataset": dataset,
        "source_commit": source_commit(), "student_parameters": sum(p.numel() for p in model.parameters()),
        "training_code_sha256": {
            name: file_sha256(Path(__file__).with_name(name)) for name in ("student.py", "training.py")
        },
        "initial_weights_sha256": initial_weights, "first_batch": audit, "hardware": execution_metadata(device),
        "k": selection["k"], "input_ids_sha256": selection["input_ids_sha256"],
        "selected_label_counts": selected_label_counts,
        "teacher_checkpoint": teacher_report["checkpoint"] if teacher_report else None,
        "teacher_preparation_s": teacher_report["total_s"] if teacher_report else None,
        "epoch_metrics": epoch_metrics,
        "time": {
            "score_s": selection["score_s"] if args.selection is None else None,
            "select_s": selection["select_s"] if args.selection is None else None,
            "selection_stage_s": selected - started, "prep_s": prepared - selected,
            "train_s": finished - prepared - evaluation_s, "eval_s": evaluated - finished + evaluation_s,
            "T_s": finished - started - evaluation_s if args.selection is None else None,
        },
    }
    if "proxy_runs" in selection:
        report["proxy_runs"] = selection["proxy_runs"]
    write_json(args.output / "selection.json", selection)
    write_json(args.output / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["teacher", "supervised", "distillation"], required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, choices=[42, 43])
    parser.add_argument("--method", choices=["random", "el2n", "matched-random", "el2n-trimmed-random",
                                             "el2n-random-removal-control"])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--removed-fraction", type=float, help="Fraction of EL2N selection replaced by random examples")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=int, help="Override student training epochs")
    parser.add_argument("--cpu-threads", type=int, help="Number of CPU threads")
    parser.add_argument("--proxy-seeds", type=int, nargs="+")
    parser.add_argument("--teacher", type=Path)
    args = parser.parse_args()
    if args.mode == "teacher":
        if any(x is not None for x in (args.validation, args.seed, args.method, args.selection,
                                      args.max_steps, args.teacher, args.proxy_seeds, args.removed_fraction, args.epochs)):
            parser.error("Teacher training uses only the full train")
    else:
        if args.seed is None or args.method is None or args.validation is None:
            parser.error("Student training requires --seed, --method and --validation")
        if (args.mode == "distillation") != (args.teacher is not None):
            parser.error("--teacher is required for distillation only")
        if args.max_steps is not None and (args.max_steps < 1 or args.selection is None):
            parser.error("--max-steps requires saved selections and must be positive")
        if args.method == "matched-random" and args.selection is None:
            parser.error("matched-random requires the saved EL2N selection")
        if args.method == "el2n-random-removal-control" and args.selection is None:
            parser.error("el2n-random-removal-control requires a saved control selection")
        if args.method == "el2n-trimmed-random":
            if args.selection is None or args.removed_fraction is None or not 0 < args.removed_fraction < 1:
                parser.error("el2n-trimmed-random requires a saved EL2N selection and --removed-fraction in (0, 1)")
        elif args.removed_fraction is not None:
            parser.error("--removed-fraction requires el2n-trimmed-random")
        if args.proxy_seeds is not None:
            if args.method != "el2n" or args.selection is not None:
                parser.error("--proxy-seeds requires inline EL2N selection")
            try:
                validate_proxy_seeds(args.proxy_seeds)
            except ValueError as error:
                parser.error(str(error))
    device = torch.device(args.device)
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("--cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    from datasets import load_from_disk

    config = json.loads(TRAIN_CONFIG.read_text())
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        config["epochs"] = args.epochs
    selection_config = json.loads(DEFAULT_CONFIG.read_text())
    if args.proxy_seeds is not None:
        selection_config["el2n"]["proxy_seeds"] = args.proxy_seeds
    train = load_from_disk(str(args.train))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == "teacher":
        prepare_teacher(train, dataset_spec(selection_config), config, device, args.output)
    else:
        validation = load_from_disk(str(args.validation))
        run_student(train, validation, selection_config, config, device, args)


if __name__ == "__main__":
    main()
