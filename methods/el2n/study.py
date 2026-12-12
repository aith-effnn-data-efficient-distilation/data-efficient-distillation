"""Run one teacher or one paired SST-2 student experiment."""

import argparse
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from methods.el2n.run import validate_proxy_seeds
from methods.el2n.series import FULL_TRAIN_SIZE, load_selection_pair, prefetch


def check_student_pair(baseline, result):
    for key in ("seed", "mode", "dataset", "config", "source_commit", "initial_weights_sha256",
                "input_ids_sha256", "k", "validation_rows", "steps", "max_steps", "selection_source",
                "training_code_sha256", "teacher_checkpoint", "teacher_preparation_s"):
        if baseline[key] != result[key]:
            raise ValueError(f"Student pair differs in {key}")
    for key in ("device", "gpu", "gpu_memory_bytes", "torch", "cuda", "cpu_threads"):
        if baseline["hardware"].get(key) != result["hardware"].get(key):
            raise ValueError(f"Student pair differs in {key}")
    if baseline["first_batch"]["rng_sha256"] != result["first_batch"]["rng_sha256"]:
        raise ValueError("Student pair has different RNG states before the first forward pass")


def summarize(output):
    methods = ["random", "el2n"]
    if (output / "matched-random").is_dir():
        methods.append("matched-random")
    results = {}
    for method in methods:
        result = json.loads((output / method / "metrics.json").read_text())
        if result["method"] != method:
            raise ValueError(f"Unexpected method in {method}/metrics.json")
        results[method] = result
    random, el2n = results["random"], results["el2n"]
    for method in methods[1:]:
        check_student_pair(random, results[method])
    full_steps = ceil(random["k"] / random["config"]["batch_size"]) * random["config"]["epochs"]
    limit = random["max_steps"]
    if random["steps"] != (full_steps if limit is None else min(full_steps, limit)):
        raise ValueError("Student pair did not complete the expected number of steps")
    if limit is None and any("epoch_metrics" in result for result in results.values()):
        expected_epochs = list(range(1, random["config"]["epochs"] + 1))
        for result in results.values():
            if [entry["epoch"] for entry in result.get("epoch_metrics", [])] != expected_epochs:
                raise ValueError("Missing epoch metrics")
    t_random, t_el2n = (report["time"]["T_s"] for report in (random, el2n))
    report = {
        "seed": random["seed"], "mode": random["mode"], "k": random["k"],
        "selection_source": random["selection_source"], "max_steps": random["max_steps"],
        "source_commit": random["source_commit"], "validation_rows": random["validation_rows"],
        "teacher_preparation_s": random["teacher_preparation_s"],
        "delta_accuracy": el2n["accuracy"] - random["accuracy"],
        "delta_macro_f1": el2n["macro_f1"] - random["macro_f1"],
        "T_el2n_over_random": t_el2n / t_random if t_random is not None else None,
    }
    if "matched-random" in results:
        control = results["matched-random"]
        if control["selected_label_counts"] != el2n["selected_label_counts"]:
            raise ValueError("Matched random class counts differ from EL2N")
        report["delta_accuracy_vs_matched_random"] = el2n["accuracy"] - control["accuracy"]
        report["delta_macro_f1_vs_matched_random"] = el2n["macro_f1"] - control["macro_f1"]
    if random.get("epoch_metrics") and el2n.get("epoch_metrics"):
        report["epoch_deltas"] = [
            {"epoch": left["epoch"], "delta_accuracy": right["accuracy"] - left["accuracy"],
             "delta_macro_f1": right["macro_f1"] - left["macro_f1"]}
            for left, right in zip(random["epoch_metrics"], el2n["epoch_metrics"])
        ]
    for result in results.values():
        report[result["method"]] = {key: result[key] for key in
                                   ("accuracy", "macro_f1", "confusion_matrix", "recall_by_label",
                                    "loss", "steps", "time",
                                    "selected_label_counts", "hardware")}
        report[result["method"]]["epoch_metrics"] = result.get("epoch_metrics", [])
    if "proxy_runs" in el2n:
        report["el2n"]["proxy_runs"] = el2n["proxy_runs"]
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    pending = output / "comparison.tmp"
    pending.write_text(summary, encoding="utf-8")
    pending.replace(output / "comparison.json")
    print(summary, end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["teacher", "supervised", "distillation"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43])
    parser.add_argument("--selection-pair", type=Path, help="Directory with random/ and el2n/ selection reports")
    parser.add_argument("--max-steps", type=int, help="Student pilot step limit")
    parser.add_argument("--epochs", type=int, help="Override student training epochs")
    parser.add_argument("--cpu-threads", type=int, help="Number of CPU threads")
    parser.add_argument("--proxy-seeds", type=int, nargs="+", help="Average EL2N scores over these proxy seeds")
    parser.add_argument("--matched-random", action="store_true", help="Add a random control with EL2N class counts")
    parser.add_argument("--teacher", type=Path, help="Teacher output directory")
    args = parser.parse_args()
    teacher_run = args.mode == "teacher"
    if args.epochs is not None and (teacher_run or args.epochs < 1):
        parser.error("--epochs requires student training and must be positive")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.proxy_seeds is not None:
        if teacher_run or args.selection_pair is not None:
            parser.error("--proxy-seeds requires inline EL2N selection")
        try:
            validate_proxy_seeds(args.proxy_seeds)
        except ValueError as error:
            parser.error(str(error))
    if args.matched_random and (args.mode != "supervised" or args.selection_pair is None or args.max_steps is not None):
        parser.error("--matched-random requires full supervised training and --selection-pair")
    if teacher_run:
        if any(x is not None for x in (args.seed, args.selection_pair, args.max_steps, args.teacher)):
            parser.error("Teacher training uses only the full train")
    else:
        if args.seed is None or (args.mode == "distillation") != (args.teacher is not None):
            parser.error("Student training needs a seed, and distillation needs a teacher")
        if args.max_steps is not None and (args.selection_pair is None or args.max_steps < 1):
            parser.error("--max-steps requires --selection-pair and must be positive")
        if args.selection_pair:
            try:
                selection, _ = load_selection_pair(args.selection_pair)
            except (OSError, ValueError, KeyError) as error:
                parser.error(f"Invalid selection pair: {error}")
            if (selection["seed"] != args.seed or selection["train_size"] != FULL_TRAIN_SIZE
                    or selection["limit"] is not None or selection["cohort_seed"] is not None):
                parser.error("--selection-pair must contain full-train selections for --seed")
        if args.teacher and not (args.teacher / "teacher.json").is_file():
            parser.error("Missing teacher.json")
    if args.output.exists():
        parser.error("Output directory already exists")

    with TemporaryDirectory(prefix="sst2-data-") as cache:
        train = Path(cache) / "train"
        validation = Path(cache) / "validation"
        prefetch(train, None if teacher_run else validation)
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1",
                            "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        command = [sys.executable, "-m", "methods.el2n.student",
                   "--mode", args.mode, "--train", str(train)]
        if args.cpu_threads is not None:
            command += ["--cpu-threads", str(args.cpu_threads)]
        if teacher_run:
            subprocess.run(command + ["--output", str(args.output)], env=env, check=True)
            return
        args.output.mkdir(parents=True, exist_ok=False)
        command += ["--seed", str(args.seed), "--validation", str(validation)]
        if args.epochs is not None:
            command += ["--epochs", str(args.epochs)]
        if args.teacher:
            command += ["--teacher", str(args.teacher)]
        methods = ("random", "el2n") if args.seed == 42 else ("el2n", "random")
        if args.matched_random:
            methods += ("matched-random",)
        for method in methods:
            variant = ["--method", method, "--output", str(args.output / method)]
            if args.selection_pair:
                source = "el2n" if method == "matched-random" else method
                variant += ["--selection", str(args.selection_pair / source / "selection.json")]
            if args.max_steps is not None:
                variant += ["--max-steps", str(args.max_steps)]
            if method == "el2n" and args.proxy_seeds is not None:
                variant += ["--proxy-seeds", *map(str, args.proxy_seeds)]
            subprocess.run(command + variant, env=env, check=True)
        summarize(args.output)


if __name__ == "__main__":
    main()
