"""Compare supervised learning and distillation on identical SST-2 Random subsets."""

from functools import partial
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import selection_followup as training
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import selection_followup as training

from kcenter import boundary, evaluate, loader, optimizer_for, read_split, reset_seed, tokenize, train_step, write_json


def distillation_loss(logits, targets, temperature, weight):
    import torch.nn.functional as F

    gold = F.cross_entropy(logits, targets[:, 0].long())
    soft = F.kl_div(F.log_softmax(logits / temperature, dim=-1),
                    F.softmax(targets[:, 1:] / temperature, dim=-1), reduction="batchmean")
    return (1 - weight) * gold + weight * temperature ** 2 * soft


def distillation_step(model, optimizer, batch, targets, device, *, temperature, weight):
    import torch

    optimizer.zero_grad(set_to_none=True)
    loss = distillation_loss(model(**batch.to(device)).logits, targets.to(device), temperature, weight)
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite distillation loss")
    loss.backward()
    optimizer.step()


def prepare_teacher(cfg, phase, model_path, train_path, validation_path, saved, out):
    import math
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    smoke = phase == "smoke"
    device = torch.device(cfg["device"])
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Enable the T4 accelerator before launching teacher preparation")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    seed = cfg["teacher_seed"]
    reset_seed(seed, device)
    train = read_split(train_path, cfg["expected_train_size"], cfg["smoke_train_size"] if smoke else None)
    validation = read_split(validation_path, cfg["validation_size"],
                            cfg["smoke_validation_size"] if smoke else None)
    started = boundary(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    teacher = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa", num_labels=2,
    ).to(device).train()
    tokens, labels = tokenize(train, range(len(train["idx"])), tokenizer, cfg["max_length"])
    optimizer = optimizer_for(cfg, teacher)
    batches = loader(tokens, labels, tokenizer, cfg["batch_size"], seed, shuffle=True)
    steps = 0
    for _ in range(cfg["teacher_epochs"]):
        for inputs, batch_labels in batches:
            train_step(teacher, optimizer, inputs, batch_labels, device)
            steps += 1
            if steps % 1000 == 0:
                print(f"Teacher step {steps}", flush=True)
    trained = boundary(device)
    if steps != math.ceil(len(labels) / cfg["batch_size"]) * cfg["teacher_epochs"]:
        raise RuntimeError("Incomplete teacher training")
    val_tokens, val_labels = tokenize(validation, range(len(validation["idx"])), tokenizer, cfg["max_length"])
    val_loader = loader(val_tokens, val_labels, tokenizer, cfg["batch_size"], seed, shuffle=False)
    metrics = evaluate(teacher, val_loader, val_labels, device)
    evaluated = boundary(device)

    seeds = cfg["seeds"][:1] if smoke else cfg["seeds"]
    budget = math.floor(cfg["fraction"] * len(labels))
    ids = set()
    for student_seed in seeds:
        ids.update(training.select_ids(train, cfg, student_seed, "random", budget, saved))
    positions = [i for i, idx in enumerate(train["idx"]) if idx in ids]
    selected_tokens, selected_labels = tokenize(train, positions, tokenizer, cfg["max_length"])
    inference = loader(selected_tokens, selected_labels, tokenizer, cfg["batch_size"], seed, shuffle=False)
    logits = []
    with torch.inference_mode():
        for inputs, _ in inference:
            output = teacher(**inputs.to(device)).logits
            if output.shape[1:] != (2,) or not torch.isfinite(output).all().item():
                raise ValueError("Invalid teacher logits")
            logits.extend(output.cpu().tolist())
    exported = dict(zip((train["idx"][i] for i in positions), logits, strict=True))
    inferred = boundary(device)
    write_json(out / "teacher-logits.json", exported)
    write_json(out / "teacher.json", dict(
        status="ok", seed=seed, train_size=len(labels), steps=steps, logits_rows=len(exported),
        train_and_prep_s=trained - started, eval_s=evaluated - trained,
        logits_s=inferred - evaluated, validation_ids=validation["idx"], labels=val_labels, **metrics,
    ))


def schedule(cfg):
    arms = [("smoke", cfg["seeds"][0], ["random", "kd"])]
    if cfg["phase"] == "full":
        arms.extend(("full", seed, ["kd", "random"] if i % 2 else ["random", "kd"])
                    for i, seed in enumerate(cfg["seeds"]))
    return arms


def select(train, cfg, seed, method, budget, saved, model_path, device):
    return training.select_ids(train, cfg, seed, "random", budget, saved), {}, None


def main():
    config_path, output, saved_path = (Path(arg).resolve() for arg in sys.argv[1:4])
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 4:
        def prepare(phase, model, train, validation, section):
            print(f"{phase}: training shared teacher", flush=True)
            subprocess.run([sys.executable, "-I", "-B", __file__, str(config_path), str(output),
                            str(saved_path), phase, "teacher", model, train, validation], check=True)

        training.run_study(config_path, cfg, output, saved_path, entry_path=__file__, schedule_for=schedule,
                           prepare_phase=prepare, supervision="paired_gold_labels_and_kd")
        return
    phase, *args = sys.argv[4:]
    section = output / phase
    saved = training.read_saved(saved_path, cfg) if phase == "full" else {}
    if args[0] == "teacher":
        prepare_teacher(cfg, phase, *args[1:], saved, section)
        return
    seed, method, model, train, validation = args
    options = {"selector": select}
    if method == "kd":
        def targets(ids, labels):
            logits = json.loads((section / "teacher-logits.json").read_text(encoding="utf-8"))
            return [[label, *logits[str(idx)]] for idx, label in zip(ids, labels, strict=True)]

        options.update(training_targets=targets, optimization_step=partial(
            distillation_step, temperature=cfg["temperature"], weight=cfg["distillation_weight"],
        ))
    training.run_arm(cfg, phase, int(seed), method, model, train, validation, saved, section, **options)


if __name__ == "__main__":
    main()
