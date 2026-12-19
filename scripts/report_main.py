"""Read pinned main-series SST-2 artifacts without model or dataset downloads.

iter_runs(export_root) yields percent-valued metrics and *training* IDs. Technical
runs and historical metric transcriptions are deliberately outside the allowlist.
Missing expected artifacts or inconsistent primary evidence fail explicitly.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterator


FULL_SERIES = "main-full"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ids(values):
    _require(isinstance(values, list), "Missing selected train IDs")
    _require(len(values) == 6734 and len(set(values)) == 6734,
             "Expected 6734 unique selected train IDs")
    _require(all(type(i) is int and 0 <= i < 67349 for i in values),
             "Invalid selected train ID")
    return values


def _metrics(matrix, stored):
    _require(len(matrix) == 2 and all(len(row) == 2 for row in matrix),
             "Expected binary confusion matrix")
    _require(all(type(x) is int and x >= 0 for row in matrix for x in row),
             "Invalid confusion counts")
    n = sum(map(sum, matrix))
    _require(n == 872, "Expected 872 validation predictions")
    accuracy = (matrix[0][0] + matrix[1][1]) / n
    f1s = []
    for c in range(2):
        tp = matrix[c][c]
        denom = 2 * tp + matrix[c][1-c] + matrix[1-c][c]
        f1s.append(2 * tp / denom if denom else 0.0)
    f1 = sum(f1s) / 2
    for key, value in (("accuracy", accuracy), ("macro_f1", f1)):
        _require(math.isclose(float(stored[key]), value, abs_tol=1e-10, rel_tol=0),
                 f"Stored {key} differs from primary evidence")
    return 100 * accuracy, 100 * f1


def _prediction_metrics(run, cp):
    labels, predictions = run["labels"], cp["predictions"]
    _require(len(labels) == len(predictions) == len(run["ids"]) == 872,
             "Invalid validation lengths")
    _require(len(set(run["ids"])) == 872, "Duplicate validation IDs")
    matrix = [[0, 0], [0, 0]]
    for label, prediction in zip(labels, predictions):
        _require(label in (0, 1) and prediction in (0, 1), "Nonbinary prediction")
        matrix[label][prediction] += 1
    return _metrics(matrix, cp)


def _paired(run, baseline, baseline_path):
    for key in ("seed", "init_sha256", "steps", "ids", "labels"):
        _require(run[key] == baseline[key], f"Paired full-model mismatch: {key}")
    if "baseline_sha256" in run:
        _require(run["baseline_sha256"] == hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                 "Baseline file SHA mismatch")


def _prediction_rows(root, path, series, method, baseline=None, baseline_path=None):
    run = _read(path)
    _require(not run.get("technical", False), f"Technical run: {path}")
    _require(run["steps"] == 2105, "Incomplete full-model training")
    selected = _ids(run["selected"])
    if baseline is not None:
        _paired(run, baseline, baseline_path)
    checkpoints = run.get("checkpoints", [dict(run, epoch=5)])
    _require([cp["epoch"] for cp in checkpoints] == ([1, 3, 5] if "checkpoints" in run else [5]),
             "Missing or duplicate full-model checkpoints")
    for cp in checkpoints:
        epoch = cp["epoch"]
        _require(epoch in (1, 3, 5), "Unexpected full-model checkpoint")
        if "steps" in cp:
            _require(cp["steps"] == 421 * epoch, "Checkpoint steps mismatch")
        acc, f1 = _prediction_metrics(run, cp)
        row = dict(series=series, method=method, seed=run["seed"], epoch=epoch,
                   ids=selected, acc=acc, f1=f1, source=str(path.relative_to(root)),
                   evidence="predictions verified; paired controls verified" if baseline is not None
                   else "predictions verified; shared archived baseline")
        # Checkpoint training time is cumulative in the full-model runner.
        if cp.get("train_s") is not None:
            row["seconds"] = cp["train_s"]
        yield row


def _el2n_pair(run, baseline):
    for key in ("seed", "steps", "initial_weights_sha256", "input_ids_sha256",
                "config", "dataset", "validation_rows", "student_parameters"):
        _require(run[key] == baseline[key], f"EL2N paired mismatch: {key}")
    _require(run["first_batch"]["rng_sha256"] == baseline["first_batch"]["rng_sha256"],
             "EL2N paired RNG mismatch")
    _require(run["mode"] == "supervised" and run["config"]["student_layers"] == 6,
             "Unexpected EL2N training protocol")


def iter_runs(root: Path) -> Iterator[dict]:
    """Yield completed allowlisted runs; root contains the exported results/.

    main-full shares five archived Random seeds and epoch 1/3/5 checkpoints.
    main-el2n-1ep and main-el2n-3ep have a six-layer student and must stay separate
    from the full-model series. EL2N metrics are checked against confusion counts,
    because individual validation predictions were not preserved there.
    """
    root = Path(root)
    results = root / "results"
    baselines = {}
    for seed in range(42, 47):
        path = (results / "semdedup" / ("baseline" if seed < 44 else "extension/training")
                / f"{seed}-random.json")
        baselines[seed] = (_read(path), path)
        yield from _prediction_rows(root, path, FULL_SERIES, "random")
    for seed in (42, 43):
        baseline, bp = baselines[seed]
        path = results / "forgetting-score/paired-validation" / f"{seed}-forgetting.json"
        # These archived runs preserve only epoch 5, despite the later docs' epoch study.
        yield from _prediction_rows(root, path, FULL_SERIES, "forgetting", baseline, bp)
        historical = _read(path.with_name(f"{seed}-random.json"))
        _paired(historical, baseline, bp)
        acc, f1 = _prediction_metrics(historical, historical)
        final = baseline["checkpoints"][-1]
        _require(acc == 100 * final["accuracy"] and
                 math.isclose(f1, 100 * final["macro_f1"], abs_tol=1e-10),
                 "Historical random differs from shared baseline")
    for seed in range(42, 47):
        baseline, bp = baselines[seed]
        phase = "full" if seed < 44 else "extension"
        path = results / f"semdedup/{phase}/training/{seed}-semdedup.json"
        yield from _prediction_rows(root, path, FULL_SERIES, "semdedup", baseline, bp)
        weighted_ids = None
        for arm in ("gradmatch-unweighted", "gradmatch-weighted"):
            path = results / f"gradmatch/series/training/{seed}-{arm}.json"
            run = _read(path)
            if weighted_ids is None:
                weighted_ids = run["selected"]
            _require(run["selected"] == weighted_ids, "GradMatch arm IDs differ")
            yield from _prediction_rows(root, path, FULL_SERIES, arm, baseline, bp)
    for folder, filename, method in (
        ("seed42-v4/raw/full", "42-less.json", "less"),
        ("quota-seed42/raw", "42-less_quota.json", "less-quota"),
    ):
        baseline, bp = baselines[42]
        path = results / "less" / folder / "training" / filename
        yield from _prediction_rows(root, path, FULL_SERIES, method, baseline, bp)
    # Audit the replacement intervention from the saved train-ID sets.
    for seed in (42, 43):
        base = results / "el2n" / str(seed)
        original = _read(base / "el2n/selection.json")
        hybrid = _read(base / "trimmed/selection.json")
        control = _read(base / "random-removal/selection.json")
        o, h, c = (set(x["selected_ids"]) for x in (original, hybrid, control))
        removed, added = o - h, h - o
        _require(len(removed) == len(added) == 1346, "Hybrid replacement budget mismatch")
        _require(removed == set(original["selected_ids"][:1346]),
                 "Hybrid did not remove the saved highest-ranked 20%")
        _require(set(control["added_ids"]) == added == c - o,
                 "Control did not add the same IDs")
        _require(set(control["removed_ids"]) == o - c and len(o - c) == 1346,
                 "Control removal IDs mismatch")
        _require(hybrid["selected_label_counts"] == control["selected_label_counts"],
                 "Hybrid/control class counts mismatch")
    for epochs in (1, 3):
        for seed in (42, 43):
            base = results / "el2n"
            phase = base / (str(seed) if epochs == 1 else f"three-epochs/{seed}")
            baseline = _read(phase / "random/metrics.json")
            arms = ("random", "el2n", "trimmed", "random-removal") if epochs == 1 else ("random", "el2n")
            for arm in arms:
                path = phase / arm / "metrics.json"
                run = _read(path)
                _el2n_pair(run, baseline)
                _require(run["steps"] == 421 * epochs, "Incomplete EL2N run")
                selection = _read(base / str(seed) / arm / "selection.json")
                selected = _ids(selection["selected_ids"])
                _require(run["k"] == selection["k"] == 6734, "EL2N budget mismatch")
                _require(run["selected_label_counts"] == selection["selected_label_counts"],
                         "EL2N selected label counts mismatch")
                _require(run["input_ids_sha256"] == selection["input_ids_sha256"],
                         "EL2N input ID SHA mismatch")
                _metrics(run["confusion_matrix"], run)
                checkpoints = run.get("epoch_metrics", [dict(run, epoch=1)])
                _require([cp["epoch"] for cp in checkpoints] == list(range(1, epochs + 1)),
                         "Missing or duplicate EL2N checkpoints")
                _require(checkpoints[-1]["confusion_matrix"] == run["confusion_matrix"],
                         "EL2N final checkpoint matrix mismatch")
                cumulative = 0.0
                for cp in checkpoints:
                    acc, f1 = _metrics(cp["confusion_matrix"], cp)
                    row = dict(series=f"main-el2n-{epochs}ep",
                               method={"trimmed": "el2n-hybrid", "random-removal": "el2n-random-removal"}.get(arm, arm),
                               seed=seed, epoch=cp["epoch"], ids=selected, acc=acc, f1=f1,
                               source=str(path.relative_to(root)),
                               evidence="confusion matrix and paired controls verified; no individual predictions")
                    # EL2N epoch_metrics train_s is per epoch, unlike full-model checkpoints.
                    if cp.get("train_s") is not None:
                        cumulative += cp["train_s"]
                        row["seconds"] = cumulative
                    elif epochs == 1 and run.get("time", {}).get("train_s") is not None:
                        row["seconds"] = run["time"]["train_s"]
                    yield row


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for record in iter_runs(args.root):
        print(json.dumps(record, ensure_ascii=False))
