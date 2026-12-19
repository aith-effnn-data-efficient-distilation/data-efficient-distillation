"""Audit additional SST-2 runs and pair them with the saved factorial controls."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from methods.grouped_oof import fold_hash, load_teacher, make_folds
from methods.selection_followup import ids_hash
from .build_kd_followup import prepare_inputs
from .compare_scdp import arm_errors, checkpoint, CORE_CONFIG, KD_CONFIG
from .report_analysis import (CONTROL, PILOT, LATER, digest, read, require, save,
                              verify_student_sources)
from .report_encode import load_split, sha
from .report_features import Features

ROOT = Path("results/followup")
BASE = Path("results/sst-series")
STUDIES = {
    "pilot": dict(group="matched-ccs-kd", seeds=list(PILOT), arms=["matched-kd", "ccs-kd"]),
    "matched": read(Path("configs/matched-kd.json")),
    "grouped": read(Path("configs/grouped-kd.json")),
}


def check_run(name, folder):
    run = read(folder / "run.json")
    cfg = run["config"]
    baseline = read(CONTROL / "run.json")
    settings = STUDIES[name]
    require(run["status"] == "ok" and run["stage"] == "complete", name)
    for k in CORE_CONFIG + KD_CONFIG:
        require(cfg[k] == baseline["config"][k], (name, k))
    for k, v in settings.items():
        require(cfg[k] == v, (name, k))
    for k in ("shared_runner_sha256", "training_runner_sha256"):
        require(run[k] == baseline[k], (name, k))
    env = read(folder / "env.json")
    require(env["lock_sha256"] == sha(Path("env/kaggle.lock.txt")), name)
    require(cfg["split_sha256"] == read(Path("configs/scdp.json"))["split_sha256"], name)
    if name != "pilot":
        expected_cfg, saved = prepare_inputs(settings)
        require(cfg == expected_cfg, name)
        require(hashlib.sha256(json.dumps(saved).encode()).hexdigest() == run["saved_selections_sha256"], name)
        for seed, ref in saved["by_seed"].items():
            for method, expected in ref["expected"].items():
                arm = read(folder / "full" / f"{seed}-{method}.json")
                require(ids_hash(arm["selected_ids"]) == expected, (name, method, seed))
        require(run["runner_sha256"] == sha(Path("methods/kd_followup.py")), name)
        require(cfg["features_sha256"] == sha(BASE / "inputs/features.txt"), name)
    if name != "grouped":
        meta = folder if name == "pilot" else folder / "full"
        require(read(meta / "teacher-provenance.json") == read(CONTROL / "teacher-provenance.json"), name)
    expected = {(s, m) for s in cfg["seeds"] for m in cfg["arms"]}
    completed = [(x["seed"], x["method"]) for x in run["completed"] if x["phase"] == "full"]
    require(sorted(completed) == sorted(expected), f"Incomplete run: {name}")
    require({p.name for p in (folder / "full").glob("[0-9]*-*.json")} ==
            {f"{s}-{m}.json" for s, m in expected}, f"Wrong files: {name}")
    for row in run["completed"]:
        if row["phase"] == "full":
            arm = read(folder / "full" / f"{row['seed']}-{row['method']}.json")
            for epoch, record in row["checkpoints"].items():
                require(all(arm["checkpoints"][epoch][k] == v for k, v in record.items()), name)
    return cfg


def audit_folds(features, cfg, folder):
    seed = cfg["teacher_seed"]
    folds, groups = make_folds(features.text, seed, cfg["grouping"])
    n = len(groups)
    old = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    meta = read(folder / "teacher-provenance.json")
    require(fold_hash(folds) == meta["folds_sha256"] == cfg["folds_sha256"], "fold hash")
    np.testing.assert_array_equal(np.concatenate(folds), np.load(folder / "folds.npy"))
    y = features.values["positive"]
    require(meta["positives"] == [int(y[f].sum()) for f in folds], "fold classes")
    require(meta["sizes"] == list(map(len, folds)) and meta["rows"] == n, "fold sizes")
    for k in ("teacher_epochs", "teacher_seed", "grouping"):
        require(meta[k] == cfg[k], k)
    new_correct = np.argmax(load_teacher(folder), axis=1) == y
    old_correct = ~features.values["mismatch"]
    old_crossed = np.isin(groups, np.intersect1d(groups[old[0]], groups[old[1]]))
    rows = []
    for name, (a, b), correct in (("ID", old, old_correct), ("grouped", folds, new_correct)):
        crossed = np.intersect1d(groups[a], groups[b])
        mask = np.isin(groups, crossed)
        rows.append(dict(split=name, groups=len(set(groups)), largest=np.bincount(groups).max(),
                         split_groups=len(crossed), rows_in_split_groups=mask.sum(),
                         full_in_split_groups=(features.values["full"] & mask).sum(),
                         teacher_correct=correct.sum(), correct_in_old_split_groups=correct[old_crossed].sum(),
                         correct_full=correct[features.values["full"]].sum(),
                         size_a=len(a), positives_a=y[a].sum(), size_b=len(b), positives_b=y[b].sum()))
    return rows


def paths(seed):
    base = CONTROL if seed in PILOT else BASE / "6-sentence-kd-confirm/full"
    sources = {m: base for m in ("random", "sentence", "random-kd", "sentence-kd")}
    if seed in PILOT:
        sources.update(matched=BASE / "1-sentenced/full", ccs=BASE / "2-hybrids/full")
        studies = ("pilot", "grouped")
    else:
        studies = ("matched",)
    for method, folder in sources.items():
        yield method, method, folder / f"{seed}-{method}.json"
    for name in studies:
        for method in STUDIES[name]["arms"]:
            key = f"grouped-{method}" if name == "grouped" else method
            yield key, method, ROOT / name / "full" / f"{seed}-{method}.json"


def check_pairing(arms, bins):
    for key, arm in arms.items():
        if key.endswith("-kd"):
            gold = key.removeprefix("grouped-").removesuffix("-kd")
            require(arm["selected_ids"] == arms[gold]["selected_ids"], f"{key}: KD selection")
    for name in ("init_sha256", "validation_ids", "labels"):
        require(all(a[name] == arms["random"][name] for a in arms.values()), name)
    require(Counter(bins[arms["sentence"]["selected_ids"]]) ==
            Counter(bins[arms["matched"]["selected_ids"]]), "length/class histogram")


def scores(arm, cfg, epoch):
    metrics, times = checkpoint(arm, cfg, epoch)
    labels = arm["labels"]
    preds = arm["checkpoints"][str(epoch)]["predictions"]
    recall = [100 * sum(y == p == c for y, p in zip(labels, preds)) / labels.count(c) for c in (0, 1)]
    return dict(acc=100*metrics["accuracy"], f1=100*metrics["macro_f1"],
                recall_neg=recall[0], recall_pos=recall[1], T_s=times["T_s"])


def observations(features, val, cfg):
    rows, subsets = [], {}
    y = features.values["positive"]
    bins = 2*features.values["length"] + y
    for seed in PILOT + LATER:
        arms = {}
        for key, method, path in paths(seed):
            arm = arms[key] = read(path)
            errors = arm_errors(arm, cfg, seed, method)
            require(not errors, (path, errors))
            require(arm["validation_ids"] == val["idx"] and arm["labels"] == val["label"], path)
            ids = arm["selected_ids"]
            if ROOT in path.parents:
                require(arm["gpu"] == "Tesla T4", path)
                if ROOT / "pilot" in path.parents:
                    require(ids_hash(ids) == arm["selected_sha256"], path)
                require(arm["selected_label_counts"] == dict(Counter(map(str, y[ids]))), path)
            subset = digest(sorted(ids))
            if subset not in subsets:
                subsets[subset] = features.measure(ids)
            for epoch in cfg["report_epochs"]:
                rows.append(dict(seed=seed, epoch=epoch, method=key, source=str(path), subset=subset,
                                 **scores(arm, cfg, epoch)))
        check_pairing(arms, bins)
    return rows, [dict(subset=k, **v) for k, v in subsets.items()]


CONTRASTS = [
    ("sentence", "matched"), ("sentence-kd", "matched-kd"),
    ("matched", "random"), ("matched-kd", "random-kd"), ("matched-kd", "matched"),
    ("ccs-kd", "random-kd"), ("ccs-kd", "ccs"),
    ("sentence-kd", "random"), ("sentence-kd", "random-kd"),
    ("grouped-sentence-kd", "grouped-random-kd"),
    ("grouped-sentence-kd", "sentence-kd"), ("grouped-random-kd", "random-kd"),
]


def contrasts(rows):
    index = {(r["seed"], r["epoch"], r["method"]): r for r in rows}
    results = []
    for epoch in (1, 3):
        for a, b in CONTRASTS:
            for sample, seeds in (("pilot", PILOT), ("confirm", LATER), ("all", PILOT + LATER)):
                if any((s, epoch, m) not in index for s in seeds for m in (a, b)):
                    continue
                pairs = [(index[s, epoch, a], index[s, epoch, b]) for s in seeds]
                diffs = [x["acc"] - y["acc"] for x, y in pairs]
                row = dict(sample=sample, epoch=epoch, method=a, control=b, n=len(pairs),
                           acc=mean(x["acc"] for x, _ in pairs), control_acc=mean(y["acc"] for _, y in pairs),
                           sd_pp=stdev(diffs), wins=sum(d > 0 for d in diffs), ties=diffs.count(0))
                for metric in ("acc", "f1", "recall_neg", "recall_pos"):
                    row[metric + "_pp"] = mean(x[metric] - y[metric] for x, y in pairs)
                results.append(row)
    return results


def main(args):
    verify_student_sources()
    configs = {name: check_run(name, ROOT / name) for name in STUDIES}
    features = Features(args.data, args.matrix, args.device)
    folds = audit_folds(features, configs["grouped"], ROOT / "grouped/full")
    rows, subsets = observations(features, load_split(args.data, "validation"), configs["matched"])
    args.out.mkdir(exist_ok=True, parents=True)
    for name, records in (("folds", folds), ("scores", rows), ("subsets", subsets),
                          ("contrasts", contrasts(rows))):
        save(args.out / f"{name}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT)
    main(p.parse_args())
