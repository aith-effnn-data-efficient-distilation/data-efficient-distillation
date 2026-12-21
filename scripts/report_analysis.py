"""Rebuild the SST-2 report from saved predictions and frozen MiniLM vectors."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from .compare_scdp import CORE_CONFIG, KD_CONFIG, PROVENANCE, build_summary, verify_files
from .report_encode import load_split
from .report_features import Features
from .report_main import iter_runs

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("results")
CONTROL = ROOT / "sst-series/5-sentence-kd/full"
MAIN = "b0d7c5a8aad84370b1d76bce8c741915af48e99f"
TEAM = "93d2cc24c39c125c9e92d4cf9e164785c841b0fa"
PILOT, LATER = tuple(range(42, 45)), tuple(range(45, 50))
FOUR = {"sentence", "ccs", "scdp", "scdp-zero"}
FAMILIES = {
    "ccs": {"ccs", "ccs25", "ccs50", "ccs75", "cutoff-only", "strata-only", "sentence-ccs"},
    "sentence": {"sentence", "sentence-random", "sentence-ccs", "matched", "longest"},
    "scdp": {"scdp", "scdp-zero"}, "facility": {"facility", "facility-proxy"},
    "signals": {"rho", "disagreement"},
}


def read(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned_tree(revision):
    """Read the immutable Git inventory once, without depending on another checkout."""
    try:
        output = subprocess.check_output(
            ["git", "ls-tree", "-rz", revision, "--", "results"], cwd=REPO)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Pinned report revision unavailable: {revision}") from error
    tree = {}
    for item in output.split(b"\0"):
        if item:
            meta, name = item.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            require(kind == "blob" and mode == "100644", (revision, name))
            tree[name.decode()] = oid
    require(tree, f"Empty pinned results tree: {revision}")
    return tree


def verify_pinned_files(root, files, tree, revision):
    """Compare original file bytes with Git blob IDs, including timing/provenance fields."""
    for name in sorted(files):
        path = root / name
        require(name in tree and path.is_file(), f"Missing pinned source: {revision}:{name}")
        data = path.read_bytes()
        oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        require(oid == tree[name], f"Provenance drift: {revision}:{name}")


def historical_sources(root, tree):
    """Require every historical arm, including replicas and the single full-train control."""
    expected = {name for name in tree if Path(name).parent.name == "full"
                and Path(name).match("[0-9]*-*.json")}
    # A new study may add its own full/ directory without changing this snapshot.
    folders = {Path(name).parent for name in expected}
    actual = {str(p.relative_to(root)) for folder in folders
              for p in (root / folder).glob("[0-9]*-*.json")}
    require(expected and actual == expected,
            f"Historical Student inventory mismatch; missing={sorted(expected - actual)}; "
            f"unexpected={sorted(actual - expected)}")
    return [str(path) for path in sorted(map(Path, expected), reverse=True)]


def verify_student_sources():
    tree = pinned_tree(TEAM)
    names = historical_sources(Path.cwd(), tree)
    # Audit the run configs, selections and teacher evidence alongside all replicas.
    folders = {str(Path(name).parent) for name in names}
    support = {name for name in tree if str(Path(name).parent) in folders and name.endswith(".json")}
    support |= {f"results/{group}/{name}.json" for group in ("scdp", "scdp-zero")
                for name in ("run", "env")}
    support |= {"results/sst-series/inputs/" + name
                for name in ("provenance.json", "features.txt", "teacher-logits.txt")}
    support.add("results/forgetting-score/seed-42/scores.csv")
    verify_pinned_files(Path.cwd(), set(names) | support, tree, TEAM)
    return [Path(name) for name in names]


def verify_main_sources(root):
    tree = pinned_tree(MAIN)
    files = [str(p.relative_to(root)) for p in (root / "results").rglob("*") if p.is_file()]
    require(files, "Missing exported main results")
    verify_pinned_files(root, files, tree, MAIN)


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def verify_checkpoint(cp, labels, steps):
    y, p = np.asarray(labels), np.asarray(cp["predictions"])
    require(len(y) == 872 and p.shape == y.shape and np.isin(p, [0, 1]).all(), "predictions")
    require(cp["steps"] == steps, "steps")
    acc = float((y == p).mean())
    f1 = st.mean(float(2*((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()))
                 for c in (0, 1))
    np.testing.assert_allclose([acc, f1], [cp["accuracy"], cp["macro_f1"]], atol=1e-10, rtol=0)
    return acc * 100, f1 * 100


def student_runs(validation):
    files = verify_student_sources()
    config = read(CONTROL / "run.json")["config"]
    teacher = read(CONTROL / "teacher-provenance.json")
    for name in ("scdp", "scdp-zero"):
        verify_files(ROOT / name)
        require(build_summary(ROOT / name)["status"] == "complete", name)
    seen, rows = {}, []
    # Prefer timings for actual arms of the two factorial series over earlier replicas.
    for path in files:
        arm = read(path)
        method, seed = arm["method"], arm["seed"]
        require(path.name == f"{seed}-{method}.json", (path, "arm identity"))
        group = path.parents[1].name
        if group == "scdp-zero":
            method = method.replace("scdp", "scdp-zero")
        if method == "kd":
            method = "legacy-kd"
        ids = arm["selected_ids"]
        k = 67349 if method == "full-train" else 6734
        require(len(ids) == arm["k"] == len(set(ids)) == k and min(ids) >= 0
                and max(ids) < 67349, path)
        require(arm["validation_ids"] == validation["idx"] and arm["labels"] == validation["label"], path)
        run = read((path.parents[1] if group.startswith("scdp") else path.parent) / "run.json")
        require(run["status"] == "ok" and run["stage"] == "complete", path)
        cfg = run["config"]
        fields = set(CORE_CONFIG) - ({"report_epochs"} if group == "kcenter" else set())
        if method.endswith("-kd") and method != "legacy-kd":
            fields.update(KD_CONFIG)
            if group.startswith("scdp") or group in ("5-sentence-kd", "6-sentence-kd-confirm"):
                meta = read(path.parent / "teacher-provenance.json")
                require(all(meta[a] == teacher[a] for a in PROVENANCE), path)
        for key in fields:
            require(cfg.get(key) == config[key], (path, key))
        checkpoints = arm["checkpoints"] if group != "kcenter" else {"1": arm}
        require(set(checkpoints) == ({"1"} if group == "kcenter" else {"1", "3"}), path)
        for epoch, cp in checkpoints.items():
            epoch = int(epoch)
            acc, f1 = verify_checkpoint(cp, arm["labels"], math.ceil(k / cfg["batch_size"]) * epoch)
            row = dict(series="student", method=method, seed=seed, epoch=epoch,
                       ids=ids, acc=acc, f1=f1, source=str(path), seconds=cp["train_s"],
                       T_s=cp["T_s"], init=arm["init_sha256"], evidence="predictions")
            key = method, seed, epoch
            fingerprint = row["init"], digest(ids), digest(cp["predictions"])
            row["repeat"] = int(key in seen)
            require(seen.setdefault(key, fingerprint) == fingerprint, (path, "repeat mismatch"))
            rows.append(row)
    lookup = {(r["method"], r["seed"], r["epoch"]): r for r in rows if not r["repeat"]}
    for r in rows:
        name, s, e = r["method"], r["seed"], r["epoch"]
        require(r["init"] == lookup["random", s, e]["init"], r["source"])
        if name.endswith("-kd"):
            base = "random" if name == "legacy-kd" else name[:-3]
            require(r["ids"] == lookup[base, s, e]["ids"], r["source"])
    return rows


def build_pairs(rows, subsets):
    by_key = {(r["series"], r["method"], r["seed"], r["epoch"]): r for r in rows
              if not r.get("repeat")}
    pairs = []
    for (series, name, seed, epoch), r in sorted(by_key.items()):
        if name == "random":
            continue
        comparisons = [("selection", "random")]
        if name == "legacy-kd":
            comparisons = [("legacy-KD", "random")]
        elif name.endswith("-kd"):
            comparisons = [("KD", name[:-3])]
            if name != "random-kd":
                comparisons += [("selection-KD", "random-kd"), ("combined", "random")]
        elif name == "gradmatch-weighted":
            comparisons = [("weighted-total", "random"), ("weights", "gradmatch-unweighted")]
        elif name == "full-train":
            comparisons = [("full", "random")]
        for effect, base in comparisons:
            ref = by_key[series, base, seed, epoch]
            if effect in ("KD", "weights", "legacy-KD"):
                require(r["subset"] == ref["subset"], (series, name, seed))
            pair = dict(series=series, method=name, control=base, effect=effect,
                        seed=seed, epoch=epoch, acc=r["acc"], f1=r["f1"],
                        delta_acc=r["acc"]-ref["acc"], delta_f1=r["f1"]-ref["f1"],
                        overlap=len(set(r["ids"]).intersection(ref["ids"])),
                        subset=r["subset"], reference=ref["subset"])
            if r["subset"] in subsets:
                for key, value in subsets[r["subset"]].items():
                    pair[key] = value - subsets[ref["subset"]][key]
            pairs.append(pair)
    return pairs


def aggregate(pairs):
    groups = defaultdict(list)
    keys = ("series", "method", "control", "effect", "epoch")
    for r in pairs:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for identity, group in groups.items():
        d = [r["delta_acc"] for r in group]
        result.append(dict(zip(keys, identity)) | dict(
            n=len(d), unique=len({r["subset"] for r in group}),
            **{key: st.mean(r[key] for r in group) for key in ("acc", "f1", "delta_acc", "delta_f1")},
            sd=st.stdev(d) if len(d)>1 else None,
            wins=sum(v>0 for v in d), ties=d.count(0), losses=sum(v<0 for v in d)))
    return result

def associations(pairs, features):
    groups = defaultdict(dict)
    for r in pairs:
        if r["series"] == "student" and r["epoch"] == 3 and r["effect"] == "selection":
            groups[r["method"]][r["seed"]] = r
    pilot = {m for m, by_seed in groups.items() if set(PILOT) <= by_seed.keys()}
    panels = {"pilot": (pilot, PILOT), "four-early": (FOUR, PILOT), "four-late": (FOUR, LATER)}
    panels.update({f"without-{f}": (pilot - methods, PILOT) for f, methods in FAMILIES.items()})
    points, stats = [], []
    for panel, (methods, seeds) in panels.items():
        current = []
        for m in sorted(methods):
            group = [groups[m][s] for s in seeds]
            current.append(dict(panel=panel, method=m, **{
                k: round(st.mean(r[k] for r in group), 12) for k in ["delta_acc", "delta_f1", *features]
            }))
        points.extend(current)
        for k in features:
            x = [r[k] for r in current]
            entry = dict(panel=panel, feature=k, n=len(current))
            for target in ["delta_acc", "delta_f1"]:
                y = [r[target] for r in current]
                entry[target] = float(spearmanr(x, y).statistic) if min(len(set(x)), len(set(y)))>1 else None
            if panel == "pilot" and k in ("internal", "coverage", "p95"):
                # Sensitivity only: correlate residual ranks after two composition controls.
                controls = np.column_stack([np.ones(len(x))] + [
                    rankdata([r[key] for r in current]) for key in ("length", "duplicates")])
                ranks = np.column_stack([rankdata(x), rankdata([r["delta_acc"] for r in current])])
                residual = ranks - controls @ np.linalg.lstsq(controls, ranks, rcond=None)[0]
                entry["adjusted_acc"] = np.corrcoef(residual.T)[0, 1]
            stats.append(entry)
    return points, stats


def main(args):
    validation = load_split(args.data, "validation")
    rows = student_runs(validation)
    print("Student checkpoints:", len(rows), flush=True)
    verify_main_sources(args.main)
    for row in iter_runs(args.main):
        if row["series"] == "main-full":
            raw = read(args.main / row["source"])
            require(raw["ids"] == validation["idx"] and raw["labels"] == validation["label"], row["source"])
        rows.append(row)
    features = Features(args.data, args.matrix, args.device)
    train_y = features.values["positive"]
    subsets = {}
    start = time.monotonic()
    for r in rows:
        r["revision"] = TEAM if r["series"] == "student" else MAIN
        if r["series"] != "main-full":
            path = Path(r["source"]) if r["series"] == "student" else args.main / r["source"]
            counts = np.bincount(train_y[r["ids"]], minlength=2)
            require(read(path)["selected_label_counts"] == {"0": int(counts[0]), "1": int(counts[1])}, path)
        r["subset"] = digest(sorted(r["ids"]))
        r["ordered"] = digest(r["ids"])
        if len(r["ids"]) == 6734 and r["subset"] not in subsets:
            subsets[r["subset"]] = features.measure(r["ids"])
            if len(subsets) % 20 == 0:
                print(len(subsets), "sets", flush=True)
    print(len(subsets), "sets in", round(time.monotonic() - start, 2), "s")
    pairs = build_pairs(rows, subsets)
    factorial = []
    for epoch in (1, 3):
        for seed in PILOT + LATER:
            arms = {r["method"]: r for r in rows if r["epoch"] == epoch and r["seed"] == seed
                    and r["series"] == "student" and not r["repeat"]}
            record = dict(epoch=epoch, seed=seed)
            for metric in ("acc", "f1"):
                a, b, c, d = [arms[m][metric] for m in ("random", "sentence", "random-kd", "sentence-kd")]
                for label, delta in zip(("selection", "kd_random", "kd_sentence", "selection_kd",
                                         "combined", "interaction"), (b-a, c-a, d-b, d-c, d-a, d-b-c+a)):
                    record[metric + "_" + label] = delta
            factorial.append(record)
    points, stats = associations(pairs, list(next(iter(subsets.values()))))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "encoder.json").write_text(json.dumps(features.info, indent=2) + "\n")
    save(args.out / "runs.csv", [{k:v for k,v in r.items() if k != "ids"} for r in rows])
    save(args.out / "subsets.csv", [dict(subset=h, **v) for h, v in subsets.items()])
    save(args.out / "factorial.csv", factorial)
    save(args.out / "pairs.csv", pairs)
    save(args.out / "summary.csv", aggregate(pairs))
    save(args.out / "points.csv", points)
    save(args.out / "correlations.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "report")
    main(p.parse_args())
