"""Verify the repeated factorial series and compare its arms on the labelled SST-2 test split."""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from .compare_scdp import CONTROL_METHODS, CORE_CONFIG, KD_CONFIG, arm_errors, checkpoint, metrics
from .report_analysis import CONTROL, LATER, PILOT, read, require, save
from .report_encode import sha

ROOT = Path("results/test-eval")
CONFIRM = Path("results/sst-series/6-sentence-kd-confirm/full")
SEEDS = PILOT + LATER
# The first pair was fixed as the primary comparison before the run, together with the interval rule.
CONTRASTS = [("sentence-kd", "random"), ("sentence-kd", "random-kd"), ("sentence-kd", "sentence"),
             ("random-kd", "random"), ("sentence", "random")]


def check_runs(root=ROOT):
    baseline, done = read(CONTROL / "run.json"), []
    for path in sorted(root.glob("run-*.json")):
        run = read(path)
        require(run["status"] == "ok" and run["stage"] == "complete", path)
        for name in CORE_CONFIG + KD_CONFIG:
            require(run["config"][name] == baseline["config"][name], (path, name))
        for name in ("shared_runner_sha256", "training_runner_sha256"):
            require(run[name] == baseline[name], (path, name))
        require(run["runner_sha256"] == sha(Path("methods/test_eval.py")), path)
        done += [(row["seed"], row["method"]) for row in run["completed"] if row["phase"] == "full"]
    require(sorted(done) == sorted((s, m) for s in SEEDS for m in CONTROL_METHODS), "Incomplete series")
    require(read(root / "env.json")["lock_sha256"] == sha(Path("env/kaggle.lock.txt")), "lock")
    return baseline["config"]


def load(root=ROOT):
    """Return test and validation correctness. Every repeated run must reproduce its published twin."""
    cfg, test = check_runs(root), read(root / "test.json")
    ids, gold = [r["idx"] for r in test], [r["label"] for r in test]
    rows, correct = [], {"test": {}, "validation": {}}
    for seed in SEEDS:
        for method in CONTROL_METHODS:
            name = f"{seed}-{method}.json"
            arm, old = read(root / "full" / name), read((CONTROL if seed in PILOT else CONFIRM) / name)
            errors = arm_errors(arm, cfg, seed, method)
            require(not errors, errors)
            for field in ("init_sha256", "selected_ids", "validation_ids", "labels", "gpu"):
                require(arm[field] == old[field], (name, field))
            for epoch in cfg["report_epochs"]:
                cp = arm["checkpoints"][str(epoch)]
                checkpoint(arm, cfg, epoch)
                require(cp["predictions"] == old["checkpoints"][str(epoch)]["predictions"], (name, epoch))
                require(cp["test_ids"] == ids and cp["test_labels"] == gold, (name, "test rows"))
                for split, labels, predictions in (("test", gold, cp["test_predictions"]),
                                                   ("validation", arm["labels"], cp["predictions"])):
                    m = metrics(labels, predictions)
                    if split == "test":
                        require(np.isclose(m["accuracy"], cp["test_accuracy"], atol=1e-12, rtol=0), name)
                    y, p = np.array(labels), np.array(predictions)
                    correct[split][method, seed, epoch] = y == p
                    rows.append(dict(split=split, seed=seed, epoch=epoch, method=method, n=len(y),
                                     correct=m["correct"], acc=100*m["accuracy"], f1=100*m["macro_f1"],
                                     recall_neg=100*(p[y == 0] == 0).mean(),
                                     recall_pos=100*(p[y == 1] == 1).mean()))
    return rows, correct


def intervals(diff, sizes=None, draws=5000):
    """95% intervals in p.p.: paired t over seeds, and a two-way bootstrap over seeds and groups of examples.

    Rows of diff are seeds. Columns are sums over a group with sizes[j] examples, or single examples by default.
    """
    n, k = diff.shape
    sizes = np.ones(k) if sizes is None else np.asarray(sizes)
    d = diff.sum(axis=1) / sizes.sum()
    half = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
    rng = np.random.default_rng(0)
    means = []
    for _ in range(draws):
        seeds, groups = rng.integers(0, n, n), rng.integers(0, k, k)
        means.append(diff[seeds].mean(axis=0)[groups].sum() / sizes[groups].sum())
    return (d.mean() - half, d.mean() + half), tuple(np.percentile(means, [2.5, 97.5]))


def contrasts(correct):
    rows = []
    for split, arms in correct.items():
        for epoch in (1, 3):
            for a, b in CONTRASTS:
                diff = 100 * np.array([arms[a, s, epoch].astype(float) - arms[b, s, epoch] for s in SEEDS])
                d = diff.mean(axis=1)
                t, boot = intervals(diff)
                low, high = max(t, boot, key=lambda x: x[1] - x[0])  # the wider interval decides
                rows.append(dict(split=split, epoch=epoch, method=a, control=b, n=len(d), acc_pp=d.mean(),
                                 sd_pp=d.std(ddof=1), low=low, high=high, t_low=t[0], t_high=t[1],
                                 boot_low=boot[0], boot_high=boot[1], wins=int((d > 0).sum()),
                                 ties=int((d == 0).sum())))
    return rows


def main(root, out):
    rows, correct = load(root)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "scores.csv", rows)
    effects = contrasts(correct)
    save(out / "contrasts.csv", effects)
    for r in effects:
        if r["epoch"] == 3:
            print(f"{r['split']:10} {r['method']} - {r['control']}: {r['acc_pp']:+.2f} "
                  f"[{r['low']:+.2f}; {r['high']:+.2f}], {r['wins']}/{r['n']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    main(args.root, args.out)
