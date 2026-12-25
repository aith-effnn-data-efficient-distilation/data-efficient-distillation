"""Compare the factorial arms on SST test fragments. The rules are fixed in docs/fragments.md."""
import argparse
from pathlib import Path

import numpy as np

from .analyze_test_eval import CONTRASTS, SEEDS, intervals, load
from .compare_scdp import CONTROL_METHODS
from .report_analysis import read, require, save
from .report_encode import sha

ROOT = Path("results/fragment-eval")
EPOCHS = (1, 3)
PRIMARY = ("sentence-kd", "random-kd")
LENGTHS = {"all": (1, 10**6), "1-4": (1, 4), "5-9": (5, 9), "10+": (10, 10**6)}


def verify_shards(runs):
    """Validate the manifests written on the machines running the repeated series."""
    test_sha = sha(runs / "test.json")
    reports = sorted(runs.glob("run-*.json"))
    require(reports, "Missing run reports")
    for report in reports:
        manifest = report.with_suffix(".sha256")
        require(manifest.is_file(), f"Missing evaluation checksums: {manifest}")
        expected = [f"{test_sha}  test.json", f"{sha(report)}  run.json"]
        for row in read(report)["completed"]:
            if row["phase"] == "full":
                name = f"full/{row['seed']}-{row['method']}.json"
                expected.append(f"{sha(runs / name)}  {name}")
        require(sorted(manifest.read_text().splitlines()) == sorted(expected),
                f"Evaluation input or outputs differ from {manifest}")


def pack(runs, out):
    """Verify complete run files against the published series, then keep one bit per answer."""
    evaluated, expected = ([(r["idx"], r["sentence"], r["label"]) for r in read(path)]
                           for path in (runs / "test.json", out / "fragments.json"))
    require(evaluated == expected, "The runs were evaluated on other texts")
    verify_shards(runs)
    correct = load(runs)[1]["test"]
    bits = np.array([[[correct[m, s, e] for e in EPOCHS] for m in CONTROL_METHODS] for s in SEEDS])
    np.savez_compressed(out / "correct.npz", bits=np.packbits(bits, axis=-1), rows=bits.shape[-1])


def unpack(root=ROOT):
    """Correctness by seed, method, epoch and fragment."""
    with np.load(root / "correct.npz") as f:
        return np.unpackbits(f["bits"], axis=-1, count=int(f["rows"])).astype(bool)


def analyze(correct, fragments):
    label = np.array([r["label"] for r in fragments])
    group = np.array([r["group"] for r in fragments])
    words = np.array([len(r["sentence"].split()) for r in fragments])
    scores, effects = [], []
    for name, (low, high) in LENGTHS.items():
        mask = (words >= low) & (words <= high)
        _, column = np.unique(group[mask], return_inverse=True)
        sizes = np.bincount(column)
        for e, epoch in enumerate(EPOCHS):
            arms = {m: correct[:, i, e][:, mask].astype(float) for i, m in enumerate(CONTROL_METHODS)}
            for m, right in arms.items():
                recall = [100 * right[:, label[mask] == c].mean() for c in (0, 1)]
                scores.append(dict(words=name, epoch=epoch, method=m, n=int(mask.sum()), acc=100*right.mean(),
                                   recall_neg=recall[0], recall_pos=recall[1]))
            for a, b in CONTRASTS:
                diff = 100 * (arms[a] - arms[b])
                sums = np.array([np.bincount(column, weights=row) for row in diff])
                t, boot = intervals(sums, sizes)
                wide = max(t, boot, key=lambda x: x[1] - x[0])  # the wider interval decides
                d = diff.mean(axis=1)
                effects.append(dict(words=name, epoch=epoch, method=a, control=b, primary=int(
                    (name, epoch, a, b) == ("all", 3, *PRIMARY)), n=len(d), sentences=len(sizes), acc_pp=d.mean(),
                    sd_pp=d.std(ddof=1), low=wide[0], high=wide[1], t_low=t[0], t_high=t[1], boot_low=boot[0],
                    boot_high=boot[1], wins=int((d > 0).sum()), ties=int((d == 0).sum())))
    return scores, effects


def main(args):
    if args.runs:
        pack(args.runs, args.root)
    scores, effects = analyze(unpack(args.root), read(args.root / "fragments.json"))
    save(args.root / "scores.csv", scores)
    save(args.root / "contrasts.csv", effects)
    for r in effects:
        if r["epoch"] == 3:
            print(f"{'*' if r['primary'] else ' '} {r['words']:4} {r['method']} - {r['control']}: {r['acc_pp']:+.2f} "
                  f"[{r['low']:+.2f}; {r['high']:+.2f}], {r['wins']}/{r['n']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--runs", type=Path, help="folder with complete run files, needed only to rebuild correct.npz")
    main(p.parse_args())
