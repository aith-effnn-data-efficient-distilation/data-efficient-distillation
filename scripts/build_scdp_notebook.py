"""Build a standalone private Kaggle notebook from the archived SST-2 controls."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from methods.kcenter import random_ids
from methods.selection_followup import ids_hash
from scripts.build_kcenter_notebook import ROOT, build
from scripts.build_sst_final_notebooks import INPUTS, RESULTS, core_support, read_json

ARCHIVES = (RESULTS / "5-sentence-kd/full", RESULTS / "6-sentence-kd-confirm/full")
ARCHIVED = ROOT / "notebooks/kaggle-scdp.ipynb"
DESTINATION = ROOT / "notebooks/kaggle-scdp-rebuilt.ipynb"
ZERO_DESTINATION = ROOT / "notebooks/kaggle-scdp-zero.ipynb"


def controls(archives=ARCHIVES, *, with_kd=True):
    """Check the archived reference before allocating GPU time."""
    configs, reference = [], {}
    sources = {"training_runner_sha256": "selection_followup.py",
               "shared_runner_sha256": "kcenter.py", "runner_sha256": "sst_series_factorial.py"}
    lock = hashlib.sha256((ROOT / "env/kaggle.lock.txt").read_bytes()).hexdigest()
    evaluation = None
    for folder in archives:
        run = read_json(folder / "run.json")
        cfg = run["config"]
        if run["status"] != "ok" or run["stage"] != "complete" or read_json(folder / "env.json")["lock_sha256"] != lock:
            raise ValueError(f"Incomplete or incompatible environment for {folder}")
        for field, name in sources.items():
            if hashlib.sha256((ROOT / "methods" / name).read_bytes()).hexdigest() != run[field]:
                raise ValueError(f"Changed archived runner {name}")
        settings = {k: v for k, v in cfg.items() if k != "seeds"}
        if configs and configs[0] != settings:
            raise ValueError("Incompatible reference protocols")
        configs.append(settings)
        if with_kd and read_json(folder / "teacher-provenance.json") != read_json(archives[0] / "teacher-provenance.json"):
            raise ValueError("Different OOF teacher caches")
        n = cfg["expected_train_size"]
        budget = math.floor(cfg["fraction"] * n)
        for seed in cfg["seeds"]:
            if str(seed) in reference:
                raise ValueError("Repeated reference seed")
            ids = random_ids(list(range(n)), budget, seed)
            control = read_json(folder / f"{seed}-random.json")
            for name in (["random", "random-kd"] if with_kd else ["random"]):
                arm = read_json(folder / f"{seed}-{name}.json")
                identity = ids_hash([arm["validation_ids"], arm["labels"]])
                if evaluation is None:
                    evaluation = identity
                if (arm["status"] != "ok" or arm["phase"] != "full" or arm["seed"] != seed
                        or arm["method"] != name or arm["selected_ids"] != ids
                        or arm["init_sha256"] != control["init_sha256"] or identity != evaluation
                        or len(arm["labels"]) != cfg["validation_size"]
                        or any(arm["checkpoints"][str(e)]["steps"] != math.ceil(budget/cfg["batch_size"]) * e
                               for e in cfg["report_epochs"])):
                    raise ValueError(f"Incompatible reference {seed}-{name}")
            reference[str(seed)] = dict(random_sha256=ids_hash(ids), init_sha256=control["init_sha256"])
    return dict(configs[0], seeds=list(map(int, reference))), reference, evaluation


def notebook(settings):
    with_kd = "scdp-kd" in settings["arms"]
    cfg, by_seed, evaluation = controls(with_kd=with_kd)
    cfg.update(group="scdp", **settings)
    if not set(map(str, cfg["seeds"])).issubset(by_seed):
        raise ValueError("Missing reference seed")
    reference = {k: cfg[k] for k in ("dataset_revision", "model_revision", "fraction")}
    support = core_support()
    for name in ("scdp_selector.py", "sst_series_factorial.py"):
        support[name] = (ROOT / "methods" / name).read_text()
    support["saved-selections.json"] = json.dumps(dict(reference, by_seed=by_seed, evaluation=evaluation))
    support["features.txt"] = (INPUTS / "features.txt").read_text()
    if with_kd:
        support["teacher-logits.txt"] = (INPUTS / "teacher-logits.txt").read_text()
        support["teacher-provenance.json"] = (ARCHIVES[0] / "teacher-provenance.json").read_text()
    book = build(experiment="scdp", config=cfg, support_files=support, runner_args=("saved-selections.json",))
    title = "SCDP · SST-2 · 10%"
    if cfg["scdp"].get("zero_policy") == "separate":
        title += " · Separate zero TF-IDF rows"
    book["cells"].insert(0, dict(cell_type="markdown", id="instructions", metadata={}, source=[
        f"# {title}\n",
        "Private Kaggle notebook. Enable Internet and T4 GPU. Run all cells. "
        "The full run checks smoke first. Use phase 'smoke' to stop there. "
        "Use arms ['scdp'] for gold only. Download the entire output directory.\n"]))
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scdp.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = read_json(args.config)
    separate = settings["scdp"].get("zero_policy") == "separate"
    dest = args.output or (ZERO_DESTINATION if separate else DESTINATION)
    if dest.resolve() == ARCHIVED.resolve():
        parser.error("Keep the original Kaggle notebook intact. Choose another output path.")
    dest.write_text(json.dumps(notebook(settings), ensure_ascii=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")
