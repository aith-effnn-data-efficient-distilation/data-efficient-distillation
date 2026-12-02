"""Package the SST-2 follow-up and its fixed train IDs for Kaggle."""

import json

from methods.selection_followup import ids_hash
from scripts.build_kcenter_notebook import ROOT, build

DESTINATION = ROOT / "notebooks/kaggle-selection-followup.ipynb"


def build_followup():
    previous = ROOT / "results/kcenter/full"

    def read(name):
        return json.loads((previous / f"{name}.json").read_text(encoding="utf-8"))

    run = read("run")
    if run["status"] != "ok" or run["phase"] != "full":
        raise ValueError("Expected the completed full K-Center run")
    baseline = run["config"]
    saved = {key: baseline[key] for key in ("dataset_revision", "model_revision", "fraction")}
    saved["by_seed"] = {}
    for seed in baseline["pair_seeds"]:
        kcenter, random = read(f"{seed}-kcenter"), read(f"{seed}-random")
        saved["by_seed"][str(seed)] = {
            "kcenter_ids": kcenter["selected_ids"],
            "random_sha256": ids_hash(random["selected_ids"]),
            "kcenter_selection_s": kcenter["score_s"] + kcenter["select_s"],
        }

    config = {key: baseline[key] for key in (
        "dataset", "dataset_revision", "subset", "model", "model_revision", "max_length",
        "learning_rate", "train_file", "validation_file", "expected_train_size", "validation_size",
        "fraction", "student_layers", "batch_size", "weight_decay", "python", "visible_device",
        "device", "cpu_threads", "smoke_train_size", "smoke_validation_size",
    )}
    config.update(phase="full", report_epochs=[1, 3], seeds=[42, 43, 44], full_train_seed=42, tfidf_strata=5)
    book = build(
        experiment="selection_followup",
        config=config,
        support_files={
            "kcenter.py": (ROOT / "methods/kcenter.py").read_text(encoding="utf-8"),
            "saved-selections.json": json.dumps(saved, separators=(",", ":")),
        },
        runner_args=("saved-selections.json",),
    )
    return book


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_followup(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
