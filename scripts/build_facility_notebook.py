"""Package the paired SST-2 Facility Location experiment for Kaggle."""

import json

from methods.selection_followup import ids_hash
from scripts.build_kcenter_notebook import ROOT, build

DESTINATION = ROOT / "notebooks/kaggle-facility-location.ipynb"


def build_paired_selection(experiment, *, extra_modules=(), **selector_config):
    previous = ROOT / "results/selection-followup/full"
    report = json.loads((previous / "run.json").read_text(encoding="utf-8"))
    if report["status"] != "ok" or report["supervision"] != "gold_labels":
        raise ValueError("Expected the completed supervised follow-up")
    config = dict(report["config"])
    del config["tfidf_strata"], config["full_train_seed"]
    config.update(embedding_batch_size=32, **selector_config)
    saved = {key: config[key] for key in ("dataset_revision", "model_revision", "fraction")}
    saved["by_seed"] = {}
    for seed in config["seeds"]:
        random = json.loads((previous / f"{seed}-random.json").read_text(encoding="utf-8"))
        saved["by_seed"][str(seed)] = {"random_sha256": ids_hash(random["selected_ids"])}
    return build(
        experiment=experiment,
        config=config,
        support_files={
            **{name: (ROOT / "methods" / name).read_text(encoding="utf-8")
               for name in ("kcenter.py", "selection_followup.py", *extra_modules)},
            "saved-selections.json": json.dumps(saved, separators=(",", ":")),
        },
        runner_args=("saved-selections.json",),
    )


def build_facility():
    return build_paired_selection("facility_location", facility_epsilon=0.1)


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_facility(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
