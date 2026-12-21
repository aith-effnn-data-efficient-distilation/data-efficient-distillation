"""Package the paired Random 10% distillation experiment."""

import json

from scripts.build_facility_notebook import ROOT, build_paired_selection

DESTINATION = ROOT / "notebooks/kaggle-distillation-random.ipynb"


def build_distillation():
    return build_paired_selection("distillation_random", teacher_seed=2026, teacher_epochs=1,
                                  temperature=2.0, distillation_weight=0.5)


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_distillation(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
