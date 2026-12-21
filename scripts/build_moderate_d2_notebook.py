"""Package Moderate and D² Pruning for Kaggle."""

import json

from scripts.build_facility_notebook import ROOT, build_paired_selection

DESTINATION = ROOT / "notebooks/kaggle-moderate-d2.ipynb"


def build_moderate_d2():
    return build_paired_selection(
        "moderate_d2", extra_modules=("ccs.py", "facility_location.py", "facility_proxy.py"),
        proxy_layers=6, scorer_seed=2026, scorer_epochs=2, d2_neighbors=10, d2_block_size=256,
        tfidf_strata=5,
    )


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_moderate_d2(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
