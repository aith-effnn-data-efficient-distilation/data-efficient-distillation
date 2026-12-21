"""Package CCS and its ablations as a self-contained Kaggle notebook."""

import json

from scripts.build_facility_notebook import ROOT, build_paired_selection

DESTINATION = ROOT / "notebooks/kaggle-ccs.ipynb"


def build_ccs():
    return build_paired_selection("ccs", ccs_strata=10, ccs_cutoff=0.1, scorer_epochs=2, scorer_seed=2026)


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_ccs(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
