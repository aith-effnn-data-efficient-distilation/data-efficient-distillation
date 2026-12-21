"""Package the Facility Location proxy ablation for Kaggle."""

import json

from scripts.build_facility_notebook import ROOT, build_paired_selection

DESTINATION = ROOT / "notebooks/kaggle-facility-proxy.ipynb"


def build_facility_proxy():
    return build_paired_selection("facility_proxy", extra_modules=("facility_location.py",),
                                  facility_epsilon=0.1, proxy_layers=6)


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_facility_proxy(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
