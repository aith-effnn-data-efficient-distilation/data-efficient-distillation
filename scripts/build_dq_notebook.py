"""Package the paired Dataset Quantization experiment for Kaggle."""

import json

from scripts.build_facility_notebook import ROOT, build_paired_selection

DESTINATION = ROOT / "notebooks/kaggle-dataset-quantization.ipynb"


def build_dq():
    return build_paired_selection("dataset_quantization", dq_bins=10)


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build_dq(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
