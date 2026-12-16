"""Rebuild the successful SST-2 confirm and compact factorial Kaggle notebooks.

The readers use only archived repository inputs and the exact OOF Teacher cache:
``results/sst-series/inputs/features.txt`` (compact features) and
``results/sst-series/inputs/teacher-logits.txt`` (lossless zlib+base64 float32
logits). No logits are recomputed or rounded.
"""

import base64
import json
import zlib
from pathlib import Path

from methods.selection_followup import ids_hash
from scripts.build_kcenter_notebook import ROOT, build


RESULTS = ROOT / "results/sst-series"
INPUTS = RESULTS / "inputs"
NOTEBOOKS = ROOT / "notebooks"

CORE_FILES = ("kcenter.py", "selection_followup.py", "ccs.py", "distillation_random.py")

OVERVIEW = {
    "confirm": (
        "# Confirmation: Random / Sentence-Level / CCS\n\n"
        "15 full Student runs on seeds 45–49. Finalists frozen from the three archived pilots; "
        "no Add Input required. Same locked environment, selector and trainer. GPU T4, Internet on. "
        "Official validation reused; this is seed robustness, not independent test. CCS timing uses "
        "cached scores; historical preparation cost must be reported separately.\n"
    ),
    "compact": (
        "# Sentence-Level + Knowledge Distillation: 2 × 2 factorial study\n\n"
        "Random, Sentence-Level, Random+KD, Sentence-Level+KD; 12 full Student runs, seeds 42–44. "
        "Uses the exact OOF teacher logits from results_3_signals.zip in a lossless compact float32 "
        "binary cache, checked against the original JSON SHA-256. Only unused CCS scores are removed "
        "from the feature cache. No Add Input, no teacher retraining. Internet and GPU required.\n"
    ),
    "confirm_kd": (
        "# Sentence-Level + Knowledge Distillation: confirmation on new seeds\n\n"
        "Random, Sentence-Level, Random+KD, Sentence-Level+KD; 20 full Student runs, seeds 45–49. "
        "Three epochs, with checkpoints after epochs 1 and 3. Uses the identical lossless OOF Teacher "
        "cache and pinned training code from the completed seed 42–44 factorial experiment. No Add "
        "Input, no Teacher retraining. Internet and GPU required. Download the entire output as a "
        "separate archive.\n"
    ),
}

DESTINATIONS = {
    "confirm": NOTEBOOKS / "kaggle-4-confirm-fixed.ipynb",
    "compact": NOTEBOOKS / "kaggle-5-sentence-kd-compact.ipynb",
    "confirm_kd": NOTEBOOKS / "kaggle-6-sentence-kd-confirm.ipynb",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def core_support():
    return {name: (ROOT / "methods" / name).read_text(encoding="utf-8") for name in CORE_FILES}


def saved_selections(config):
    reference = {key: config[key] for key in ("dataset_revision", "model_revision", "fraction")}
    reference["by_seed"] = {}
    for seed in (42, 43, 44):
        arm = read_json(ROOT / f"results/ccs/full/{seed}-random.json")
        reference["by_seed"][str(seed)] = {"random_sha256": ids_hash(arm["selected_ids"])}
    return json.dumps(reference)


def compact_features():
    return (INPUTS / "features.txt").read_bytes().decode("ascii")


def confirm_features():
    compact = json.loads(zlib.decompress(base64.b64decode(compact_features().encode("ascii"))))
    scorer = read_json(ROOT / "results/ccs/full/scorer.json")
    if scorer["train_ids_sha256"] != ids_hash(list(range(67349))):
        raise ValueError("Unexpected CCS scorer train IDs")
    if len(compact["full"]) != 6801 or len(compact["lengths"]) != 67349:
        raise ValueError("Unexpected compact feature cache")
    data = dict(compact, scores=scorer["difficulty"])
    packed = zlib.compress(json.dumps(data, separators=(",", ":")).encode())
    return base64.b64encode(packed).decode("ascii")


def _assemble(*, config, runner, support, prefix, overview, compact, trailing_newline):
    built = build(experiment="sst_series", config=config, support_files=support,
                  runner_args=("saved-selections.json",))
    config_source = "".join(built["cells"][0]["source"])
    generated_run = "".join(built["cells"][1]["source"])
    bootstrap = generated_run[generated_run.index("\nimport hashlib") + 1:]
    bootstrap = bootstrap.replace('("sst_series-" + CONFIG["phase"])',
                                  f'("{prefix}-" + CONFIG["phase"])')
    lock = (ROOT / "env/kaggle.lock.txt").read_text(encoding="utf-8")
    run_source = (f"LOCK_TEXT = {lock!r}\n\nRUNNER = {runner!r}\n\n"
                  f"SUPPORT_FILES = {support!r}\n\n") + bootstrap
    book = {
        "cells": [
            {"cell_type": "markdown", "metadata": {},
             "source": overview.splitlines(keepends=True), "id": "overview"},
            {"cell_type": "code", "id": "config", "metadata": {},
             "source": config_source.splitlines(keepends=True),
             "execution_count": None, "outputs": []},
            {"cell_type": "code", "id": "run", "metadata": {},
             "source": run_source.splitlines(keepends=True),
             "execution_count": None, "outputs": []},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    compile(runner, "runner", "exec")
    dump = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) if compact else
            json.dumps(book, ensure_ascii=False, indent=1))
    return dump + ("\n" if trailing_newline else ""), book


def build_confirm():
    config = read_json(RESULTS / "4-confirm/full/run.json")["config"]
    runner = (ROOT / "methods/sst_series_confirm.py").read_text(encoding="utf-8")
    support = core_support()
    support["saved-selections.json"] = saved_selections(config)
    support["features.txt"] = confirm_features()
    support["confirm-provenance.json"] = json.dumps(
        read_json(RESULTS / "4-confirm/full/confirm-provenance.json"))
    text, _ = _assemble(config=config, runner=runner, support=support, prefix="confirm-fixed",
                        overview=OVERVIEW["confirm"], compact=False, trailing_newline=False)
    return text


def _factorial(series, overview_key, trailing_newline):
    config = read_json(RESULTS / series / "full/run.json")["config"]
    runner = (ROOT / "methods/sst_series_factorial.py").read_text(encoding="utf-8")
    support = core_support()
    support["saved-selections.json"] = saved_selections(config)
    support["features.txt"] = compact_features()
    support["teacher-provenance.json"] = json.dumps(
        read_json(RESULTS / series / "full/teacher-provenance.json"))
    support["teacher-logits.txt"] = (INPUTS / "teacher-logits.txt").read_bytes().decode("ascii")
    prefix = "sentence-kd-confirm" if overview_key == "confirm_kd" else "sentence-kd"
    text, _ = _assemble(config=config, runner=runner, support=support, prefix=prefix,
                        overview=OVERVIEW[overview_key], compact=overview_key == "compact",
                        trailing_newline=trailing_newline)
    return text


def build_sentence_kd_compact():
    return _factorial("5-sentence-kd", "compact", trailing_newline=False)


def build_sentence_kd_confirm():
    return _factorial("6-sentence-kd-confirm", "confirm_kd", trailing_newline=True)


BUILDERS = {
    "confirm": build_confirm,
    "compact": build_sentence_kd_compact,
    "confirm_kd": build_sentence_kd_confirm,
}


def main():
    for key, builder in BUILDERS.items():
        DESTINATIONS[key].write_text(builder(), encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
