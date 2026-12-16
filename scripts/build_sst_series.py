"""Build the first three SST-2 notebooks after scripts.analyze_sentences.

The successful confirm and compact factorial notebooks (4-6) are built from
archived repository inputs by scripts.build_sst_final_notebooks.
"""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import zlib

from methods.selection_followup import ids_hash
from scripts.build_kcenter_notebook import ROOT, build


def main():
    cfg = json.loads((ROOT / "results/distillation-random/full/run.json").read_text())["config"]
    reference = {key: cfg[key] for key in ("dataset_revision", "model_revision", "fraction")}
    reference["by_seed"] = {}
    for seed in cfg["seeds"]:
        ids = json.loads((ROOT / f"results/ccs/full/{seed}-random.json").read_text())["selected_ids"]
        reference["by_seed"][str(seed)] = dict(random_sha256=ids_hash(ids))
    data = json.loads((Path(tempfile.gettempdir()) / "sst-meta.json").read_text())
    scorer = json.loads((ROOT / "results/ccs/full/scorer.json").read_text())
    assert scorer["train_ids_sha256"] == ids_hash(list(range(67349)))
    assert len(data["full"]) == 6801
    data["scores"] = scorer["difficulty"]
    packed = zlib.compress(json.dumps(data, separators=(",", ":")).encode())
    cfg.update(study=hashlib.sha256(packed).hexdigest(), historical_ccs_s=scorer["scorer_s"])
    for i, group in enumerate(("sentences", "hybrids", "signals"), 1):
        config = dict(cfg, group=group)
        files = {name: (ROOT / "methods" / name).read_text(encoding="utf8") for name in
                 ("kcenter.py", "selection_followup.py", "ccs.py", "distillation_random.py")}
        files["saved-selections.json"] = json.dumps(reference)
        files["features.txt"] = base64.b64encode(packed).decode()
        book = build(experiment="sst_series", config=config, support_files=files,
                     runner_args=("saved-selections.json",))
        cell = book["cells"][1]
        source = "".join(cell["source"]).replace('("sst_series-" + CONFIG', f'("{group}-" + CONFIG')
        compile(source, group, "exec")
        cell["source"] = source.splitlines(keepends=True)
        path = ROOT / f"notebooks/kaggle-{i}-{group}.ipynb"
        path.write_text(json.dumps(book, indent=1, ensure_ascii=False)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
