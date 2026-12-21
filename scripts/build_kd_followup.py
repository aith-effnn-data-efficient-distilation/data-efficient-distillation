"""Build standalone notebooks from pinned team inputs. Run from the repository root."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

from methods.selection_followup import ids_hash
from methods.sst_series_factorial import select
from scripts.build_scdp_notebook import ARCHIVES, controls
from scripts.build_sst_final_notebooks import _assemble, compact_features, core_support, INPUTS, read_json, RESULTS


def prepare_inputs(settings):
    cfg, refs, evaluation = controls()
    mode = settings["teacher_mode"]
    if mode not in ("cached", "grouped"):
        raise ValueError("Unknown teacher mode")
    features = compact_features()
    data = json.loads(zlib.decompress(base64.b64decode(features)))
    cfg.update(settings, split_sha256=read_json("configs/scdp.json")["split_sha256"],
               features_sha256=hashlib.sha256(features.encode()).hexdigest())
    train = dict(idx=list(range(len(data["labels"]))), label=data["labels"])
    budget = int(len(train["idx"]) * cfg["fraction"])
    by_seed = {}
    for seed in cfg["seeds"]:
        folder, = [d for d in ARCHIVES if (d / f"{seed}-sentence.json").exists()]
        sentence = read_json(folder / f"{seed}-sentence.json")["selected_ids"]
        bins = 2*np.array(data["lengths"]) + data["labels"]
        expected = {}
        for method in cfg["arms"]:
            selected, _, _ = select(train, cfg, seed, method, budget, refs, None, None, data=data)
            if method.startswith("matched"):
                if not np.array_equal(np.sort(bins[sentence]), np.sort(bins[selected])):
                    raise ValueError("Selection is not length/class matched")
                old = RESULTS / "1-sentenced/full" / f"{seed}-matched.json"
            else:
                old = folder / f"{seed}-{method}.json"
            if old.exists() and read_json(old)["selected_ids"] != selected:
                raise ValueError(f"Archived ID mismatch: {old}")
            if not method.startswith("matched") and not old.exists():
                raise ValueError(f"Missing reference: {old}")
            expected[method] = ids_hash(selected)
        by_seed[str(seed)] = dict(refs[str(seed)], evaluation=evaluation, expected=expected)
    ref = {k: cfg[k] for k in ("dataset_revision", "model_revision", "fraction")}
    return cfg, dict(ref, by_seed=by_seed)


def build(settings):
    cfg, saved = prepare_inputs(settings)
    support = core_support()
    support["sst_series_factorial.py"] = Path("methods/sst_series_factorial.py").read_text()
    support["features.txt"] = compact_features()
    support["saved-selections.json"] = json.dumps(saved)
    if cfg["teacher_mode"] == "cached":
        support["teacher-provenance.json"] = (ARCHIVES[0]/"teacher-provenance.json").read_text()
        support["teacher-logits.txt"] = (INPUTS/"teacher-logits.txt").read_text()
    else:
        support["grouped_oof.py"] = Path("methods/grouped_oof.py").read_text()
    raw, _ = _assemble(config=cfg, runner=Path("methods/kd_followup.py").read_text(),
                       support=support, prefix=cfg["group"], compact=True, trailing_newline=False,
                       overview=f'# SST-2 · {cfg["group"]}\n\nPrivate T4. Internet on. Use full results only.\n')
    if len(raw.encode()) >= 1_000_000:
        raise ValueError("Oversize notebook")
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(build(read_json(args.settings)), encoding="utf-8")
