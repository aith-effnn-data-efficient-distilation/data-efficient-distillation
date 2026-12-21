"""Private Kaggle entry point for paired selection and OOF sensitivity studies."""
import base64
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distillation_random as kd
import kcenter as core
import selection_followup as training
from sst_series_factorial import cached_teacher, read, select


def schedule(cfg):
    seeds, arms = cfg["seeds"], cfg["arms"]
    runs = [("smoke", seeds[0], arms)]
    if cfg["phase"] == "full":
        runs.extend(("full", s, arms[::-1] if i % 2 else arms) for i, s in enumerate(seeds))
    return runs


def prepare(phase, model, train_path, val_path, section, *, cfg, saved_path):
    for key, path in (("train", train_path), ("validation", val_path)):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != cfg["split_sha256"][key]:
            raise ValueError(f"Unexpected {key} parquet")
    if cfg["teacher_mode"] == "grouped":
        from grouped_oof import fit
        limit = cfg["smoke_train_size"] if phase == "smoke" else None
        train = core.read_split(train_path, cfg["expected_train_size"], limit)
        fit(cfg, model, train, section)
    else:
        _, meta = cached_teacher(saved_path, cfg)
        core.write_json(section / "teacher-provenance.json", meta)


def main():
    config, output, saved_path = map(Path, sys.argv[1:4])
    cfg = read(config)
    references = training.read_saved(saved_path, cfg)
    if len(sys.argv) == 4:
        training.run_study(config, cfg, output, saved_path, entry_path=__file__,
                           schedule_for=schedule, supervision="per_arm",
                           prepare_phase=partial(prepare, cfg=cfg, saved_path=saved_path))
        return

    phase, seed, method, model, train, val = sys.argv[4:]
    section = output / phase
    features = saved_path.with_name("features.txt").read_bytes()
    if hashlib.sha256(features).hexdigest() != cfg["features_sha256"]:
        raise ValueError("Unexpected features")
    data = json.loads(zlib.decompress(base64.b64decode(features)))
    options = {}
    if method.endswith("-kd"):
        if cfg["teacher_mode"] == "grouped":
            from grouped_oof import load_teacher
            teacher = load_teacher(section)
        else:
            teacher, _ = cached_teacher(saved_path, cfg)
        options.update(training_targets=lambda ids, labels: [[y, *teacher[i]] for i,y in zip(ids, labels)],
                       optimization_step=partial(kd.distillation_step, temperature=cfg["temperature"],
                                                 weight=cfg["distillation_weight"]))
    training.run_arm(cfg, phase, int(seed), method, model, train, val, references if phase=="full" else {},
                     section, selector=partial(select, data=data), **options)
    if phase == "full":
        result = read(section / f"{seed}-{method}.json")
        ref = references[seed]
        if (result["init_sha256"] != ref["init_sha256"] or
                training.ids_hash(result["selected_ids"]) != ref["expected"][method] or
                training.ids_hash([result["validation_ids"], result["labels"]]) != ref["evaluation"]):
            raise ValueError("Run differs from frozen pairing")


if __name__ == "__main__":
    main()
