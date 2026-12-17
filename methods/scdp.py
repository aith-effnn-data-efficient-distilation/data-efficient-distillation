"""Train SCDP on fixed SST-2 subsets with labels and optionally cached OOF logits."""
import base64
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distillation_random as kd
import kcenter as core
import scdp_selector
import selection_followup as training
from sst_series_factorial import cached_teacher, read


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule(cfg):
    seeds, arms = cfg["seeds"], cfg["arms"]
    if arms not in (["scdp"], ["scdp", "scdp-kd"]):
        raise ValueError("Expected scdp or paired scdp and scdp-kd")
    runs = [("smoke", seeds[0], arms)]
    if cfg["phase"] == "full":
        runs.extend(("full", seed, arms[::-1] if i % 2 else arms)
                    for i, seed in enumerate(seeds))
    return runs


def prepare(phase, model, train_path, val_path, section, *, cfg, saved_path):
    # This hook runs once per phase. Smoke deliberately exercises stratification too.
    for name, path in (("train", train_path), ("validation", val_path)):
        if digest(path) != cfg["split_sha256"][name]:
            raise ValueError(f"Unexpected {name} parquet")
    limit = cfg["smoke_train_size"] if phase == "smoke" else None
    train = core.read_split(train_path, cfg["expected_train_size"], limit)
    features = saved_path.with_name("features.txt")
    if digest(features) != cfg["features_sha256"]:
        raise ValueError("Unexpected training features")
    data = json.loads(zlib.decompress(base64.b64decode(features.read_bytes())))
    n = len(train["idx"])
    if train["idx"] != list(range(n)) or train["label"] != data["labels"][:n]:
        raise ValueError("SST-2 rows do not align with archived training IDs")
    start = perf_counter()
    distances, diagnostics = scdp_selector.scores(train["sentence"], cfg["scdp"])
    scoring_s = perf_counter() - start
    if not diagnostics.get("converged", True) or not np.isfinite(distances).all():
        raise ValueError("SCDP distances did not converge")
    file = section / "distances.npy"
    np.save(file, distances, allow_pickle=False)
    core.write_json(section / "selection.json", dict(
        train_sha256=digest(train_path), rows=n, scoring_s=scoring_s,
        distances_sha256=digest(file), diagnostics=diagnostics,
        selector_sha256=digest(scdp_selector.__file__), settings=cfg["scdp"]))
    if "scdp-kd" in cfg["arms"]:
        _, meta = cached_teacher(saved_path, cfg)
        core.write_json(section / "teacher-provenance.json", meta)


def select(train, cfg, seed, method, budget, saved, model_path, device, *, distances, features, zero_rows=None):
    if train["idx"] != list(range(len(distances))):
        raise ValueError("Unexpected train order for distance cache")
    ids, bins = scdp_selector.sample(distances, budget, seed, cfg["scdp"], zero_rows=zero_rows)

    def coverage():
        lengths = np.asarray(features["lengths"])[ids]
        return dict(mean_tokens=float(lengths.mean()), median_tokens=float(np.median(lengths)),
                    length_p90=float(np.percentile(lengths, 90)),
                    words_le_3=sum(len(train["sentence"][i].split()) <= 3 for i in ids))

    details = dict(bins=bins, selected_sha256=training.ids_hash(ids),
                   full_sentences=len(set(ids).intersection(features["full"])),
                   nonpad_tokens=sum(features["lengths"][i] for i in ids),
                   supervision="kd" if method.endswith("-kd") else "gold")
    return ids, details, coverage


def main():
    config, output, saved_path = map(Path, sys.argv[1:4])
    cfg = read(config)
    if len(sys.argv) == 4:
        training.run_study(config, cfg, output, saved_path, entry_path=__file__,
                           schedule_for=schedule, supervision="paired_gold_labels_and_kd",
                           prepare_stage="scdp", prepare_phase=partial(
                               prepare, cfg=cfg, saved_path=saved_path))
        return
    phase, seed, method, model, train, val = sys.argv[4:]
    section = output / phase
    meta = read(section / "selection.json")
    file = section / "distances.npy"
    if digest(file) != meta["distances_sha256"] or meta["settings"] != cfg["scdp"]:
        raise ValueError("SCDP cache mismatch")
    distances = np.load(file, allow_pickle=False)
    features = json.loads(zlib.decompress(base64.b64decode(saved_path.with_name("features.txt").read_bytes())))
    options = {}
    if method == "scdp-kd":
        teacher, _ = cached_teacher(saved_path, cfg)
        options.update(training_targets=lambda ids, labels: [[y, *teacher[i]] for i, y in zip(ids, labels)],
                       optimization_step=partial(kd.distillation_step, temperature=cfg["temperature"],
                                                 weight=cfg["distillation_weight"]))
    training.run_arm(cfg, phase, int(seed), method, model, train, val, {}, section,
                     selector=partial(select, distances=distances, features=features,
                                      zero_rows=meta["diagnostics"].get("zero_rows")), **options)


if __name__ == "__main__":
    main()
