"""Audit the six SST-2 series from extracted results or source zip archives.

Usage:
  python -m scripts.audit_sst_series
  python -m scripts.audit_sst_series path/to/results/sst-series
  python -m scripts.audit_sst_series path/to/archives/with/results_*.zip
"""

import statistics as st
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "1-sentenced": 15,
    "2-hybrids": 18,
    "3-signals": 15,
    "4-confirm": 15,
    "5-sentence-kd": 12,
    "6-sentence-kd-confirm": 20,
}


def check_arm(name, arm):
    assert arm["status"] == "ok", name
    assert arm["k"] == len(arm["selected_ids"]) == len(set(arm["selected_ids"])) == 6734, name
    assert all(0 <= i < 67349 for i in arm["selected_ids"]), name
    assert len(arm["labels"]) == len(arm["validation_ids"]) == len(set(arm["validation_ids"])) == 872, name
    y = arm["labels"]
    for epoch, checkpoint in arm["checkpoints"].items():
        p = checkpoint["predictions"]
        assert len(p) == 872 and checkpoint["steps"] == 421 * int(epoch), name
        accuracy = sum(a == b for a, b in zip(y, p)) / len(y)
        f1 = st.mean(
            2 * sum(a == b == label for a, b in zip(y, p)) / (y.count(label) + p.count(label))
            for label in [0, 1]
        )
        assert abs(accuracy - checkpoint["accuracy"]) < 1e-10, (name, epoch)
        assert abs(f1 - checkpoint["macro_f1"]) < 1e-10, (name, epoch)


def check_pairs(rows, label):
    for (seed, method), arm in rows.items():
        base = rows[seed, "random"]
        assert all(arm[k] == base[k] for k in ["init_sha256", "validation_ids", "labels"]), (label, seed, method)
        if method.endswith("-kd"):
            assert arm["selected_ids"] == rows[seed, method[:-3]]["selected_ids"], (label, seed, method)


def check_repeated_controls(all_rows):
    seen = {}
    for name, rows in all_rows.items():
        for key, arm in rows.items():
            if key in seen:
                old_name, old = seen[key]
                same = (
                    all(arm[k] == old[k] for k in ["init_sha256", "selected_ids", "validation_ids", "labels"])
                    and all(c["predictions"] == old["checkpoints"][e]["predictions"]
                            for e, c in arm["checkpoints"].items())
                )
                assert same, (key, old_name, name)
                print("repeat", key, old_name, name, "same", same)
            else:
                seen[key] = (name, arm)


def archive_audit(root):
    import hashlib
    import json
    import struct
    import zipfile

    data, runs = {}, {}
    for path in sorted(root.glob("results*.zip")):
        with zipfile.ZipFile(path) as archive:
            rows = {}
            for member in archive.namelist():
                if member.endswith("/run.json"):
                    runs[path.stem] = json.loads(archive.read(member))
                if "/full/" not in member or not member.endswith(".json"):
                    continue
                if not member.split("/")[-1][0].isdigit():
                    continue
                arm = json.loads(archive.read(member))
                check_arm(member, arm)
                rows[arm["seed"], arm["method"]] = arm
            if rows:
                check_pairs(rows, path.stem)
                data[path.stem] = rows
                report = runs[path.stem]
                print(path.stem, len(rows), "status", report["status"], report["stage"],
                      "time", report["elapsed_s"], "shared/training",
                      report["shared_runner_sha256"], report["training_runner_sha256"])
    assert sum(map(len, data.values())) == 95
    assert all(runs[name]["status"] == "ok" and runs[name]["stage"] == "complete" for name in data)
    assert len({runs[name]["shared_runner_sha256"] for name in data}) == 1
    assert len({runs[name]["training_runner_sha256"] for name in data}) == 1
    print("all rows", sum(map(len, data.values())))
    check_repeated_controls(data)

    def get_member(archive_name, suffix):
        with zipfile.ZipFile(root / archive_name) as archive:
            names = [n for n in archive.namelist() if n.endswith(suffix)]
            assert len(names) == 1, (archive_name, suffix, names)
            return archive.read(names[0])

    fac = data["results_5_sentence-kd"]
    fac6 = data["results_6_sentence_kd"]
    fac8 = fac | fac6
    assert len(fac8) == 32
    assert set(fac6) == {(s, m) for s in range(45, 50)
                         for m in ["random", "sentence", "random-kd", "sentence-kd"]}
    assert {k: v for k, v in runs["results_5_sentence-kd"]["config"].items() if k != "seeds"} == {
        k: v for k, v in runs["results_6_sentence_kd"]["config"].items() if k != "seeds"}
    p5 = json.loads(get_member("results_5_sentence-kd.zip", "/teacher-provenance.json"))
    p6 = json.loads(get_member("results_6_sentence_kd.zip", "/teacher-provenance.json"))
    assert p5 == p6
    raw = get_member("results_3_signals.zip", "/full/signals.json")
    assert hashlib.sha256(raw).hexdigest() == p6["source_signals_sha256"]
    assert hashlib.sha256(get_member("results_3_signals.zip", "/pilot-signals.json")).hexdigest() == p6["source_pilot_sha256"]
    teacher = json.loads(raw)["teacher"]
    assert len(teacher) == 67349
    binary = b"".join(struct.pack("<ff", *row) for row in teacher)
    assert hashlib.sha256(binary).hexdigest() == p6["teacher_binary_sha256"]
    for archive_name, rows in [("results_5_sentence-kd.zip", fac), ("results_6_sentence_kd.zip", fac6)]:
        summary = json.loads(get_member(archive_name, "/factorial-summary.json"))
        for row in summary:
            if row["phase"] != "full":
                continue
            seed, epoch = row["seed"], str(row["epoch"])
            accuracy = {m: rows[seed, m]["checkpoints"][epoch]["accuracy"]
                        for m in ["random", "sentence", "random-kd", "sentence-kd"]}
            assert all(abs(accuracy[m] - row["accuracy"][m]) < 1e-10 for m in accuracy)
            assert abs(row["interaction"] - (accuracy["sentence-kd"] - accuracy["sentence"]
                                             - accuracy["random-kd"] + accuracy["random"])) < 1e-10
    print("AUDIT PASSED: 95 full trainings, 190 checkpoints; factorial cache provenance verified against original float32 logits")


def extracted_audit(root):
    import base64
    import hashlib
    import json
    import zlib

    data, runs = {}, {}
    for folder, expected in EXPECTED.items():
        full = root / folder / "full"
        rows = {}
        for path in sorted(full.glob("*.json")):
            if not path.name[0].isdigit():
                continue
            arm = json.loads(path.read_text(encoding="utf-8"))
            check_arm(path.name, arm)
            rows[arm["seed"], arm["method"]] = arm
        assert len(rows) == expected, (folder, len(rows), expected)
        check_pairs(rows, folder)
        data[folder] = rows
        report = json.loads((full / "run.json").read_text(encoding="utf-8"))
        runs[folder] = report
        assert report["status"] == "ok" and report["stage"] == "complete", folder
        print(folder, len(rows), "status", report["status"], report["stage"],
              "runner", report["runner_sha256"][:12])
    assert sum(map(len, data.values())) == 95
    assert len({runs[name]["shared_runner_sha256"] for name in data}) == 1
    assert len({runs[name]["training_runner_sha256"] for name in data}) == 1
    for folder, expected_runner in [
        ("1-sentenced", "methods/sst_series.py"),
        ("2-hybrids", "methods/sst_series.py"),
        ("3-signals", "methods/sst_series.py"),
        ("4-confirm", "methods/sst_series_confirm.py"),
        ("5-sentence-kd", "methods/sst_series_factorial.py"),
        ("6-sentence-kd-confirm", "methods/sst_series_factorial.py"),
    ]:
        runner = ROOT / expected_runner
        if runner.exists():
            assert hashlib.sha256(runner.read_bytes()).hexdigest() == runs[folder]["runner_sha256"], (folder, runner)
    print("all rows", sum(map(len, data.values())))
    check_repeated_controls(data)

    fac = data["5-sentence-kd"]
    fac6 = data["6-sentence-kd-confirm"]
    assert set(fac) == {(s, m) for s in range(42, 45)
                        for m in ["random", "sentence", "random-kd", "sentence-kd"]}
    assert set(fac6) == {(s, m) for s in range(45, 50)
                         for m in ["random", "sentence", "random-kd", "sentence-kd"]}
    c5 = runs["5-sentence-kd"]["config"]
    c6 = runs["6-sentence-kd-confirm"]["config"]
    assert {k: v for k, v in c5.items() if k != "seeds"} == {
        k: v for k, v in c6.items() if k != "seeds"}
    p5 = json.loads((root / "5-sentence-kd/full/teacher-provenance.json").read_text(encoding="utf-8"))
    p6 = json.loads((root / "6-sentence-kd-confirm/full/teacher-provenance.json").read_text(encoding="utf-8"))
    assert p5 == p6
    features = (root / "inputs/features.txt").read_bytes()
    assert hashlib.sha256(features).hexdigest() == p5["features_sha256"]
    compact = json.loads(zlib.decompress(base64.b64decode(features)))
    assert len(compact["full"]) == 6801 and len(compact["lengths"]) == 67349
    encoder = (root / "inputs/teacher-logits.txt").read_bytes()
    binary = zlib.decompress(base64.b64decode(encoder))
    assert hashlib.sha256(binary).hexdigest() == p5["teacher_binary_sha256"]
    import numpy as np
    shape = (67349, 2)
    logits = np.frombuffer(binary, dtype="<f4").reshape(shape).tolist()
    raw = json.dumps(logits, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == p5["teacher_logits_sha256"]
    for folder in ("5-sentence-kd", "6-sentence-kd-confirm"):
        summary = json.loads((root / folder / "full/factorial-summary.json").read_text(encoding="utf-8"))
        for row in summary:
            if row["phase"] != "full":
                continue
            seed, epoch = row["seed"], str(row["epoch"])
            accuracy = {m: data[folder][seed, m]["checkpoints"][epoch]["accuracy"]
                        for m in ["random", "sentence", "random-kd", "sentence-kd"]}
            assert all(abs(accuracy[m] - row["accuracy"][m]) < 1e-10 for m in accuracy)
            assert abs(row["interaction"] - (accuracy["sentence-kd"] - accuracy["sentence"]
                                             - accuracy["random-kd"] + accuracy["random"])) < 1e-10
    print("AUDIT PASSED: extracted 95 full trainings, 190 checkpoints; compact feature and teacher logit SHA-256 verified")


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sst-series"
    if target.is_dir() and list(target.glob("results*.zip")):
        archive_audit(target)
    else:
        extracted_audit(target)


if __name__ == "__main__":
    main()
