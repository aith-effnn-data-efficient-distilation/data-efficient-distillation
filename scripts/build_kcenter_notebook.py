"""Generate the self-contained Kaggle notebook using the smoke bootstrap."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/kaggle-kcenter.ipynb"


def build(*, experiment="kcenter", config=None, support_files=None, runner_args=()):
    book = json.loads((ROOT / "notebooks/kaggle-smoke.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: cell for cell in book["cells"]}

    def source(cell_id, value):
        cells[cell_id]["source"] = value.splitlines(keepends=True)

    if config is None:
        base_config = {}
        exec("".join(cells["config"]["source"]), base_config)
        cfg = base_config["CONFIG"]
        for key in ("train_split", "eval_split", "train_size", "eval_size", "seed", "text_column",
                    "label_column", "num_labels", "dtype", "attention"):
            del cfg[key]
        config = dict(
            phase="smoke", **cfg, train_file="sst2/train-00000-of-00001.parquet",
            validation_file="sst2/validation-00000-of-00001.parquet",
            expected_train_size=67349, validation_size=872, smoke_train_size=128,
            smoke_validation_size=64, fraction=0.10, pair_seeds=[42, 43],
            student_layers=6, epochs=1, batch_size=16, embedding_batch_size=32,
            weight_decay=0.01, cpu_threads=2,
        )
    source("config", "CONFIG = " + json.dumps(config, indent=4) + "\n")
    lock = (ROOT / "env/kaggle.lock.txt").read_text(encoding="utf-8")
    runner = (ROOT / "methods" / f"{experiment}.py").read_text(encoding="utf-8")

    bootstrap = "".join(cells["run"]["source"])
    bootstrap = bootstrap.replace(
        'OUTPUT = Path("/kaggle/working")\nOUTPUT.mkdir(parents=True, exist_ok=True)',
        'ROOT_OUTPUT = Path("/kaggle/working") / ("kcenter-" + CONFIG["phase"])\n'
        'ROOT_OUTPUT.mkdir(parents=True, exist_ok=True)\n'
        'OUTPUT = Path(tempfile.mkdtemp(prefix="run-", dir=ROOT_OUTPUT))\n'
        'print("Output:", OUTPUT, flush=True)',
    )
    bootstrap = bootstrap.replace('"smoke.py"', '"kcenter.py"').replace('"smoke.json"', '"run.json"')
    bootstrap = bootstrap.replace("sst2-smoke-", "sst2-kcenter-").replace(
        "Smoke did not record", "K-Center did not record",
    )
    bootstrap = bootstrap.replace("import shutil\n", "import shutil\nimport signal\n")
    bootstrap = bootstrap.replace('    mode = "locked" if LOCK_TEXT else "pilot"\n', '    mode = "locked"\n')
    bootstrap = bootstrap.replace("if LOCK_TEXT and lock != LOCK_TEXT:", "if lock != LOCK_TEXT:")
    bootstrap = bootstrap.replace('        if mode == "pilot":\n            publish("kaggle.lock.txt", lock)\n', "")
    bootstrap = bootstrap.replace(
        '        if LOCK_TEXT:\n'
        '            req = BOOT / "kaggle.lock.txt"\n'
        '            req.write_bytes(LOCK_TEXT.encode())\n'
        '            call([*install, "--no-deps", "--require-hashes", "-r", str(req)])\n'
        '        else:\n'
        '            call([*install, *PILOT_REQUIREMENTS])',
        '        req = BOOT / "kaggle.lock.txt"\n'
        '        req.write_bytes(LOCK_TEXT.encode())\n'
        '        call([*install, "--no-deps", "--require-hashes", "-r", str(req)])',
    )
    bootstrap = bootstrap.replace(
        '            call([python, "-I", str(script), str(cfg), str(OUTPUT)])',
        '''            with (OUTPUT / "experiment.log").open("w", encoding="utf-8") as stream:
                with subprocess.Popen(
                    [python, "-I", "-u", str(script), str(cfg), str(OUTPUT)], env=child,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                    start_new_session=True,
                ) as proc:
                    try:
                        for line in proc.stdout:
                            print(line, end="", flush=True)
                            stream.write(line)
                            stream.flush()
                    except KeyboardInterrupt:
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGINT)
                        raise
                    code = proc.wait()
                    if code in (-signal.SIGINT, 130):
                        raise KeyboardInterrupt
                    if code:
                        raise subprocess.CalledProcessError(code, proc.args)''',
    )
    bootstrap = bootstrap.replace(
        'contents = log.read_text(errors="replace")',
        'with (OUTPUT / "experiment.log").open(encoding="utf-8") as stream:\n'
        '                contents = stream.read(2500)',
    )
    payload = "LOCK_TEXT = r'''" + lock + "'''\n\nRUNNER = r'''" + runner + "'''\n\n"
    if support_files:
        payload += f"SUPPORT_FILES = {support_files!r}\n\n"
        bootstrap = bootstrap.replace(
            "    script.write_bytes(RUNNER.encode())",
            "    script.write_bytes(RUNNER.encode())\n"
            "    for name, content in SUPPORT_FILES.items():\n"
            "        (BOOT / name).write_bytes(content.encode())",
        )
    for name in runner_args:
        bootstrap = bootstrap.replace('str(OUTPUT)], env=child,',
                                      f'str(OUTPUT), str(BOOT / {name!r})], env=child,')
    if experiment != "kcenter":
        bootstrap = bootstrap.replace('("kcenter-" + CONFIG["phase"])', f'("{experiment}-" + CONFIG["phase"])')
        bootstrap = bootstrap.replace('"kcenter.py"', f'"{experiment}.py"')
        bootstrap = bootstrap.replace("sst2-kcenter-", f"sst2-{experiment}-")
        bootstrap = bootstrap.replace("K-Center did not record", "Experiment did not record")
    source("run", payload + bootstrap)
    book["cells"] = [cells["config"], cells["run"]]
    for cell in book["cells"]:
        cell.update(execution_count=None, outputs=[])
        compile("".join(cell["source"]), cell["id"], "exec")
    return book


if __name__ == "__main__":
    DESTINATION.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
