"""Build the standalone selector notebook from its CLI and the tested smoke bootstrap."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    book = json.loads((ROOT / "notebooks/kaggle-smoke.ipynb").read_text())
    cells = {c["id"]: c for c in book["cells"]}

    def source(key, text):
        cells[key]["source"] = text.splitlines(keepends=True)

    source("readme", "# Forgetting Score · GLUE SST-2\n\nОдна T4, Internet On, Run All. По умолчанию обрабатывается полный train. Для пилота задайте CONFIG[\"limit\"] = 1029. Результаты — в /kaggle/working.")
    config = "".join(cells["config"]["source"]).replace('"train_split": "train", "eval_split": "validation",', '"train_file": "sst2/train-00000-of-00001.parquet",')
    config = config.replace('"train_size": 4, "eval_size": 8,', '"expected_train_size": 67349, "limit": None,')
    config = config.rstrip().removesuffix("}") + '    "epochs": 5, "batch_size": 16, "fraction": 0.10, "weight_decay": 0.01,\n}\n'
    source("config", config)
    runner = (ROOT / "methods/forgetting_score.py").read_text()
    source("smoke-runner", "RUNNER = r'''" + runner + "'''")
    cells["smoke-runner"]["id"] = "forgetting-runner"
    bootstrap = "".join(cells["run"]["source"]).replace('"smoke.json"', '"run.json"')
    bootstrap = bootstrap.replace('"smoke.py"', '"forgetting_score.py"').replace("sst2-smoke-", "sst2-forgetting-")
    bootstrap = bootstrap.replace('        set_stage("venv")', '        install_start = time.monotonic()\n        set_stage("venv")')
    bootstrap = bootstrap.replace('        set_stage("startup")', '        env["install_s"] = time.monotonic() - install_start\n        set_stage("startup")')
    bootstrap = bootstrap.replace('        result["elapsed_s"]', '        result["install_s"] = env.get("install_s")\n        result["elapsed_s"]')
    bootstrap = bootstrap.replace(
        'str(cfg), str(OUTPUT)])',
        'str(cfg), str(OUTPUT), "--bootstrap-env", str(OUTPUT / "env.json")])',
    )
    bootstrap = bootstrap.replace('stage="preflight"', 'stage="cleanup"')
    preflight = '        if platform.system()'
    bootstrap = bootstrap.replace(
        preflight,
        '        for name in ("scores.csv", "selected_ids.json", "scores.csv.tmp", "selected_ids.json.tmp"):\n'
        '            (OUTPUT / name).unlink(missing_ok=True)\n'
        '        set_stage("preflight")\n' + preflight,
    )
    source("run", bootstrap)
    return book


if __name__ == "__main__":
    (ROOT / "notebooks/kaggle-forgetting.ipynb").write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n")
