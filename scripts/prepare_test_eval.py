"""Unpack the published factorial notebook and add the test evaluation, ready for one T4."""
import argparse
import ast
import json
from pathlib import Path
import shutil

NOTEBOOK = Path("notebooks/kaggle-6-sentence-kd-confirm.ipynb")
TEST = Path("results/test-eval/test.json")
SHARDS = [[42, 43], [44, 45], [46, 47], [48, 49]]


def notebook_inputs(path=NOTEBOOK):
    """Return CONFIG, LOCK_TEXT, RUNNER and SUPPORT_FILES exactly as Kaggle executed them."""
    names, values = {"CONFIG", "LOCK_TEXT", "RUNNER", "SUPPORT_FILES"}, {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
                    values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


def prepare(out, test=TEST):
    out.mkdir(parents=True)
    inputs = notebook_inputs()
    files = {**inputs["SUPPORT_FILES"], "factorial.py": inputs["RUNNER"], "lock.txt": inputs["LOCK_TEXT"]}
    for i, seeds in enumerate(SHARDS):
        files[f"config-{i}.json"] = json.dumps({**inputs["CONFIG"], "seeds": seeds})
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    for source in ("methods/test_eval.py", "scripts/run_test_eval.sh"):
        shutil.copy(source, out)
    shutil.copy(test, out / "test.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--test", type=Path, default=TEST, help="labelled rows to evaluate")
    args = p.parse_args()
    prepare(args.out, args.test)
