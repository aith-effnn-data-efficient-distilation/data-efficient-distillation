"""Original factorial experiment, unchanged, plus an extra evaluation on the labelled test split."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factorial
import kcenter as core
import selection_followup as training

factorial.__file__ = __file__  # child processes must re-enter through this file
original_evaluate = training.evaluate


def evaluate(model, batches, labels, device):
    metrics = original_evaluate(model, batches, labels, device)
    from transformers import AutoTokenizer
    cfg, model_path = json.loads(Path(sys.argv[1]).read_text()), sys.argv[7]
    rows = json.loads((HERE / "test.json").read_text())
    if sys.argv[4] == "smoke":
        rows = rows[:64]
    test = {key: [row[key] for row in rows] for key in ("idx", "sentence", "label")}
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokens, gold = core.tokenize(test, range(len(rows)), tokenizer, cfg["max_length"])
    held = original_evaluate(model, core.loader(tokens, gold, tokenizer, cfg["batch_size"], 0, shuffle=False),
                             gold, device)
    metrics.update(test_ids=test["idx"], test_labels=gold, **{f"test_{k}": v for k, v in held.items()})
    return metrics


training.evaluate = evaluate
if __name__ == "__main__":
    factorial.main()
