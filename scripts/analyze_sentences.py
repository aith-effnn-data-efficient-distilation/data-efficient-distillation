"""Read the pinned train files from a local cache and build selection metadata."""
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def normalize(text):
    return " ".join(text.lower().replace("-lrb-", "(").replace("-rrb-", ")").split())


def main():
    cache = Path(tempfile.gettempdir())
    train = pq.read_table(cache / "sst.parquet").to_pydict()
    assert train["idx"] == list(range(67349))
    labels = train["label"]
    sentences = list(map(normalize, train["sentence"]))
    references = [json.loads(line) for line in (cache / "sst.jsonl").read_text("utf8").splitlines()]
    roots = {(normalize(row["text"]), row["label"]) for row in references}
    counts = Counter(sentences)
    full = [i for i, s in enumerate(sentences) if counts[s] == 1 and (s, labels[i]) in roots]
    tokenizer = Tokenizer.from_file(str(cache / "sst-tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=128)
    lengths = [len(t.ids) for t in tokenizer.encode_batch(train["sentence"])]
    meta = dict(full=full, lengths=lengths, labels=labels)
    (cache / "sst-meta.json").write_text(json.dumps(meta))
    mask = np.isin(train["idx"], full)
    nested = set()
    vocabulary = set(sentences)
    for i in full:
        words = sentences[i].split()
        for start in range(len(words)):
            for end in range(start + 1, len(words) + 1):
                phrase = " ".join(words[start:end])
                if phrase != sentences[i] and phrase in vocabulary:
                    nested.add(phrase)
    print(len(references), len(roots), len(full))
    print("method seed full% nested% repeats pos% avg p50 p90 total")
    for folder, method in [("", "train"), ("ccs", "random"), ("ccs", "ccs"),
                           ("facility-location", "facility"), ("moderate-d2", "d2"),
                           ("moderate-d2", "moderate"), ("dataset-quantization", "dq")]:
        for seed in ([0] if not folder else [42, 43, 44]):
            path = Path("results") / folder / "full" / f"{seed}-{method}.json"
            ids = train["idx"] if not folder else json.loads(path.read_text())["selected_ids"]
            texts = [sentences[i] for i in ids]
            lens = np.array(lengths)[ids]
            print(method, seed, round(mask[ids].mean()*100, 2),
                  round(100*sum(s in nested for s in texts)/len(ids), 2), len(ids)-len(set(texts)),
                  round(np.mean(np.array(labels)[ids])*100, 2), round(lens.mean(), 2),
                  *np.percentile(lens, [50, 90]), lens.sum())


if __name__ == "__main__":
    main()
