"""Encode the pinned training split once, without fitting or using validation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(data, split):
    path = data / (split + ".parquet")
    expected = json.loads(Path("configs/scdp.json").read_text())["split_sha256"]
    if sha(path) != expected[split]:
        raise ValueError(f"Unexpected split {path}")
    table = pq.read_table(path).to_pydict()
    if table["idx"] != list(range(len(table["idx"]))):
        raise ValueError("Unexpected SST-2 row order")
    return table


@torch.inference_mode()
def encode(args):
    start = time.monotonic()
    train = load_split(args.data, "train")
    if args.model_dir is None:
        from huggingface_hub import snapshot_download
        args.model_dir = Path(snapshot_download(MODEL, revision=REV, allow_patterns=[
            "config.json", "model.safetensors", "tokenizer*.json", "vocab.txt",
            "special_tokens_map.json", "sentence_bert_config.json", "1_Pooling/config.json"]))
    if sha(args.model_dir / "model.safetensors") != "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db":
        raise ValueError("Expected the pinned MiniLM weights")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, use_safetensors=True).eval().to(args.device)
    sentences = train["sentence"]
    vectors = np.empty((len(sentences), 384), dtype="float32")
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    for start_idx in range(0, len(order), args.batch):
        ids = order[start_idx:start_idx + args.batch]
        inputs = tokenizer([sentences[i] for i in ids], truncation=True, max_length=256,
                           padding=True, pad_to_multiple_of=8, return_tensors="pt").to(args.device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        vectors[ids] = torch.nn.functional.normalize(pooled).cpu().numpy()
        if start_idx % (args.batch * 40) == 0:
            print(start_idx, round(time.monotonic() - start, 1), flush=True)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    np.save(args.out, vectors)
    info = dict(model=MODEL, revision=REV, weights_sha256=sha(args.model_dir / "model.safetensors"),
                train_sha256=sha(args.data / "train.parquet"), npy_sha256=sha(args.out),
                shape=list(vectors.shape), pooling="mean_nonpad_L2", max_length=256,
                batch=args.batch, device=args.device, seconds=time.monotonic() - start)
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    encode(parser.parse_args())
