"""Measure the effect of a six-layer encoder on Facility Location."""

import json
from pathlib import Path
import sys

if __package__:
    from . import facility_location as facility
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import facility_location as facility

training = facility.training


def load_proxy(model_path, depth):
    import torch
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if not 0 < depth < config.num_hidden_layers:
        raise ValueError("The proxy must use fewer layers than the checkpoint")
    config.num_hidden_layers = depth
    config.layer_types = config.layer_types[:depth]
    return AutoModel.from_pretrained(
        model_path, config=config, local_files_only=True, dtype=torch.float32,
        attn_implementation="sdpa",
    )


def encode_proxy(sentences, tokenizer, model_path, cfg, device):
    import torch
    from torch.nn.functional import normalize

    model = load_proxy(model_path, cfg["proxy_layers"]).to(device).eval()
    size = cfg["embedding_batch_size"]
    embeddings = torch.empty((len(sentences), model.config.hidden_size), device=device)
    with torch.inference_mode():
        for offset in range(0, len(sentences), size):
            batch = tokenizer(sentences[offset:offset + size], truncation=True, padding=True,
                              max_length=cfg["max_length"], return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embeddings[offset:offset + len(hidden)] = normalize(pooled.float())
    return embeddings


def select(train, cfg, seed, method, budget, saved, model_path, device):
    if method != "facility-proxy":
        return facility.select(train, cfg, seed, method, budget, saved, model_path, device)
    ids, metadata, diagnose = facility.select(
        train, cfg, seed, "facility", budget, saved, model_path, device, encoder=encode_proxy,
    )
    return ids, dict(metadata, proxy_layers=cfg["proxy_layers"]), diagnose


def schedule(cfg):
    methods = ["random", "facility", "facility-proxy"]
    arms = [("smoke", cfg["seeds"][0], methods)]
    if cfg["phase"] == "full":
        for i, seed in enumerate(cfg["seeds"]):
            offset = i % len(methods)
            arms.append(("full", seed, methods[offset:] + methods[:offset]))
    return arms


if __name__ == "__main__":
    config_path, output, saved_path = (Path(arg).resolve() for arg in sys.argv[1:4])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if len(sys.argv) == 4:
        training.run_study(config_path, config, output, saved_path, entry_path=__file__, schedule_for=schedule)
    else:
        phase, seed, method, model, train, validation = sys.argv[4:]
        saved = training.read_saved(saved_path, config) if phase == "full" else {}
        training.run_arm(config, phase, int(seed), method, model, train, validation, saved, output / phase,
                         selector=select)
