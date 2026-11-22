"""EL2N for SST-2, using a single early checkpoint per selection seed."""

from time import perf_counter

import numpy as np


def el2n_scores(probabilities, labels):
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    if labels.ndim != 1 or probabilities.shape != (len(labels), 2):
        raise ValueError("Expected two probabilities per SST-2 label")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels")
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Invalid class probabilities")
    targets = np.eye(2)[labels.astype(int)]
    return np.linalg.norm(probabilities - targets, axis=1)


def top_ids(train_ids, scores, k):
    if scores.keys() != set(train_ids):
        raise ValueError("EL2N scores must cover the train IDs exactly")
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError("Non-finite EL2N score")
    # Smaller original SST-2 idx wins an exact tie.
    return sorted(train_ids, key=lambda idx: (-scores[idx], idx))[:k]


def score_train(train, config, seed, device="cuda:0", *, timings=None):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("EL2N pilot requires a GPU")
    if config["epochs"] < 1:
        raise ValueError("Train the scoring model for at least one epoch")

    def boundary():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    set_seed(seed)
    started = boundary()
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"], revision=config["revision"], num_labels=2,
        dtype=torch.float32, attn_implementation="sdpa",
    ).to(device)
    loaded = boundary()

    def collate(rows):
        inputs = tokenizer(
            [row["sentence"] for row in rows], padding=True, truncation=True,
            max_length=config["max_length"], return_tensors="pt",
        )
        labels = torch.tensor([row["label"] for row in rows])
        return [row["idx"] for row in rows], inputs.to(device), labels

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    loader = DataLoader(train, batch_size=config["batch_size"], collate_fn=collate,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(config["epochs"]):
        for _, inputs, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=labels.to(device)).loss
            loss.backward()
            optimizer.step()
    trained = boundary()

    model.eval()
    scores = {}
    with torch.inference_mode():
        scoring_loader = DataLoader(train, batch_size=config["batch_size"], collate_fn=collate)
        for ids, inputs, labels in scoring_loader:
            probs = model(**inputs).logits.softmax(dim=-1).cpu().numpy()
            scores.update(zip(ids, el2n_scores(probs, labels.numpy())))
    finished = boundary()
    if timings is not None:
        timings.update(model_load_s=loaded - started, proxy_train_s=trained - loaded,
                       inference_s=finished - trained)
    return scores
