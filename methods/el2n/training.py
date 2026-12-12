"""ModernBERT training and evaluation for the paired SST-2 experiment."""

import hashlib
from itertools import chain
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def reset_rng(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)


def boundary(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def load_model(config, device, *, student=False, checkpoint=None):
    source = checkpoint or config["model"]
    revision = None if checkpoint else config["revision"]
    architecture = AutoConfig.from_pretrained(source, revision=revision, local_files_only=True)
    if student:
        layers = config["student_layers"]
        if not 0 < layers < architecture.num_hidden_layers:
            raise ValueError("The student must have fewer encoder layers than ModernBERT-base")
        architecture.num_hidden_layers = layers
        architecture.layer_types = architecture.layer_types[:layers]
    return AutoModelForSequenceClassification.from_pretrained(
        source, revision=revision, config=architecture, local_files_only=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).to(device)


def load_tokenizer(config):
    return AutoTokenizer.from_pretrained(config["model"], revision=config["revision"],
                                         local_files_only=True)


def tokenize(rows, tokenizer, max_length):
    tokens = tokenizer(list(rows["sentence"]), truncation=True, max_length=max_length)
    return [{"idx": idx, "label": label, **{name: values[i] for name, values in tokens.items()}}
            for i, (idx, label) in enumerate(zip(rows["idx"], rows["label"]))]


def loader(rows, tokenizer, batch_size, *, seed, shuffle):
    def collate(batch):
        inputs = [{k: v for k, v in row.items() if k not in ("idx", "label")} for row in batch]
        return ([row["idx"] for row in batch], tokenizer.pad(inputs, return_tensors="pt"),
                torch.tensor([row["label"] for row in batch]))

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


def loss_for(logits, labels, config, teacher_logits=None):
    hard_loss = F.cross_entropy(logits, labels)
    if teacher_logits is None:
        return hard_loss
    temperature = config["temperature"]
    weight = config["distillation_weight"]
    soft_loss = F.kl_div(F.log_softmax(logits / temperature, dim=-1),
                         F.softmax(teacher_logits.detach() / temperature, dim=-1),
                         reduction="batchmean")
    return (1 - weight) * hard_loss + weight * temperature ** 2 * soft_loss


def teacher_batch(logits_by_id, ids, device):
    return torch.stack([logits_by_id[idx] for idx in ids]).to(device)


@torch.inference_mode()
def teacher_predictions(model, rows, tokenizer, config, device, seed):
    model.eval()
    predictions = {}
    for ids, inputs, _ in loader(rows, tokenizer, config["batch_size"], seed=seed, shuffle=False):
        logits = model(**inputs.to(device)).logits.cpu()
        if logits.shape != (len(ids), 2) or not torch.isfinite(logits).all():
            raise ValueError("Invalid teacher logits")
        predictions.update(zip(ids, logits.unbind()))
    return predictions


def train_model(model, rows, tokenizer, config, device, seed, *, teacher_logits=None, max_steps=None,
                first_batch=None, epoch_end=None):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    batches = loader(rows, tokenizer, config["batch_size"], seed=seed, shuffle=True)
    steps = 0
    for epoch in range(config["epochs"]):
        for ids, inputs, labels in batches:
            if steps == 0 and first_batch is not None:
                first_batch(ids)
            optimizer.zero_grad(set_to_none=True)
            targets = None if teacher_logits is None else teacher_batch(teacher_logits, ids, device)
            loss = loss_for(model(**inputs.to(device)).logits, labels.to(device), config, targets)
            loss.backward()
            optimizer.step()
            steps += 1
            if steps == max_steps and steps % len(batches) != 0:
                return training_result(loss, steps)
        if epoch_end is not None:
            epoch_end(epoch + 1, steps)
            model.train()
        if steps == max_steps:
            return training_result(loss, steps)
    return training_result(loss, steps)


def training_result(loss, steps):
    loss = loss.detach().item()
    if not np.isfinite(loss):
        raise ValueError("Non-finite training loss")
    return {"loss": loss, "steps": steps}


def classification_metrics(labels, predictions):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    f1 = []
    for label in (0, 1):
        expected = labels == label
        predicted = predictions == label
        support = expected.sum() + predicted.sum()
        f1.append(2 * (expected & predicted).sum() / support if support else 0.0)
    return {"accuracy": float(np.mean(labels == predictions)), "macro_f1": float(np.mean(f1))}


def class_diagnostics(labels, predictions):
    labels = np.asarray(labels, dtype=np.intp)
    predictions = np.asarray(predictions, dtype=np.intp)
    # Rows are gold labels and columns are predictions, in SST-2 label order (0, 1).
    confusion = np.zeros((2, 2), dtype=int)
    np.add.at(confusion, (labels, predictions), 1)
    recall = {str(label): float(hits / total) if total else 0.0
              for label, (hits, total) in enumerate(zip(confusion.diagonal(), confusion.sum(axis=1)))}
    return {"confusion_matrix": confusion.tolist(), "recall_by_label": recall}


@torch.inference_mode()
def evaluate(model, rows, tokenizer, config, device, seed):
    model.eval()
    truth, predicted = [], []
    for _, inputs, labels in loader(rows, tokenizer, config["batch_size"], seed=seed, shuffle=False):
        logits = model(**inputs.to(device)).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits")
        truth.extend(labels.tolist())
        predicted.extend(logits.argmax(dim=-1).tolist())
    return (classification_metrics(truth, predicted) | class_diagnostics(truth, predicted)
            | {"validation_rows": len(truth)})


def weights_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in chain(model.named_parameters(), model.named_buffers()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
