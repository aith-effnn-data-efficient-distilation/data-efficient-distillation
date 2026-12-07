"""Checkpoint-weighted LESS for SST-2; model and accelerator imports are lazy.

The LoRA/Adam/projected-gradient construction follows the pinned LESS author code.
Classification uses training-only reference examples and one cross-entropy task.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import time

from experiment_io import dump, sha256

AUTHOR_COMMIT = '8abf9628b9a814ac3045445eebc8ba3c908fdc78'


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def split_dataset(ids, labels, seed, selection, fraction, num_labels):
    """Return stable row positions using independent reference and warmup RNGs."""
    import numpy as np
    ids, labels = np.asarray(ids), np.asarray(labels)
    if ids.ndim != 1 or labels.shape != ids.shape or len(set(ids.tolist())) != len(ids):
        raise ValueError('Training IDs must be unique and aligned with labels')
    if set(labels.tolist()) != set(range(num_labels)):
        raise ValueError('Unexpected classification labels')
    count = selection['reference_per_class']
    if not isinstance(count, int) or count <= 0:
        raise ValueError('reference_per_class must be positive')
    reference_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    reference = []
    for label in range(num_labels):
        available = np.flatnonzero(labels == label)
        if len(available) < count:
            raise ValueError('Insufficient examples for balanced reference')
        reference.extend(reference_rng.choice(available, count, replace=False).tolist())
    excluded = set(reference)
    candidates = [i for i in range(len(ids)) if i not in excluded]
    warmup_fraction = selection['warmup_fraction']
    if not 0 < warmup_fraction <= 1 or not 0 < fraction <= 1:
        raise ValueError('Invalid selection or warmup fraction')
    warmup_count = math.floor(warmup_fraction * len(candidates))
    budget = math.floor(fraction * len(ids))
    if not warmup_count or not 0 < budget <= len(candidates):
        raise ValueError('Insufficient candidate or warmup budget')
    warmup_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    warmup = warmup_rng.choice(candidates, warmup_count, replace=False).tolist()
    return dict(reference=reference, candidates=candidates, warmup=warmup, budget=budget)


def adam_direction(gradient, exp_avg, exp_avg_sq, betas, eps):
    """Author LESS direction, with frozen moments and no bias correction."""
    import torch
    if gradient.shape != exp_avg.shape or gradient.shape != exp_avg_sq.shape:
        raise ValueError('Adam gradient/moment shape mismatch')
    if not all(torch.isfinite(x).all().item() for x in (gradient, exp_avg, exp_avg_sq)):
        raise ValueError('Nonfinite gradient or Adam moment')
    b1, b2 = betas
    if not (0 <= b1 < 1 and 0 <= b2 < 1 and eps > 0) or (exp_avg_sq < 0).any().item():
        raise ValueError('Invalid Adam settings or second moment')
    result = (b1 * exp_avg + (1 - b1) * gradient) / torch.sqrt(
        b2 * exp_avg_sq + (1 - b2) * gradient.square() + eps)
    if not torch.isfinite(result).all().item():
        raise ValueError('Nonfinite Adam direction')
    return result


def normalize_projected(projected):
    import torch
    projected = projected.float()
    if projected.ndim != 2 or not torch.isfinite(projected).all().item():
        raise ValueError('Invalid projected gradients')
    lengths = torch.linalg.vector_norm(projected, dim=1, keepdim=True)
    if not torch.isfinite(lengths).all().item() or (lengths <= 0).any().item():
        raise ValueError('Zero or nonfinite projected gradient norm')
    return projected / lengths


def checkpoint_score(candidates, reference):
    """Average pairwise cosine: do not renormalize the reference mean."""
    import numpy as np
    candidates, reference = np.asarray(candidates), np.asarray(reference)
    if (candidates.ndim != 2 or reference.ndim != 2 or not len(reference)
            or candidates.shape[1] != reference.shape[1]
            or not np.isfinite(candidates).all() or not np.isfinite(reference).all()):
        raise ValueError('Invalid checkpoint representations')
    return candidates @ reference.mean(axis=0, dtype=np.float64)


def checkpoint_weights(learning_rates):
    import numpy as np
    rates = np.asarray(learning_rates, dtype=np.float64)
    if rates.ndim != 1 or not len(rates) or not np.isfinite(rates).all() or (rates < 0).any() or rates.sum() <= 0:
        raise ValueError('Invalid checkpoint learning rates')
    return rates / rates.sum()


def stable_topk(ids, scores, budget):
    import numpy as np
    ids, scores = np.asarray(ids), np.asarray(scores)
    if (ids.ndim != 1 or scores.shape != ids.shape or not np.isfinite(scores).all()
            or len(set(ids.tolist())) != len(ids) or not 0 < budget <= len(ids)):
        raise ValueError('Invalid top-k input')
    order = np.lexsort((ids, -scores))[:budget]
    return ids[order].tolist()


def linear_schedule_factor(step, warmup_steps, total_steps):
    if not 0 <= warmup_steps <= total_steps or total_steps <= 0:
        raise ValueError('Invalid scheduler steps')
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    return max(0., (total_steps - step) / max(1, total_steps - warmup_steps))


def build_model(cfg, model_path, seed):
    import numpy as np
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification
    t, s = cfg['training'], cfg['selection']
    if t['dtype'] != 'float32' or t['attention'] != 'sdpa':
        raise ValueError('LESS scorer requires configured float32 and sdpa')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    base = AutoModelForSequenceClassification.from_pretrained(
        model_path, revision=t['model_revision'], local_files_only=True,
        num_labels=t['num_labels'], dtype=getattr(torch, t['dtype']),
        attn_implementation=t['attention'])
    suffixes = s['lora_target_modules']
    if set(suffixes) != {'attn.Wqkv', 'attn.Wo'} or set(s['modules_to_save']) != {'head', 'classifier'}:
        raise ValueError('Unexpected ModernBERT attention or classification modules')
    modules = dict(base.named_modules())
    for name in s['modules_to_save']:
        if name not in modules:
            raise ValueError(f'Missing classification module: {name}')
    targets = [name for name in modules if any(name.endswith('.' + suffix) or name == suffix for suffix in suffixes)]
    if not targets or any(not any(name.endswith('.' + suffix) or name == suffix for name in targets) for suffix in suffixes):
        raise ValueError('Missing ModernBERT attention LoRA targets')
    if any('.mlp.' in name for name in targets):
        raise ValueError('MLP modules cannot be LoRA targets')
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=s['lora_r'],
        lora_alpha=s['lora_alpha'], lora_dropout=s['lora_dropout'], bias='none',
        target_modules=targets, modules_to_save=s['modules_to_save']))
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    lora = [(name, parameter) for name, parameter in trainable if '.lora_A.' in name or '.lora_B.' in name]
    if not lora or {name.split('.lora_')[0].removeprefix('base_model.model.') for name, _ in lora} != set(targets):
        raise ValueError('Discovered LoRA parameters do not match attention targets')
    for name, _ in trainable:
        if '.lora_A.' in name or '.lora_B.' in name:
            continue
        if not any(f'.{saved}.modules_to_save.' in '.' + name for saved in s['modules_to_save']):
            raise ValueError(f'Unexpected trainable backbone parameter: {name}')
    for saved in s['modules_to_save']:
        if not any(f'.{saved}.modules_to_save.' in '.' + name for name, _ in trainable):
            raise ValueError(f'Classification module is not trained and saved: {saved}')
    model.to(torch.device(t['device']))
    if any(parameter.dtype != torch.float32 for _, parameter in trainable):
        raise ValueError('Scorer trainables must be float32')
    return model, lora


def per_example_gradient(model, batch, lora):
    import torch
    if batch['labels'].numel() != 1:
        raise ValueError('LESS gradients require one example')
    if model.training:
        raise ValueError('LESS gradients require eval mode')
    logits = model(**{key: value for key, value in batch.items() if key != 'labels'}).logits
    loss = torch.nn.functional.cross_entropy(logits, batch['labels'])
    if not torch.isfinite(loss).item():
        raise ValueError('Nonfinite scorer loss')
    gradients = torch.autograd.grad(loss, tuple(parameter for _, parameter in lora))
    vector = torch.cat([gradient.detach().reshape(-1) for gradient in gradients])
    if not torch.isfinite(vector).all().item():
        raise ValueError('Nonfinite raw gradient')
    return vector


def _sync(device):
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _checkpoint(model, lora, optimizer, path, provenance, epoch, steps, rates, examples):
    import torch
    state = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    moments = {}
    for name, parameter in lora:
        entry = optimizer.state[parameter]
        moments[name] = {key: entry[key].detach().cpu().clone() for key in ('exp_avg', 'exp_avg_sq')}
    if any(not torch.isfinite(value).all().item() for value in state.values()) or any(
            not torch.isfinite(value).all().item() for entry in moments.values() for value in entry.values()):
        raise ValueError('Nonfinite checkpoint state')
    checkpoint = dict(schema_version=1, provenance=provenance, epoch=epoch, steps=steps,
        epoch_steps=len(rates), examples=examples, mean_learning_rate=sum(rates) / len(rates),
        trainable_state=state, lora_names=[name for name, _ in lora],
        lora_shapes=[list(parameter.shape) for _, parameter in lora], moments=moments)
    torch.save(checkpoint, path)
    return {key: checkpoint[key] for key in ('epoch', 'steps', 'epoch_steps', 'examples', 'mean_learning_rate')}


def load_checkpoint(model, lora, path, provenance):
    """Restore only trainables; frozen base weights remain the pinned initialization."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    names = [name for name, _ in lora]
    if (checkpoint['provenance'] != provenance or checkpoint['lora_names'] != names
            or checkpoint['lora_shapes'] != [list(parameter.shape) for _, parameter in lora]
            or list(checkpoint['trainable_state']) != list(trainable)
            or list(checkpoint['moments']) != names):
        raise ValueError('Checkpoint provenance or parameter ordering mismatch')
    with torch.no_grad():
        for name, parameter in trainable.items():
            saved = checkpoint['trainable_state'][name]
            if saved.shape != parameter.shape or not torch.isfinite(saved).all().item():
                raise ValueError('Invalid saved trainable tensor')
            parameter.copy_(saved.to(parameter.device))
            if not torch.equal(parameter, saved.to(parameter.device)):
                raise ValueError('Checkpoint reload equality failed')
    for name, parameter in lora:
        for key in ('exp_avg', 'exp_avg_sq'):
            value = checkpoint['moments'][name][key]
            if value.shape != parameter.shape or not torch.isfinite(value).all().item():
                raise ValueError('Invalid saved Adam moments')
    return checkpoint


def warmup_model(model, lora, loader, selection, out, provenance):
    """Accumulate summed losses, then divide by actual examples at each step."""
    import torch
    trainables = [parameter for parameter in model.parameters() if parameter.requires_grad]
    accumulation = selection['gradient_accumulation_steps']
    epochs = selection['warmup_epochs']
    if accumulation <= 0 or epochs <= 0 or not len(loader):
        raise ValueError('Invalid warmup steps')
    total_steps = math.ceil(len(loader) / accumulation) * epochs
    warmup_steps = math.ceil(total_steps * selection['warmup_ratio'])
    optimizer = torch.optim.AdamW(trainables, lr=selection['learning_rate'],
        weight_decay=selection['weight_decay'], betas=tuple(selection['adam_betas']), eps=selection['adam_eps'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: linear_schedule_factor(step, warmup_steps, total_steps))
    device = next(model.parameters()).device
    summaries, steps = [], 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, epochs + 1):
        model.train()
        examples = pending = 0
        rates = []
        _sync(device)
        started = time.monotonic()
        for index, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            count = batch['labels'].numel()
            loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise ValueError('Nonfinite warmup loss')
            (loss * count).backward()
            pending += count
            examples += count
            if (index + 1) % accumulation and index + 1 != len(loader):
                continue
            for parameter in trainables:
                if parameter.grad is not None:
                    parameter.grad.div_(pending)
            norm = torch.nn.utils.clip_grad_norm_(trainables, selection['max_grad_norm'], error_if_nonfinite=True)
            if not torch.isfinite(norm).item():
                raise ValueError('Nonfinite warmup gradient')
            rates.append(float(optimizer.param_groups[0]['lr']))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            steps += 1
        _sync(device)
        elapsed = time.monotonic() - started
        path = out / f'epoch-{epoch}.pt'
        started = time.monotonic()
        summary = _checkpoint(model, lora, optimizer, path, provenance, epoch, steps, rates, examples)
        summaries.append(dict(**summary, path=str(path.name), sha256=sha256(path), warmup_s=elapsed,
                              checkpoint_s=time.monotonic() - started))
        print(f'less warmup epoch={epoch} steps={steps} mean_lr={summary["mean_learning_rate"]:.9g}', flush=True)
    if steps != total_steps:
        raise ValueError('Incomplete warmup')
    del scheduler, optimizer
    return summaries


def _project_rows(model, lora, positions, batch_for, projector, path, selection, moments=None):
    import numpy as np
    import torch
    matrix = np.lib.format.open_memmap(path, mode='w+', dtype='float32',
        shape=(len(positions), selection['projection_dim']))
    device = next(model.parameters()).device
    avg = avg_sq = None
    if moments is not None:
        avg = torch.cat([moments[name]['exp_avg'].reshape(-1) for name, _ in lora]).to(device)
        avg_sq = torch.cat([moments[name]['exp_avg_sq'].reshape(-1) for name, _ in lora]).to(device)
        moment_versions = (avg._version, avg_sq._version)
    buffer, offset, gradient_s, projection_s = [], 0, 0., 0.
    model.eval()
    model.zero_grad(set_to_none=True)
    def flush():
        nonlocal buffer, offset, projection_s
        _sync(device)
        started = time.monotonic()
        packed = torch.stack(buffer).to(dtype=getattr(torch, selection['projection_dtype']))
        buffer.clear()
        if not torch.isfinite(packed).all().item():
            raise ValueError('Nonfinite float16 projection input')
        projected = normalize_projected(projector.project(packed, model_id=selection['projection_model_id']))
        matrix[offset:offset + len(projected)] = projected.detach().cpu().numpy()
        offset += len(projected)
        del packed, projected
        _sync(device)
        projection_s += time.monotonic() - started
    for position in positions:
        _sync(device)
        started = time.monotonic()
        vector = per_example_gradient(model, batch_for([position]), lora)
        if moments is not None:
            vector = adam_direction(vector, avg, avg_sq, selection['adam_betas'], selection['adam_eps'])
        buffer.append(vector.to(dtype=getattr(torch, selection['projection_dtype'])))
        del vector
        _sync(device)
        gradient_s += time.monotonic() - started
        if len(buffer) == selection['projection_batch_size']:
            flush()
    if buffer:
        flush()
    if offset != len(positions) or (moments is not None and moment_versions != (avg._version, avg_sq._version)):
        raise ValueError('Incomplete projection or mutated Adam moments')
    matrix.flush()
    del matrix, avg, avg_sq
    return dict(gradient_s=gradient_s, projection_s=projection_s, rows=offset, path=path.name,
                sha256=sha256(path))


def make_projector(cfg, gradient_dim):
    import sys
    import torch
    from trak_projector import BasicProjector, CudaProjector, ProjectionType
    s = cfg['selection']
    backend = s.get('projection_backend', 'basic')
    common = dict(grad_dim=gradient_dim, proj_dim=s['projection_dim'], seed=s['projection_seed'],
                  proj_type=ProjectionType.rademacher, device=cfg['training']['device'])
    if backend == 'cuda':
        sys.path.insert(0, cfg['runtime']['fast_jl_dir'])
        return CudaProjector(**common, max_batch_size=s['projection_batch_size'])
    if backend == 'basic':
        return BasicProjector(**common, dtype=getattr(torch, s['projection_dtype']),
                              block_size=s['projection_block_size'])
    raise ValueError('Unknown projection backend: ' + backend)


def select_dataset(cfg, out, seed, model_path, train_file):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    t, s, out = cfg['training'], cfg['selection'], Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(t['device'])
    if device.type == 'cuda':
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(device) != t['expected_gpu']:
            raise ValueError('Unexpected accelerator')
        torch.cuda.reset_peak_memory_stats(device)
    if s['micro_batch_size'] != 1 or s['projection_dtype'] != 'float16':
        raise ValueError('LESS requires one-example gradients and float16 projection inputs')
    started = time.monotonic()
    raw = pq.read_table(train_file).to_pydict()
    ids = raw['idx']
    if len(ids) != t['expected_train_size'] or len(set(ids)) != len(ids):
        raise ValueError('Unexpected full training data')
    limit = s['limit']
    if limit is not None:
        if cfg['mode'] != 'technical' or not isinstance(limit, int) or not 0 < limit <= len(ids):
            raise ValueError('Selection limit is allowed only in technical mode')
        raw = {key: values[:limit] for key, values in raw.items()}
    if any(len(values) != len(raw['idx']) for values in raw.values()):
        raise ValueError('Unaligned training columns')
    split = split_dataset(raw['idx'], raw[t['label_column']], seed, s, t['fraction'], t['num_labels'])
    mapped = {name: [raw['idx'][i] for i in split[key]] for key, name in
              (('reference', 'reference_ids'), ('candidates', 'candidate_ids'), ('warmup', 'warmup_ids'))}
    train_digest = sha256(train_file)
    data = dict(ids=raw['idx'], labels=raw[t['label_column']], train_sha256=train_digest,
                original_train_size=len(ids), **mapped)
    dump(out / 'data.json', data)
    dump(out / 'reference_ids.json', mapped['reference_ids'])
    dump(out / 'warmup_ids.json', mapped['warmup_ids'])
    dump(out / 'candidate_ids.json', mapped['candidate_ids'])
    provenance = dict(seed=seed, author_commit=AUTHOR_COMMIT, train_sha256=train_digest,
        config_sha256=_json_hash(cfg), reference_ids_sha256=sha256(out / 'reference_ids.json'),
        warmup_ids_sha256=sha256(out / 'warmup_ids.json'),
        candidate_ids_sha256=sha256(out / 'candidate_ids.json'),
        source_sha256={name: sha256(Path(__file__).with_name(name)) for name in ('less_selection.py', 'trak_projector.py')},
        base_model=t['model'], base_revision=t['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=t['model_revision'], local_files_only=True)
    def batch_for(positions):
        batch = tokenizer([raw[t['text_column']][i] for i in positions], padding='max_length', truncation=True,
            max_length=t['max_length'], return_attention_mask=True, return_tensors='pt')
        batch['labels'] = torch.tensor([raw[t['label_column']][i] for i in positions], dtype=torch.long)
        return {key: value.to(device) for key, value in batch.items()}
    loader_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    loader_seed = int(loader_rng.integers(0, 2**63 - 1))
    loader = DataLoader(split['warmup'], batch_size=s['micro_batch_size'], shuffle=True,
        collate_fn=batch_for, generator=torch.Generator().manual_seed(loader_seed))
    model, lora = build_model(cfg, model_path, seed)
    ordered = [dict(name=name, shape=list(parameter.shape), numel=parameter.numel()) for name, parameter in lora]
    trainables = [dict(name=name, shape=list(parameter.shape)) for name, parameter in model.named_parameters() if parameter.requires_grad]
    preparation_s = time.monotonic() - started
    checkpoint_dir = out / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoints = warmup_model(model, lora, loader, s, checkpoint_dir, provenance)
    weights = checkpoint_weights([entry['mean_learning_rate'] for entry in checkpoints])
    gradient_dim = sum(parameter.numel() for _, parameter in lora)
    projector = make_projector(cfg, gradient_dim)
    scores = np.zeros(len(split['candidates']), dtype=np.float64)
    projection_dir = out / 'projected'
    projection_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    for summary, weight in zip(checkpoints, weights, strict=True):
        checkpoint = load_checkpoint(model, lora, checkpoint_dir / summary['path'], provenance)
        versions = {name: parameter._version for name, parameter in model.named_parameters()}
        epoch = summary['epoch']
        reference_path = projection_dir / f'epoch-{epoch}-reference.npy'
        candidate_path = projection_dir / f'epoch-{epoch}-candidates.npy'
        summary['reference'] = _project_rows(model, lora, split['reference'], batch_for, projector,
            reference_path, s)
        summary['candidates'] = _project_rows(model, lora, split['candidates'], batch_for, projector,
            candidate_path, s, checkpoint['moments'])
        if versions != {name: parameter._version for name, parameter in model.named_parameters()}:
            raise ValueError('Scoring mutated model parameters')
        reference = np.load(reference_path, mmap_mode='r')
        candidates = np.load(candidate_path, mmap_mode='r')
        # Float64 aggregation avoids accumulating checkpoint rounding in ranking.
        scores += float(weight) * checkpoint_score(candidates, reference)
        summary['weight'] = float(weight)
        del checkpoint, reference, candidates
        print(f'less scored epoch={epoch} candidates={len(scores)}', flush=True)
    gradient_projection_s = time.monotonic() - started
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite LESS scores')
    np.save(out / 'scores.npy', scores)
    chosen = stable_topk(mapped['candidate_ids'], scores, split['budget'])
    dump(out / 'selected_ids.json', chosen)
    dump(out / 'selection.json', dict(status='ok', seed=seed, algorithm='less', budget=split['budget'],
        selected=len(chosen), candidate_count=len(scores), reference_count=len(split['reference']),
        warmup_count=len(split['warmup']), score_row_ids='candidate_ids.json',
        selection_rule='global descending score, ascending train ID on ties',
        scores_sha256=sha256(out / 'scores.npy'), selected_ids_sha256=sha256(out / 'selected_ids.json'),
        checkpoint_weights=weights.tolist(), provenance=provenance))
    dump(out / 'scorer.json', dict(status='ok', seed=seed, provenance=provenance,
        preparation_s=preparation_s, warmup_s=sum(entry['warmup_s'] for entry in checkpoints),
        checkpoint_s=sum(entry['checkpoint_s'] for entry in checkpoints),
        gradient_projection_s=gradient_projection_s, gradients_s=gradient_projection_s,
        warmup_count=len(split['warmup']), population_count=len(raw['idx']),
        gradient_s=sum(entry[k]['gradient_s'] for entry in checkpoints for k in ('reference', 'candidates')),
        projection_s=sum(entry[k]['projection_s'] for entry in checkpoints for k in ('reference', 'candidates')),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
        steps=checkpoints[-1]['steps'], loader_seed=loader_seed, gradient_dimension=gradient_dim,
        lora_parameters=ordered, trainable_parameters=trainables, checkpoints=checkpoints,
        scheduler='linear_with_warmup', checkpoint_reload_equality_checked=True))
