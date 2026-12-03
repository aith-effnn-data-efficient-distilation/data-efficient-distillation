"""Atomic experiment artifacts and checks for archived, paired predictions."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix='.pending-') as work:
        pending = Path(work) / path.name
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        pending.replace(path)


def metrics(labels, predictions, classes):
    if not labels or len(labels) != len(predictions) or any(p not in classes for p in predictions):
        raise ValueError('Invalid predictions')
    recall, f1 = [], []
    for c in classes:
        tp = sum(y == c and p == c for y, p in zip(labels, predictions))
        fn = sum(y == c and p != c for y, p in zip(labels, predictions))
        fp = sum(y != c and p == c for y, p in zip(labels, predictions))
        recall.append(tp / (tp + fn) if tp + fn else 0.)
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    return dict(accuracy=sum(y == p for y, p in zip(labels, predictions)) / len(labels),
                macro_f1=sum(f1) / len(classes), recall=recall)


def verify_predictions(result, cfg):
    if len(result['ids']) != cfg['validation_size'] or len(set(result['ids'])) != len(result['ids']):
        raise ValueError('Invalid validation IDs')
    if [c['epoch'] for c in result['checkpoints']] != cfg['eval_epochs']:
        raise ValueError('Checkpoint epochs differ')
    steps = (len(result['selected']) + cfg['batch_size'] - 1) // cfg['batch_size']
    for checkpoint in result['checkpoints']:
        if checkpoint['steps'] != checkpoint['epoch'] * steps:
            raise ValueError('Checkpoint steps differ')
        actual = metrics(result['labels'], checkpoint['predictions'], list(range(cfg['num_labels'])))
        for key in ('accuracy', 'macro_f1'):
            if abs(actual[key] - checkpoint[key]) > 1e-12:
                raise ValueError(f'Prediction metric mismatch: {key}')
        if any(abs(a-b)>1e-12 for a,b in zip(actual['recall'],checkpoint['recall'],strict=True)):
            raise ValueError('Recall mismatch')
    if result['steps'] != steps * cfg['epochs']:
        raise ValueError('Final steps differ')


def load_baseline(directory, cfg, seed):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(directory / name) != digest:
            raise ValueError(f'Baseline artifact hash mismatch: {name}')
    run = json.loads((directory / 'run.json').read_text())
    ignored = {'experiment', 'baseline_dir', 'selected_ids_path', 'selection_dir', 'ids_file_sha256'}
    for key, value in run['config'].items():
        if key not in ignored and cfg.get(key) != value:
            raise ValueError(f'Baseline config mismatch: {key}')
    if run['status'] != 'ok':
        raise ValueError('Baseline did not complete')
    result = json.loads((directory / f'{seed}-random.json').read_text())
    k = int(cfg['fraction'] * cfg['expected_train_size'])
    if result['arm'] != 'random' or result['seed'] != seed or len(set(result['selected'])) != k or len(result['selected']) != k:
        raise ValueError('Invalid random baseline')
    verify_predictions(result, cfg)
    return result


def mapped_baseline(cfg, seed):
    """Verify the original manifest entries needed for a portable baseline package."""
    spec = cfg['baselines'][str(seed)]
    root = Path(spec['root'])
    manifest = json.loads((root / spec['manifest']).read_text())
    for name in {spec['result'], spec['run'], spec['environment']}:
        if manifest['files'].get(name) != sha256(root / name):
            raise ValueError(f'Baseline artifact hash mismatch: {name}')
    run = json.loads((root / spec['run']).read_text())
    archived = run['config'].get('training', run['config'])
    metadata = {'experiment', 'baseline_dir', 'selected_ids_path', 'selection_dir',
                'ids_file_sha256', 'pair_seeds', 'baseline_mode'}
    for key, value in archived.items():
        if key not in metadata and cfg.get(key) != value:
            raise ValueError(f'Baseline config mismatch: {key}')
    if run['status'] != 'ok' or seed not in archived['pair_seeds']:
        raise ValueError('Baseline incomplete or seed absent')
    environment = json.loads((root / spec['environment']).read_text())
    for key in spec.get('environment_key', '').split('.'):
        if key:
            environment = environment[key]
    if environment['lock_sha256'] != cfg['lock_sha256']:
        raise ValueError('Baseline lock mismatch')
    if 'installed_versions' in cfg:
        normalize = lambda versions: {k.lower().replace('_', '-'): v for k, v in versions.items()}
        if normalize(environment['installed_versions']) != normalize(cfg['installed_versions']):
            raise ValueError('Baseline installed versions mismatch')
    result = json.loads((root / spec['result']).read_text())
    k = int(cfg['fraction'] * cfg['expected_train_size'])
    if result['arm'] != 'random' or result['seed'] != seed or len(result['selected']) != k or len(set(result['selected'])) != k:
        raise ValueError('Invalid random baseline')
    verify_predictions(result, cfg)
    return result
