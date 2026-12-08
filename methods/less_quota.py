"""Training-only class-quota ablation using immutable cached LESS scores."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_io import dump, mapped_baseline, sha256, verify_predictions


def control_budget(cfg):
    from less import Budget
    hours=cfg['budget']['run_t4_hours']
    if cfg['mode']!='series' or not math.isfinite(hours) or hours<=0:
        raise ValueError('Invalid training-only budget')
    budget=Budget(cfg)
    budget.deadline=min(budget.deadline,cfg['runtime']['started_at_unix']+
        hours*3600/cfg['budget']['allocated_gpus']-cfg['budget']['cleanup_reserve_s'])
    return budget


def proportional_quotas(labels, budget):
    counts = Counter(labels)
    total = len(labels)
    if not total or not isinstance(budget, int) or not 0 < budget <= total:
        raise ValueError('Invalid population or budget')
    quotas = {c: budget * n // total for c, n in counts.items()}
    order = sorted(counts, key=lambda c: (-(budget * counts[c] % total), c))
    for c in order[:budget - sum(quotas.values())]:
        quotas[c] += 1
    return quotas


def quota_selection(data, scores, fraction):
    import numpy as np
    ids, labels, candidates, reference = (data[k] for k in ('ids', 'labels', 'candidate_ids', 'reference_ids'))
    if len(ids) != len(labels) or len(set(ids)) != len(ids) or len(set(reference)) != len(reference):
        raise ValueError('Invalid population/reference IDs')
    if not set(reference) <= set(ids) or candidates != [i for i in ids if i not in set(reference)]:
        raise ValueError('Candidate ordering or reference exclusion differs')
    scores = np.asarray(scores)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all() or not 0 < fraction <= 1:
        raise ValueError('Invalid scores or fraction')
    budget = math.floor(fraction * len(ids))
    quotas = proportional_quotas(labels, budget)
    by_id = dict(zip(ids, labels, strict=True))
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]))
    chosen, used = [], Counter()
    for i in order:
        c = by_id[candidates[i]]
        if used[c] < quotas[c]:
            chosen.append(candidates[i]); used[c] += 1
    if len(chosen) != budget or any(used[c] != n for c, n in quotas.items()):
        raise ValueError('Insufficient candidates for proportional quotas')
    return chosen, quotas


def load_source(cfg):
    import numpy as np
    source = cfg['source']; root = Path(source['root'])
    if sha256(root/'manifest.json') != source['manifest_sha256']:
        raise ValueError('Source manifest identity mismatch')
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['status'] != 'ok':
        raise ValueError('Source run did not complete')
    for name in source['files'].values():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe source path')
        if manifest['files'].get(name) != sha256(root/name):
            raise ValueError('Source artifact hash mismatch: '+name)
    def read(key): return json.loads((root/source['files'][key]).read_text())
    data, original, selection, old_cfg = (read(k) for k in ('data', 'result', 'selection', 'config'))
    t = cfg['training']
    if (cfg['quota_policy'] != 'population_proportional' or t['pair_seeds'] != [cfg['run_seed']]
            or original['seed'] != cfg['run_seed'] or selection['seed'] != cfg['run_seed']
            or t['arms'] != {cfg['arm']: {'weighted': False}}):
        raise ValueError('Unsupported quota control identity')
    keys = ('model', 'model_revision', 'dataset', 'dataset_revision', 'train_file', 'validation_file',
            'expected_train_size', 'validation_size', 'fraction', 'num_labels', 'max_length',
            'dtype', 'attention', 'learning_rate', 'weight_decay', 'batch_size', 'epochs', 'eval_epochs', 'lock_sha256')
    if any(t[k] != old_cfg['training'][k] for k in keys):
        raise ValueError('Target protocol differs from source LESS run')
    if len(data['ids']) != t['expected_train_size'] or set(data['labels']) != set(range(t['num_labels'])):
        raise ValueError('Unexpected source training population')
    if data['train_sha256'] != selection['provenance']['train_sha256']:
        raise ValueError('Source train identity differs')
    scores = np.load(root/source['files']['scores'], allow_pickle=False)
    verify_predictions(original, t)
    if (original['selected'] != read('selected') or original['selected_ids_sha256'] != sha256(root/source['files']['selected'])
            or selection['scores_sha256'] != sha256(root/source['files']['scores'])):
        raise ValueError('Source selection/result identity differs')
    return data, scores, original


def prepare(cfg, output):
    data, scores, original = load_source(cfg)
    chosen, quotas = quota_selection(data, scores, cfg['training']['fraction'])
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    dump(output/'selected_ids.json', chosen)
    dump(output/'selection.json', dict(status='ok', seed=cfg['run_seed'], algorithm=cfg['arm'],
        quota_policy=cfg['quota_policy'], quotas=quotas, population_counts=Counter(data['labels']),
        selected=len(chosen), reference_excluded=True, original_overlap=len(set(chosen)&set(original['selected'])),
        selected_ids_sha256=sha256(output/'selected_ids.json'), source=cfg['source'],
        train_sha256=data['train_sha256'], tie_rule='descending score, ascending ID',
        quota_rounding='largest integer remainders, ascending class on ties'))
    return data, original


def compare(cfg, output, original):
    t = cfg['training']; seed = cfg['run_seed']; output = Path(output)
    result = json.loads((output/f'{seed}-{cfg["arm"]}.json').read_text())
    baseline = mapped_baseline(t, seed)
    verify_predictions(result, t)
    selected_path = Path(t['selection_dir'])/str(seed)/'selected_ids.json'
    if (result['seed'] != seed or result['arm'] != cfg['arm'] or result['technical']
            or result['selected'] != json.loads(selected_path.read_text())
            or result['selected_ids_sha256'] != sha256(selected_path)
            or result['baseline_sha256'] != original['baseline_sha256']):
        raise ValueError('Quota result identity differs')
    for other in (baseline, original):
        if any(result[k] != other[k] for k in ('init_sha256', 'steps', 'ids', 'labels', 'gpu', 'seed')):
            raise ValueError('Paired target metadata differ')
    pairs=[]
    for q, r, g in zip(result['checkpoints'], baseline['checkpoints'], original['checkpoints'], strict=True):
        pairs.append(dict(epoch=q['epoch'], quota={k:q[k] for k in ('accuracy','macro_f1','recall')},
            random={k:r[k] for k in ('accuracy','macro_f1','recall')}, global_less={k:g[k] for k in ('accuracy','macro_f1','recall')},
            delta_random_pp={k:100*(q[k]-r[k]) for k in ('accuracy','macro_f1')},
            delta_global_less_pp={k:100*(q[k]-g[k]) for k in ('accuracy','macro_f1')}))
    dump(output/'comparison.json', dict(status='ok', seed=seed, primary_epoch=t['epochs'], pairs=pairs))


def training_command(python, source_dir, config_path, output):
    """Internal worker command; the bootstrap must supervise its process group."""
    worker = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from less_quota import run\n"
        "run(json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]))\n"
    )
    return [str(python), '-I', '-c', worker, str(source_dir), str(config_path), str(output)]


def run_training(args, log_path):
    # The notebook bootstrap owns the process group and the shared deadline.
    # Inherit that group so its timeout also terminates the training descendant.
    import subprocess
    with Path(log_path).open('a') as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(cfg, output):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download
    output=Path(output); t=cfg['training']; seed=cfg['run_seed']
    data, original=prepare(cfg, output/'selection'/str(seed))
    t['selection_dir']=str(output/'selection')
    def fetch(key): return hf_hub_download(t['dataset'], t[key], repo_type='dataset', revision=t['dataset_revision'])
    train, val=fetch('train_file'), fetch('validation_file')
    raw=pq.read_table(train, columns=['idx',t['label_column']]).to_pydict()
    if sha256(train)!=data['train_sha256'] or raw['idx']!=data['ids'] or raw[t['label_column']]!=data['labels']:
        raise ValueError('Downloaded training data differ from cached score data')
    model=snapshot_download(t['model'],revision=t['model_revision'],allow_patterns=['*.json','model.safetensors'])
    dump(output/'inputs.json',dict(train_sha256=sha256(train),validation_sha256=sha256(val)))
    path=output/'training-config.json';dump(path,t)
    destination=output/'training';destination.mkdir()
    print('training quota selection',flush=True)
    run_training([sys.executable,'-I',str(Path(__file__).with_name('paired_training.py')),
        str(path),str(destination),model,train,val,str(seed),cfg['arm']],output/'training.log')
    compare(cfg,destination,original)
    print(json.dumps(json.loads((destination/'comparison.json').read_text())),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('config',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if not args.prepare_only:
        parser.error('Standalone training is disabled; use the Kaggle notebook/bootstrap. '
                     'Use --prepare-only for local selection.')
    cfg=json.loads(args.config.read_text())
    prepare(cfg,args.output)
