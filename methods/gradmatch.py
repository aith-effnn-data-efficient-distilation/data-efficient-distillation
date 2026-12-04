"""Scorer, gradient extraction, timed OMP and paired evaluation for static GradMatch."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_io import dump, sha256, mapped_baseline, verify_predictions


SOURCE_FILES = ('gradmatch.py', 'gradmatch_omp.py', 'paired_training.py', 'experiment_io.py')


def normalize_config(cfg):
    cfg = copy.deepcopy(cfg)
    if cfg['mode'] not in ('technical', 'feasibility', 'series'):
        raise ValueError('Unknown run mode')
    if cfg['mode'] == 'technical':
        cfg['selection']['limit'] = cfg['pilot']['limit']
    elif cfg['selection']['limit'] is not None:
        raise ValueError('Full-size runs require selection.limit=null')
    return cfg


def fingerprint(cfg, seed, train_file):
    keys = ('model', 'model_revision', 'dataset', 'dataset_revision', 'train_file', 'text_column',
            'label_column', 'max_length', 'num_labels', 'dtype', 'attention', 'learning_rate',
            'weight_decay', 'batch_size', 'fraction', 'expected_train_size', 'device', 'expected_gpu')
    return dict(seed=seed, training={k:cfg['training'][k] for k in keys},
        selection=cfg['selection'], train_sha256=sha256(train_file), lock_sha256=cfg['training']['lock_sha256'],
        code={name:sha256(Path(__file__).parent/name) for name in SOURCE_FILES})


def seal(out, key):
    files = {str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    dump(out/'manifest.json', dict(status='ok', fingerprint=key, files=files))


def restore(source, target, key):
    manifest = json.loads((source/'manifest.json').read_text())
    if manifest['status'] != 'ok' or manifest['fingerprint'] != key:
        raise ValueError('Selection cache fingerprint mismatch')
    for name, digest in manifest['files'].items():
        if sha256(source/name) != digest:
            raise ValueError(f'Selection cache hash mismatch: {name}')
    for name in ('selected_ids.json', 'weights.json', 'selection.json', 'scorer.json', 'gradients.npy', 'data.json'):
        if name not in manifest['files']:
            raise ValueError(f'Selection cache missing {name}')
    if not any(n.startswith('checkpoint/') for n in manifest['files']):
        raise ValueError('Selection cache missing checkpoint')
    shutil.copytree(source, target)


def prepare(cfg, out, seed, model_path, train_file):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from gradmatch_omp import class_gradients
    t, s = cfg['training'], cfg['selection']
    device = torch.device(t['device'])
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(device) != t['expected_gpu']:
        raise ValueError('Unexpected accelerator')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    raw = pq.read_table(train_file).to_pydict()
    if len(raw['idx']) != t['expected_train_size'] or len(set(raw['idx'])) != len(raw['idx']):
        raise ValueError('Unexpected training data')
    if s['limit'] is not None:
        raw = {k:v[:s['limit']] for k,v in raw.items()}
    dump(out/'data.json', dict(ids=raw['idx'], labels=raw[t['label_column']], train_sha256=sha256(train_file)))
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokens = tok(raw[t['text_column']], truncation=True, max_length=t['max_length'])
    def collate(batch):
        encoded = tok.pad([{key:values[i] for key,values in tokens.items()} for i in batch], padding=True, return_tensors='pt')
        return encoded, torch.tensor([raw[t['label_column']][i] for i in batch])
    def loader(shuffle):
        return DataLoader(range(len(raw['idx'])), batch_size=t['batch_size'], shuffle=shuffle,
                          collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True,
        num_labels=t['num_labels'], dtype=getattr(torch,t['dtype']), attn_implementation=t['attention'])
    initial = hashlib.sha256()
    for name, parameter in model.named_parameters():
        initial.update(name.encode()); initial.update(parameter.detach().contiguous().numpy().data)
    if initial.hexdigest() != mapped_baseline(t, seed)['init_sha256']:
        raise ValueError('Scorer initialization differs from Random')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    preparation_s = time.monotonic() - started
    started = time.monotonic(); steps = 0
    training = loader(True)
    for epoch in range(s['warmup_epochs']):
        model.train()
        for batch, labels in training:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(device), labels=labels.to(device)).loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite scorer loss')
            loss.backward(); optimizer.step(); steps += 1
        print(f'scorer seed={seed} epoch={epoch+1} steps={steps}', flush=True)
    torch.cuda.synchronize(); warmup_s = time.monotonic() - started
    started = time.monotonic()
    model.save_pretrained(out/'checkpoint'); tok.save_pretrained(out/'checkpoint')
    checkpoint = {p.name:sha256(p) for p in (out/'checkpoint').iterdir() if p.is_file()}
    checkpoint_s = time.monotonic() - started
    del optimizer
    model.eval()
    classifier = model.get_submodule(s['classifier_module'])
    if not isinstance(classifier, torch.nn.Linear) or classifier.out_features != t['num_labels']:
        raise ValueError('Expected a final linear classification layer')
    captured = []
    handle = classifier.register_forward_pre_hook(lambda module,args: captured.append(args[0].detach()))
    gradients = np.lib.format.open_memmap(out/'gradients.npy', mode='w+', dtype='float32',
        shape=(len(raw['idx']),classifier.in_features+1))
    offset = 0; started = time.monotonic()
    try:
        with torch.no_grad():
            for batch, labels in loader(False):
                captured.clear(); logits = model(**batch.to(device)).logits
                if len(captured) != 1:
                    raise ValueError('Classifier hook did not capture exactly one input')
                h = captured[0]; y = labels.to(device)
                g = class_gradients(logits,h,y)
                if not torch.isfinite(g).all():
                    raise ValueError('Nonfinite gradients')
                if offset == 0:
                    # Check actual model head, not a guessed CLS representation.
                    with torch.enable_grad():
                        check = torch.nn.functional.linear(h[:1], classifier.weight, classifier.bias)
                        loss = torch.nn.functional.cross_entropy(check, y[:1])
                        dw, db = torch.autograd.grad(loss, (classifier.weight, classifier.bias))
                        actual = torch.cat((db[y[0]:y[0]+1],dw[y[0]]))
                        torch.testing.assert_close(actual,g[0],rtol=1e-4,atol=1e-6)
                gradients[offset:offset+len(labels)] = g.cpu().numpy(); offset += len(labels)
    finally:
        handle.remove()
    gradients.flush()
    if offset != len(raw['idx']):
        raise ValueError('Incomplete gradient pass')
    torch.cuda.synchronize()
    dump(out/'scorer.json', dict(status='ok', seed=seed, steps=steps, init_sha256=initial.hexdigest(),
        checkpoint=checkpoint, gradients_sha256=sha256(out/'gradients.npy'), preparation_s=preparation_s,
        warmup_s=warmup_s, checkpoint_s=checkpoint_s, gradients_s=time.monotonic()-started,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        memory=Path('/proc/self/status').read_text() if Path('/proc/self/status').exists() else None))


def select_stage(cfg, out, seed):
    import numpy as np
    from gradmatch_omp import select
    data = json.loads((out/'data.json').read_text())
    gradients = np.load(out/'gradients.npy', mmap_mode='r')
    started = time.monotonic()
    ids, weights, report = select(data['ids'],data['labels'],gradients,
        int(len(data['ids'])*cfg['training']['fraction']),seed,
        {**cfg['selection'], 'device':cfg['training']['device']})
    dump(out/'selected_ids.json',ids)
    dump(out/'weights.json',dict(ids=ids,weights=weights))
    dump(out/'selection.json',dict(status='ok',seed=seed,omp_fill_s=time.monotonic()-started,**report))


def comparison(cfg, out):
    pairs = []
    for seed in cfg['pair_seeds']:
        results = {arm:json.loads((out/f'{seed}-{arm}.json').read_text()) for arm in cfg['arms']}
        results['random'] = mapped_baseline(cfg, seed)
        for result in results.values():
            verify_predictions(result,cfg)
            if any(result[k] != results['random'][k] for k in ('init_sha256','steps','ids','labels','gpu')):
                raise ValueError('Pair metadata differ')
        weighted = next(a for a,v in cfg['arms'].items() if v['weighted'])
        plain = next(a for a,v in cfg['arms'].items() if not v['weighted'])
        if results[weighted]['selected'] != results[plain]['selected']:
            raise ValueError('Weighted/unweighted selections differ')
        for a,b in ((plain,'random'),(weighted,'random'),(weighted,plain)):
            for x,y in zip(results[a]['checkpoints'],results[b]['checkpoints'],strict=True):
                pairs.append(dict(seed=seed,epoch=x['epoch'],contrast=f'{a}-{b}',
                    left={k:x[k] for k in ('accuracy','macro_f1')},right={k:y[k] for k in ('accuracy','macro_f1')},
                    delta_pp={k:100*(x[k]-y[k]) for k in ('accuracy','macro_f1')}))
    summary = {}
    for contrast in sorted({p['contrast'] for p in pairs}):
        summary[contrast] = {}
        for epoch in cfg['eval_epochs']:
            summary[contrast][str(epoch)] = {}
            for metric in ('accuracy','macro_f1'):
                values = [p['delta_pp'][metric] for p in pairs if p['contrast']==contrast and p['epoch']==epoch]
                summary[contrast][str(epoch)][metric] = dict(mean=statistics.mean(values),
                    sample_sd=statistics.stdev(values) if len(values)>1 else None,
                    wins=sum(v>0 for v in values),ties=sum(v==0 for v in values),losses=sum(v<0 for v in values))
    dump(out/'comparison.json',dict(status='ok',primary_epoch=cfg['epochs'],pairs=pairs,summary=summary))


def run(cfg, out, report):
    cfg = normalize_config(cfg)
    cfg_path = out/'config.json'
    dump(cfg_path, cfg)
    from huggingface_hub import hf_hub_download, snapshot_download
    if cfg['mode']=='series' and str(cfg['pilot']['seed']) not in cfg.get('selection_cache',{}):
        raise ValueError('Series requires the successful feasibility selection cache')
    t = cfg['training']
    for seed in t['pair_seeds']:
        mapped_baseline(t,seed)
    start = time.monotonic()
    model = snapshot_download(t['model'],revision=t['model_revision'],allow_patterns=['*.json','model.safetensors'])
    train = hf_hub_download(t['dataset'],t['train_file'],repo_type='dataset',revision=t['dataset_revision'])
    val = hf_hub_download(t['dataset'],t['validation_file'],repo_type='dataset',revision=t['dataset_revision']) if cfg['mode']=='series' else '-'
    report['download_s'] = time.monotonic()-start
    def child(args, stage, timeout=None):
        report.update(stage=stage); dump(out/'run.json',report)
        before = time.monotonic()
        try:
            subprocess.run([sys.executable,'-I',*args],check=True,timeout=timeout)
        finally:
            report.setdefault('timings',{})[stage] = time.monotonic()-before
            dump(out/'run.json',report)
    seeds = t['pair_seeds'] if cfg['mode']=='series' else [cfg['pilot']['seed']]
    for seed in seeds:
        target = out/'selection'/str(seed)
        target.parent.mkdir(exist_ok=True)
        key = fingerprint(cfg,seed,train)
        cached = cfg.get('selection_cache',{}).get(str(seed))
        if cached:
            restore(Path(cached),target,key)
        else:
            target.mkdir()
            child([__file__,str(cfg_path),str(target),'--stage','prepare','--seed',str(seed),'--model',model,'--train',train],f'prepare:{seed}')
            child([__file__,str(cfg_path),str(target),'--stage','select','--seed',str(seed)],f'omp:{seed}',cfg['selection']['omp_timeout_s'])
            seal(target,key)
    if cfg['mode']=='feasibility':
        return
    training = dict(t, selection_dir=str(out/'selection'))
    if cfg['mode']=='technical':
        training.update(technical_batches=cfg['pilot']['training_batches'],selection_limit=cfg['selection']['limit'])
    training_path = out/'training-config.json'; dump(training_path,training)
    destination = out/'training'; destination.mkdir()
    for seed in seeds:
        for arm in training['arms']:
            child([str(Path(__file__).with_name('paired_training.py')),str(training_path),str(destination),
                   model,train,val,str(seed),arm],f'training:{seed}:{arm}')
    if cfg['mode']=='series':
        comparison(training,destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config',type=Path); parser.add_argument('output',type=Path)
    parser.add_argument('--stage',choices=['prepare','select']); parser.add_argument('--seed',type=int)
    parser.add_argument('--model'); parser.add_argument('--train')
    args = parser.parse_args(); cfg=normalize_config(json.loads(args.config.read_text()))
    os.environ['CUDA_VISIBLE_DEVICES']=cfg['training']['visible_device']
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare':
        prepare(cfg,args.output,args.seed,args.model,args.train); return
    if args.stage=='select':
        select_stage(cfg,args.output,args.seed); return
    report=dict(status='running',stage='preflight',config=cfg); start=time.monotonic()
    dump(args.output/'run.json',report)
    try:
        run(cfg,args.output,report)
        report.update(status='ok',stage='complete')
    except BaseException as error:
        report.update(status='failed',error=str(error)); raise
    finally:
        report['elapsed_s']=time.monotonic()-start
        dump(args.output/'run.json',report)


if __name__=='__main__':
    main()
