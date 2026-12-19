"""Budgeted LESS orchestration; selection and target training use separate interpreters."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_io import dump, mapped_baseline, sha256, verify_predictions

SOURCE_FILES = ('less.py', 'less_selection.py', 'less_cuda_build.py', 'trak_projector.py', 'paired_training.py', 'experiment_io.py')


def normalize_config(cfg):
    cfg = copy.deepcopy(cfg)
    if cfg['mode'] not in ('technical', 'series'):
        raise ValueError('Unknown LESS mode')
    if cfg.get('run_after_pilot') and (cfg['mode'] != 'technical' or cfg['training']['pair_seeds'] != [cfg['run_seed']] or cfg['pilot']['seed'] != cfg['run_seed']):
        raise ValueError('run_after_pilot requires one declared seed and a matching technical pilot')
    if cfg['mode'] == 'technical':
        cfg['selection']['limit'] = cfg['pilot']['limit']
    elif cfg['selection']['limit'] is not None:
        raise ValueError('Full-size runs require selection.limit=null')
    if cfg['run_seed'] not in cfg['training']['pair_seeds']:
        raise ValueError('run_seed is absent from declared pair_seeds')
    return cfg


class Budget:
    def __init__(self, cfg):
        self.cfg = cfg['budget']
        b = self.cfg
        self.started_at = cfg.get('runtime', {}).get('started_at_unix')
        if isinstance(self.started_at, bool) or not isinstance(self.started_at, (int, float)) or not math.isfinite(self.started_at):
            raise ValueError('runtime.started_at_unix must be captured at notebook execution start')
        if self.started_at > time.time():
            raise ValueError('Execution start is in the future')
        for key in ('total_t4_hours', 'allocated_gpus', 'pilot_t4_hours', 'projection_timeout_s', 'safety_factor', 'cleanup_reserve_s'):
            if not math.isfinite(b[key]) or b[key] <= 0:
                raise ValueError('Invalid budget: '+key)
        if not math.isfinite(b['spent_t4_hours']) or not 0 <= b['spent_t4_hours'] < b['total_t4_hours']:
            raise ValueError('Invalid previously spent T4 hours')
        self.cap = b['total_t4_hours'] - b['spent_t4_hours']
        if cfg['mode'] == 'technical':
            self.cap = min(self.cap, b['pilot_t4_hours'])
        self.deadline = self.started_at + self.cap * 3600 / b['allocated_gpus'] - b['cleanup_reserve_s']

    def spent(self):
        return self.cfg['spent_t4_hours'] + max(0., time.time()-self.started_at) * self.cfg['allocated_gpus']/3600

    def timeout(self, stage_limit=None):
        value = self.deadline-time.time()
        if stage_limit is not None:
            value = min(value, stage_limit)
        if value <= 0:
            raise TimeoutError('Allocated GPU budget exhausted')
        return value


def run_process(args, log_path, budget, stage_limit=None, env=None):
    """Own one process group, including subprocesses; kill the entire group on failure."""
    timeout = budget.timeout(stage_limit)
    with Path(log_path).open('a') as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            if code:
                raise subprocess.CalledProcessError(code, args)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def protocol_key(cfg, train_sha):
    selection = dict(cfg['selection'], limit=None)
    t = cfg['training']
    keys = ('model','model_revision','dataset','dataset_revision','train_file','expected_train_size',
            'text_column','label_column','num_labels','max_length','dtype','attention','fraction',
            'learning_rate','batch_size','epochs','weight_decay','eval_epochs','pair_seeds','lock_sha256','expected_gpu')
    return dict(training={k:t[k] for k in keys}, selection=selection, train_sha256=train_sha,
                selection_lock_sha256=cfg['runtime']['selection_lock_sha256'],
                cuda_build=cfg.get('cuda_build'), cuda_build_identity=cfg['runtime'].get('cuda_build_identity'),
                code={n:sha256(Path(__file__).with_name(n)) for n in SOURCE_FILES})


def seal(path, key, status='ok'):
    files = {str(p.relative_to(path)):sha256(p) for p in sorted(path.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    dump(path/'manifest.json', dict(status=status, fingerprint=key, files=files))


def verify_seal(path, key):
    manifest = json.loads((path/'manifest.json').read_text())
    if manifest['status'] != 'ok' or manifest['fingerprint'] != key:
        raise ValueError('LESS cache fingerprint/status mismatch')
    for name, digest in manifest['files'].items():
        if sha256(path/name) != digest:
            raise ValueError('LESS cache artifact mismatch: '+name)
    return manifest


def projection_forecast(cfg, times, spent):
    s, t, b = cfg['selection'], cfg['training'], cfg['budget']
    if len(times) != b['projection_repeats']+1 or any(not math.isfinite(x) or x <= 0 for x in times):
        raise ValueError('Invalid projection measurements')
    references = s['reference_per_class']*t['num_labels']
    batches = math.ceil((t['expected_train_size']-references)/s['projection_batch_size']) + math.ceil(references/s['projection_batch_size'])
    checkpoints = s['warmup_epochs']*len(t['pair_seeds'])
    seconds = checkpoints*(times[0] + batches*max(times[1:]))*b['safety_factor']
    hours = seconds*b['allocated_gpus']/3600
    return dict(status='ok' if spent+hours <= b['total_t4_hours'] else 'over_budget',
                measured_s=times, batches_per_checkpoint=batches, checkpoints=checkpoints,
                projected_t4_hours=hours, spent_t4_hours=spent, total_projected_t4_hours=spent+hours)


def benchmark_projection(cfg, out, model_path):
    import torch
    from less_selection import build_model, make_projector
    s, t = cfg['selection'], cfg['training']
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(t['device']) != t['expected_gpu']:
        raise ValueError('Unexpected accelerator')
    model, parameters = build_model(cfg, model_path, cfg['pilot']['seed'])
    dim = sum(p.numel() for _,p in parameters)
    dump(out/'projection-shape.json', dict(gradient_dimension=dim, parameter_names=[n for n,_ in parameters],
        parameter_shapes=[list(p.shape) for _,p in parameters], projection_dimension=s['projection_dim'],
        allocated_gpus=cfg['budget']['allocated_gpus']))
    del parameters, model
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    projector = make_projector(cfg, dim)
    # A fixed nonzero probe does not advance any experimental RNG stream.
    probe = torch.ones(s['projection_batch_size'], dim, device=t['device'], dtype=getattr(torch,s['projection_dtype']))
    times = []
    for index in range(cfg['budget']['projection_repeats']+1):
        torch.cuda.synchronize(); before=time.monotonic()
        output = projector.project(probe, s['projection_model_id'])
        torch.cuda.synchronize(); times.append(time.monotonic()-before)
        if not torch.isfinite(output).all() or not (output.float().norm(dim=1)>0).all():
            raise ValueError('Invalid projection probe output')
        dump(out/'projection-progress.json', dict(completed=index+1, measured_s=times))
    # Nonuniform full-shape probes exercise both 8/16 CUDA dispatch paths.
    generator = torch.Generator(device=t['device']).manual_seed(123)
    probe = torch.randn(probe.shape, device=t['device'], dtype=probe.dtype, generator=generator)
    expected = projector.project(probe, s['projection_model_id'])
    torch.testing.assert_close(expected, projector.project(probe, s['projection_model_id']), rtol=0, atol=0)
    for rows in (1, 7, 8, 9, 15):
        torch.testing.assert_close(expected[:rows], projector.project(probe[:rows].contiguous(), s['projection_model_id']), rtol=.005, atol=.1)
    torch.testing.assert_close(expected * .5, projector.project(probe * .5, s['projection_model_id']), rtol=.005, atol=.1)
    report=projection_forecast(cfg,times,Budget(cfg).spent())
    report['backend']=s.get('projection_backend','basic')
    report['full_shape_repeat_partial_and_scaling_checks']='passed' 
    report.update(gradient_dimension=dim, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                  allocated_gpus=cfg['budget']['allocated_gpus'])
    dump(out/'projection.json',report)


def baseline_seconds(results):
    # Older archives store cumulative train time only at checkpoints. Missing
    # evaluation timings use the slowest measured archive evaluation, not zero.
    evaluations = [r['evaluation_s'] for r in results if 'evaluation_s' in r]
    if not evaluations or any(not math.isfinite(x) or x <= 0 for x in evaluations):
        raise ValueError('No valid archived evaluation timing')
    seconds = [r['checkpoints'][-1]['train_s'] + r.get('evaluation_s', max(evaluations)) for r in results]
    if any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise ValueError('Invalid archived target timing')
    return seconds


def full_forecast(cfg, scorer, baseline_seconds, install_seconds, spent):
    s,t,b=cfg['selection'],cfg['training'],cfg['budget']
    refs=s['reference_per_class']*t['num_labels']
    full_warmup=math.floor((t['expected_train_size']-refs)*s['warmup_fraction'])
    warmup=scorer['warmup_s']*full_warmup/scorer['warmup_count']
    gradients=scorer['gradients_s']*t['expected_train_size']/scorer['population_count']
    per_seed=warmup+gradients+scorer['checkpoint_s']+scorer.get('preparation_s',0)+max(baseline_seconds)+install_seconds
    hours=per_seed*len(t['pair_seeds'])*b['safety_factor']*b['allocated_gpus']/3600
    return dict(status='ok' if spent+hours <= b['total_t4_hours'] else 'over_budget',
                projected_remaining_t4_hours=hours, spent_t4_hours=spent, total_projected_t4_hours=spent+hours)


def compare(cfg, directory):
    pairs=[]
    for seed in cfg['pair_seeds']:
        result=json.loads((directory/f'{seed}-less.json').read_text()); baseline=mapped_baseline(cfg,seed)
        verify_predictions(result,cfg)
        if result['seed']!=seed or result['arm']!='less' or len(set(result['selected']))!=int(cfg['fraction']*cfg['expected_train_size']):
            raise ValueError('Invalid LESS result identity/budget')
        if any(result[k]!=baseline[k] for k in ('init_sha256','steps','ids','labels','gpu')):
            raise ValueError('Paired training metadata differ')
        for left,right in zip(result['checkpoints'],baseline['checkpoints'],strict=True):
            pairs.append(dict(seed=seed,epoch=left['epoch'],delta_pp={m:100*(left[m]-right[m]) for m in ('accuracy','macro_f1')}))
    summary={}
    for epoch in cfg['eval_epochs']:
        summary[str(epoch)]={}
        for metric in ('accuracy','macro_f1'):
            values=[p['delta_pp'][metric] for p in pairs if p['epoch']==epoch]
            summary[str(epoch)][metric]=dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None,
                wins=sum(v>0 for v in values),ties=sum(v==0 for v in values),losses=sum(v<0 for v in values))
    dump(directory/'comparison.json',dict(status='ok',primary_epoch=cfg['epochs'],pairs=pairs,summary=summary))


def run(cfg, out):
    import shutil
    cfg=normalize_config(cfg); budget=Budget(cfg); out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config_path=out/'config.json';dump(config_path,cfg)
    report=dict(status='running',stage='preflight',config=cfg,timings={})
    key=None
    def stage(name,args,timeout=None):
        report['stage']=name;dump(out/'run.json',report);print(name,flush=True);before=time.monotonic()
        try:
            run_process(args,out/'process.log',budget,timeout)
        finally:
            report['timings'][name]=time.monotonic()-before;dump(out/'run.json',report)
    def selection_stage(name,seed):
        return [cfg['runtime']['selection_python'],'-I',str(Path(__file__).resolve()),str(config_path),str(out),
                '--stage',name,'--seed',str(seed)]
    try:
        # Other archived seeds provide measured evaluation timings; they are never retrained.
        baselines=[mapped_baseline(cfg['training'],int(seed)) for seed in cfg['training']['baselines']]
        seed=cfg['pilot']['seed'] if cfg['mode']=='technical' else cfg['run_seed']
        stage('download',selection_stage('download',seed))
        paths=json.loads((out/'inputs.json').read_text());key=protocol_key(cfg,paths['train_sha256'])
        if cfg['mode']=='technical':
            stage('projection',selection_stage('projection',seed),cfg['budget']['projection_timeout_s'])
            if json.loads((out/'projection.json').read_text())['status']!='ok':
                report.update(status='over_budget',stage='projection');return
        else:
            if not cfg.get('pilot_output'):
                raise ValueError('Series requires a completed compatible technical pilot')
            pilot=Path(cfg['pilot_output']);verify_seal(pilot,key)
            forecast=json.loads((pilot/'forecast.json').read_text())
            if forecast['status']!='ok':raise ValueError('Pilot did not establish feasibility')
            per_seed=forecast['projected_remaining_t4_hours']/len(cfg['training']['pair_seeds'])
            remaining=sum(s>=seed for s in cfg['training']['pair_seeds'])
            if budget.spent()+per_seed*remaining>cfg['budget']['total_t4_hours']:
                report.update(status='over_budget',stage='forecast');return
        selected=out/'selection'/str(seed); cached=cfg.get('selection_cache',{}).get(str(seed))
        selection_key=dict(protocol=key,seed=seed,limit=cfg['selection']['limit'])
        if cached:
            verify_seal(Path(cached),selection_key);shutil.copytree(cached,selected)
        else:
            stage('selection',selection_stage('select',seed));seal(selected,selection_key)
        training=dict(cfg['training'],selection_dir=str(out/'selection'))
        if cfg['mode']=='technical':
            training.update(technical_batches=cfg['pilot']['training_batches'],selection_limit=cfg['selection']['limit'])
        training_config=out/'training-config.json';dump(training_config,training)
        destination=out/'training';destination.mkdir()
        stage('training',[cfg['runtime']['training_python'],'-I',str(Path(__file__).with_name('paired_training.py')),
            str(training_config),str(destination),paths['model'],paths['train'],paths['validation'],str(seed),'less'])
        if cfg['mode']=='technical':
            scorer=json.loads((selected/'scorer.json').read_text())
            forecast=full_forecast(cfg,scorer,baseline_seconds(baselines),cfg['runtime']['install_s']+report['timings']['download'],budget.spent())
            dump(out/'forecast.json',forecast)
            report.update(status=forecast['status'],stage='complete' if forecast['status']=='ok' else 'forecast')
        else:
            compare(dict(training,pair_seeds=[seed]),destination)
            report.update(status='ok',stage='complete')
    except (TimeoutError,subprocess.TimeoutExpired) as error:
        report.update(status='budget_timeout',error=str(error))
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        report['spent_t4_hours']=budget.spent();dump(out/'run.json',report)
        if key is not None:seal(out,key,report['status'])
        print(report['status'],report['stage'],str(out),flush=True)
    return report


def run_requested(cfg, out):
    """Optionally qualify and run one full seed in the same installed environment."""
    cfg=normalize_config(cfg)
    if not cfg.get('run_after_pilot'):
        return run(cfg,out)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    active=out/'pilot'
    result=dict(status='failed',stage='pilot')
    try:
        run(cfg,active)
        result=json.loads((active/'run.json').read_text())
        if result['status']!='ok':return result
        full=copy.deepcopy(cfg)
        full.pop('run_after_pilot')
        full.update(mode='series',pilot_output=str(active))
        full['selection']['limit']=None
        active=out/'full'
        run(full,active)
        result=json.loads((active/'run.json').read_text())
        return result
    finally:
        if (active/'run.json').exists():result=json.loads((active/'run.json').read_text())
        else:result=dict(status='failed',stage=active.name)
        result=dict(result,phase=active.name)
        dump(out/'run.json',result)
        if (active/'manifest.json').exists():
            key=json.loads((active/'manifest.json').read_text())['fingerprint']
            seal(out,key,result['status'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--stage',choices=['download','projection','select']);parser.add_argument('--seed',type=int)
    args=parser.parse_args();cfg=normalize_config(json.loads(args.config.read_text()))
    os.environ['CUDA_VISIBLE_DEVICES']=cfg['training']['visible_device']
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.stage:return run_requested(cfg,args.output)
    if args.stage=='download':
        from huggingface_hub import snapshot_download,hf_hub_download
        t=cfg['training'];model=snapshot_download(t['model'],revision=t['model_revision'],allow_patterns=['*.json','model.safetensors'])
        train=hf_hub_download(t['dataset'],t['train_file'],repo_type='dataset',revision=t['dataset_revision'])
        val=hf_hub_download(t['dataset'],t['validation_file'],repo_type='dataset',revision=t['dataset_revision']) if cfg['mode']=='series' else '-'
        dump(args.output/'inputs.json',dict(model=model,train=train,validation=val,train_sha256=sha256(train)));return
    paths=json.loads((args.output/'inputs.json').read_text())
    if args.stage=='projection':return benchmark_projection(cfg,args.output,paths['model'])
    from less_selection import select_dataset
    target=args.output/'selection'/str(args.seed);target.mkdir(parents=True)
    select_dataset(cfg,target,args.seed,paths['model'],paths['train'])


if __name__=='__main__':main()
