"""Standalone Kaggle bootstrap. CONFIG, SOURCES, locks and original baselines are embedded."""
import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from urllib.parse import urldefrag


def execute():
    cfg=copy.deepcopy(CONFIG)
    output=Path(tempfile.mkdtemp(prefix='less-',dir=cfg['output_root']))
    boot=Path(tempfile.mkdtemp(prefix='less-code-'))
    for name,source in SOURCES.items():(boot/name).write_text(source)
    sys.path.insert(0,str(boot))
    from less import Budget, normalize_config, run_requested, run_process, seal
    from experiment_io import dump, mapped_baseline, sha256
    cfg=normalize_config(cfg)
    report=dict(status='running',stage='preflight',environments={},started_at_unix=cfg['runtime'].get('started_at_unix'))
    budget=None
    try:
        budget=Budget(cfg)
        if platform.system()!='Linux' or platform.machine()!='x86_64' or f'{sys.version_info.major}.{sys.version_info.minor}'!=cfg['training']['python']:
            raise RuntimeError('Expected Kaggle Linux x86_64 Python '+cfg['training']['python'])
        gpus=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10).stdout.splitlines()
        if len(gpus)!=cfg['budget']['allocated_gpus'] or any(name.strip()!=cfg['training']['expected_gpu'] for name in gpus):
            raise ValueError('Allocated GPUs differ from configured budget/hardware')
        report['allocated_gpus']=gpus
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(BASELINE_ZIP))) as archive:archive.extractall(boot)
        for spec in cfg['training']['baselines'].values():spec['root']=str(boot/spec['root'])
        if hashlib.sha256(TRAIN_LOCK.encode()).hexdigest()!=cfg['training']['lock_sha256']:
            raise ValueError('Training lock differs from baseline config')
        for seed in cfg['training']['pair_seeds']:mapped_baseline(cfg['training'],seed)
        for key in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER'):os.environ.pop(key,None)
        os.environ.update(CUDA_VISIBLE_DEVICES=cfg['training']['visible_device'],TOKENIZERS_PARALLELISM='false',PIP_DISABLE_PIP_VERSION_CHECK='1')
        shutil.copytree(boot,output/'source',ignore=shutil.ignore_patterns('baselines'))
        (output/'source/kaggle.lock.txt').write_text(TRAIN_LOCK)
        (output/'source/less-extra.lock.txt').write_text(SELECTION_EXTRA_LOCK)
        def call(args):run_process(args,output/'process.log',budget)
        def install(name,lock_text):
            report['stage']='install:'+name;dump(output/'bootstrap.json',report);print(report['stage'],flush=True)
            start=time.monotonic();venv=boot/name
            call([sys.executable,'-m','venv','--without-pip',str(venv)])
            python=str(venv/'bin/python');lock=boot/(name+'.lock.txt');lock.write_text(lock_text)
            receipt=output/(name+'-pip.json');pip=[sys.executable,'-m','pip','--python',python]
            call([*pip,'install','--no-cache-dir','--no-deps','--require-hashes','--only-binary=:all:','-r',str(lock),'--report',str(receipt)])
            call([*pip,'check'])
            installed=json.loads(receipt.read_text())['install']
            actual={f"{p['metadata']['name']} @ {urldefrag(p['download_info']['url']).url} --hash=sha256:{p['download_info']['archive_info']['hashes']['sha256']}".lower() for p in installed}
            if actual!={line.strip().lower() for line in lock_text.splitlines() if line.strip()}:
                raise ValueError('Installed wheel receipt differs from lock')
            versions={p['metadata']['name'].lower().replace('_','-'):p['metadata']['version'] for p in installed}
            report['environments'][name]=dict(lock_sha256=sha256(lock),installed_versions=versions,install_s=time.monotonic()-start)
            return python,versions
        selection_python,_=install('selection',TRAIN_LOCK+SELECTION_EXTRA_LOCK)
        training_python,versions=install('training',TRAIN_LOCK)
        build_seconds=0
        if cfg['selection'].get('projection_backend','basic')=='cuda':
            report['stage']='build:fast_jl';dump(output/'bootstrap.json',report);print(report['stage'],flush=True)
            build_config=boot/'build-config.json';dump(build_config,cfg)
            run_process([selection_python,'-I',str(boot/'less_cuda_build.py'),str(build_config),str(output/'fast-jl')],
                        output/'process.log',budget,cfg['cuda_build']['timeout_s'])
            built=json.loads((output/'fast-jl/build.json').read_text())
            cfg['runtime'].update(fast_jl_dir=built['extension_dir'],cuda_build_identity=built['identity'])
            build_seconds=built['build_s']
            report['cuda_build']=built
        cfg['training']['installed_versions']=versions
        for seed in cfg['training']['pair_seeds']:mapped_baseline(cfg['training'],seed)
        cfg['runtime'].update(selection_python=selection_python,training_python=training_python,
            selection_lock_sha256=hashlib.sha256((TRAIN_LOCK+SELECTION_EXTRA_LOCK).encode()).hexdigest(),
            install_s=build_seconds+sum(e['install_s'] for e in report['environments'].values()))
        dump(output/'config.json',cfg);report['stage']=cfg['mode'];dump(output/'bootstrap.json',report)
        run_requested(cfg,output)
        result=json.loads((output/'run.json').read_text());report.update(status=result['status'],stage=result['stage'])
    except (TimeoutError,subprocess.TimeoutExpired) as error:
        report.update(status='budget_timeout',error=str(error))
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        report['spent_t4_hours']=budget.spent() if budget else None
        dump(output/'bootstrap.json',report)
        if (output/'manifest.json').exists():
            key=json.loads((output/'manifest.json').read_text())['fingerprint'];seal(output,key,report['status'])
        print(report['status'],report['stage'],str(output),flush=True)
        shutil.rmtree(boot)


execute()
