"""Training-only Kaggle bootstrap; all inputs embedded by the notebook builder."""
import base64
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urldefrag
import zipfile


def execute():
    cfg=copy.deepcopy(CONFIG)
    output=Path(tempfile.mkdtemp(prefix='less-quota-',dir=cfg['output_root']))
    boot=Path(tempfile.mkdtemp(prefix='less-quota-code-'))
    for name,source in SOURCES.items():(boot/name).write_text(source)
    sys.path.insert(0,str(boot))
    from less import run_process,seal
    from less_quota import control_budget
    from experiment_io import dump,sha256,mapped_baseline
    report=dict(status='running',stage='preflight'); budget=None
    try:
        budget=control_budget(cfg)
        if platform.system()!='Linux' or platform.machine()!='x86_64' or f'{sys.version_info.major}.{sys.version_info.minor}'!=cfg['training']['python']:
            raise RuntimeError('Unexpected Kaggle runtime')
        gpus=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10).stdout.splitlines()
        if len(gpus)!=cfg['budget']['allocated_gpus'] or any(g.strip()!=cfg['training']['expected_gpu'] for g in gpus):
            raise ValueError('Allocated GPU hardware differs')
        report['allocated_gpus']=gpus
        with zipfile.ZipFile(io.BytesIO(base64.b85decode(INPUT_ZIP))) as archive:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in archive.namelist()):
                raise ValueError('Unsafe bundled path')
            archive.extractall(boot)
        cfg['source']['root']=str(boot/'inputs')
        for spec in cfg['training']['baselines'].values():spec['root']=str(boot/spec['root'])
        if hashlib.sha256(TRAIN_LOCK.encode()).hexdigest()!=cfg['training']['lock_sha256']:
            raise ValueError('Training lock mismatch')
        mapped_baseline(cfg['training'],cfg['run_seed'])
        shutil.copytree(boot/'inputs',output/'cached-inputs')
        (output/'source').mkdir()
        for name in SOURCES:shutil.copy2(boot/name,output/'source'/name)
        (output/'source/kaggle.lock.txt').write_text(TRAIN_LOCK)
        for k in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER'):os.environ.pop(k,None)
        os.environ.update(CUDA_VISIBLE_DEVICES=cfg['training']['visible_device'],TOKENIZERS_PARALLELISM='false',PIP_DISABLE_PIP_VERSION_CHECK='1')
        def call(args):run_process(args,output/'process.log',budget)
        report['stage']='install:training';dump(output/'run.json',report);print(report['stage'],flush=True)
        before=time.monotonic();venv=boot/'training';call([sys.executable,'-m','venv','--without-pip',str(venv)])
        python=str(venv/'bin/python');lock=boot/'kaggle.lock.txt';lock.write_text(TRAIN_LOCK)
        receipt=output/'training-pip.json';pip=[sys.executable,'-m','pip','--python',python]
        call([*pip,'install','--no-cache-dir','--no-deps','--require-hashes','--only-binary=:all:','-r',str(lock),'--report',str(receipt)])
        call([*pip,'check'])
        installed=json.loads(receipt.read_text())['install']
        actual={f"{p['metadata']['name']} @ {urldefrag(p['download_info']['url']).url} --hash=sha256:{p['download_info']['archive_info']['hashes']['sha256']}".lower() for p in installed}
        if actual!={line.strip().lower() for line in TRAIN_LOCK.splitlines() if line.strip()}:
            raise ValueError('Installed wheel receipt differs from lock')
        versions={p['metadata']['name'].lower().replace('_','-'):p['metadata']['version'] for p in installed}
        cfg['training']['installed_versions']=versions;mapped_baseline(cfg['training'],cfg['run_seed'])
        report['environment']=dict(lock_sha256=sha256(lock),installed_versions=versions,install_s=time.monotonic()-before)
        path=output/'config.json';dump(path,cfg)
        report['stage']='select-and-train';dump(output/'run.json',report);print(report['stage'],flush=True)
        call([python,'-I',str(boot/'less_quota.py'),str(path),str(output)])
        comparison=json.loads((output/'training/comparison.json').read_text())
        if comparison['status']!='ok':raise ValueError('Comparison incomplete')
        print(json.dumps(comparison),flush=True)
        report.update(status='ok',stage='complete')
    except (TimeoutError,subprocess.TimeoutExpired) as error:
        report.update(status='budget_timeout',error=str(error));raise
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        report['spent_t4_hours']=budget.spent() if budget else None
        dump(output/'run.json',report)
        seal(output,dict(config=cfg,source_sha256={n:sha256(boot/n) for n in SOURCES}),report['status'])
        print(report['status'],report['stage'],str(output),flush=True)
        shutil.rmtree(boot)

execute()
