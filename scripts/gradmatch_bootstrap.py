"""Standalone Kaggle bootstrap; embedded CONFIG, SOURCES, TRAIN_LOCK, BASELINE_ZIP."""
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


def execute():
    started=time.monotonic(); cfg=copy.deepcopy(CONFIG)
    output=Path(tempfile.mkdtemp(prefix='gradmatch-',dir=cfg['output_root']))
    boot=Path(tempfile.mkdtemp(prefix='gradmatch-code-'))
    for name,source in SOURCES.items():
        (boot/name).write_text(source)
    sys.path.insert(0,str(boot))
    from experiment_io import dump, sha256, mapped_baseline
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(BASELINE_ZIP))) as archive:
        archive.extractall(boot)
    for spec in cfg['training']['baselines'].values():
        spec['root']=str(boot/spec['root'])
    if cfg['mode']=='technical':
        cfg['selection']['limit']=cfg['pilot']['limit']
    elif cfg['selection']['limit'] is not None:
        raise ValueError('Full-size runs require selection.limit=null')
    report=dict(status='running',stage='preflight',config=cfg,source_sha256={n:sha256(boot/n) for n in SOURCES})
    dump(output/'config.json',cfg); dump(output/'bootstrap.json',report)
    # Persist the exact executable sources and lock along with every saved output.
    shutil.copytree(boot,output/'source',ignore=shutil.ignore_patterns('results'))
    (output/'source/kaggle.lock.txt').write_text(TRAIN_LOCK)
    child=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER'):
        child.pop(key,None)
    child.update(CUDA_VISIBLE_DEVICES=cfg['training']['visible_device'],TOKENIZERS_PARALLELISM='false',PIP_DISABLE_PIP_VERSION_CHECK='1')
    def call(args):
        with (output/'process.log').open('a') as log:
            result=subprocess.run(args,env=child,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Child exited {result.returncode}: '+(output/'process.log').read_text(errors='replace')[-6000:])
    def stage(name):
        report['stage']=name; dump(output/'bootstrap.json',report); print(name,flush=True)
    try:
        if platform.system()!='Linux' or platform.machine()!='x86_64' or f'{sys.version_info.major}.{sys.version_info.minor}'!=cfg['training']['python']:
            raise RuntimeError('Expected Kaggle Linux x86_64 Python '+cfg['training']['python'])
        if hashlib.sha256(TRAIN_LOCK.encode()).hexdigest()!=cfg['training']['lock_sha256']:
            raise ValueError('Training lock differs from config')
        for seed in cfg['training']['pair_seeds']:
            mapped_baseline(cfg['training'],seed)
        report['host']=dict(python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),
            nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout,
            meminfo=Path('/proc/meminfo').read_text().splitlines()[0])
        stage('install'); before=time.monotonic()
        venv=boot/'venv';call([sys.executable,'-m','venv','--without-pip',str(venv)])
        python=str(venv/'bin/python'); lock=boot/'kaggle.lock.txt';lock.write_text(TRAIN_LOCK)
        pip=[sys.executable,'-m','pip','--python',python]; receipt=output/'pip.json'
        call([*pip,'install','--no-cache-dir','--no-deps','--require-hashes','--only-binary=:all:',
              '-r',str(lock),'--report',str(receipt)])
        call([*pip,'check'])
        installed=json.loads(receipt.read_text())['install']
        versions={p['metadata']['name'].lower().replace('_','-'):p['metadata']['version'] for p in installed}
        from urllib.parse import urldefrag
        actual={f"{p['metadata']['name']} @ {urldefrag(p['download_info']['url']).url} --hash=sha256:{p['download_info']['archive_info']['hashes']['sha256']}".lower() for p in installed}
        expected={line.strip().lower() for line in TRAIN_LOCK.splitlines() if line.strip()}
        if actual!=expected:
            raise ValueError('Installed wheels differ from lock')
        cfg['training']['installed_versions']=versions
        for seed in cfg['training']['pair_seeds']:
            mapped_baseline(cfg['training'],seed)
        report['environment']=dict(lock_sha256=sha256(lock),installed_versions=versions,install_s=time.monotonic()-before)
        path=boot/'config.json';dump(path,cfg);dump(output/'config.json',cfg)
        stage(cfg['mode']);call([python,'-I',str(boot/'gradmatch.py'),str(path),str(output)])
        report.update(status='ok',stage='complete')
    except BaseException as error:
        report.update(status='failed',error=str(error));raise
    finally:
        report['elapsed_s']=time.monotonic()-started;dump(output/'bootstrap.json',report)
        print(report['status'],report['stage'],output,flush=True)
        shutil.rmtree(boot)


execute()
