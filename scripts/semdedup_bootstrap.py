"""Standalone Kaggle bootstrap; CONFIG, SOURCES, BASELINE_ZIP and locks are embedded by builder."""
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
    start=time.monotonic()
    cfg=copy.deepcopy(CONFIG)
    if cfg['pilot']:
        cfg['selection'].update(limit=cfg['pilot_settings']['limit'],num_clusters=cfg['pilot_settings']['num_clusters'])
    output=Path(tempfile.mkdtemp(prefix='semdedup-',dir=cfg['output_root']))
    boot=Path(tempfile.mkdtemp(prefix='semdedup-code-'))
    for name,source in SOURCES.items():
        (boot/name).write_text(source)
    sys.path.insert(0,str(boot))
    from experiment_io import dump, sha256
    baseline=boot/'baseline';baseline.mkdir()
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(BASELINE_ZIP))) as archive:
        archive.extractall(baseline)
    cfg['training'].update(baseline_dir=str(baseline),selection_dir=str(output/'selection'))
    report=dict(status='running',stage='preflight',config=cfg,
                source_sha256={n:sha256(boot/n) for n in SOURCES},environments={})
    dump(output/'config.json',cfg)
    dump(output/'run.json',report)
    child=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER'):
        child.pop(key,None)
    child.update(CUDA_VISIBLE_DEVICES=cfg['selection']['visible_device'],TOKENIZERS_PARALLELISM='false',PIP_DISABLE_PIP_VERSION_CHECK='1')
    log=output/'process.log'
    def call(args):
        with log.open('a') as stream:
            result=subprocess.run(args,env=child,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Child exited {result.returncode}: '+log.read_text(errors='replace')[-5000:])
    def stage(name):
        report['stage']=name
        dump(output/'run.json',report)
        print(name,flush=True)
    def install(name,lock):
        stage('install:'+name);before=time.monotonic()
        venv=boot/name
        call([sys.executable,'-m','venv','--without-pip',str(venv)])
        python=str(venv/'bin/python');req=boot/(name+'.lock.txt');req.write_text(lock)
        pip=[sys.executable,'-m','pip','--python',python]
        receipt=output/(name+'-pip.json')
        call([*pip,'install','--no-cache-dir','--no-deps','--require-hashes','--only-binary=:all:',
              '-r',str(req),'--report',str(receipt)])
        call([*pip,'check'])
        installed=json.loads(receipt.read_text())['install']
        actual={item['metadata']['name'].lower().replace('_','-'):item['metadata']['version'] for item in installed}
        archived=json.loads((baseline/'env.json').read_text())
        expected={name.lower().replace('_','-'):version for name,version in archived['installed_versions'].items()}
        if any(actual.get(name)!=version for name,version in expected.items()):
            raise ValueError('Installed versions differ from baseline')
        expected_lines={line.strip() for line in lock.splitlines() if line.strip()}
        from urllib.parse import urldefrag
        actual_lines={f"{item['metadata']['name']} @ {urldefrag(item['download_info']['url']).url} --hash=sha256:{item['download_info']['archive_info']['hashes']['sha256']}" for item in installed}
        if {x.lower() for x in actual_lines}!={x.lower() for x in expected_lines}:
            raise ValueError('Installed wheel receipt differs from lock')
        report['environments'][name]=dict(install_s=time.monotonic()-before,lock_sha256=sha256(req),installed_versions=actual)
        dump(output/'run.json',report)
        return python,venv
    try:
        if platform.system()!='Linux' or platform.machine()!='x86_64' or f'{sys.version_info.major}.{sys.version_info.minor}'!=cfg['training']['python']:
            raise RuntimeError('Expected Kaggle Linux x86_64 Python '+cfg['training']['python'])
        archived=json.loads((baseline/'env.json').read_text())
        if hashlib.sha256(TRAIN_LOCK.encode()).hexdigest()!=archived['lock_sha256']:
            raise ValueError('Training lock differs from archived baseline')
        report['host']=dict(python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),
            nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout,
            meminfo=Path('/proc/meminfo').read_text().splitlines()[0])
        python,venv=install('selection',TRAIN_LOCK+SELECTION_EXTRA_LOCK)
        selection_cfg=boot/'selection.json';dump(selection_cfg,cfg['selection'])
        stage('selection')
        call([python,'-I',str(boot/'semdedup.py'),str(selection_cfg),str(output/'selection')])
        shutil.rmtree(venv)
        if not cfg['pilot']:
            python,venv=install('training',TRAIN_LOCK)
            training_cfg=boot/'training.json';dump(training_cfg,cfg['training'])
            stage('training');training_out=output/'training';training_out.mkdir()
            call([python,'-I',str(boot/'paired_training.py'),str(training_cfg),str(training_out)])
        report.update(status='ok',stage='complete')
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        selection_report=output/'selection/run.json'
        if selection_report.exists():
            report['selection_status']=json.loads(selection_report.read_text())
        raise
    finally:
        report['elapsed_s']=time.monotonic()-start
        dump(output/'run.json',report)
        print(report['status'],report['stage'],output,flush=True)
        shutil.rmtree(boot)
        if report['status']=='ok':
            print(shutil.make_archive(str(output),'zip',root_dir=output),flush=True)


execute()
