"""Package LESS with original baseline bytes and independent selection/training locks."""
import argparse
import base64
import copy
import io
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods'))
from less import SOURCE_FILES


def build(mode=None,config_path=None,submitted_at=None):
    cfg=json.loads(Path(config_path or ROOT/'configs/less.json').read_text())
    if mode:cfg['mode']=mode
    if submitted_at is not None:cfg['budget']['submitted_at_unix']=submitted_at
    paths={}
    for seed,spec in cfg['training']['baselines'].items():
        original=ROOT/spec['root'];spec['root']=f'baselines/{seed}'
        for name in {spec['manifest'],spec['result'],spec['run'],spec['environment']}:
            paths[str(Path(spec['root'])/name)]=original/name
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(paths.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,path.read_bytes())
    cells=[]
    def cell(kind,name,source):
        item=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
        if kind=='code':item.update(execution_count=None,outputs=[])
        cells.append(item)
    cell('markdown','readme','# LESS · SST-2 · '+cfg['mode']+'\n\n'
         'GPU T4 ×2, Internet On; one GPU computes, both allocated GPUs count toward the 12 T4-hour budget. '
         'The first code cell starts the execution budget automatically; queue time is excluded. '
         'Include prior attempts and startup/output overhead in spent_t4_hours. '
         'Save Version → Save & Run All. Start with technical; series needs a successful pilot_output. '
         'Each series notebook runs only CONFIG["run_seed"]. run_after_pilot=true qualifies and runs the single declared seed in one session. '
         'An over_budget result is a feasibility stop, never a quality result. Random is not retrained.\n')
    cell('code','config','import time\n_LESS_STARTED_AT = time.time()\nCONFIG = '+repr(cfg)+'\nCONFIG["runtime"]["started_at_unix"] = _LESS_STARTED_AT\n')
    sources={name:(ROOT/'methods'/name).read_text() for name in (*SOURCE_FILES,'TRAK-LICENSE','LESS-LICENSE')}
    cell('code','sources','SOURCES = '+repr(sources)+'\n')
    cell('code','dependencies','TRAIN_LOCK = '+repr((ROOT/'env/kaggle.lock.txt').read_text())+'\nSELECTION_EXTRA_LOCK = '+repr((ROOT/'env/less-extra.lock.txt').read_text())+'\nBASELINE_ZIP = '+repr(base64.b64encode(stream.getvalue()).decode())+'\n')
    cell('code','run',(ROOT/'scripts/less_bootstrap.py').read_text())
    return dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['technical','series']);parser.add_argument('--config',type=Path)
    parser.add_argument('--submitted-at',type=float);parser.add_argument('--output',type=Path,default=ROOT/'notebooks/kaggle-less.ipynb')
    args=parser.parse_args();args.output.write_text(json.dumps(build(args.mode,args.config,args.submitted_at),indent=1,ensure_ascii=False)+'\n')
