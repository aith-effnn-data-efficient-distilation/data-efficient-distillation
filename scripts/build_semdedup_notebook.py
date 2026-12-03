"""Generate portable notebooks from the reviewed CLI sources and archived baseline."""
import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build(pilot=False, config_path=None):
    config=json.loads(Path(config_path or ROOT/'configs/semdedup.json').read_text())
    config['pilot']=pilot
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT/'results/semdedup/baseline').iterdir()):
            info=zipfile.ZipInfo(path.name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,path.read_bytes())
    cells=[]
    def cell(kind,name,text):
        item=dict(cell_type=kind,id=name,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':item.update(execution_count=None,outputs=[])
        cells.append(item)
    baseline_note = 'Random is trained once per new seed in a fresh process.' if config['training'].get('baseline_mode') == 'fresh' else 'Random is archived, never retrained.'
    cell('markdown','readme','# SemDeDup · SST-2 · '+('technical pilot' if pilot else 'paired evaluation')+'\n\nGPU T4 ×2, Internet On. Run All. Only one T4 is used. '+baseline_note+' Outputs are in a fresh /kaggle/working/semdedup-* directory. Change experiment parameters in CONFIG.\n')
    cell('code','config','CONFIG = '+repr(config)+'\n')
    cell('code','sources','SOURCES = '+repr({p.name:p.read_text() for p in [ROOT/'methods/experiment_io.py',ROOT/'methods/semdedup.py',ROOT/'methods/paired_training.py']})+'\n')
    cell('code','dependencies','TRAIN_LOCK = '+repr((ROOT/'env/kaggle.lock.txt').read_text())+'\nSELECTION_EXTRA_LOCK = '+repr((ROOT/'env/semdedup-extra.lock.txt').read_text())+'\nBASELINE_ZIP = '+repr(base64.b64encode(stream.getvalue()).decode())+'\n')
    cell('code','run',(ROOT/'scripts/semdedup_bootstrap.py').read_text())
    return dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--output',type=Path);parser.add_argument('--config',type=Path)
    args=parser.parse_args();target=args.output or ROOT/'notebooks/kaggle-semdedup.ipynb'
    target.write_text(json.dumps(build(args.pilot,args.config),ensure_ascii=False,indent=1)+'\n')
