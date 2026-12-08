"""Build a self-contained GradMatch notebook with original, manifest-checked baselines."""
import argparse
import base64
import copy
import io
import json
from pathlib import Path
import zipfile
ROOT = Path(__file__).resolve().parents[1]


def build(mode=None, config_path=None):
    cfg = json.loads(Path(config_path or ROOT/'configs/gradmatch.json').read_text())
    if mode:
        cfg['mode'] = mode
    stream = io.BytesIO(); paths = {}
    for spec in cfg['training']['baselines'].values():
        for name in {spec['manifest'],spec['result'],spec['run'],spec['environment']}:
            source = ROOT/spec['root']/name
            paths[str(Path(spec['root'])/name)] = source
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,source in sorted(paths.items()):
            info = zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0)); info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,source.read_bytes())
    cells = []
    def cell(kind,name,source):
        obj=dict(cell_type=kind,id=name,metadata={},source=source.splitlines(keepends=True))
        if kind=='code':obj.update(execution_count=None,outputs=[])
        cells.append(obj)
    cell('markdown','readme','# GradMatch-static · SST-2 · '+cfg['mode']+'\n\n'
         'GPU T4 ×2, Internet On. One T4 is used. Save Version → Save & Run All. '
         'Run technical, then feasibility; for series attach the successful feasibility Output '
         'and set CONFIG["selection_cache"]["42"] to its selection/42 directory. '
         'All parameters are in CONFIG. Random is archived and never retrained.\n')
    cell('code','config','CONFIG = '+repr(cfg)+'\n')
    sources={name:(ROOT/'methods'/name).read_text() for name in ('gradmatch.py','gradmatch_omp.py','paired_training.py','experiment_io.py','CORDS-LICENSE')}
    cell('code','sources','SOURCES = '+repr(sources)+'\n')
    cell('code','dependencies','TRAIN_LOCK = '+repr((ROOT/'env/kaggle.lock.txt').read_text())+'\nBASELINE_ZIP = '+repr(base64.b64encode(stream.getvalue()).decode())+'\n')
    cell('code','run',(ROOT/'scripts/gradmatch_bootstrap.py').read_text())
    return dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['technical','feasibility','series'])
    parser.add_argument('--config',type=Path); parser.add_argument('--output',type=Path,default=ROOT/'notebooks/kaggle-gradmatch.ipynb')
    args=parser.parse_args(); args.output.write_text(json.dumps(build(args.mode,args.config),indent=1,ensure_ascii=False)+'\n')
