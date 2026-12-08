"""Package cached LESS scores and the original Random baseline for quota control."""
import argparse
import base64
import io
import json
import lzma
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]


def build(config_path=None):
    cfg=json.loads(Path(config_path or ROOT/'configs/less-quota-seed42.json').read_text())
    paths={}
    source=ROOT/cfg['source']['root']
    for name in {'manifest.json',*cfg['source']['files'].values()}:paths['inputs/'+name]=source/name
    cfg['source']['root']='inputs'
    for seed,spec in cfg['training']['baselines'].items():
        original=ROOT/spec['root'];spec['root']=f'baselines/{seed}'
        for name in {spec['manifest'],spec['result'],spec['run'],spec['environment']}:
            paths[str(Path(spec['root'])/name)]=original/name
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_LZMA) as archive:
        for name,path in sorted(paths.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_LZMA
            archive.writestr(info,path.read_bytes())
    cells=[]
    def cell(kind,name,text):
        value=dict(cell_type=kind,id=name,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':value.update(execution_count=None,outputs=[])
        cells.append(value)
    cell('markdown','readme','# LESS-lite class-quota control\n\nT4 ×2, Internet On. Saved scores only; no warmup or gradient computation. Same archived Random, one seed, five target epochs. Primary evaluation: epoch 5. Quotas use full-train class proportions. This is a separate classification ablation. All settings in CONFIG. Save & Run All.\n')
    cell('code','config','import time\n_STARTED_AT = time.time()\nCONFIG = '+repr(cfg)+'\nCONFIG["runtime"]["started_at_unix"] = _STARTED_AT\n')
    sources={n:(ROOT/'methods'/n).read_text() for n in ('less_quota.py','less.py','paired_training.py','experiment_io.py')}
    cell('code','sources','import base64, json, lzma\nSOURCES = json.loads(lzma.decompress(base64.b85decode('+repr(base64.b85encode(lzma.compress(json.dumps(sources).encode())).decode())+')))\n')
    cell('code','inputs','TRAIN_LOCK = '+repr((ROOT/'env/kaggle.lock.txt').read_text())+'\nINPUT_ZIP = '+repr(base64.b85encode(stream.getvalue()).decode())+'\n')
    cell('code','run',(ROOT/'scripts/less_quota_bootstrap.py').read_text())
    return dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,default=ROOT/'notebooks/kaggle-less-quota-seed42.ipynb');a=p.parse_args()
    a.output.write_text(json.dumps(build(a.config),indent=1,ensure_ascii=False)+'\n')
