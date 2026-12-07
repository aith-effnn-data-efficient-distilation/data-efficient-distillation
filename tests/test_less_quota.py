import copy
import base64
import io
import zipfile
import json
import os
import signal
import subprocess
import time
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods'));sys.path.insert(0,str(ROOT/'scripts'))
from less_quota import proportional_quotas,quota_selection,load_source,prepare,control_budget,training_command
from build_less_quota_notebook import build


class QuotaTests(unittest.TestCase):
    def test_integer_remainders_and_class_ties(self):
        self.assertEqual(proportional_quotas([0]*3+[1]*7,3),{0:1,1:2})
        self.assertEqual(proportional_quotas([1,0],1),{0:1,1:0})

    def test_noncontiguous_ids_reference_and_score_ties(self):
        data=dict(ids=[50,11,90,4,30,7],labels=[0,0,0,1,1,1],reference_ids=[50],candidate_ids=[11,90,4,30,7])
        chosen,quotas=quota_selection(data,[2,2,10,10,9],.5)
        self.assertEqual(quotas,{0:2,1:1})
        self.assertEqual(chosen,[4,11,90])
        self.assertNotIn(50,chosen)
        bad=copy.deepcopy(data);bad['candidate_ids'].reverse()
        with self.assertRaises(ValueError):quota_selection(bad,[2,2,10,10,9],.5)
        with self.assertRaises(ValueError):quota_selection(data,[2,2,float('nan'),10,9],.5)
        with self.assertRaises(ValueError):quota_selection(data,[2,2,10,10,9],1.)

    def test_actual_cached_selection_and_tampering(self):
        cfg=json.loads((ROOT/'configs/less-quota-seed42.json').read_text());cfg['source']['root']=str(ROOT/cfg['source']['root'])
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'selection';data,_=prepare(cfg,output)
            chosen=json.loads((output/'selected_ids.json').read_text());lookup=dict(zip(data['ids'],data['labels']))
            self.assertEqual(len(set(chosen)),6734)
            self.assertEqual([sum(lookup[i]==c for i in chosen) for c in [0,1]],[2978,3756])
            source=Path(tmp)/'source';shutil.copytree(cfg['source']['root'],source);cfg['source']['root']=str(source)
            scores=source/cfg['source']['files']['scores'];values=np.load(scores);values[0]+=1;np.save(scores,values)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):load_source(cfg)

    def test_run_cap_and_total_cap_share_clock(self):
        cfg=json.loads((ROOT/'configs/less-quota-seed42.json').read_text());cfg['runtime']['started_at_unix']=1000.
        with patch('less.time.time',return_value=1300.):
            budget=control_budget(cfg)
            self.assertEqual(budget.deadline,1000+2*3600/2-120)
            self.assertEqual(budget.timeout(),3180.)
            cfg['budget']['total_t4_hours']=cfg['budget']['spent_t4_hours']+.5
            self.assertAlmostEqual(control_budget(cfg).deadline,1000+.5*3600/2-120)
            cfg['runtime'].pop('started_at_unix')
            with self.assertRaises(ValueError):control_budget(cfg)

    def test_direct_training_cli_rejects_before_side_effects(self):
        cfg=json.loads((ROOT/'configs/less-quota-seed42.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json';output=Path(tmp)/'output'
            for runtime in ({}, {'started_at_unix':time.time()-10000}):
                with self.subTest(runtime=runtime):
                    cfg['runtime']=runtime;path.write_text(json.dumps(cfg))
                    result=subprocess.run([sys.executable,'-I',str(ROOT/'methods/less_quota.py'),str(path),str(output)],
                                          cwd=ROOT,capture_output=True,text=True,timeout=10)
                    self.assertEqual(result.returncode,2)
                    self.assertIn('Standalone training is disabled',result.stderr)
                    self.assertFalse(output.exists())

    def test_prepare_only_cli_still_reproduces_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'selection'
            subprocess.run([sys.executable,'-I',str(ROOT/'methods/less_quota.py'),
                            str(ROOT/'configs/less-quota-seed42.json'),str(output),'--prepare-only'],
                           cwd=ROOT,capture_output=True,text=True,check=True,timeout=10)
            self.assertEqual((output/'selected_ids.json').read_bytes(),
                             (ROOT/'results/less/quota-seed42/selection/42/selected_ids.json').read_bytes())

    def test_internal_worker_passes_arguments_and_propagates_failure(self):
        with tempfile.TemporaryDirectory(prefix='quota worker ') as tmp:
            root=Path(tmp);config=root/'config.json';output=root/'result $file.json'
            config.write_text(json.dumps({'marker':'expected'}))
            module=root/'less_quota.py'
            module.write_text('import json\ndef run(cfg, output):\n    output.write_text(json.dumps(cfg))\n')
            command=training_command(sys.executable,root,config,output)
            subprocess.run(command,check=True,capture_output=True,text=True,timeout=10)
            self.assertEqual(json.loads(output.read_text()),{'marker':'expected'})
            module.write_text('def run(cfg, output):\n    raise RuntimeError("worker failed")\n')
            result=subprocess.run(command,capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('worker failed',result.stderr)

    @unittest.skipUnless(os.name=='posix', 'Process groups require POSIX')
    def test_watchdog_kills_training_descendant(self):
        from less import run_process
        class Deadline:
            def timeout(self, limit=None): return .6
        with tempfile.TemporaryDirectory() as tmp:
            pid_file=Path(tmp)/'training.pid'
            child="import os,time;from pathlib import Path;Path("+repr(str(pid_file))+").write_text(str(os.getpid()));time.sleep(30)"
            parent="import sys;sys.path.insert(0,"+repr(str(ROOT/'methods'))+");from less_quota import run_training;run_training("+repr([sys.executable,'-c',child])+","+repr(str(Path(tmp)/'training.log'))+")"
            pid=None
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_process([sys.executable,'-c',parent],Path(tmp)/'parent.log',Deadline())
                self.assertTrue(pid_file.exists(), 'Training descendant must actually start')
                pid=int(pid_file.read_text())
                for _ in range(20):
                    state=subprocess.run(['ps','-o','stat=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
                    if not state or state.startswith('Z'):break
                    time.sleep(.05)
                self.assertTrue(not state or state.startswith('Z'), 'Training escaped watchdog')
            finally:
                if pid is not None:
                    try:os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError:pass

    def test_generated_notebook_matches_and_cells_compile(self):
        notebook=build()
        self.assertEqual(json.loads((ROOT/'notebooks/kaggle-less-quota-seed42.ipynb').read_text()),notebook)
        env={}
        for cell in notebook['cells']:
            if cell['id'] in ('sources','inputs'):exec(''.join(cell['source']),env)
        for name,source in env['SOURCES'].items():
            self.assertEqual(source,(ROOT/'methods'/name).read_text())
        cfg=json.loads((ROOT/'configs/less-quota-seed42.json').read_text())
        with zipfile.ZipFile(io.BytesIO(base64.b85decode(env['INPUT_ZIP']))) as archive:
            for name in ['manifest.json',*cfg['source']['files'].values()]:
                self.assertEqual(archive.read('inputs/'+name),(ROOT/cfg['source']['root']/name).read_bytes())
        self.assertLess(len(json.dumps(notebook).encode()),900000)
        for cell in notebook['cells']:
            if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')


if __name__=='__main__':unittest.main()
