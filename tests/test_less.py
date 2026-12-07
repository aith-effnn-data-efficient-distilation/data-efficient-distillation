import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods'))
import less

class LessRunnerTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/less.json').read_text())
        self.cfg['runtime']['started_at_unix']=time.time()

    def test_projection_cost_includes_two_allocated_gpus_and_all_checkpoints(self):
        result=less.projection_forecast(self.cfg,[1.,2.,3.,4.],.1)
        expected=20*(1+4210*4)*1.5*2/3600
        self.assertAlmostEqual(result['projected_t4_hours'],expected)
        self.assertEqual(result['status'],'over_budget')
        self.assertEqual(less.projection_forecast(self.cfg,[.01]*4,0)['status'],'ok')
        with self.assertRaises(ValueError):less.projection_forecast(self.cfg,[0]*4,0)

    def test_budget_excludes_queue_but_includes_installation_and_reserve(self):
        self.cfg['budget']['submitted_at_unix']=-20000
        self.cfg['runtime']['started_at_unix']=1000
        with patch.object(less.time,'time',return_value=1300):
            b=less.Budget(self.cfg)
            self.assertAlmostEqual(b.spent(),600/3600)
            self.assertEqual(b.timeout(),1380)
            self.assertEqual(b.timeout(120),120)
        with patch.object(less.time,'time',return_value=1400):
            child=less.Budget(json.loads(json.dumps(self.cfg)))
            self.assertAlmostEqual(child.spent(),800/3600)
            self.assertEqual(child.timeout(),1280)
        with patch.object(less.time,'time',return_value=3000):
            with self.assertRaises(TimeoutError):less.Budget(self.cfg).timeout()

    def test_budget_requires_valid_shared_execution_origin(self):
        for value in (None, True, float('nan'), float('inf'), time.time()+1000):
            self.cfg['runtime']['started_at_unix']=value
            with self.assertRaises(ValueError):less.Budget(self.cfg)

    def test_cache_rejects_changed_bytes_and_failed_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'ids.json').write_text('[1,2]')
            less.seal(p,{'seed':42});less.verify_seal(p,{'seed':42})
            (p/'ids.json').write_text('[1,3]')
            with self.assertRaises(ValueError):less.verify_seal(p,{'seed':42})
            less.seal(p,{'seed':42},'over_budget')
            with self.assertRaises(ValueError):less.verify_seal(p,{'seed':42})

    def test_gate_stops_before_selection_and_training(self):
        self.cfg['runtime'].update(selection_python=sys.executable,selection_lock_sha256='test')
        def child(args,log,budget,stage_limit=None):
            out=Path(args[4]);stage=args[6]
            if stage=='download':
                less.dump(out/'inputs.json',{'train_sha256':'test'})
            elif stage=='projection':less.dump(out/'projection.json',{'status':'over_budget'})
            else:self.fail('Unexpected expensive stage '+stage)
        with tempfile.TemporaryDirectory() as tmp, patch.object(less,'mapped_baseline',return_value={}), patch.object(less,'run_process',side_effect=child) as calls:
            less.run(self.cfg,Path(tmp))
            self.assertEqual(calls.call_count,2)
            self.assertEqual(json.loads((Path(tmp)/'run.json').read_text())['status'],'over_budget')

    def test_actual_archived_target_timing(self):
        cfg=self.cfg['training']
        for spec in cfg['baselines'].values():spec['root']=str(ROOT/spec['root'])
        archives=[less.mapped_baseline(cfg,seed) for seed in cfg['pair_seeds']]
        times=less.baseline_seconds(archives)
        self.assertEqual(len(times),5)
        for value,result in zip(times,archives):self.assertGreater(value,result['checkpoints'][-1]['train_s'])
        report=less.full_forecast(self.cfg,dict(warmup_s=1,gradients_s=1,checkpoint_s=1,warmup_count=49,population_count=1029),times,10,.2)
        self.assertIn(report['status'],('ok','over_budget'))

    def test_single_seed_uses_existing_archives_for_timing(self):
        cfg=json.loads((ROOT/'configs/less-cuda-lite-seed42.json').read_text())
        self.assertEqual(cfg['training']['pair_seeds'],[42])
        for spec in cfg['training']['baselines'].values():spec['root']=str(ROOT/spec['root'])
        archives=[less.mapped_baseline(cfg['training'],int(seed)) for seed in cfg['training']['baselines']]
        self.assertNotIn('evaluation_s',archives[0])
        self.assertEqual(len(less.baseline_seconds(archives)),5)

    def test_pilot_to_full_preserves_origin_and_resets_only_size_limit(self):
        cfg=json.loads((ROOT/'configs/less-cuda-lite-seed42.json').read_text())
        cfg['runtime']['started_at_unix']=time.time()
        calls=[]
        def child(c,out):
            out=Path(out);out.mkdir(parents=True,exist_ok=True);calls.append(c)
            less.dump(out/'run.json',dict(status='ok',stage='complete'))
            less.seal(out,{'key':'same'})
            return None
        with tempfile.TemporaryDirectory() as tmp, patch.object(less,'run',side_effect=child):
            less.run_requested(cfg,Path(tmp))
            overall=json.loads((Path(tmp)/'run.json').read_text())
            self.assertEqual(overall['phase'],'full')
            self.assertEqual(overall['status'],'ok')
        self.assertEqual(len(calls),2)
        pilot,full=calls
        self.assertEqual(pilot['selection']['limit'],1029)
        self.assertIsNone(full['selection']['limit'])
        self.assertEqual(full['mode'],'series')
        self.assertEqual(full['runtime'],pilot['runtime'])
        self.assertEqual(full['budget'],pilot['budget'])
        self.assertEqual(full['training'],pilot['training'])
        self.assertEqual(full['selection'],dict(pilot['selection'],limit=None))
        self.assertEqual(full['training']['pair_seeds'],[42])

    def test_automatic_full_run_stops_on_failed_pilot_or_propagates_failure(self):
        cfg=json.loads((ROOT/'configs/less-cuda-lite-seed42.json').read_text())
        cfg['runtime']['started_at_unix']=time.time()
        for failure_phase in ('pilot','full'):
            calls=[]
            def child(c,out):
                out=Path(out);out.mkdir(parents=True,exist_ok=True);calls.append(out.name)
                status='over_budget' if failure_phase=='pilot' else ('failed' if out.name=='full' else 'ok')
                less.dump(out/'run.json',dict(status=status,stage='forecast' if status=='over_budget' else 'training'))
                less.seal(out,{'key':'same'},status)
                if status=='failed':raise RuntimeError('full failed')
            with tempfile.TemporaryDirectory() as tmp, patch.object(less,'run',side_effect=child):
                if failure_phase=='full':
                    with self.assertRaises(RuntimeError):less.run_requested(cfg,Path(tmp))
                else:less.run_requested(cfg,Path(tmp))
                overall=json.loads((Path(tmp)/'run.json').read_text())
                self.assertEqual(overall['phase'],failure_phase)
                self.assertEqual(overall['status'],'over_budget' if failure_phase=='pilot' else 'failed')
                self.assertEqual(json.loads((Path(tmp)/'manifest.json').read_text())['status'],overall['status'])
            self.assertEqual(calls,['pilot'] if failure_phase=='pilot' else ['pilot','full'])

    def test_cuda_build_arch_patch_is_narrow(self):
        from less_cuda_build import patch_setup
        original = "from os import environ\nenviron['TORCH_CUDA_ARCH_LIST']=\"7.0+PTX\"\nKERNEL_UNCHANGED = True\n"
        patched=patch_setup(original)
        self.assertNotIn('7.0+PTX',patched)
        self.assertTrue(patched.endswith('KERNEL_UNCHANGED = True\n'))
        with self.assertRaises(ValueError):patch_setup('unknown upstream source')

    def test_cuda_cache_identity_and_lite_protocol(self):
        cfg=json.loads((ROOT/'configs/less-cuda-lite.json').read_text())
        self.assertEqual(cfg['selection']['warmup_epochs'],1)
        self.assertEqual(cfg['training']['epochs'],5)
        cfg['runtime']={'selection_lock_sha256':'lock','cuda_build_identity':{'nvcc':'a'}}
        a=json.loads(json.dumps(less.protocol_key(cfg,'train')))
        cfg['runtime']['cuda_build_identity']['nvcc']='b'
        self.assertNotEqual(a,less.protocol_key(cfg,'train'))

    def test_projector_explicit_backend_has_no_silent_fallback(self):
        from less_selection import make_projector
        cfg=self.cfg
        cfg['selection']['projection_backend']='cuda';cfg['runtime']['fast_jl_dir']='/missing-extension'
        with patch('trak_projector.CudaProjector',side_effect=ImportError('missing')):
            with self.assertRaises(ImportError):make_projector(cfg,12)
        cfg['selection']['projection_backend']='unknown'
        with self.assertRaises(ValueError):make_projector(cfg,12)

    def test_watchdog_stops_process(self):
        class ShortBudget:
            def timeout(self,limit):return .05
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(subprocess.TimeoutExpired):
                less.run_process([sys.executable,'-c','import time;time.sleep(60)'],Path(tmp)/'log',ShortBudget())

    def test_notebook_matches_sources_and_is_deterministic(self):
        spec=importlib.util.spec_from_file_location('less_builder',ROOT/'scripts/build_less_notebook.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        notebook=module.build();self.assertEqual(notebook,module.build())
        self.assertEqual(notebook,json.loads((ROOT/'notebooks/kaggle-less.ipynb').read_text()))
        scope={}
        with patch('time.time',return_value=12345):exec(''.join(notebook['cells'][1]['source']),scope)
        self.assertEqual(scope['CONFIG']['runtime']['started_at_unix'],12345)
        exec(''.join(notebook['cells'][2]['source']),scope)
        for name in less.SOURCE_FILES:self.assertEqual(scope['SOURCES'][name],(ROOT/'methods'/name).read_text())

if __name__=='__main__':unittest.main()
