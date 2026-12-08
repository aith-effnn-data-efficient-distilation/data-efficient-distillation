import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods'))
from gradmatch_omp import class_gradients, omp_v1, quotas, select
from paired_training import align_weights, weighted_ce
from experiment_io import mapped_baseline, dump, sha256
from gradmatch import restore, seal, comparison, normalize_config, SOURCE_FILES


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


class OMPTests(unittest.TestCase):
    def test_matches_pinned_cords(self):
        author=module('cords_reference',ROOT/'tests/fixtures/cords_omp_v1.py')
        for seed in range(8):
            gen=torch.Generator().manual_seed(seed)
            A=torch.randn(9,20,generator=gen);b=A.sum(1)
            for budget in (1,2):
                ref=author.OrthogonalMP_REG_Parallel_V1(A,b,tol=1e-100,nnz=budget,positive=True,lam=.5)
                actual,_=omp_v1(A,b,budget,.5,1e-100)
                torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)

    def test_true_head_gradient(self):
        torch.manual_seed(3)
        h=torch.randn(4,7);labels=torch.tensor([0,1,1,0]);layer=torch.nn.Linear(7,2)
        logits=layer(h);g=class_gradients(logits,h,labels)
        for i,y in enumerate(labels):
            dw,db=torch.autograd.grad(torch.nn.functional.cross_entropy(logits[i:i+1],labels[i:i+1]),
                                     (layer.weight,layer.bias),retain_graph=True)
            torch.testing.assert_close(g[i],torch.cat((db[y:y+1],dw[y])))

    def test_zero_nonfinite_and_repeat(self):
        A=torch.tensor([[1.,1.,0.],[0.,0.,1.]])
        w,m=omp_v1(A,torch.zeros(2),3,.5,1e-100)
        self.assertEqual(m['stop'],'zero_target');self.assertEqual(w.sum(),0)
        w,m=omp_v1(A,A.sum(1),3,.5,1e-100)
        self.assertEqual(m['stop'],'repeated_candidate');self.assertTrue(torch.isfinite(w).all())
        with self.assertRaises(ValueError):omp_v1(A,torch.tensor([float('nan'),1.]),2,.5,1e-100)

    def test_quota_fill_and_determinism(self):
        ids=np.arange(99)+100;labels=np.repeat([0,1,2],[33,33,33]);g=np.ones((99,4),dtype='float32')
        cfg=dict(device='cpu',lam=.5,eps=1e-100)
        self.assertEqual(quotas(labels,10),[(0,4),(1,3),(2,3)])
        a,w,m=select(ids,labels,g,10,42,cfg)
        self.assertEqual((a,w,m),select(ids,labels,g,10,42,cfg))
        self.assertEqual(len(set(a)),10);self.assertEqual(m['omp_support'],3)
        self.assertTrue(all(x>0 for x in w))
        self.assertNotEqual(a,select(ids,labels,g,10,43,cfg)[0])
        with self.assertRaisesRegex(ValueError,'no positive support'):
            select(ids,labels,np.zeros_like(g),10,42,cfg)

    def test_negative_singleton_is_not_a_positive_selection(self):
        w,_=omp_v1(torch.ones(2,2),-torch.ones(2),1,.5,1e-100)
        self.assertTrue((w<=0).all())


class TrainingTests(unittest.TestCase):
    def test_mapping_is_by_id(self):
        self.assertEqual(align_weights([9,4,8,2],[2,9,8],[.2,.9,.8]),[.9,.8,.2])
        for weights in ([1,-1,2],[1,float('nan'),2],[1,0,2],[1,2]):
            with self.assertRaises(ValueError):align_weights([9,4,8,2],[2,9,8],weights)
        with self.assertRaises(ValueError):align_weights([1],[3],[1])

    def test_uniform_loss_and_gradient(self):
        torch.manual_seed(2)
        logits=torch.randn(17,2,requires_grad=True);labels=torch.arange(17)%2
        plain=torch.nn.functional.cross_entropy(logits,labels)
        weighted=weighted_ce(logits,labels,torch.ones(17))
        torch.testing.assert_close(plain,weighted)
        torch.testing.assert_close(torch.autograd.grad(plain,logits,retain_graph=True)[0],
                                   torch.autograd.grad(weighted,logits)[0])
        expected=(torch.nn.functional.cross_entropy(logits,labels,reduction='none')*torch.arange(1,18)).sum()/153
        torch.testing.assert_close(weighted_ce(logits,labels,torch.arange(1,18,dtype=torch.float32)),expected)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/gradmatch.json').read_text())['training']
        for spec in self.cfg['baselines'].values():spec['root']=str(ROOT/spec['root'])

    def test_all_five_archives_and_protocol(self):
        for seed in range(42,47):
            result=mapped_baseline(self.cfg,seed)
            self.assertEqual(result['steps'],2105);self.assertEqual(len(result['selected']),6734)
        for key,value in [('model_revision','wrong'),('epochs',3),('lock_sha256','bad'),('max_length',64)]:
            bad=copy.deepcopy(self.cfg);bad[key]=value
            with self.assertRaises(ValueError):mapped_baseline(bad,44)
        bad=copy.deepcopy(self.cfg);bad['installed_versions']={'torch':'bad'}
        with self.assertRaisesRegex(ValueError,'versions'):mapped_baseline(bad,42)

    def test_changed_artifact_is_rejected(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            spec=self.cfg['baselines']['42'];root=Path(directory)
            for key in ('result','run','environment','manifest'):shutil.copy(Path(spec['root'])/spec[key],root/spec[key])
            spec['root']=directory
            (root/spec['result']).write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):mapped_baseline(self.cfg,42)

    def test_comparison_three_contrasts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for seed in self.cfg['pair_seeds']:
                result=mapped_baseline(self.cfg,seed)
                for arm in self.cfg['arms']:dump(root/f'{seed}-{arm}.json',{**result,'arm':arm})
            comparison(self.cfg,root)
            report=json.loads((root/'comparison.json').read_text())
            self.assertEqual(len(report['pairs']),45)
            for epochs in report['summary'].values():
                for metrics in epochs.values():
                    for stats in metrics.values():self.assertEqual(stats,dict(mean=0.,sample_sd=0.,wins=0,ties=5,losses=0))


class LifecycleTests(unittest.TestCase):
    def test_cli_and_child_stages_apply_pilot_limit(self):
        import gradmatch
        cfg=json.loads((ROOT/'configs/gradmatch.json').read_text())
        cfg['pilot']['limit']=137
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'input.json';dump(config,cfg)
            for stage,handler in ((None,'run'),('prepare','prepare'),('select','select_stage')):
                args=['gradmatch.py',str(config),str(root/'output')]
                if stage:args.extend(['--stage',stage,'--seed','42'])
                with patch.object(sys,'argv',args),patch.object(gradmatch,handler) as invoked:
                    gradmatch.main()
                self.assertEqual(invoked.call_args.args[0]['selection']['limit'],137)
            self.assertIsNone(json.loads(config.read_text())['selection']['limit'])

    def test_runner_passes_effective_config_to_children(self):
        import gradmatch
        cfg=json.loads((ROOT/'configs/gradmatch.json').read_text())
        cfg['pilot']['limit']=137
        hub=types.SimpleNamespace(snapshot_download=lambda *a,**kw:'model',hf_hub_download=lambda *a,**kw:'train')
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);config=out/'input.json';dump(config,cfg)
            with patch.dict(sys.modules,{'huggingface_hub':hub}),patch.object(gradmatch,'mapped_baseline'),patch.object(gradmatch,'fingerprint',return_value={}),patch.object(gradmatch,'seal'),patch.object(gradmatch.subprocess,'run') as child:
                gradmatch.run(cfg,out,{})
            for call in child.call_args_list[:2]:
                child_config=json.loads(Path(call.args[0][3]).read_text())
                self.assertEqual(child_config['selection']['limit'],137)
            training=json.loads((out/'training-config.json').read_text())
            self.assertEqual(training['selection_limit'],137)
            self.assertEqual(training['technical_batches'],cfg['pilot']['training_batches'])
            self.assertIsNone(json.loads(config.read_text())['selection']['limit'])

    def test_full_runs_reject_selection_limit(self):
        cfg=json.loads((ROOT/'configs/gradmatch.json').read_text())
        for mode in ('feasibility','series'):
            cfg['mode']=mode
            self.assertIsNone(normalize_config(cfg)['selection']['limit'])
            cfg['selection']['limit']=137
            with self.assertRaisesRegex(ValueError,'Full-size runs'):normalize_config(cfg)
            cfg['selection']['limit']=None
        cfg['mode']='typo'
        with self.assertRaisesRegex(ValueError,'Unknown run mode'):normalize_config(cfg)

    def test_cache_fingerprint_is_portable_but_checks_relevant_code(self):
        import gradmatch
        import shutil
        cfg=json.loads((ROOT/'configs/gradmatch.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);train=root/'train';train.write_bytes(b'train fixture')
            packed=root/'packed';packed.mkdir()
            for name in SOURCE_FILES:shutil.copy(ROOT/'methods'/name,packed/name)
            expected=gradmatch.fingerprint(cfg,42,train)
            with patch.object(gradmatch,'__file__',str(packed/'gradmatch.py')):
                self.assertEqual(expected,gradmatch.fingerprint(cfg,42,train))
                (packed/'unrelated.py').write_text('unrelated')
                self.assertEqual(expected,gradmatch.fingerprint(cfg,42,train))
                for name in SOURCE_FILES:
                    source=packed/name;original=source.read_bytes()
                    source.write_bytes(original+b'\n# changed\n')
                    self.assertNotEqual(expected,gradmatch.fingerprint(cfg,42,train))
                    source.write_bytes(original)

    def test_cache_requires_complete_hash_verified_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.mkdir()
            for name in ('selected_ids.json','weights.json','selection.json','scorer.json','gradients.npy','data.json'):
                (source/name).write_bytes(b'fixture')
            (source/'checkpoint').mkdir();(source/'checkpoint/model.safetensors').write_bytes(b'fixture')
            seal(source,{'key':'value'})
            restore(source,root/'restored',{'key':'value'})
            with self.assertRaisesRegex(ValueError,'fingerprint'):restore(source,root/'bad',{'key':'other'})
            (source/'weights.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):restore(source,root/'bad',{'key':'value'})

    def test_failure_status_and_timeout(self):
        import gradmatch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'config.json'
            dump(config,json.loads((ROOT/'configs/gradmatch.json').read_text()))
            with patch.object(sys,'argv',['gradmatch.py',str(config),str(root/'output')]),patch.object(gradmatch,'run',side_effect=TimeoutError('OMP timeout')):
                with self.assertRaises(TimeoutError):gradmatch.main()
            report=json.loads((root/'output/run.json').read_text())
            self.assertEqual(report['status'],'failed');self.assertIn('timeout',report['error'])

    def test_notebook_sync_and_preflight(self):
        builder=module('gradmatch_builder',ROOT/'scripts/build_gradmatch_notebook.py')
        book=builder.build();self.assertEqual(book,json.loads((ROOT/'notebooks/kaggle-gradmatch.ipynb').read_text()))
        scope={}
        for cell in book['cells'][1:-1]:exec(''.join(cell['source']),scope)
        self.assertEqual(set(SOURCE_FILES),{name for name in scope['SOURCES'] if name.endswith('.py')})
        with tempfile.TemporaryDirectory() as directory:
            scope['CONFIG']['output_root']=directory
            scope['CONFIG']['pilot']['limit']=137
            with patch('platform.system',return_value='NotLinux'):
                with self.assertRaisesRegex(RuntimeError,'Expected Kaggle'):exec(''.join(book['cells'][-1]['source']),scope)
            out=next(Path(directory).glob('gradmatch-*'))
            self.assertEqual(json.loads((out/'config.json').read_text())['selection']['limit'],137)
            self.assertEqual(json.loads((out/'bootstrap.json').read_text())['status'],'failed')


if __name__=='__main__':unittest.main()
