import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods'))
from semdedup import normalized, predecessor_scores, exact_budget, score_clusters
from experiment_io import dump, load_baseline, verify_predictions


class SelectorTests(unittest.TestCase):
    def test_blocked_matches_author_reference(self):
        x=normalized(np.random.default_rng(1).normal(size=(29,7)))
        x[5]=x[0]
        ref=torch.triu(torch.tensor(x)@torch.tensor(x).T,diagonal=1).max(0).values.numpy()
        for block in (1,4,16,40):
            np.testing.assert_allclose(predecessor_scores(x,block,'cpu'),ref,atol=2e-7)

    def test_all_predecessors_including_removed(self):
        # B resembles A, C resembles B more than A; B still participates in C's score.
        angles=np.deg2rad([0,20,40]);x=np.column_stack((np.cos(angles),np.sin(angles))).astype('float32')
        scores=predecessor_scores(x,2,'cpu')
        self.assertAlmostEqual(scores[2],np.cos(angles[1]),places=6)
        self.assertGreater(scores[2],x[0]@x[2])

    def test_empty_singleton_clusters_and_order(self):
        x=np.array([[1,0],[1,0],[0,1]],dtype='float32')
        scores,_,ranks=score_clusters(x,np.array([0,0,1]),x,2,'cpu')
        np.testing.assert_equal(scores,[0,1,0]);np.testing.assert_equal(ranks,[0,1,0])

    def test_budget_ties_and_seed(self):
        ids=list(range(100));scores=np.ones(100)
        a,meta=exact_budget(ids,scores,10,42)
        self.assertEqual(a,exact_budget(ids,scores,10,42)[0])
        self.assertNotEqual(a,exact_budget(ids,scores,10,43)[0])
        self.assertEqual(len(set(a)),10);self.assertEqual(meta['boundary_size'],100)
        self.assertEqual(meta['boundary_selected'],10)
        self.assertEqual(exact_budget([3,2,1],[.2,.1,.9],2,42)[0],[2,3])

    def test_invalid_vectors(self):
        for x in ([[0,0]],[[float('nan'),1]],[[float('inf'),1]]):
            with self.assertRaises(ValueError):normalized(x)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'configs/semdedup.json').read_text())['training']
        self.base=ROOT/'results/semdedup/baseline'

    def test_archived_metrics_and_old_epoch5(self):
        for seed in self.cfg['pair_seeds']:
            data=load_baseline(self.base,self.cfg,seed)
            old=json.loads((ROOT/f'results/forgetting-score/paired-validation/{seed}-random.json').read_text())
            for key in ('predictions','accuracy','macro_f1'):
                self.assertEqual(data['checkpoints'][-1][key],old[key])
            for key in ('selected','ids','labels','init_sha256','steps'):
                self.assertEqual(data[key],old[key])

    def test_baseline_mismatch(self):
        self.cfg['batch_size']=32
        with self.assertRaisesRegex(ValueError,'batch_size'):load_baseline(self.base,self.cfg,42)

    def test_bad_predictions_rejected(self):
        d=load_baseline(self.base,self.cfg,42);d['checkpoints'][0]['predictions'][0]^=1
        with self.assertRaises(ValueError):verify_predictions(d,self.cfg)

    def test_atomic_failure_preserves_previous(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.json';dump(p,{'status':'ok'})
            with self.assertRaises(ValueError):dump(p,{'value':float('nan')})
            self.assertEqual(json.loads(p.read_text()),{'status':'ok'})
            self.assertEqual(list(Path(d).iterdir()),[p])

    def test_notebook_sync(self):
        spec=importlib.util.spec_from_file_location('builder',ROOT/'scripts/build_semdedup_notebook.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.assertEqual(mod.build(),json.loads((ROOT/'notebooks/kaggle-semdedup.ipynb').read_text()))

    def test_training_loop_matches_archived_operations(self):
        # Additional timing/synchronization does not change training/eval/RNG operations.
        def loop(path):
            tree=ast.parse(path.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_arm')
            node=next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='epoch')
            node.body=[n for n in node.body if not (isinstance(n,(ast.Assign,ast.AugAssign)) and 'evaluation_' in ast.unparse(n))]
            # One extra synchronization after predictions is a wall-clock measurement only.
            node.body=[n for n in node.body if not (isinstance(n,ast.Expr) and ast.unparse(n)=='torch.cuda.synchronize(device)')]
            class UnweightedProduction(ast.NodeTransformer):
                def visit_If(self, item):
                    condition = ast.unparse(item.test)
                    if condition == 'batch_weights is None':
                        return item.body
                    if condition == 'technical' or condition.startswith('technical and '):
                        return None
                    return self.generic_visit(item)
                def visit_Assign(self, item):
                    if any(isinstance(t, ast.Name) and t.id == 'batch_weights' for t in item.targets):
                        return None
                    return item
            node = UnweightedProduction().visit(node)
            return ast.dump(node,include_attributes=False)
        self.assertEqual(loop(ROOT/'methods/paired_training.py'),loop(self.base/'source_runner.py'))


if __name__=='__main__':unittest.main()


class LifecycleTests(unittest.TestCase):
    def test_selector_failure_records_stage(self):
        import semdedup
        with tempfile.TemporaryDirectory() as directory:
            cfg=Path(directory)/'cfg.json';dump(cfg,{'visible_device':'0'})
            out=Path(directory)/'result'
            def failed_run(config,target,report):
                report['stage']='embeddings'
                dump(target/'completed.json',{'kept':True})
                raise RuntimeError('synthetic failure')
            with patch.object(sys,'argv',['semdedup.py',str(cfg),str(out)]),patch.object(semdedup,'run',side_effect=failed_run):
                with self.assertRaisesRegex(RuntimeError,'synthetic'):semdedup.main()
            result=json.loads((out/'run.json').read_text())
            self.assertEqual((result['status'],result['stage']),('failed','embeddings'))
            self.assertTrue((out/'completed.json').exists())

    def test_bootstrap_preflight_failure_is_recorded(self):
        spec=importlib.util.spec_from_file_location('builder',ROOT/'scripts/build_semdedup_notebook.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        scope={}
        book=mod.build(pilot=True)
        for cell in book['cells'][1:-1]:exec(''.join(cell['source']),scope)
        with tempfile.TemporaryDirectory() as directory:
            scope['CONFIG']['output_root']=directory
            with patch('platform.system',return_value='NotLinux'):
                with self.assertRaisesRegex(RuntimeError,'Expected Kaggle'):
                    exec(''.join(book['cells'][-1]['source']),scope)
            outputs=list(Path(directory).glob('semdedup-*'));self.assertEqual(len(outputs),1)
            report=json.loads((outputs[0]/'run.json').read_text())
            self.assertEqual((report['status'],report['stage']),('failed','preflight'))
            self.assertEqual(json.loads((outputs[0]/'config.json').read_text())['selection']['limit'],1029)


class FreshBaselineTests(unittest.TestCase):
    def test_fresh_baseline_rejects_wrong_seed_and_predictions(self):
        from paired_training import read_baseline
        cfg=json.loads((ROOT/'configs/semdedup-extension.json').read_text())['training']
        result=json.loads((ROOT/'results/semdedup/baseline/42-random.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory); dump(out/'44-random.json',result)
            with self.assertRaisesRegex(ValueError,'Invalid fresh'):read_baseline(cfg,out,44)
            result['seed']=44;result['checkpoints'][0]['predictions'][0]^=1
            dump(out/'44-random.json',result)
            with self.assertRaisesRegex(ValueError,'metric mismatch'):read_baseline(cfg,out,44)

    def test_fresh_mode_runs_both_arms_and_checks_pair(self):
        import paired_training
        from types import SimpleNamespace
        cfg=json.loads((ROOT/'configs/semdedup-extension.json').read_text())['training']
        cfg['pair_seeds']=[42]
        hub=SimpleNamespace(snapshot_download=lambda *a,**kw:'model',hf_hub_download=lambda *a,**kw:'data')
        for bad_pair in (False,True):
            with tempfile.TemporaryDirectory() as directory:
                out=Path(directory); config=out/'cfg.json';dump(config,cfg);calls=[]
                def child(args,**kwargs):
                    arm=args[-1];calls.append(arm)
                    source=ROOT/('results/semdedup/baseline/42-random.json' if arm=='random' else 'results/semdedup/full/training/42-semdedup.json')
                    result=json.loads(source.read_text())
                    if bad_pair and arm=='semdedup':result['init_sha256']='wrong'
                    dump(out/f'42-{arm}.json',result)
                with patch.dict(sys.modules,{'huggingface_hub':hub}),patch.object(sys,'argv',['paired_training.py',str(config),str(out)]),patch.object(paired_training.subprocess,'run',side_effect=child):
                    if bad_pair:
                        with self.assertRaisesRegex(ValueError,'Pair metadata'):paired_training.main()
                        self.assertFalse((out/'comparison.json').exists())
                    else:
                        paired_training.main()
                        report=json.loads((out/'comparison.json').read_text())
                        self.assertEqual(len(report['pairs']),3)
                self.assertEqual(calls,['random','semdedup'])

    def test_extension_preserves_protocol_and_notebook(self):
        original=json.loads((ROOT/'configs/semdedup.json').read_text())
        extension=json.loads((ROOT/'configs/semdedup-extension.json').read_text())
        self.assertEqual(extension['selection']['seeds'],[44,45,46])
        self.assertTrue(set(original['selection']['seeds']).isdisjoint(extension['selection']['seeds']))
        self.assertEqual(extension['selection']['seeds'],extension['training']['pair_seeds'])
        extension['selection']['seeds']=original['selection']['seeds']
        for key in ('pair_seeds','experiment'):extension['training'][key]=original['training'][key]
        self.assertEqual(extension['training'].pop('baseline_mode'),'fresh')
        self.assertEqual(extension,original)
        spec=importlib.util.spec_from_file_location('builder',ROOT/'scripts/build_semdedup_notebook.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.assertEqual(mod.build(config_path=ROOT/'configs/semdedup-extension.json'),json.loads((ROOT/'notebooks/kaggle-semdedup-extension.ipynb').read_text()))
