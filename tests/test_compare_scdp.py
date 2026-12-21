"""Exercise pairing against the immutable completed archives, without writing them."""

from copy import deepcopy
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import compare_scdp as compare


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = Path('/virtual/scdp-run')
        cls.evidence = {}
        seeds = []
        for folder in compare.REFERENCES:
            report = json.loads((folder / 'run.json').read_text())
            seeds.extend(report['config']['seeds'])
            for seed in report['config']['seeds']:
                for method in ('random', 'random-kd'):
                    arm = json.loads((folder / f'{seed}-{method}.json').read_text())
                    name = 'scdp' + ('-kd' if method.endswith('-kd') else '')
                    arm['method'] = name
                    cls.evidence[cls.run_dir / 'full' / f'{seed}-{name}.json'] = arm
        report['config'].update(seeds=seeds, arms=['scdp', 'scdp-kd'])
        cls.evidence[cls.run_dir / 'run.json'] = report
        cls.evidence[cls.run_dir / 'full/selection.json'] = {'scoring_s': 12.5}
        cls.evidence[cls.run_dir / 'full/teacher-provenance.json'] = json.loads(
            (compare.REFERENCES[0] / 'teacher-provenance.json').read_text())

    def setUp(self):
        self.data = deepcopy(self.evidence)
        self.record_runs()

    def record_runs(self):
        """Create the synthetic runner's journal before injecting any corruption."""
        report = self.data[self.run_dir / 'run.json']
        cfg = report['config']
        report['completed'] = []
        for seed in cfg['seeds']:
            for method in cfg['arms']:
                arm = self.arm(seed, method)
                checkpoints = {e: {k: cp[k] for k in ('accuracy', 'macro_f1', 'steps', 'T_s')}
                               for e, cp in arm['checkpoints'].items()}
                report['completed'].append(dict(phase='full', seed=seed, method=method,
                                                k=arm['k'], checkpoints=checkpoints))

    def summary(self):
        original = compare.read_json
        exists = Path.exists

        def read(path):
            if path in self.data:
                return self.data[path], []
            if self.run_dir in path.parents:
                return {}, [f'{path}: missing']
            return original(path)

        def present(path):
            return path in self.data if self.run_dir in path.parents else exists(path)

        with patch.object(compare, 'read_json', side_effect=read), patch.object(Path, 'exists', present):
            return compare.build_summary(self.run_dir)

    def row(self, summary, method='scdp', reference='random', epoch=3):
        return next(r for r in summary['comparisons'] if
                    (r['method'], r['reference'], r['epoch']) == (method, reference, epoch))

    def arm(self, seed=42, method='scdp'):
        return self.data[self.run_dir / 'full' / f'{seed}-{method}.json']

    def test_archived_metrics_and_all_eight_pairs(self):
        result = self.summary()
        self.assertEqual(result['status'], 'complete', result['comparisons'][0]['excluded'])
        self.assertEqual(result['expected_seeds'], list(range(42, 50)))
        self.assertEqual(len(result['comparisons']), 8)
        row = self.row(result)
        self.assertEqual(row['metrics']['accuracy'], dict(n=8, mean_pp=0, sample_sd_pp=0, wins=0, ties=8))
        self.assertEqual(row['metrics']['macro_f1']['mean_pp'], 0)
        self.assertEqual(result['primary']['verdict'], 'not_promising')
        self.assertEqual(result['cold_scoring_s'], 12.5)
        self.assertAlmostEqual(row['mean_timings']['T_s'], sum(row['mean_timings'][k] for k in ('prep_s', 'selection_s', 'train_s')))

    def test_missing_seed_is_partial_never_silently_paired(self):
        del self.data[self.run_dir / 'full/49-scdp.json']
        result = self.summary()
        row = self.row(result)
        self.assertEqual(row['status'], 'partial')
        self.assertEqual(row['metrics']['accuracy']['n'], 7)
        self.assertEqual(row['excluded'][0]['seed'], 49)
        self.assertEqual(result['primary']['verdict'], 'partial')

    def test_config_hash_identity_steps_and_predictions_are_checked(self):
        mutations = [
            lambda: self.data[self.run_dir / 'run.json']['config'].__setitem__('learning_rate', .1),
            lambda: self.data[self.run_dir / 'run.json'].__setitem__('training_runner_sha256', 'bad'),
            lambda: self.data[self.run_dir / 'run.json'].__setitem__('shared_runner_sha256', 'bad'),
            lambda: self.arm().__setitem__('init_sha256', 'bad'),
            lambda: self.arm()['validation_ids'].reverse(),
            lambda: self.arm()['labels'].reverse(),
            lambda: self.arm().__setitem__('checkpoints', None),
            lambda: self.arm()['checkpoints']['3'].__setitem__('steps', 1),
            lambda: self.arm()['checkpoints']['3']['predictions'].__setitem__(0, 1 - self.arm()['checkpoints']['3']['predictions'][0]),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.data = deepcopy(self.evidence)
                self.record_runs()
                mutation()
                self.assertEqual(self.row(self.summary())['status'], 'partial')

    def test_gold_kd_order_must_match(self):
        self.arm(method='scdp-kd')['selected_ids'].reverse()
        summary = self.summary()
        self.assertEqual(self.row(summary)['status'], 'partial')
        self.assertEqual(self.row(summary, 'scdp-kd', 'random-kd')['status'], 'partial')

    def test_teacher_cache_mismatch_affects_only_kd(self):
        self.data[self.run_dir / 'full/teacher-provenance.json']['teacher_logits_sha256'] = 'bad'
        summary = self.summary()
        self.assertEqual(self.row(summary)['status'], 'complete')
        self.assertEqual(self.row(summary, 'scdp-kd', 'random-kd')['metrics']['accuracy']['n'], 0)

    def test_gold_only_needs_no_teacher_or_kd(self):
        self.data[self.run_dir / 'run.json']['config']['arms'] = ['scdp']
        self.record_runs()
        for path in list(self.data):
            if path.name.endswith('-scdp-kd.json') or path.name == 'teacher-provenance.json':
                del self.data[path]
        summary = self.summary()
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(len(summary['comparisons']), 4)

    def test_primary_rule_uses_strict_correct_count_wins(self):
        for seed in range(42, 48):
            arm = self.arm(seed)
            cp = arm['checkpoints']['3']
            index = next(i for i, (y, p) in enumerate(zip(arm['labels'], cp['predictions'])) if y != p)
            cp['predictions'][index] = arm['labels'][index]
            cp.update({k: v for k, v in compare.metrics(arm['labels'], cp['predictions']).items() if k != 'correct'})
        self.record_runs()
        summary = self.summary()
        self.assertEqual(summary['primary']['verdict'], 'promising')
        self.assertEqual(self.row(summary)['strict_correct_wins'], 6)
        cp = self.arm(47)['checkpoints']['3']
        original = self.evidence[self.run_dir / 'full/47-scdp.json']['checkpoints']['3']
        cp.update(deepcopy(original))
        self.record_runs()
        self.assertEqual(self.summary()['primary']['verdict'], 'not_promising')


    def separate_fixture(self):
        report = json.loads((compare.ORIGINAL / 'run.json').read_text())
        report['config']['scdp']['zero_policy'] = 'separate'
        self.data[self.run_dir / 'run.json'] = report
        selection = json.loads((compare.ORIGINAL / 'full/selection.json').read_text())
        selection['settings'] = deepcopy(report['config']['scdp'])
        self.data[self.run_dir / 'full/selection.json'] = selection
        self.record_runs()

    def test_separate_adds_original_pairs_and_label_only_for_variant(self):
        self.assertNotIn('variant', self.summary())
        self.separate_fixture()
        summary = self.summary()
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(summary['variant'], 'separate_zero_rows')
        self.assertEqual(len(summary['comparisons']), 12)
        self.assertEqual(summary['historical_reference'], 'results/scdp')
        for method, reference in [('scdp', 'original-scdp'), ('scdp-kd', 'original-scdp-kd')]:
            for epoch in (1, 3):
                self.assertEqual(self.row(summary, method, reference, epoch)['metrics']['accuracy']['n'], 8)

    def test_separate_gold_only_can_use_original_with_both_arms(self):
        self.separate_fixture()
        self.data[self.run_dir / 'run.json']['config']['arms'] = ['scdp']
        self.record_runs()
        del self.data[self.run_dir / 'full/teacher-provenance.json']
        summary = self.summary()
        self.assertEqual(summary['status'], 'complete')
        self.assertEqual(len(summary['comparisons']), 6)
        self.assertEqual(self.row(summary, 'scdp', 'original-scdp')['status'], 'complete')

    def test_original_settings_splits_and_kd_metadata_must_match(self):
        for key in ('split_sha256', 'scdp', 'temperature'):
            with self.subTest(key=key):
                self.data = deepcopy(self.evidence)
                self.separate_fixture()
                cfg = self.data[self.run_dir / 'run.json']['config']
                if key == 'split_sha256':
                    cfg[key]['validation'] = 'bad'
                elif key == 'scdp':
                    cfg[key]['n_strata'] += 1
                else:
                    cfg[key] += 1
                summary = self.summary()
                method, ref = ('scdp-kd', 'original-scdp-kd') if key == 'temperature' else ('scdp', 'original-scdp')
                self.assertEqual(self.row(summary, method, ref)['status'], 'partial')

    def test_historical_reference_cannot_be_candidate(self):
        self.separate_fixture()
        with patch.object(compare, 'ORIGINAL', self.run_dir):
            row = self.row(self.summary(), 'scdp', 'original-scdp')
        self.assertEqual(row['status'], 'partial')
        self.assertTrue(any('itself' in reason for reason in row['excluded'][0]['reasons']))

    def test_journal_mismatch_only_excludes_the_affected_arm(self):
        rows = self.data[self.run_dir / 'run.json']['completed']
        kd = next(r for r in rows if r['seed'] == 42 and r['method'] == 'scdp-kd')
        kd['checkpoints']['1']['T_s'] += 1
        result = self.summary()
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(self.row(result)['status'], 'complete')
        for epoch in (1, 3):
            row = self.row(result, 'scdp-kd', 'random-kd', epoch)
            self.assertEqual([r['seed'] for r in row['excluded']], [42])

    def test_missing_duplicate_and_unexpected_completed_runs(self):
        for case in ('missing', 'duplicate', 'unexpected', 'missing_epoch', 'missing_field'):
            with self.subTest(case=case):
                self.record_runs()
                rows = self.data[self.run_dir / 'run.json']['completed']
                if case == 'missing':
                    rows.pop(0)
                elif case == 'duplicate':
                    rows.append(deepcopy(rows[0]))
                elif case == 'unexpected':
                    rows.append(dict(rows[0], seed=900))
                elif case == 'missing_epoch':
                    del rows[0]['checkpoints']['1']
                else:
                    del rows[0]['checkpoints']['3']['macro_f1']
                result = self.summary()
                self.assertEqual(result['status'], 'partial')
                self.assertEqual(result['primary']['verdict'], 'partial')


class VerificationTests(unittest.TestCase):
    def test_swapping_both_seed_files_between_real_variants_is_rejected(self):
        original = compare.ORIGINAL
        separate = original.with_name('scdp-zero')
        with TemporaryDirectory() as tmp:
            for target, source in ((separate, original), (original, separate)):
                with self.subTest(target=target.name):
                    run = shutil.copytree(target, Path(tmp) / target.name)
                    compare.verify_files(run)
                    self.assertEqual(compare.build_summary(run)['status'], 'complete')
                    for name in ('42-scdp.json', '42-scdp-kd.json'):
                        shutil.copyfile(source / 'full' / name, run / 'full' / name)
                    result = compare.build_summary(run)
                    self.assertEqual(result['status'], 'partial')
                    self.assertEqual(result['primary']['verdict'], 'partial')
                    for row in result['comparisons']:
                        self.assertEqual([r['seed'] for r in row['excluded']], [42])
                    with self.assertRaisesRegex(ValueError, 'completed'):
                        compare.verify_files(run)

    def verify(self, separate=False, mutate=None):
        from hashlib import sha256

        root = Path('/virtual/verify-scdp')
        names = ['run.json', 'env.json', 'full/selection.json', 'full/42-scdp.json']
        data = {root / n: json.loads((compare.ORIGINAL / n).read_text()) for n in names}
        cfg = data[root / 'run.json']['config']
        cfg.update(seeds=[42], arms=['scdp'])
        report = data[root / 'run.json']
        report['completed'] = [r for r in report['completed']
                               if r['seed'] == 42 and r['method'] == 'scdp']
        runner, selector = b'new runner', b'new selector'
        if separate:
            cfg['scdp']['zero_policy'] = 'separate'
            selection = data[root / 'full/selection.json']
            selection['settings'] = deepcopy(cfg['scdp'])
            selection['selector_sha256'] = sha256(selector).hexdigest()
            data[root / 'run.json']['runner_sha256'] = sha256(runner).hexdigest()
            arm = data[root / 'full/42-scdp.json']
            selection['diagnostics']['zero_rows'] = [arm['selected_ids'][0]]
            arm['bins'] = dict(counts=[1, arm['train_size'] - 1] + [0] * 98,
                               quotas=[1, arm['k'] - 1] + [0] * 98)
        if mutate:
            mutate(data, root)
        read_text, read_bytes = Path.read_text, Path.read_bytes

        def text(path, *args, **kwargs):
            if path in data:
                return json.dumps(data[path])
            return read_text(path, *args, **kwargs)

        def binary(path):
            if path == compare.ROOT / 'methods/scdp.py':
                return runner
            if path == compare.ROOT / 'methods/scdp_selector.py':
                return selector
            if root in path.parents:
                return read_bytes(compare.ORIGINAL / path.relative_to(root))
            return read_bytes(path)

        with patch.object(Path, 'read_text', text), patch.object(Path, 'read_bytes', binary):
            compare.verify_files(root)

    def test_original_frozen_pair_still_verifies_after_current_files_change(self):
        self.verify()

    def test_separate_requires_current_hash_pair(self):
        self.verify(separate=True)
        for field, name in [('runner_sha256', 'run.json'), ('selector_sha256', 'full/selection.json')]:
            with self.subTest(field=field):
                frozen = json.loads((compare.ORIGINAL / name).read_text())[field]
                with self.assertRaises(ValueError):
                    self.verify(separate=True, mutate=lambda data, root: data[root / name].__setitem__(field, frozen))

    def test_original_rejects_mixed_hash_pair(self):
        from hashlib import sha256
        with self.assertRaises(ValueError):
            self.verify(mutate=lambda data, root: data[root / 'run.json'].__setitem__(
                'runner_sha256', sha256(b'new runner').hexdigest()))

    def test_zero_rows_validate_ids_counts_and_membership(self):
        def set_rows(value):
            return lambda data, root: data[root / 'full/selection.json']['diagnostics'].__setitem__('zero_rows', value)

        changes = [set_rows(None), set_rows([0, 0]), set_rows([True]), set_rows([-1]),
                   set_rows([67349]), set_rows([1.5]),
                   lambda data, root: data[root / 'full/42-scdp.json']['bins']['counts'].__setitem__(0, 2),
                   lambda data, root: data[root / 'full/42-scdp.json']['bins']['quotas'].__setitem__(0, 0)]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify(separate=True, mutate=change)
        self.verify(separate=True, mutate=set_rows([]))


if __name__ == '__main__':
    unittest.main()
