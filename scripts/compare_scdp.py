"""Pair a downloaded SCDP run with the frozen SST-2 controls (standard library only)."""

import argparse
from collections import defaultdict
import json
import math
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'results/scdp'
REFERENCES = tuple(ROOT / 'results/sst-series' / name / 'full'
                   for name in ('5-sentence-kd', '6-sentence-kd-confirm'))
CONTROL_METHODS = ('random', 'sentence', 'random-kd', 'sentence-kd')
INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError)
CORE_CONFIG = ('dataset', 'dataset_revision', 'subset', 'train_file', 'validation_file',
               'model', 'model_revision', 'student_layers', 'max_length', 'learning_rate',
               'weight_decay', 'batch_size', 'fraction', 'expected_train_size',
               'validation_size', 'report_epochs', 'phase', 'device', 'cpu_threads')
KD_CONFIG = ('teacher_seed', 'teacher_epochs', 'temperature', 'distillation_weight')
PROVENANCE = ('dataset_revision', 'model_revision', 'teacher_seed', 'teacher_epochs',
              'teacher_logits_sha256', 'teacher_binary_sha256', 'teacher_rows', 'scope',
              'fold_count', 'fold_0_size')


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('expected JSON object')
        return value, []
    except (OSError, ValueError) as error:
        return {}, [f'{path}: {error}']


def metrics(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError('missing or misaligned predictions')
    if any(type(x) is not int or x not in (0, 1) for x in labels + predictions):
        raise ValueError('expected binary integer labels and predictions')
    correct = sum(y == p for y, p in zip(labels, predictions))
    f1 = []
    for label in (0, 1):
        tp = sum(y == p == label for y, p in zip(labels, predictions))
        denominator = sum(y == label for y in labels) + sum(p == label for p in predictions)
        f1.append(2 * tp / denominator if denominator else 0.)
    return dict(correct=correct, accuracy=correct / len(labels), macro_f1=mean(f1))


def equal_fields(first, second, fields, prefix):
    return [f'{prefix}.{key} missing or differs' for key in fields
            if key not in first or key not in second or first[key] != second[key]]


def arm_errors(arm, cfg, seed, method):
    errors = []
    for key, expected in [('status', 'ok'), ('phase', 'full'), ('seed', seed),
                          ('method', method), ('train_size', cfg.get('expected_train_size')),
                          ('supervision', 'kd' if method.endswith('-kd') else 'gold')]:
        if arm.get(key) != expected:
            errors.append(f'{method}.{key} differs')
    ids = arm.get('selected_ids', [])
    k = math.floor(cfg.get('fraction', 0) * cfg.get('expected_train_size', 0))
    if (not ids or len(ids) != k or len(set(ids)) != k or arm.get('k') != k
            or any(type(i) is not int or not 0 <= i < cfg.get('expected_train_size', 0) for i in ids)):
        errors.append(f'{method}.selection size/IDs invalid')
    labels, val_ids = arm.get('labels', []), arm.get('validation_ids', [])
    if len(labels) != cfg.get('validation_size') or len(val_ids) != len(labels) or len(set(val_ids)) != len(val_ids):
        errors.append(f'{method}.validation size/IDs invalid')
    if not arm.get('init_sha256'):
        errors.append(f'{method}.initialization missing')
    return errors


def checkpoint(arm, cfg, epoch):
    cp = arm.get('checkpoints', {}).get(str(epoch), {})
    measured = metrics(arm.get('labels', []), cp.get('predictions', []))
    for metric in ('accuracy', 'macro_f1'):
        if not math.isclose(cp.get(metric, -1), measured[metric], abs_tol=1e-12):
            raise ValueError(f'stored {metric} disagrees with predictions')
    if cp.get('steps') != math.ceil(arm['k'] / cfg['batch_size']) * epoch:
        raise ValueError('incomplete optimizer steps')
    timing = {key: arm.get(key) for key in ('prep_s', 'selection_s')}
    timing.update({key: cp.get(key) for key in ('train_s', 'T_s')})
    if any(not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0 for v in timing.values()):
        raise ValueError('missing or invalid timing')
    if not math.isclose(timing['T_s'], sum(timing[key] for key in ('prep_s', 'selection_s', 'train_s')), abs_tol=1e-6):
        raise ValueError('T_s differs from prep + selection + train')
    return measured, timing


def aggregate(rows, metric):
    values = [r['delta_pp'][metric] for r in rows]
    return dict(n=len(values), mean_pp=mean(values) if values else None,
                sample_sd_pp=stdev(values) if len(values) > 1 else None,
                wins=sum(v > 0 for v in values), ties=sum(v == 0 for v in values))


def completed_runs(report, *, methods=None):
    """Index full runs only. Keep duplicates visible so no file wins by accident."""
    cfg = report.get('config', {})
    records = defaultdict(list)
    if methods is None:
        methods = cfg.get('arms')
        if methods not in (['scdp'], ['scdp', 'scdp-kd']):
            return records, ['invalid run.config.arms for SCDP']
    issues = []
    if report.get('stage') != 'complete' or report.get('status') != 'ok':
        issues.append('run is not complete')
    rows = report.get('completed')
    if not isinstance(rows, list):
        return records, issues + ['missing run.json.completed']
    for row in rows:
        if not isinstance(row, dict) or row.get('phase') not in ('smoke', 'full'):
            issues.append('invalid run.json.completed entry')
            continue
        if row['phase'] == 'smoke':
            continue
        seed, method = row.get('seed'), row.get('method')
        if seed not in cfg.get('seeds', []) or method not in methods:
            issues.append(f'unexpected run.json.completed entry: {seed}-{method}')
            continue
        records[seed, method].append(row)
    return records, issues


def completion_errors(records, cfg, arm, seed, method):
    """The runner copies these exact values into run.json after each full training."""
    label = f'run.json.completed {seed}-{method}'
    rows = records.get((seed, method), [])
    if len(rows) != 1:
        return [f'{label}: expected one record, found {len(rows)}']
    record = rows[0]
    errors = equal_fields(record, arm, ('phase', 'seed', 'method', 'k'), label)
    saved, actual = record.get('checkpoints'), arm.get('checkpoints')
    epochs = {str(e) for e in cfg.get('report_epochs', [])}
    if not epochs or any(not isinstance(cp, dict) or set(cp) != epochs for cp in (saved, actual)):
        return errors + [f'{label}: checkpoint epochs differ']
    for epoch in sorted(epochs):
        if not isinstance(saved[epoch], dict) or not isinstance(actual[epoch], dict):
            errors.append(f'{label}: invalid epoch {epoch}')
            continue
        errors += equal_fields(saved[epoch], actual[epoch], ('accuracy', 'macro_f1', 'steps', 'T_s'),
                               f'{label} epoch {epoch}')
    return errors


def build_summary(run_dir, reference_dirs=None):
    """Read evidence without writing; incompatible seeds remain visible in each comparison."""
    run_dir = Path(run_dir)
    report, issues = read_json(run_dir / 'run.json')
    cfg = report.get('config', {})
    reference_dirs = REFERENCES if reference_dirs is None else reference_dirs
    references, expected = {}, []
    for folder in map(Path, reference_dirs):
        archived, errors = read_json(folder / 'run.json')
        # The factorial controls predate config.arms. Their journal covers all four methods.
        control_records, control_issues = completed_runs(archived, methods=CONTROL_METHODS)
        issues.extend(errors)
        issues.extend(f'{folder}: {reason}' for reason in control_issues)
        for seed in archived.get('config', {}).get('seeds', []):
            if seed in references:
                issues.append(f'duplicate reference seed {seed}')
            references[seed] = (folder, archived, control_records, control_issues)
            expected.append(seed)
    expected = sorted(set(expected))
    if len(expected) != 8:
        issues.append(f'expected eight archived seeds, found {len(expected)}')
    if cfg.get('seeds') != expected:
        issues.append('run.config.seeds differs from archived expected seeds')
    records, candidate_issues = completed_runs(report)
    selection, errors = read_json(run_dir / 'full/selection.json')
    issues.extend(errors)
    try:
        zero_ids = verify_cache(run_dir, report, selection)
    except INPUT_ERRORS as error:
        zero_ids = set()
        candidate_issues.append(f'shared selector cache: {error}')
    issues.extend(candidate_issues)
    scoring = selection.get('scoring_s')
    if not isinstance(scoring, (float, int)) or not math.isfinite(scoring) or scoring < 0:
        issues.append('missing or invalid cold scoring_s')
        scoring = None
    # Gold-only studies deliberately do not need a teacher cache or KD arms.
    gold_only = cfg.get('arms') == ['scdp']
    methods = ['scdp'] if gold_only else ['scdp', 'scdp-kd']
    candidate_provenance, provenance_errors = ({}, []) if gold_only else read_json(run_dir / 'full/teacher-provenance.json')
    separate = cfg.get('scdp', {}).get('zero_policy') == 'separate'
    original_errors = []
    if separate:
        original_report, original_errors = read_json(ORIGINAL / 'run.json')
        original_selection, errors = read_json(ORIGINAL / 'full/selection.json')
        original_errors += errors
        original_cfg = original_report.get('config', {})
        original_errors += equal_fields(cfg, original_cfg, ('split_sha256', 'seeds'), 'original_config')
        settings = dict(cfg.get('scdp', {}))
        settings.pop('zero_policy', None)
        if settings != original_cfg.get('scdp'):
            original_errors.append('original selector settings differ beyond zero_policy')
        if original_selection.get('settings') != original_cfg.get('scdp'):
            original_errors.append('original selection settings differ')
        if selection.get('settings') != cfg.get('scdp'):
            original_errors.append('variant selection settings differ')
        for meta, config in ((selection, cfg), (original_selection, original_cfg)):
            if meta.get('train_sha256') != config.get('split_sha256', {}).get('train'):
                original_errors.append('selection split hash differs')
        if run_dir.resolve() == ORIGINAL.resolve():
            original_errors.append('historical SCDP reference cannot be the candidate itself')
        if original_report.get('status') != 'ok':
            original_errors.append('original run.status is not ok')
        try:
            verify_files(ORIGINAL)
        except INPUT_ERRORS as error:
            original_errors.append(f'original files: {error}')
    # Verify each candidate once, even if another seed or the KD arm is missing.
    candidates = {}
    for method in methods:
        for seed in expected:
            arm, errors = read_json(run_dir / 'full' / f'{seed}-{method}.json')
            errors += completion_errors(records, cfg, arm, seed, method)
            if not errors and not candidate_issues:
                try:
                    verify_selection(arm, cfg, zero_ids)
                except INPUT_ERRORS as error:
                    errors.append(f'{seed}-{method} selection: {error}')
            candidates[seed, method] = arm, errors

    comparisons = []
    for method in methods:
        for baseline in ('random', 'sentence') + (('original-scdp',) if separate else ()):
            control = baseline + ('-kd' if method.endswith('-kd') else '')
            for epoch in (1, 3):
                rows, excluded = [], []
                for seed in expected:
                    folder, archived, control_records, control_issues = references[seed]
                    historical = baseline == 'original-scdp'
                    if historical:
                        folder, archived = ORIGINAL / 'full', original_report
                    acfg = archived.get('config', {})
                    errors = equal_fields(cfg, acfg, CORE_CONFIG, 'config')
                    if historical:
                        errors += original_errors
                    errors += equal_fields(report, archived,
                                           ('shared_runner_sha256', 'training_runner_sha256'), 'runner')
                    if cfg.get('seeds') != expected:
                        errors.append('run.config.seeds differs from archived expected seeds')
                    errors += candidate_issues
                    arm, load_errors = candidates[seed, method]
                    reference_method = method if historical else control
                    ref, ref_errors = read_json(folder / f'{seed}-{reference_method}.json')
                    errors += load_errors + ref_errors
                    if not historical:
                        errors += control_issues
                        errors += completion_errors(control_records, acfg, ref, seed, reference_method)
                    errors += arm_errors(arm, cfg, seed, method) + arm_errors(ref, acfg, seed, reference_method)
                    errors += equal_fields(arm, ref, ('init_sha256', 'validation_ids', 'labels', 'k', 'train_size'), 'pair')
                    if method.endswith('-kd'):
                        errors += equal_fields(cfg, acfg, KD_CONFIG, 'kd_config') + provenance_errors
                        provenance, load_errors = read_json(folder / 'teacher-provenance.json')
                        errors += load_errors + equal_fields(candidate_provenance, provenance, PROVENANCE, 'teacher')
                        gold, _ = candidates[seed, 'scdp']
                        errors += equal_fields(arm, gold, ('selected_ids', 'k'), 'gold_kd')
                        if historical:
                            reference_gold, load_errors = read_json(folder / f'{seed}-scdp.json')
                            errors += load_errors + equal_fields(ref, reference_gold, ('selected_ids', 'k'), 'original_gold_kd')
                    # If both arms exist, gold also verifies their exact serialized selection order.
                    elif not gold_only:
                        kd_path = run_dir / 'full' / f'{seed}-scdp-kd.json'
                        if kd_path.exists():
                            kd, _ = candidates[seed, 'scdp-kd']
                            errors += equal_fields(arm, kd, ('selected_ids', 'k'), 'gold_kd')
                    if not errors:
                        try:
                            measured, timing = checkpoint(arm, cfg, epoch)
                            reference, ref_timing = checkpoint(ref, acfg, epoch)
                        except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
                            errors.append(f'epoch {epoch}: {error}')
                    if errors:
                        excluded.append(dict(seed=seed, reasons=sorted(set(errors))))
                        continue
                    rows.append(dict(seed=seed, candidate=measured, reference=reference,
                                     delta_pp={m: 100 * (measured[m] - reference[m]) for m in ('accuracy', 'macro_f1')},
                                     correct_delta=measured['correct'] - reference['correct'],
                                     timings=timing, reference_timings=ref_timing))
                comparisons.append(dict(method=method, reference=control, epoch=epoch,
                                        status='complete' if len(rows) == len(expected) == 8 else 'partial',
                                        metrics={m: aggregate(rows, m) for m in ('accuracy', 'macro_f1')},
                                        strict_correct_wins=sum(r['correct_delta'] > 0 for r in rows),
                                        mean_timings={k: mean(r['timings'][k] for r in rows) if rows else None
                                                      for k in ('prep_s', 'selection_s', 'train_s', 'T_s')},
                                        reference_mean_timings={k: mean(r['reference_timings'][k] for r in rows) if rows else None
                                                                for k in ('prep_s', 'selection_s', 'train_s', 'T_s')},
                                        per_seed=rows, excluded=excluded))
    primary = next(c for c in comparisons if c['method'] == 'scdp' and c['reference'] == 'random' and c['epoch'] == 3)
    verdict = ('partial' if primary['status'] != 'complete' else
               'promising' if sum(r['correct_delta'] for r in primary['per_seed']) > 0 and primary['strict_correct_wins'] >= 6
               else 'not_promising')
    summary = dict(status='partial' if issues or any(c['status'] != 'complete' for c in comparisons) else 'complete',
                expected_seeds=expected, issues=issues, cold_scoring_s=scoring,
                primary=dict(comparison='scdp vs random, gold, epoch 3', verdict=verdict,
                             descriptive_only=True, rule='8 compatible pairs; mean accuracy delta > 0; >=6 strict correct-count wins'),
                comparisons=comparisons)
    if separate:
        summary.update(variant='separate_zero_rows', historical_reference='results/scdp')
    return summary


def selection_diagnostics(run_dir, seeds):
    """Summarize the gold subsets once, without double-counting their KD copies."""
    from itertools import combinations

    full = Path(run_dir) / 'full'
    selected, per_seed = {}, []
    for seed in seeds:
        arm, errors = read_json(full / f'{seed}-scdp.json')
        if errors or arm.get('status') != 'ok':
            continue
        ids = arm['selected_ids']
        selected[seed] = set(ids)
        per_seed.append(dict(seed=seed, n=len(ids), full_sentences=arm['full_sentences'],
                             positive=arm['selected_label_counts']['1'], **arm['coverage']))
    overlaps = [len(a & b) for a, b in combinations(selected.values(), 2)]
    return dict(per_seed=per_seed, pair_count=len(overlaps),
                min_overlap=min(overlaps, default=None), max_overlap=max(overlaps, default=None),
                mean_overlap=mean(overlaps) if overlaps else None)


def frozen_artifacts():
    """Read the original hash pair from literal assignments, without executing notebook code."""
    import ast
    from hashlib import sha256

    book = json.loads((ROOT / 'notebooks/kaggle-scdp.ipynb').read_text())
    values = {}
    for cell in book['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ('CONFIG', 'RUNNER', 'SUPPORT_FILES'):
                    values[name] = ast.literal_eval(node.value)
    pair = tuple(sha256(source.encode()).hexdigest() for source in
                 (values['RUNNER'], values['SUPPORT_FILES']['scdp_selector.py']))
    return values['CONFIG'], pair


def verify_cache(run_dir, report, selection):
    """Shared evidence must be valid before any seed can contribute."""

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    cfg = report['config']
    stage = run_dir / 'full'
    pair = report['runner_sha256'], selection['selector_sha256']
    current = digest(ROOT / 'methods/scdp.py'), digest(ROOT / 'methods/scdp_selector.py')
    original_cfg, frozen = frozen_artifacts()
    historical = (cfg['scdp'] == original_cfg['scdp']
                  and cfg['split_sha256'] == original_cfg['split_sha256'])
    if (pair != current and not (historical and pair == frozen)
            or cfg['scdp'].get('zero_policy') == 'separate' and pair != current
            or selection['distances_sha256'] != digest(stage / 'distances.npy')
            or selection['train_sha256'] != cfg['split_sha256']['train']
            or selection['settings'] != cfg['scdp'] or not selection['diagnostics']['converged']):
        raise ValueError('Selector, training data, or distance cache differs')
    separate = cfg['scdp'].get('zero_policy') == 'separate'
    zero_rows = selection['diagnostics'].get('zero_rows')
    if separate and (not isinstance(zero_rows, list)
                     or any(type(i) is not int or not 0 <= i < cfg['expected_train_size'] for i in zero_rows)
                     or len(set(zero_rows)) != len(zero_rows)):
        raise ValueError('Missing or invalid sparse zero_rows IDs')
    zero_ids = set(zero_rows) if separate else set()
    env = json.loads((run_dir / 'env.json').read_text())
    if env['lock_sha256'] != digest(ROOT / 'env/kaggle.lock.txt'):
        raise ValueError('Different environment lock')
    return zero_ids


def verify_selection(arm, cfg, zero_ids):
    checksum = sha256(json.dumps(arm['selected_ids'], separators=(',', ':')).encode()).hexdigest()
    counts, quotas = arm['bins']['counts'], arm['bins']['quotas']
    if zero_ids and (not counts or not quotas or counts[0] != len(zero_ids)
            or len(set(arm['selected_ids']) & zero_ids) != quotas[0]):
        raise ValueError('Zero-row bin integrity failed')
    if (checksum != arm['selected_sha256'] or sum(counts) != arm['train_size']
            or sum(quotas) != arm['k'] or len(counts) != len(quotas)
            or len(counts) != cfg['scdp']['n_strata']
            or any(not 0 <= q <= size for q, size in zip(quotas, counts))):
        raise ValueError('Selection integrity failed')


def verify_files(run_dir):
    """Strict check for callers requiring a complete archive."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / 'run.json').read_text())
    cfg = report['config']
    stage = run_dir / 'full'
    zero_ids = verify_cache(run_dir, report, json.loads((stage / 'selection.json').read_text()))
    records, issues = completed_runs(report)
    if issues:
        raise ValueError('; '.join(issues))
    for seed in cfg['seeds']:
        for method in cfg['arms']:
            arm = json.loads((stage / f'{seed}-{method}.json').read_text())
            errors = completion_errors(records, cfg, arm, seed, method)
            if errors:
                raise ValueError('; '.join(errors))
            verify_selection(arm, cfg, zero_ids)


def write_summary(run_dir):
    """Replace a previous result even when this run cannot be interpreted."""
    try:
        summary = build_summary(run_dir)
        if summary['status'] == 'complete':
            summary['selection'] = selection_diagnostics(run_dir, summary['expected_seeds'])
        text = json.dumps(summary, indent=2, allow_nan=False)
    except INPUT_ERRORS as error:
        summary = dict(status='partial', issues=[f'Invalid input: {error}'],
                       primary=dict(verdict='partial'), comparisons=[], cold_scoring_s=None)
        text = json.dumps(summary, indent=2)

    with TemporaryDirectory(dir=run_dir) as tmp:
        path = Path(tmp) / 'summary.json'
        path.write_text(text + '\n', encoding='utf-8')
        path.replace(run_dir / 'summary.json')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args(argv)
    summary = write_summary(args.run_dir)
    for issue in summary['issues']:
        print(issue)
    for row in summary['comparisons']:
        values = row['metrics']['accuracy']
        delta = 'n/a' if values['mean_pp'] is None else f"{values['mean_pp']:+.3f}"
        sd = 'n/a' if values['sample_sd_pp'] is None else f"{values['sample_sd_pp']:.3f}"
        f1 = row['metrics']['macro_f1']
        f1_delta = 'n/a' if f1['mean_pp'] is None else f"{f1['mean_pp']:+.3f}"
        f1_sd = 'n/a' if f1['sample_sd_pp'] is None else f"{f1['sample_sd_pp']:.3f}"
        print(f"{row['method']} - {row['reference']} e{row['epoch']}: {delta} ± {sd} pp; "
              f"F1={f1_delta} ± {f1_sd} pp; wins={row['strict_correct_wins']}/{values['n']}; {row['status']}")
    print(f"{summary['status']}; primary={summary['primary']['verdict']}; cold_scoring_s={summary['cold_scoring_s']}")
    return 0 if summary['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
