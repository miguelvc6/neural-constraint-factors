#!/usr/bin/env python3
"""Exercise real training/checkpoint/evaluation CLIs on an isolated CUDA sample.

The full frozen interner, vocabularies and model architectures are retained.
These one-epoch artifacts are integration checks, never paper results.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from modules.paper_suite import DEFAULT_VARIANT, run_names, require_cuda
from modules.class_hierarchy import sha256_file


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + '\n')


def sample_rows(path, count, seed=42, tail_count=0):
    families = pq.read_table(path, columns=['constraint_type']).column(0).to_numpy()
    rng = np.random.default_rng(seed)
    # Include every available family, then fill without duplicating records.
    chosen = {int(rng.choice(np.flatnonzero(families == family))) for family in np.unique(families)}
    if tail_count:
        import pyarrow.compute as pc
        density = pq.read_table(path, columns=['factor_constraint_ids', 'subject_objects', 'object_objects'])
        for column in density.columns:
            sizes = pc.list_value_length(column).fill_null(0).to_numpy()
            chosen.update(int(i) for i in np.argsort(sizes, kind='stable')[-tail_count:])
    target = min(max(count, len(chosen)), len(families))
    for index in rng.permutation(len(families)):
        if len(chosen) == target:
            break
        chosen.add(int(index))
    chosen = np.array(sorted(chosen))
    tables, start = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        local = chosen[(chosen >= start) & (chosen < start + len(batch))] - start
        if len(local):
            tables.append(pa.Table.from_batches([batch]).take(local))
        start += len(batch)
        if start > chosen[-1]:
            break
    return pa.concat_tables(tables)


def prepare(source, variant, train_rows=256, val_rows=64, tail_count=0):
    dataset = ROOT / 'data/interim' / variant
    if dataset.exists():
        raise FileExistsError(f'Refusing to replace a smoke dataset: {dataset}')
    original = ROOT / 'data/interim' / source
    dataset.mkdir(parents=True)
    for filename in ('identity_contract.json', 'target_vocabs.json', 'globalintencoder.txt'):
        (dataset / filename).symlink_to(original / filename)
    registry = ROOT / 'data/interim' / f'constraint_registry_{variant}.parquet'
    registry.symlink_to(ROOT / 'data/interim' / f'constraint_registry_{source}.parquet')
    parent = json.loads((original / 'dataset_manifest.json').read_text())
    label = {'contract': parent['contract'], 'integration_sample': True,
             'source_dataset_manifest_sha256': sha256_file(original / 'dataset_manifest.json')}
    write_json(dataset / 'label_manifest.json', label)
    splits = {}
    tables = {}
    for split, size in (('train', train_rows), ('val', val_rows), ('test', 20),
                        ('val_unexpressible', 10), ('test_unexpressible', 10)):
        tables[split] = sample_rows(original / f'df_{split}.parquet', size,
                                   tail_count=tail_count if split in ('train', 'val') else 0)
    for split in ('val', 'test'):
        tables[split + '_verified'] = pa.concat_tables([tables[split], tables[split + '_unexpressible']])
    for split, table in tables.items():
        path = dataset / f'df_{split}.parquet'
        pq.write_table(table, path, compression='zstd', row_group_size=32)
        splits[split] = {'path': str(path.relative_to(ROOT)), 'rows': len(table),
                         'size_bytes': path.stat().st_size, 'sha256': sha256_file(path)}
    write_json(dataset / 'dataset_manifest.json', {**label, 'splits': splits,
               'sampling_performed': True, 'training_performed': False})
    names = run_names(variant)
    for system, name in names.items():
        config = json.loads((ROOT / 'models' / run_names(source)[system] / 'config.json').read_text())
        config['model_config']['dataset_variant'] = variant
        config['training_config']['num_epochs'] = 1
        config['integration_sample'] = {'source_variant': source, 'paper_result': False}
        if system == 'G0':
            config['proposal_config']['config_tag'] = names['A1']
        write_json(ROOT / 'models' / name / 'config.json', config)
    return splits


def validate_outputs(variant):
    """Exercise the production artifact checks, with a declared one-epoch scope."""
    import pandas as pd
    from modules.identity_acceptance import load_acceptance_context, inspect_rows
    spec = importlib.util.spec_from_file_location('smoke_readiness', ROOT / 'scripts/check_corrected_paper_readiness.py')
    readiness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(readiness)
    readiness.VARIANT, readiness.RUNS = variant, run_names(variant)
    readiness.EXPECTED_TRAINING_CONFIG['num_epochs'] = 1
    readiness.EXPECTED_RERANKER_TRAINING_CONFIG['num_epochs'] = 1
    dataset = ROOT / 'data/interim' / variant
    context = load_acceptance_context(dataset)
    readiness.VOCABULARY = context.vocabulary
    report = {'variant': variant, 'paper_result': False, 'evaluation_splits':{}, 'core_acceptance':{}}
    for split in ('train','val','test'):
        rows = pq.read_table(dataset / f'df_{split}.parquet').to_pylist()
        result = inspect_rows(rows, evaluator=context.evaluator, vocabulary=context.vocabulary)
        if result['counts']['failed_rows']:
            raise ValueError(f'Smoke core acceptance failed: {split}')
        report['core_acceptance'][split] = result
    for split in ('test','test_verified'):
        readiness.SPLIT = split
        frame = pd.read_parquet(dataset / f'df_{split}.parquet')
        readiness.EXPECTED_ROWS = len(frame)
        report['evaluation_splits'][split] = {system: readiness._check_evaluation(system, frame,
            verify_graph_checksums=True) for system in readiness.PAPER_ROW_NAMES}
    readiness.SPLIT = 'test'
    readiness.EXPECTED_ROWS = len(pd.read_parquet(dataset / 'df_test.parquet', columns=['source_index']))
    report['sidecars'] = {system:readiness._check_sidecars(system) for system in readiness.SIDECAR_RUNS}
    core = report['evaluation_splits']['test']
    sr = ROOT / 'models' / run_names(variant)['G0'] / 'evaluations'
    membership = json.loads((sr / 'candidate_membership_audit.json').read_text())
    if (membership['status'] != 'ok' or membership['membership_rate'] != 1.0
            or membership['row_count'] != readiness.EXPECTED_ROWS
            or membership['predictions']['sha256'] != core['G0']['predictions_sha256']):
        raise ValueError('Smoke candidate membership failed')
    deletion = json.loads((sr / 'deletion_degeneracy/deletion_degeneracy_summary.json').read_text())
    if deletion['overall']['dfb_paper_metrics'] != core['DFB']['paper_metrics']:
        raise ValueError('Smoke deletion diagnostic differs from Delete-Focus evaluation')
    labels = json.loads((ROOT / 'models/paper_diagnostics' / variant / 'label_semantics_audit.json').read_text())
    if labels['mismatch_count'] or any(labels['splits'][split]['overall']['rows'] != item['counts']['rows']
                                     for split, item in report['core_acceptance'].items()):
        raise ValueError('Smoke label reconstruction failed')
    report['candidate_membership'] = membership
    report['deletion_diagnostic'] = deletion
    report['label_audit'] = labels
    report['status'] = 'passed'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-variant', default=DEFAULT_VARIANT)
    parser.add_argument('--variant', default='cuda_smoke_20260917_minocc100')
    parser.add_argument('--output', type=Path, default=Path('reports/training_readiness_2026-09-17'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-outputs-only', action='store_true')
    parser.add_argument('--train-rows', type=int, default=256)
    parser.add_argument('--val-rows', type=int, default=64)
    parser.add_argument('--tail-count', type=int, default=0,
                        help='Also include this many largest neighborhoods/factor sets in train and val.')
    args = parser.parse_args()
    if not args.variant.startswith('cuda_smoke_') or args.variant == args.source_variant:
        raise ValueError('Smoke output must use a separate cuda_smoke_* variant')
    run_names(args.variant)
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.check_outputs_only:
        write_json(output / 'cuda_artifact_validation.json', validate_outputs(args.variant))
        return 0
    gpu = require_cuda()
    report_path = output / 'cuda_integration.json'
    if args.resume:
        report = json.loads(report_path.read_text())
        if report['variant'] != args.variant:
            raise ValueError('Cannot resume another smoke generation')
    else:
        report = {'status': 'running', 'variant': args.variant, 'source_variant': args.source_variant,
                  'cuda': gpu, 'scope': 'one epoch; full architectures and configured batch sizes; sampled rows',
                  'splits': prepare(args.source_variant, args.variant, args.train_rows, args.val_rows, args.tail_count),
                  'sampling': {'train_rows': args.train_rows, 'val_rows': args.val_rows, 'tail_count': args.tail_count}, 'steps': []}
    write_json(report_path, report)
    spec = importlib.util.spec_from_file_location('smoke_scheduler', ROOT / 'src/10_scheduler.py')
    scheduler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scheduler)
    names = run_names(args.variant)
    commands = [('graphs', [sys.executable, 'scripts/build_identity_dataset.py', '--stage', 'graphs',
                            '--output', f'data/interim/{args.variant}', '--workers', '2'])]
    for system, name in names.items():
        directory = Path('models') / name
        config = json.loads((directory / 'config.json').read_text())
        commands.append((system + ':train', scheduler._build_train_command(scheduler._infer_experiment_kind(config), directory / 'config.json')))
        for label, action, command in scheduler.evaluation_steps(directory, config, ('test', 'test_verified'), strict=True, batch_size=8):
            commands.append((system + ':' + label.split(':')[-1] + ':' + action, command))
    for split in ('test', 'test_verified'):
        commands.append(('baselines:' + split, [sys.executable, 'src/09_eval.py', '--run-baselines',
                         '--dataset', args.variant, '--registry-dataset', args.variant, '--split', split,
                         '--strict-global-metrics', '--per-constraint-csv']))
    for name, command in scheduler.paper_diagnostics(args.variant):
        if name not in ('benchmark', 'paper_readiness', 'suite_acceptance'):
            commands.append((name, command))
    completed = {step['name'] for step in report['steps'] if step['return_code'] == 0}
    for number, (name, command) in enumerate(commands):
        if args.resume and name in completed:
            continue
        logfile = output / f'{number:02d}_{name.replace(":", "_")}.log'
        print(f'{name}: {" ".join(command)}', flush=True)
        started = time.monotonic()
        with logfile.open('w') as handle:
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
        report['steps'].append({'name': name, 'command': command, 'return_code': result.returncode,
                               'seconds': time.monotonic() - started, 'log': str(logfile.relative_to(ROOT))})
        report['status'] = 'running' if result.returncode == 0 else 'failed'
        write_json(report_path, report)
        if result.returncode:
            print(logfile.read_text()[-10000:])
            return 1
    write_json(output / 'cuda_artifact_validation.json', validate_outputs(args.variant))
    report['status'] = 'passed'
    write_json(report_path, report)
    print(json.dumps({'status': 'passed', 'report': str(report_path)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
