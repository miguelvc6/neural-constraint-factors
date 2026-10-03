#!/usr/bin/env python3
"""Replay real validators on a fixed, label-independent timing sample."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def realised_order(analysis, method, record):
    """Shared deterministic realization of the registered label-blind tie law."""
    blocks = analysis.method_blocks(method, record)
    def priority(index):
        return analysis.digest(['verification-tie-v1', record['source_key'], record['candidates'][index]])
    return [index for block in blocks for index in sorted(block, key=priority)]


def verify_detail(record, index, detail):
    pre = [int(bool(satisfied)) if checkable else 2 for checkable, satisfied in
           zip(detail['pre_checkable'], detail['pre_satisfied'])]
    post = [int(bool(satisfied)) if checkable else 2 for checkable, satisfied in
            zip(detail['post_checkable'], detail['post_satisfied'])]
    if (pre != record['pre_outcome'] or post != record['candidate_outcome'][index] or
            list(detail['local_constraint_ids']) != record['factor_ids'] or
            detail['primary_factor_index'] != record['primary_factor_index'] or
            bool(detail['post_focus_present']) != record['base_preserved'][index]):
        raise ValueError('Live fixed-scope validator differs from cached outcomes or preservation')
    primary = record['primary_factor_index']
    safe = bool(detail['post_focus_present'] and post[primary] == 1 and
                all(post[i] != 2 for i, value in enumerate(pre) if value != 2))
    if safe != record['candidate_safe_labels'][index]:
        raise ValueError('Live acceptance differs from cached criterion')
    return safe


def run(args):
    import torch

    repo, directory = Path(args.repository_root).resolve(), Path(args.analysis_directory).resolve()
    source = Path(args.analysis_source).resolve()
    analysis = load('verification_efficiency_analysis', source)
    plan_path = directory / 'plan.json'
    if analysis.sha256(plan_path) != args.expected_plan_sha256:
        raise ValueError('Timing plan hash differs')
    plan = analysis.read_json(plan_path)
    if (plan['protocol'] != analysis.PROTOCOL or
            plan['source_files'][str(source)] != analysis.sha256(source) or
            plan['source_files'][str(Path(__file__).resolve())] != analysis.sha256(Path(__file__)) or
            subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() != analysis.SOURCE_COMMIT):
        raise ValueError('Frozen benchmark protocol or sources differ')
    datasets, inputs, _ = analysis.load_inputs(repo)
    if inputs != plan['input_files']:
        raise ValueError('Timing inputs differ from the analysis plan')
    output = directory / 'timing'
    if output.exists():
        raise FileExistsError('Timing output already exists')
    output.mkdir()
    analysis.write_json(output / 'status.json', {'status': 'initializing', 'plan_sha256': args.expected_plan_sha256})
    try:
        os.chdir(repo)
        sys.path[:0] = [str(repo / 'src'), str(repo / 'scripts')]
        torch.set_num_threads(2)
        start = time.perf_counter()
        evaluator_source = repo / 'src/09_eval.py'
        evaluation = load('verification_live_evaluation', evaluator_source)
        export_provenance = analysis.read_json(repo / analysis.RUNTIME /
            'verification_efficiency_inputs_v1/seed42/provenance.json')
        selection = repo / export_provenance['selection_parquet']
        support = evaluation._maybe_prepare_global_support(
            selection.parent.name, 100, split='val', none_class=0,
            strict=True, registry_dataset='full')
        if support is None or analysis.sha256(support.dataset_path) != plan['selection_parquet_sha256']:
            raise ValueError('Live symbolic source differs')
        initialization_seconds = time.perf_counter() - start
        from modules import reranker_eval
        original_validator = reranker_eval.evaluate_constraint_detailed
        calls = [0]
        def counted_validator(*positional, **keywords):
            calls[0] += 1
            return original_validator(*positional, **keywords)
        reranker_eval.evaluate_constraint_detailed = counted_validator
        records, validated_candidates = [], 0
        selected_keys = {}
        policies = [(method, budget) for budget in (2, 8) for method in analysis.METHODS]
        policies.append(('exhaustive', 8))
        selected = []
        for seed in analysis.SEEDS:
            for role in analysis.COUNTS:
                candidates = sorted(datasets[seed][role], key=lambda r:
                    analysis.hashlib.sha256(('verification-timing-v1:' + r['source_key']).encode()).hexdigest())
                sample = candidates[:analysis.PROTOCOL['timing_sample_rows_per_seed_role']]
                selected_keys[f'{seed}:{role}'] = [r['source_key'] for r in sample]
                selected.extend(sample)
        for role in analysis.COUNTS:
            if any(selected_keys[f'{seed}:{role}'] != selected_keys[f'42:{role}'] for seed in (43, 44)):
                raise ValueError('Timing source graphs differ across model seeds')
        for case, record in enumerate(selected):
            source_row = support.rows[record['split_row_index']]
            if (str(source_row.source_key) != record['source_key'] or
                    int(source_row.source_index) != record['source_index']):
                raise ValueError('Live source row identity differs')
            def validate(index):
                detail = support.evaluator.evaluate_full(source_row,
                    candidate_slots=record['candidates'][index],
                    primary_factor_index=record['primary_factor_index'],
                    factor_constraint_ids=record['factor_ids'])
                return verify_detail(record, index, detail)
            eligible = [i for i, valid in enumerate(record['base_preserved']) if valid]
            if eligible:
                validate(eligible[0])  # Shared warmup, excluded from timed policies.
                validated_candidates += 1
            for repetition in range(analysis.PROTOCOL['timing_repetitions']):
                offset = (case + repetition * 5) % len(policies)
                scheduled = policies[offset:] + policies[:offset]
                for method, budget in scheduled:
                    calls[0] = 0
                    begin = time.perf_counter()
                    order = eligible if method == 'exhaustive' else realised_order(analysis, method, record)
                    checked, accepted, accepted_index = 0, False, None
                    for index in order[:budget]:
                        good = validate(index)
                        checked += 1
                        validated_candidates += 1
                        if good and not accepted:
                            accepted, accepted_index = True, index
                        if accepted and method != 'exhaustive':
                            break
                    elapsed = time.perf_counter() - begin
                    expected_order = order[:budget]
                    first = next((j+1 for j, i in enumerate(expected_order)
                                  if record['candidate_safe_labels'][i]), None)
                    expected_count = len(expected_order) if method == 'exhaustive' or first is None else first
                    if checked != expected_count or accepted != (first is not None):
                        raise ValueError('Live stopped policy differs from its fixed ordering')
                    records.append({'seed': record['seed'], 'role': record['role'],
                        'source_key': record['source_key'], 'subject': record['subject'],
                        'method': method, 'budget': budget, 'repetition': repetition,
                        'verification_stage_seconds': elapsed, 'candidate_validations': checked,
                        'constraint_validator_invocations': calls[0], 'accepted': accepted,
                        'accepted_candidate_index': accepted_index})
            if (case + 1) % 4 == 0:
                print(json.dumps({'timing_cases_complete': case + 1, 'total': len(selected)}), flush=True)
        reranker_eval.evaluate_constraint_detailed = original_validator
        row_file = output / 'measurements.jsonl'
        with row_file.open('w') as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        grouped = defaultdict(list)
        for row in records:
            grouped[row['seed'], row['role'], row['method'], row['budget']].append(row)
        summaries = []
        for (seed, role, method, budget), items in sorted(grouped.items()):
            times = [item['verification_stage_seconds'] for item in items]
            summaries.append({'seed': seed, 'role': role, 'method': method, 'budget': budget,
                'distinct_source_graphs': len({r['source_key'] for r in items}), 'repetitions': 3,
                'mean_verification_stage_seconds': statistics.mean(times),
                'median_verification_stage_seconds': statistics.median(times),
                'mean_candidate_validations': statistics.mean(r['candidate_validations'] for r in items),
                'mean_constraint_validator_invocations': statistics.mean(r['constraint_validator_invocations'] for r in items),
                'accepted_fraction_realised_order': statistics.mean(r['accepted'] for r in items)})
        result = {'status': 'complete', 'plan_sha256': args.expected_plan_sha256,
            'hostname': platform.node(), 'python': platform.python_version(), 'cpu_threads': 2,
            'initialization_seconds_excluded': initialization_seconds,
            'precheck_cost_included': False, 'neural_inference_cost_included': False,
            'sample_keys': selected_keys, 'measurements': len(records),
            'live_candidate_replays_checked_including_warmup': validated_candidates,
            'all_replayed_outcomes_match': True, 'per_condition': summaries,
            'source_sha256': {str(evaluator_source): analysis.sha256(evaluator_source),
                str(repo / 'src/modules/reranker_eval.py'): analysis.sha256(repo / 'src/modules/reranker_eval.py')},
            'registry_sha256': analysis.sha256(support.evaluator.registry_path),
            'hierarchy_identity': support.evaluator.hierarchy_identity,
            'interpretation_limit': 'Warm serial verification-stage timings on 16 label-independent graphs per role and seed, repeated three times. Fixed hash realization of analytic tie/random policies. Startup, shared base precheck, proposal generation, feature extraction and neural inference excluded; no end-to-end acceleration claim.'}
        analysis.write_json(output / 'summary.json', result)
        analysis.write_json(output / 'status.json', {'status': 'complete', 'completed_at': analysis.now(),
            'summary_sha256': analysis.sha256(output / 'summary.json'),
            'measurements_sha256': analysis.sha256(row_file), 'plan_sha256': args.expected_plan_sha256})
        print(json.dumps({'status': 'complete', 'measurements': len(records),
                          'live_replays': validated_candidates}), flush=True)
    except Exception as exc:
        analysis.write_json(output / 'status.json', {'status': 'failed', 'error_type': type(exc).__name__,
            'error': str(exc), 'plan_sha256': args.expected_plan_sha256})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository-root', required=True)
    parser.add_argument('--analysis-source', required=True)
    parser.add_argument('--analysis-directory', required=True)
    parser.add_argument('--expected-plan-sha256', required=True)
    run(parser.parse_args())
