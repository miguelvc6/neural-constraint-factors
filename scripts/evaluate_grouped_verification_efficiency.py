#!/usr/bin/env python3
"""Receipt-bound budget analysis of completed common-pool repair rankings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

SOURCE_COMMIT = '85d47d9cba30f148f25554fa17773f61305b456a'
RUNTIME = Path('.runtime/factor-consequence-20260928')
COUNTS = {'selection_event': 7510, 'selection_ordinary': 612}
SEEDS = (42, 43, 44)
BUDGETS = (1, 2, 4, 8)
METHODS = ('a1', 'b0', 'a1_off', 'b0_historical', 'random', 'pool_order')
COMPARISONS = ('b0', 'a1_off', 'b0_historical', 'random')
PROTOCOL = {
    'version': 1, 'stage': 'exploratory_grouped_verification_efficiency',
    'seeds': list(SEEDS), 'roles': COUNTS, 'budgets': list(BUDGETS),
    'primary': {'role': 'selection_event', 'budget': 2,
                'contrast': 'a1_minus_b0', 'metric': 'accepted_repairs_per_all_rows'},
    'score': 'existing_graph_plus_action_candidate_product_scores',
    'precheck': 'same_exact_base_preservation_mask_for_all_methods',
    'acceptance': 'primary_satisfied_and_base_preserved_and_no_pre_checkable_factor_becomes_unknown',
    'secondary_regressions_excluded_by_acceptance': False,
    'tie_policy': 'exact_expectation_of_uniform_permutation_within_exact_score_ties',
    'random_policy': 'exact_expectation_of_uniform_order_without_replacement',
    'stop': 'first_acceptable_repair_else_abstain_at_budget_or_pool_exhaustion',
    'cost_unit': 'full_fixed_scope_candidate_validation_request',
    'bootstrap_draws': 2000, 'bootstrap_seed': 20261003,
    'bootstrap_unit': 'canonical_focus_subject',
    'timing_sample_rows_per_seed_role': 16, 'timing_repetitions': 3,
    'timing_selection': 'SHA256(verification-timing-v1:source_key)_ascending_no_outcome_access',
    'confirmation_rows_used': 0,
    'latency_scope': 'warm_serial_verification_stage_after_scores_exist_no_neural_inference_or_generation',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def score_blocks(scores, eligible):
    """Ordering depends only on predictions and a shared structural mask."""
    if len(scores) != len(eligible) or any(type(x) is not bool for x in eligible):
        raise ValueError('Score/mask dimensions or types differ')
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x)
           for x in scores):
        raise ValueError('Non-finite or non-numeric ranking score')
    groups = defaultdict(list)
    for index, (value, valid) in enumerate(zip(scores, eligible)):
        if valid:
            groups[value].append(index)
    return [groups[value] for value in sorted(groups, reverse=True)]


def first_success_distribution(blocks, labels):
    """Exact first-success rank law under label-blind random tie breaking."""
    if any(type(x) is not bool for x in labels):
        raise ValueError('Expected boolean acceptance labels')
    indices = [i for block in blocks for i in block]
    if len(set(indices)) != len(indices) or any(not 0 <= i < len(labels) for i in indices):
        raise ValueError('Ordering is not a subset permutation')
    if any(not block for block in blocks):
        raise ValueError('Empty ranking block')
    offset = 0
    for block in blocks:
        successes = sum(labels[i] for i in block)
        if successes:
            size = len(block)
            denominator = math.comb(size, successes)
            return [(offset + position,
                     math.comb(size - position, successes - 1) / denominator)
                    for position in range(1, size - successes + 2)]
        offset += len(block)
    return []


def expectations(blocks, labels, budgets=BUDGETS):
    count = sum(map(len, blocks))
    distribution = first_success_distribution(blocks, labels)
    result = {'success': [], 'validations': []}
    for budget in budgets:
        if type(budget) is not int or budget < 1:
            raise ValueError('Expected positive integer budget')
        cap = min(budget, count)
        result['success'].append(sum(p for rank, p in distribution if rank <= cap))
        result['validations'].append(sum(min(rank, cap) * p for rank, p in distribution)
                                     if distribution else float(cap))
    return result


def method_blocks(method, record):
    eligible = record['base_preserved']
    if method == 'random':
        indices = [i for i, flag in enumerate(eligible) if flag]
        return [indices] if indices else []
    if method == 'pool_order':
        return [[i] for i, flag in enumerate(eligible) if flag]
    return score_blocks(record['scores'][method], eligible)


def checked_evaluation(root, receipts):
    status = read_json(root / 'status.json')
    if status.get('status') != 'complete':
        raise ValueError(f'Incomplete input: {root}')
    receipts[str(root / 'status.json')] = sha256(root / 'status.json')
    for key, expected in status.items():
        if key.endswith('_sha256'):
            filename = key[:-7]
            if Path(filename).name != filename or sha256(root / filename) != expected:
                raise ValueError(f'Input artifact receipt differs: {root}/{filename}')
            receipts[str(root / filename)] = expected
    provenance = read_json(root / 'provenance.json')
    if provenance.get('source_commit') != SOURCE_COMMIT:
        raise ValueError('Completed evaluator source identity differs')
    return provenance


def indexed_rows(path, count):
    result = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['source_key']
            if key in result:
                raise ValueError('Repeated source key')
            result[key] = row
    if len(result) != count:
        raise ValueError('Source row population differs')
    return result


def load_inputs(repo):
    receipts, datasets, cohort = {}, {}, None
    transfer = repo / RUNTIME / 'grouped_action_pathway_transfer_v1'
    receipt = read_json(transfer / 'import_status.json')
    if (receipt.get('status') != 'verified' or receipt.get('manifest_sha256') !=
            'dd92dc0b9e202a68db9a6f8f1bf6400c95e21fcf3ce40489de92080b24cae63a' or
            sha256(transfer / 'manifest.json') != receipt['manifest_sha256']):
        raise ValueError('Completed H100 input import differs')
    for filename in ('manifest.json', 'import_status.json'):
        receipts[str(transfer / filename)] = sha256(transfer / filename)
    for seed in SEEDS:
        export = repo / RUNTIME / 'verification_efficiency_inputs_v1' / f'seed{seed}'
        meta_prov = checked_evaluation(export, receipts)
        if (meta_prov['seed'] != seed or meta_prov['confirmation_rows_used'] != 0 or
                meta_prov['rows_by_role'] != COUNTS):
            raise ValueError('Candidate export scope differs')
        metadata = indexed_rows(export / 'candidates.jsonl', sum(COUNTS.values()))
        if seed == 42:
            full = repo / RUNTIME / 'grouped_repair_preservation_aux_seed42_v1_eval_v1'
        else:
            full = repo / RUNTIME / 'grouped_action_aux_replication_v1_eval_v1' / f'seed{seed}'
        off = repo / RUNTIME / 'grouped_pressure_off_action_aux_eval_v1' / f'seed{seed}'
        full_prov, off_prov = checked_evaluation(full, receipts), checked_evaluation(off, receipts)
        export_cache = meta_prov['cache_provenance']
        if (full_prov['cache_provenance']['chunks']['val'] != export_cache['chunks']['val'] or
                full_prov['cache_provenance']['val_manifest_sha256'] != export_cache['val_manifest_sha256'] or
                full_prov['selection_parquet_sha256'] != meta_prov['selection_parquet_sha256'] or
                off_prov['selection_parquet_sha256'] != meta_prov['selection_parquet_sha256']):
            raise ValueError('Candidate identities are not from the scored selection cache')
        if cohort is None:
            cohort = meta_prov['selection_parquet_sha256']
        if meta_prov['selection_parquet_sha256'] != cohort:
            raise ValueError('Source cohorts differ across seeds')
        datasets[seed] = {}
        for role, count in COUNTS.items():
            a1_name = f'{role}_a1_rows.jsonl' if seed == 42 else f'{role}_a1_graph_plus_action_rows.jsonl'
            b0_name = f'{role}_b0_rows.jsonl' if seed == 42 else f'{role}_b0_graph_plus_action_rows.jsonl'
            rows = {'a1': indexed_rows(full / a1_name, count),
                    'b0': indexed_rows(full / b0_name, count),
                    'a1_off': indexed_rows(off / f'{role}_graph_plus_action_a1_off_rows.jsonl', count)}
            role_meta = {key: row for key, row in metadata.items() if row['role'] == role}
            if len(role_meta) != count or any(set(mapping) != set(role_meta) for mapping in rows.values()):
                raise ValueError('Paired model/metadata identities differ')
            records = []
            for key in sorted(role_meta):
                item = role_meta[key]
                candidates, eligible, labels = item['candidates'], item['base_preserved'], item['candidate_safe_labels']
                n = len(candidates)
                if (not 1 <= n <= 8 or digest(candidates) != item['candidate_pool_sha256'] or
                        len(eligible) != n or len(labels) != n or
                        any(type(x) is not bool for x in eligible + labels) or
                        any(good and not valid for good, valid in zip(labels, eligible))):
                    raise ValueError('Candidate identities, mask or labels differ')
                primary, pre = item['primary_factor_index'], item['pre_outcome']
                outcomes = item['candidate_outcome']
                if (not 0 <= primary < len(pre) or pre[primary] != 0 or
                        len(outcomes) != n or any(len(values) != len(pre) for values in outcomes) or
                        len(item['factor_ids']) != len(pre)):
                    raise ValueError('Fixed validator target dimensions differ')
                known = [i for i, value in enumerate(pre) if value != 2]
                recomputed = [bool(valid and values[primary] == 1 and all(values[i] != 2 for i in known))
                              for valid, values in zip(eligible, outcomes)]
                if recomputed != labels:
                    raise ValueError('Acceptance labels do not match the fixed criterion')
                scores = {'b0_historical': item['b0_historical_scores']}
                for arm, mapping in rows.items():
                    scored = mapping[key]
                    values = scored['candidate_product_scores']
                    if (scored['source_index'] != item['source_index'] or len(values) != n or
                            scored['safe_candidates'] != sum(labels) or
                            scored['safe_exists'] != any(labels) or
                            ('candidate_safe_labels' in scored and scored['candidate_safe_labels'] != labels)):
                        raise ValueError('Common scored candidate labels differ')
                    best = max(range(n), key=lambda i: values[i])
                    if bool(scored['selected_safe']['max_product']) != labels[best]:
                        raise ValueError('Saved selected action and candidate ordering disagree')
                    scores[arm] = values
                for values in scores.values():
                    score_blocks(values, eligible)
                records.append({**item, 'seed': seed, 'scores': scores})
            datasets[seed][role] = records
    for role in COUNTS:
        reference = [(r['source_key'], r['source_index'], r['subject'], r['pre_outcome'], r['factor_ids'])
                     for r in datasets[42][role]]
        if any([(r['source_key'], r['source_index'], r['subject'], r['pre_outcome'], r['factor_ids'])
                for r in datasets[s][role]] != reference for s in (43, 44)):
            raise ValueError('Seed-specific pools changed source graphs or fixed validator scope')
    subjects = {}
    for role, records in datasets[42].items():
        for row in records:
            previous = subjects.setdefault(row['subject'], role)
            if previous != role:
                raise ValueError('Canonical subject crosses selection roles')
    return datasets, receipts, cohort


def summarize_rows(records, outcomes, method):
    count, supported = len(records), sum(any(r['candidate_safe_labels']) for r in records)
    result = []
    for position, budget in enumerate(BUDGETS):
        successes = sum(item[method]['success'][position] for item in outcomes)
        calls = sum(item[method]['validations'][position] for item in outcomes)
        supported_calls = sum(item[method]['validations'][position] for row, item in zip(records, outcomes)
                              if any(row['candidate_safe_labels']))
        result.append({'budget': budget, 'expected_accepted_repairs': successes,
            'accepted_repairs_per_all_rows': successes / count,
            'recall_on_supported': successes / supported if supported else None,
            'expected_abstentions': count - successes, 'mean_candidate_validations': calls / count,
            'mean_validations_on_supported': supported_calls / supported if supported else None,
            'mean_validations_on_unsupported': (calls - supported_calls) / (count - supported)
                                              if count != supported else None,
            'candidate_validations_per_accepted_repair': calls / successes if successes else None,
            'accepted_checkability_losses': 0, 'accepted_base_removals': 0})
    return result


def bootstrap(records, outcomes, seed, role):
    import numpy as np

    groups = sorted({r['subject'] for r in records})
    group_index = {value: i for i, value in enumerate(groups)}
    variables = [(other, metric, position) for other in COMPARISONS
                 for metric in ('success', 'validations') for position in range(len(BUDGETS))]
    totals = np.zeros((len(groups), len(variables) + 1), dtype=np.float64)
    for row, item in zip(records, outcomes):
        index = group_index[row['subject']]
        totals[index, 0] += 1
        for col, (other, metric, position) in enumerate(variables, 1):
            totals[index, col] += item['a1'][metric][position] - item[other][metric][position]
    rng = np.random.default_rng(PROTOCOL['bootstrap_seed'] + seed + (1000 if role == 'selection_ordinary' else 0))
    samples = []
    for begin in range(0, PROTOCOL['bootstrap_draws'], 16):
        size = min(16, PROTOCOL['bootstrap_draws'] - begin)
        indices = rng.integers(0, len(groups), size=(size, len(groups)))
        values = totals[indices].sum(axis=1)
        samples.append(values[:, 1:] / values[:, :1])
    draws = np.concatenate(samples)
    observed = totals[:, 1:].sum(axis=0) / len(records)
    result = {other: {} for other in COMPARISONS}
    for col, (other, metric, position) in enumerate(variables):
        item = result[other].setdefault(str(BUDGETS[position]), {})
        name = 'yield_difference' if metric == 'success' else 'mean_candidate_validation_difference'
        item[name] = float(observed[col])
        item[name + '_paired_subject_ci95'] = [float(v) for v in np.quantile(draws[:, col], [.025, .975])]
    return {'canonical_subject_groups': len(groups), 'draws': PROTOCOL['bootstrap_draws'],
            'unit': 'canonical_focus_subject', 'a1_minus': result}


def markdown(result):
    lines = ['# Verification efficiency on existing development pools', '',
        'Primary: accepted repair yield at two candidate validations on all event rows.',
        'Every method receives the same exact base-preservation precheck. Acceptance uses',
        'the existing primary-fix, preservation and retained-checkability criterion.',
        'Tie and random-order results are exact expectations. Unsupported rows and abstentions',
        'remain in the denominators. No retraining or independent confirmation is involved.', '',
        '| Seed | Pool-supported rows | A1 yield % | B0 yield % | Pressure-off yield % | Random yield % | A1 − B0 points [95% paired CI] |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for seed in result['per_seed']:
        scope = seed['scopes']['selection_event']
        methods = scope['methods']
        def yield_at(method):
            return 100 * methods[method][1]['accepted_repairs_per_all_rows']
        contrast = scope['paired_uncertainty']['a1_minus']['b0']['2']
        ci = contrast['yield_difference_paired_subject_ci95']
        lines.append(f"| {seed['seed']} | {scope['supported_rows']}/{scope['rows']} | "
            f"{yield_at('a1'):.2f} | {yield_at('b0'):.2f} | {yield_at('a1_off'):.2f} | "
            f"{yield_at('random'):.2f} | {100*contrast['yield_difference']:+.2f} "
            f"[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] |")
    lines += ['', '| Seed | Method | Budget 1 yield % | Budget 2 yield % | Budget 4 yield % | Full-pool yield % | Mean validations at budget 2 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for seed in result['per_seed']:
        scope = seed['scopes']['selection_event']
        for method in METHODS:
            values = scope['methods'][method]
            yields = ' | '.join(f"{100*v['accepted_repairs_per_all_rows']:.2f}" for v in values)
            lines.append(f"| {seed['seed']} | {method} | {yields} | {values[1]['mean_candidate_validations']:.3f} |")
    lines += ['', 'All methods must reach the same finite-pool ceiling at the full budget;',
        'they can differ in how many candidates they validate before success. Exhaustive',
        'verification validates every eligible candidate and supplies the reference ceiling.',
        'Accepted checkability loss is prevented by symbolic rejection, not a learned guarantee.',
        'Known secondary regressions are not excluded by this fixed acceptance definition.',
        'Candidate counts are not individual constraint invocations or end-to-end runtime.',
        'Ordinary-row results, stopped costs, all paired contrasts and input hashes are in JSON.', '']
    if 'timing' in result:
        lines += ['Live fixed-scope validators were replayed on the fixed hash-selected timing sample.',
            'Every replayed pre/post outcome, scope and base-preservation flag matched the cache.',
            'Timing excludes initialization, generation, neural feature extraction and inference;',
            'it cannot establish a full-system speedup. See timing/summary.json for measurements.', '']
    return '\n'.join(lines)


def run(args):
    repo, output = Path(args.repository_root).resolve(), Path(args.output_directory).resolve()
    benchmark, document = Path(args.benchmark_source).resolve(), Path(args.protocol_document).resolve()
    if (not output.is_relative_to(repo) or any(not p.is_relative_to(repo) for p in (benchmark, document)) or
            subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() != SOURCE_COMMIT):
        raise ValueError('Expected contained files in the frozen checkout')
    datasets, inputs, cohort = load_inputs(repo)
    sources = {str(Path(__file__).resolve()): sha256(Path(__file__)),
               str(benchmark): sha256(benchmark), str(document): sha256(document)}
    if args.mode == 'prepare':
        if output.exists():
            raise FileExistsError('Plan output already exists')
        output.mkdir(parents=True)
        plan = {'protocol': PROTOCOL, 'source_commit': SOURCE_COMMIT, 'created_at': now(),
                'source_files': sources, 'input_files': inputs, 'selection_parquet_sha256': cohort}
        write_json(output / 'plan.json', plan)
        write_json(output / 'status.json', {'status': 'planned', 'plan_sha256': sha256(output / 'plan.json')})
        print(json.dumps({'status': 'planned', 'plan_sha256': sha256(output / 'plan.json')}), flush=True)
        return
    if (not args.expected_plan_sha256 or sha256(output / 'plan.json') != args.expected_plan_sha256 or
            read_json(output / 'status.json').get('status') != 'planned'):
        raise ValueError('Expected an untouched prepared plan and its explicit hash')
    plan = read_json(output / 'plan.json')
    if (plan['protocol'] != PROTOCOL or plan['source_files'] != sources or plan['input_files'] != inputs or
            plan['source_commit'] != SOURCE_COMMIT or plan['selection_parquet_sha256'] != cohort):
        raise ValueError('Frozen plan, sources or data receipts changed')
    write_json(output / 'status.json', {'status': 'running', 'started_at': now(), 'plan_sha256': args.expected_plan_sha256})
    try:
        results = []
        with (output / 'row_expectations.jsonl').open('w') as stream:
            for seed in SEEDS:
                scopes = {}
                for role, records in datasets[seed].items():
                    outcomes = []
                    for row in records:
                        item = {method: expectations(method_blocks(method, row), row['candidate_safe_labels'])
                                for method in METHODS}
                        outcomes.append(item)
                        n = sum(row['base_preserved'])
                        ceiling = int(any(row['candidate_safe_labels']))
                        if any(abs(value['success'][-1] - ceiling) > 1e-12 for value in item.values()):
                            raise ValueError('Full-budget verification did not attain the common pool ceiling')
                        stream.write(json.dumps({'seed': seed, 'role': role, 'source_key': row['source_key'],
                            'subject': row['subject'], 'candidate_pool_sha256': row['candidate_pool_sha256'],
                            'eligible_candidates': n, 'safe_supported': bool(ceiling), 'methods': item},
                            sort_keys=True, allow_nan=False) + '\n')
                    supported = sum(any(r['candidate_safe_labels']) for r in records)
                    total_eligible = sum(sum(r['base_preserved']) for r in records)
                    scopes[role] = {'rows': len(records), 'supported_rows': supported,
                        'candidate_count_distribution': dict(Counter(len(r['candidates']) for r in records)),
                        'eligible_candidate_count_distribution': dict(Counter(sum(r['base_preserved']) for r in records)),
                        'methods': {method: summarize_rows(records, outcomes, method) for method in METHODS},
                        'exhaustive_reference': {'accepted_repairs': supported,
                            'yield': supported / len(records), 'candidate_validations': total_eligible,
                            'mean_candidate_validations': total_eligible / len(records)},
                        'paired_uncertainty': bootstrap(records, outcomes, seed, role)}
                    print(json.dumps({'seed': seed, 'role': role, 'status': 'analyzed'}), flush=True)
                results.append({'seed': seed, 'scopes': scopes})
        result = {'status': 'complete', 'stage': PROTOCOL['stage'], 'protocol': PROTOCOL,
            'source_commit': SOURCE_COMMIT, 'plan_sha256': args.expected_plan_sha256,
            'input_receipts': inputs, 'per_seed': results,
            'interpretation_limit': 'Existing inspected development cohort; seed-specific common proposal pools. Analytic tie/random expectations. Accepted safety is bounded to the declared cached validator criterion. No independent confirmation or end-to-end speed claim.'}
        event_deltas = [r['scopes']['selection_event']['paired_uncertainty']['a1_minus']['b0']['2']['yield_difference'] for r in results]
        result['descriptive_across_seeds'] = {'primary_yield_difference_a1_minus_b0': sum(event_deltas)/3,
            'positive_primary_seed_count': sum(value > 0 for value in event_deltas), 'model_seeds': 3, 'source_cohorts': 1}
        write_json(output / 'summary.json', result)
        write_json(output / 'status.json', {'status': 'benchmarking', 'plan_sha256': args.expected_plan_sha256})
        with (output / 'benchmark.log').open('w') as log:
            subprocess.run([sys.executable, str(benchmark), '--repository-root', str(repo),
                '--analysis-source', str(Path(__file__).resolve()), '--analysis-directory', str(output),
                '--expected-plan-sha256', args.expected_plan_sha256], cwd=repo,
                stdout=log, stderr=subprocess.STDOUT, check=True)
        timing = read_json(output / 'timing/status.json')
        if timing.get('status') != 'complete' or sha256(output / 'timing/summary.json') != timing['summary_sha256']:
            raise ValueError('Live-validator timing receipt differs')
        result['timing'] = {'status_sha256': sha256(output / 'timing/status.json'), **timing}
        result['completed_at'] = now()
        write_json(output / 'summary.json', result)
        (output / 'report.md').write_text(markdown(result))
        write_json(output / 'status.json', {'status': 'complete', 'completed_at': now(),
            'plan_sha256': args.expected_plan_sha256, 'summary_sha256': sha256(output / 'summary.json'),
            'report_sha256': sha256(output / 'report.md'),
            'row_expectations_sha256': sha256(output / 'row_expectations.jsonl'),
            'timing_status_sha256': sha256(output / 'timing/status.json')})
        print(json.dumps({'status': 'complete', 'summary_sha256': sha256(output / 'summary.json')}), flush=True)
    except Exception as exc:
        write_json(output / 'status.json', {'status': 'failed', 'error_type': type(exc).__name__,
            'error': str(exc), 'plan_sha256': args.expected_plan_sha256, 'updated_at': now()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository-root', required=True)
    parser.add_argument('--output-directory', required=True)
    parser.add_argument('--benchmark-source', required=True)
    parser.add_argument('--protocol-document', required=True)
    parser.add_argument('--mode', choices=['prepare', 'run'], required=True)
    parser.add_argument('--expected-plan-sha256')
    run(parser.parse_args())
