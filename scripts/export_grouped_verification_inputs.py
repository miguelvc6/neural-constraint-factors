#!/usr/bin/env python3
"""Export immutable candidate identities and labels from completed selection caches."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE_COMMIT = '85d47d9cba30f148f25554fa17773f61305b456a'
RUNTIME = Path('.runtime/factor-consequence-20260928')
COUNTS = {'selection_event': 7510, 'selection_ordinary': 612}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def run(args):
    import pyarrow.parquet as pq
    import torch

    repo = Path(args.repository_root).resolve()
    output = Path(args.output_directory).resolve()
    if not output.is_relative_to(repo) or output.exists() or args.seed not in (42, 43, 44):
        raise ValueError('Expected fresh in-repository export for a registered seed')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() != SOURCE_COMMIT:
        raise ValueError('Frozen source checkout differs')
    os.chdir(repo)
    sys.path[:0] = [str(repo / 'src'), str(repo / 'scripts')]
    source = repo / 'scripts/train_factor_consequence_probe.py'
    spec = importlib.util.spec_from_file_location('verification_cache_probe', source)
    probe = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = probe
    spec.loader.exec_module(probe)
    torch.set_num_threads(2)
    cache_root = repo / RUNTIME / 'grouped_full_consequence_v1' / f'seed{args.seed}/cache_val'
    cache = probe.Cache(val_directory=cache_root, validation_only=True)
    manifest = json.loads((cache_root / 'val/manifest.json').read_text())
    sample = manifest['samples']['a1']
    if any(sample[k] != manifest['samples']['b0'][k]
           for k in ('source_parquet', 'parquet_sha256', 'sample_rows')):
        raise ValueError('A1/B0 selection identities differ')
    parquet = repo / sample['source_parquet']
    if sha256(parquet) != sample['parquet_sha256']:
        raise ValueError('Selection Parquet differs')
    table = pq.read_table(parquet, columns=['source_key', 'source_index', 'subject',
                                           'constraint_type', 'grouped_partition_role'])
    if table.num_rows != sample['sample_rows']:
        raise ValueError('Selection row count differs')
    columns = table.to_pydict()
    output.mkdir(parents=True)
    status = output / 'status.json'
    write_json(status, {'status': 'exporting', 'seed': args.seed})
    try:
        seen, counts = set(), Counter()
        destination = output / 'candidates.jsonl'
        with destination.open('w') as stream:
            for row in cache.rows('val'):
                identity = row['identity']
                index = int(identity['split_row_index'])
                if not 0 <= index < table.num_rows or index in seen:
                    raise ValueError('Invalid or repeated cache row')
                seen.add(index)
                for name in ('source_key', 'source_index', 'constraint_type'):
                    if identity[name] != columns[name][index]:
                        raise ValueError('Cache/selection identity mismatch')
                role = columns['grouped_partition_role'][index]
                if role not in COUNTS:
                    raise ValueError('Non-selection row in development cache')
                if identity['constraint_type'] != 'conflictWith':
                    continue
                if columns['subject'][index] is None:
                    raise ValueError('Missing canonical subject')
                candidates = row['candidates'].tolist()
                if len(candidates) > 8 or len({tuple(c) for c in candidates}) != len(candidates):
                    raise ValueError('Candidate pool is not unique and bounded')
                primary = int(row['primary_factor_index'])
                pre = row['pre_outcome'].tolist()
                if pre[primary] != 0:
                    raise ValueError('Expected known primary violation')
                outcomes = row['candidate_outcome'].tolist()
                preserved = row['base_preserved'].tolist()
                known = [i for i, value in enumerate(pre) if value != 2]
                safe = [bool(base and values[primary] == 1 and
                             all(values[i] != 2 for i in known))
                        for base, values in zip(preserved, outcomes)]
                record = {'source_key': str(identity['source_key']),
                    'source_index': int(identity['source_index']), 'split_row_index': index,
                    'subject': str(columns['subject'][index]), 'role': role,
                    'candidates': candidates, 'candidate_pool_sha256': row['candidate_pool_sha256'],
                    'base_preserved': preserved, 'candidate_safe_labels': safe,
                    'pre_outcome': pre, 'candidate_outcome': outcomes,
                    'factor_ids': row['factor_ids'].tolist(), 'primary_factor_index': primary,
                    'b0_historical_scores': row['b0_scores'].tolist()}
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                counts[role] += 1
        if len(seen) != table.num_rows or dict(counts) != COUNTS:
            raise ValueError('Incomplete frozen selection population')
        provenance = {'source_commit': SOURCE_COMMIT, 'seed': args.seed,
            'stage': 'verification_efficiency_candidate_export_v1',
            'export_source_sha256': sha256(Path(__file__)),
            'probe_source_sha256': sha256(source), 'cache_provenance': cache.provenance,
            'selection_parquet': sample['source_parquet'],
            'selection_parquet_sha256': sample['parquet_sha256'],
            'rows_by_role': dict(counts), 'confirmation_rows_used': 0}
        write_json(output / 'provenance.json', provenance)
        write_json(status, {'status': 'complete', 'seed': args.seed,
            'completed_at': datetime.now(timezone.utc).isoformat(),
            'candidates.jsonl_sha256': sha256(destination),
            'provenance.json_sha256': sha256(output / 'provenance.json'),
            'bytes': destination.stat().st_size, 'rows_by_role': dict(counts)})
        print(json.dumps({'status': 'complete', 'seed': args.seed, 'rows_by_role': dict(counts),
                          'status_sha256': sha256(status)}), flush=True)
    except Exception as exc:
        write_json(status, {'status': 'failed', 'seed': args.seed,
                            'error_type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository-root', required=True)
    parser.add_argument('--output-directory', required=True)
    parser.add_argument('--seed', type=int, required=True)
    run(parser.parse_args())
