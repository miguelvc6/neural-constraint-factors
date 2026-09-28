#!/usr/bin/env python3
"""A small cache must be complete and informative before scaling its sample."""
import argparse
import hashlib
import json
from pathlib import Path


def check(cache, output):
    cache, output = Path(cache), Path(output)
    summary_path = cache / 'train/summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'complete' and summary['rows'] > 0
    assert len(summary['family_support']) == 10, summary['family_support']
    assert summary['contrast_support']['factors_with_candidate_label_variation'] > 0
    assert summary['exact_ordered_input_label_collisions_within_chunks'] == 0
    for family in summary['family_support']:
        counts = summary['labels'][f'{family}/primary/candidate']['counts']
        assert int(counts.get('0', 0)) > 0 and int(counts.get('1', 0)) > 0, (family, counts)
    manifest = json.loads((cache / 'manifest.json').read_text())
    assert not manifest['candidate_policy']['gold_injection']
    assert not manifest['candidate_policy']['validator_selection']
    result = {'status': 'passed_for_exploratory_probe',
        'profile_summary_sha256': hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        'rows': summary['rows'], 'family_support': summary['family_support'],
        'contrast_support': summary['contrast_support'],
        'elapsed_seconds_excluding_initial_load': summary['elapsed_seconds_this_invocation'],
        'limitations': ['This checks observed support and ordered-input collisions, not complete input sufficiency.',
            'External hierarchy and parameter binding remain documented representation limitations.',
            'Proceeding does not establish a factor-architecture advantage.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(output)
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    check(args.cache, args.output)
