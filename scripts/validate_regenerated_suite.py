#!/usr/bin/env python3
"""Accept a complete corrected paper run, bound to its dataset and current inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from modules.paper_suite import (DEFAULT_VARIANT, EVALUATION_SPLITS, run_names, diagnostic_dir,
                                validate_input_reports, read_json)
from modules.semantics_provenance import expected_semantic_contracts
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION
from modules.class_hierarchy import sha256_file


def validate_completed_suite(root, variant, *, require_paper=False, verify_files=True):
    manifest = validate_input_reports(root, variant, verify_files=verify_files)
    directory = diagnostic_dir(root, variant)
    readiness = read_json(directory / 'corrected_paper_readiness.json')
    if readiness.get('ready') is not True or readiness.get('dataset_variant') != variant:
        raise ValueError('Paper readiness has not passed for this generation')
    if readiness.get('semantic_contracts') != expected_semantic_contracts() or readiness.get('validator_semantics_version') != VALIDATOR_SEMANTICS_VERSION:
        raise ValueError('Paper readiness has stale semantics')
    if require_paper and not readiness.get('paper'):
        raise ValueError('Final manuscript acceptance requires --paper in the readiness check')
    for split in EVALUATION_SPLITS:
        systems = readiness['evaluation_splits'][split]
        if set(systems) != {'B0','A1','M1C','M1D','G0','DFB','AMB','CFM','CDM'}:
            raise ValueError(f'Incomplete model/baseline suite: {split}')
        for system, item in systems.items():
            if item['row_count'] != manifest['splits'][split]['rows'] or item['dataset_sha256'] != manifest['splits'][split]['sha256']:
                raise ValueError(f'Stale readiness dataset: {system}/{split}')
            if sha256_file(root / item['predictions_path']) != item['predictions_sha256']:
                raise ValueError(f'Predictions changed after readiness: {system}/{split}')
            required = {'model', 'predictions_manifest', 'per_constraint.csv', 'historical_strata.csv'}
            if system in run_names(variant):
                required.update(('config', 'checkpoint', 'history'))
            if not required.issubset(item.get('bound_artifacts', {})):
                raise ValueError(f'Incomplete readiness bindings: {system}/{split}')
            for key, bound in item['bound_artifacts'].items():
                if sha256_file(root / bound['path']) != bound['sha256']:
                    raise ValueError(f'{key} changed after readiness: {system}/{split}')
    for system in ('A1', 'M1C', 'M1D'):
        bindings = readiness['sidecars'][system]['bound_artifacts']
        if set(bindings) != {'h2', 'oracle'}:
            raise ValueError(f'Incomplete sidecars: {system}')
        for key, bound in bindings.items():
            if sha256_file(root / bound['path']) != bound['sha256']:
                raise ValueError(f'{key} changed after readiness: {system}')
    benchmark = read_json(directory / 'benchmark_provenance_and_statistics.json')
    if benchmark['identity_contract'] != manifest['contract']['identity']:
        raise ValueError('Benchmark diagnostic belongs to another generation')
    if benchmark['input_identity']['dataset_manifest']['sha256'] != sha256_file(root / 'data/interim' / variant / 'dataset_manifest.json'):
        raise ValueError('Benchmark diagnostic is stale')
    labels = read_json(directory / 'label_semantics_audit.json')
    if labels.get('mismatch_count') != 0 or labels.get('semantic_contracts') != expected_semantic_contracts():
        raise ValueError('Full label reconstruction audit has not passed')
    if labels.get('identity_contract') != manifest['contract']['identity']:
        raise ValueError('Label audit belongs to another identity generation')
    if labels['label_manifest']['sha256'] != sha256_file(root / 'data/interim' / variant / 'label_manifest.json'):
        raise ValueError('Label manifest changed after label audit')
    for split in ('train', 'val', 'test'):
        if labels['splits'][split]['overall']['rows'] != manifest['splits'][split]['rows']:
            raise ValueError(f'Label audit did not cover all {split} rows')
        if labels['splits'][split]['sha256'] != manifest['splits'][split]['sha256']:
            raise ValueError(f'Label audit has stale {split} data')
    g0 = root / 'models' / run_names(variant)['G0'] / 'evaluations'
    membership = read_json(g0 / 'candidate_membership_audit.json')
    if membership.get('status') != 'ok' or membership.get('membership_rate') != 1.0:
        raise ValueError('Candidate-SR label-blind membership failed')
    if membership['row_count'] != manifest['splits']['test']['rows']:
        raise ValueError('Candidate membership did not cover the complete core test')
    if membership['predictions']['sha256'] != readiness['systems']['G0']['predictions_sha256']:
        raise ValueError('Candidate membership belongs to different predictions')
    deletion = read_json(g0 / 'deletion_degeneracy/deletion_degeneracy_summary.json')
    if deletion['overall']['dfb_paper_metrics'] != readiness['systems']['DFB']['paper_metrics']:
        raise ValueError('Deletion diagnostic does not reproduce the Delete-Focus baseline')
    for payload in (membership, deletion):
        if payload.get('semantic_contracts') != expected_semantic_contracts():
            raise ValueError('Candidate-SR diagnostic has stale semantic contracts')
        if payload['predictions']['sha256'] != readiness['systems']['G0']['predictions_sha256']:
            raise ValueError('Candidate-SR diagnostic belongs to another prediction artifact')
    return {'status': 'passed', 'variant': variant, 'rows': {s:manifest['splits'][s]['rows'] for s in EVALUATION_SPLITS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default=DEFAULT_VARIANT)
    parser.add_argument('--skip-expensive-input-checks', action='store_true')
    parser.add_argument('--require-paper', action='store_true')
    args = parser.parse_args()
    print(json.dumps(validate_completed_suite(ROOT, args.variant, require_paper=args.require_paper,
                     verify_files=not args.skip_expensive_input_checks)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
