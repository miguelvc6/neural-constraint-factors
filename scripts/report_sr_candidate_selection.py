#!/usr/bin/env python3
"""Produce Candidate–SR's S3 row from authenticated A1 availability and SR events."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from modules.candidates import CandidateConfig
from modules.evaluation_artifacts import atomic_write_json, sha256_file, repository_relative_path
from modules.paper_suite import DEFAULT_VARIANT, run_names


def load(path):
    return json.loads(Path(path).read_text())


def authenticate(identity):
    path = ROOT / identity['path']
    if sha256_file(path) != identity['sha256']:
        raise ValueError(f'Artifact identity changed: {path}')


def selection_rates(frame, maximum):
    spec = importlib.util.spec_from_file_location('sr_oracle_predicates', ROOT / 'scripts/analyze_candidate_oracle.py')
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    safe = non_vacuous = 0
    for row in frame.to_dict(orient='records'):
        detail = {'events': {name: {'numerator': row[f'metric_{name}_numerator']}
                            for name in ('pfr', 'srr', 'delta_local_satisfaction', 'disruption')},
                  # EPPF is PFR and post-base-present; safe already requires PFR.
                  'post_base_present': row['metric_eppf_numerator']}
        safe += oracle._safe_flag(detail, max_disruption=maximum)
        non_vacuous += oracle._non_vacuous_safe_flag(detail, max_disruption=maximum)
    if not len(frame):
        raise ValueError('Empty selection population')
    return {'support': len(frame), 'selected_safe_count': safe,
            'selected_non_vacuous_safe_count': non_vacuous,
            'selected_safe_rate': safe / len(frame),
            'selected_non_vacuous_safe_rate': non_vacuous / len(frame)}


def build_report(variant):
    names = run_names(variant)
    proposal = ROOT / 'models' / names['A1']
    sr = ROOT / 'models' / names['G0']
    oracle_path = proposal / 'evaluations/oracle/oracle_summary.json'
    oracle = load(oracle_path)
    membership_path = sr / 'evaluations/candidate_membership_audit.json'
    membership = load(membership_path)
    manifest_path = sr / 'evaluations/predictions.manifest.json'
    manifest = load(manifest_path)
    history = load(sr / 'training_history.json')
    config = load(sr / 'config.json')
    frozen = history['training_provenance']['proposal_checkpoint']
    if frozen['sha256'] != oracle['checkpoint']['sha256'] or frozen['sha256'] != membership['proposal']['checkpoint']['sha256']:
        raise ValueError('SR, oracle and membership use different proposal checkpoints')
    if oracle['config']['sha256'] != membership['proposal']['config']['sha256']:
        raise ValueError('Proposal config differs')
    for identity in (frozen, oracle['checkpoint'], oracle['config'], oracle['dataset'],
                     manifest['config'], manifest['checkpoint'], manifest['predictions'],
                     manifest['dataset']['artifact'], membership['config']):
        authenticate(identity)
    if membership['predictions']['sha256'] != manifest['predictions']['sha256'] or membership['predictions']['manifest_sha256'] != sha256_file(manifest_path):
        raise ValueError('Membership does not authenticate these predictions')
    if membership['status'] != 'ok' or membership['membership_rate'] != 1.0:
        raise ValueError('SR candidate membership did not pass')
    default = CandidateConfig(include_gold=False)
    candidate_config = {key: config['training_config'].get(key, getattr(default, key))
                        for key in oracle['candidate_config']}
    candidate_config['include_gold'] = False
    if candidate_config != oracle['candidate_config'] or candidate_config['include_gold']:
        raise ValueError('SR and A1 candidate policies differ')
    if membership['candidate_protocol']['include_gold'] is not False:
        raise ValueError('Membership audit includes gold')
    if oracle['dataset']['sha256'] != manifest['dataset']['artifact']['sha256'] or manifest['split'] != 'test':
        raise ValueError('Population differs')
    for field in ('semantic_contracts', 'validator_semantics_version'):
        if oracle[field] != manifest[field] or membership[field] != manifest[field]:
            raise ValueError(f'Semantics differ: {field}')
    if oracle['hierarchy']['content_sha256'] != manifest['hierarchy']['content_sha256']:
        raise ValueError('Hierarchy differs')
    frame = pd.read_parquet(sr / 'evaluations/predictions.parquet')
    if not (len(frame) == manifest['row_count'] == membership['row_count'] == oracle['overall']['support']):
        raise ValueError('Row counts differ')
    if abs(membership['mean_candidate_count'] - oracle['overall']['candidate_count_mean']) > 1e-12:
        raise ValueError('Candidate counts differ')
    rates = selection_rates(frame, oracle['max_safe_disruption'])
    rates.update({key: oracle['overall'][key] for key in ('oracle_safe_available_rate',
        'oracle_non_vacuous_safe_available_rate', 'candidate_count_mean', 'candidate_set_nonempty_rate')})
    sources = {str(path.relative_to(ROOT)): sha256_file(path) for path in
               (oracle_path, membership_path, manifest_path, sr / 'training_history.json')}
    return {'status': 'passed', 'schema_version': 1, 'dataset_variant': variant, 'split': 'test',
            'system': 'G0', 'availability_system': 'A1', 'candidate_config': candidate_config,
            'max_safe_disruption': oracle['max_safe_disruption'], 'overall': rates, 'sources': sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default=DEFAULT_VARIANT)
    args = parser.parse_args()
    report = build_report(args.variant)
    path = ROOT / 'models' / run_names(args.variant)['G0'] / 'evaluations/oracle/sr_selection_summary.json'
    atomic_write_json(path, report)
    print(repository_relative_path(path))


if __name__ == '__main__':
    main()
