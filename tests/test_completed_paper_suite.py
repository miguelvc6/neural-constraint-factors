import importlib.util
import json
from pathlib import Path

import pytest

from modules.paper_suite import diagnostic_dir, run_names, BASELINES
from modules.class_hierarchy import sha256_file
from modules.semantics_provenance import expected_semantic_contracts
from modules.constraint_checkers import VALIDATOR_SEMANTICS_VERSION


@pytest.fixture
def completed_suite(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('completed_gate', Path(__file__).resolve().parents[1] / 'scripts/validate_regenerated_suite.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    variant = 'fixture_minocc100'
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return {'path':str(path.relative_to(tmp_path)), 'sha256':sha256_file(path)}
    manifest = {'contract':{'identity':{'version':2}}, 'splits':{
        name:{'rows': 5 if name == 'test_verified' else 3, 'sha256': name + '-sha'}
        for name in ('train','val','test','test_verified')}}
    dataset = tmp_path / 'data/interim' / variant
    manifest_file = write(dataset / 'dataset_manifest.json', manifest)
    labels_file = write(dataset / 'label_manifest.json', {})
    monkeypatch.setattr(module, 'validate_input_reports', lambda *a, **k: manifest)
    diagnostic = diagnostic_dir(tmp_path, variant)
    semantics = {'semantic_contracts':expected_semantic_contracts(), 'validator_semantics_version':VALIDATOR_SEMANTICS_VERSION}
    readiness = {**semantics, 'ready':True, 'dataset_variant':variant, 'evaluation_splits':{}, 'sidecars':{}, 'paper':None}
    for split in ('test', 'test_verified'):
        readiness['evaluation_splits'][split] = {}
        for system in (*run_names(variant), *BASELINES):
            base = tmp_path / 'artifacts' / split / system
            prediction = write(base / 'predictions.parquet', [])
            keys = ['model','predictions_manifest','per_constraint.csv','historical_strata.csv']
            if system in run_names(variant):
                keys += ['config','checkpoint','history']
            readiness['evaluation_splits'][split][system] = {
                'row_count':manifest['splits'][split]['rows'], 'dataset_sha256':manifest['splits'][split]['sha256'],
                'predictions_path':prediction['path'], 'predictions_sha256':prediction['sha256'],
                'paper_metrics':{}, 'bound_artifacts':{key:write(base/key, {}) for key in keys}}
    readiness['systems'] = readiness['evaluation_splits']['test']
    for system in ('A1','M1C','M1D'):
        readiness['sidecars'][system] = {'bound_artifacts':{key:write(tmp_path / 'sidecars' / system / key, {}) for key in ('h2','oracle')}}
    write(diagnostic / 'corrected_paper_readiness.json', readiness)
    write(diagnostic / 'benchmark_provenance_and_statistics.json', {
        'identity_contract':manifest['contract']['identity'], 'input_identity':{'dataset_manifest':manifest_file}})
    write(diagnostic / 'label_semantics_audit.json', {**semantics, 'identity_contract':manifest['contract']['identity'],
        'mismatch_count':0, 'label_manifest':labels_file, 'splits':{
            split:{'overall':{'rows':3},'sha256':split+'-sha'} for split in ('train','val','test')}})
    sr = tmp_path / 'models' / run_names(variant)['G0'] / 'evaluations'
    predictions = {'sha256':readiness['systems']['G0']['predictions_sha256']}
    write(sr / 'candidate_membership_audit.json', {**semantics, 'status':'ok','membership_rate':1.0,'row_count':3,'predictions':predictions})
    write(sr / 'deletion_degeneracy/deletion_degeneracy_summary.json', {**semantics,'predictions':predictions,
          'overall':{'dfb_paper_metrics':{}}})
    return module, tmp_path, variant, readiness, write


def test_complete_both_cohort_artifact_set_passes(completed_suite):
    module, root, variant, _, _ = completed_suite
    assert module.validate_completed_suite(root, variant)['status'] == 'passed'
    with pytest.raises(ValueError, match='manuscript acceptance'):
        module.validate_completed_suite(root, variant, require_paper=True)


@pytest.mark.parametrize('change', ['missing_broader_system','stale_checkpoint','missing_binding','changed_h2'])
def test_completed_gate_rejects_stale_or_partial_artifacts(completed_suite, change):
    module, root, variant, readiness, write = completed_suite
    if change == 'missing_broader_system':
        del readiness['evaluation_splits']['test_verified']['B0']
    elif change == 'stale_checkpoint':
        write(root / readiness['systems']['B0']['bound_artifacts']['checkpoint']['path'], {'changed':True})
    elif change == 'missing_binding':
        del readiness['systems']['B0']['bound_artifacts']['checkpoint']
    else:
        write(root / readiness['sidecars']['M1C']['bound_artifacts']['h2']['path'], {'changed':True})
    write(diagnostic_dir(root, variant) / 'corrected_paper_readiness.json', readiness)
    with pytest.raises(ValueError):
        module.validate_completed_suite(root, variant)
