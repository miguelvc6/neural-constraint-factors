from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from modules.config import ModelConfig, TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_stable_models_tests', ROOT / 'scripts/prepare_stable_models.py')
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)


def args(normalization='batch'):
    return preparation.parser().parse_args(['--a1-normalization', normalization])


def canonical(system):
    return preparation.read(ROOT / preparation.SOURCE_RUNS[system] / 'config.json')


@pytest.mark.parametrize('normalization', ['batch', 'layer'])
@pytest.mark.parametrize('system', ['B0', 'A1'])
def test_fresh_config_matches_requested_backbone_and_preserves_other_model_and_loss_settings(system, normalization):
    original = canonical(system)
    source = deepcopy(original)
    source['training_config']['initialization_checkpoint'] = 'models/old/checkpoint.pth'
    source['initialize_from'] = 'an old run'
    source['training_provenance'] = {'train_graph': 'sample graph'}
    actual = preparation.fresh_configuration(source, args(normalization), system=system)
    assert set(actual) == {'model_config', 'training_config', 'identity_contract', 'comparison_protocol'}
    expected_model = ModelConfig.from_mapping(original['model_config']).to_dict()
    expected_model.update(num_layers=4, hidden_channels=400, head_hidden=400,
                          num_embedding_size=128, dropout=0.17, role_embedding_dim=16)
    expected_model['normalization'] = normalization if system == 'A1' else 'batch'
    assert actual['model_config'] == expected_model
    assert actual['identity_contract'] == original['identity_contract']
    expected_training = TrainingConfig.from_mapping(original['training_config']).to_dict()
    expected_training.update(seed=42, batch_size=256, learning_rate=1e-4, num_epochs=30,
        early_stopping_rounds=8, scheduler_patience=2, stream_shuffle_buffer_size=8192,
        num_workers=0, pin_memory=False, validation_subset_size=None,
        initialization_checkpoint=None, save_last_checkpoint=True)
    assert actual['training_config'] == expected_training
    assert source['training_config']['initialization_checkpoint'] == 'models/old/checkpoint.pth'
    assert canonical(system) == original
    design = actual['comparison_protocol']
    assert design['name'] == 'user_requested_matched_backbone'
    assert design['source_config'] == preparation.SOURCE_RUNS[system] + '/config.json'
    assert design['role'] == ('backbone_matched_baseline' if system == 'B0' else 'factorized_model')
    expected_changes = {
        'num_layers': {'from': 2, 'to': 4},
        'hidden_channels': {'from': 128, 'to': 400},
        'head_hidden': {'from': 128, 'to': 400},
        'dropout': {'from': 0.5, 'to': 0.17},
    } if system == 'B0' else {}
    assert design['backbone_changes_from_source'] == expected_changes


@pytest.mark.parametrize('normalization', ['batch', 'layer'])
def test_both_models_share_explicit_requested_backbone(normalization):
    configs = {system: preparation.fresh_configuration(canonical(system), args(normalization), system=system)
               for system in ('B0', 'A1')}
    preparation.validate_matched_backbone(configs)
    requested = {'num_layers': 4, 'hidden_channels': 400, 'head_hidden': 400,
                 'num_embedding_size': 128, 'dropout': 0.17, 'role_embedding_dim': 16}
    for config in configs.values():
        assert {key: config['model_config'][key] for key in requested} == requested
        assert config['comparison_protocol']['matched_backbone'] == requested
    # Equal backbone dimensions do not replace either scientific representation.
    assert configs['B0']['model_config']['model'] == 'GIN'
    assert configs['B0']['model_config']['constraint_representation'] == 'eswc_passive'
    assert configs['B0']['training_config']['factor_loss']['enabled'] is False
    assert configs['A1']['model_config']['model'] == 'GIN_PRESSURE'
    assert configs['A1']['model_config']['constraint_representation'] == 'factorized'
    assert configs['A1']['model_config']['pressure_enabled'] is True
    assert configs['A1']['training_config']['factor_loss']['enabled'] is True


@pytest.mark.parametrize('field,bad', [('num_layers', 40), ('hidden_channels', 128),
    ('head_hidden', 128), ('num_embedding_size', 400), ('dropout', 0.5), ('role_embedding_dim', 8)])
@pytest.mark.parametrize('system', ['B0', 'A1'])
def test_matching_gate_rejects_backbone_drift(system, field, bad):
    configs = {name: preparation.fresh_configuration(canonical(name), args(), system=name)
               for name in ('B0', 'A1')}
    configs[system]['model_config'][field] = bad
    with pytest.raises(ValueError, match=system + ' differs from the requested matched backbone'):
        preparation.validate_matched_backbone(configs)


def test_normalization_is_an_explicit_required_decision():
    with pytest.raises(SystemExit):
        preparation.parser().parse_args([])
    with pytest.raises(SystemExit):
        args('automatic')


@pytest.mark.parametrize('change', ['variant', 'encoding', 'sample'])
def test_fresh_config_rejects_sample_or_wrong_cohort(change):
    source = canonical('A1')
    if change == 'variant':
        source['model_config']['dataset_variant'] = 'cuda_smoke_stability_minocc100'
    elif change == 'encoding':
        source['model_config']['encoding'] = 'other'
    else:
        source['integration_sample'] = {'source_variant': preparation.VARIANT}
    with pytest.raises(ValueError, match='not canonical full-data'):
        preparation.fresh_configuration(source, args(), system='A1')


def full_manifest():
    counts = {'train': 11, 'val': 4, 'test': 5, 'val_unexpressible': 2,
              'test_unexpressible': 3, 'val_verified': 6, 'test_verified': 8}
    return {'sampling_performed': False, 'contract': {'identity': canonical('A1')['identity_contract']},
            'splits': {name: {'rows': count, 'path': f'data/interim/{preparation.VARIANT}/df_{name}.parquet'}
                       for name, count in counts.items()}}


@pytest.mark.parametrize('change', ['sampled', 'missing_sampling_flag', 'sample_metadata',
                                   'sample_path', 'missing_split', 'partial_verified'])
def test_full_scope_requires_complete_unsampled_canonical_splits(change):
    manifest = full_manifest()
    if change == 'sampled':
        manifest['sampling_performed'] = True
    elif change == 'missing_sampling_flag':
        del manifest['sampling_performed']
    elif change == 'sample_metadata':
        manifest['integration_sample'] = False
    elif change == 'sample_path':
        manifest['splits']['train']['path'] = 'data/interim/sample/df_train.parquet'
    elif change == 'missing_split':
        del manifest['splits']['test_unexpressible']
    else:
        manifest['splits']['test_verified']['rows'] -= 1
    with pytest.raises(ValueError):
        preparation.require_full_scope(manifest, {'sampling_performed': False})


def test_row_verification_must_also_be_full_scope():
    with pytest.raises(ValueError, match='row verification'):
        preparation.require_full_scope(full_manifest(), {'sampling_performed': True})


@pytest.mark.parametrize('field', ['identity_contract', 'entity_class_ids', 'predicate_class_ids'])
def test_source_must_match_identity_and_frozen_vocabulary(field):
    source = canonical('A1')
    vocab = {key: source['model_config'][key] for key in ('entity_class_ids', 'predicate_class_ids')}
    if field == 'identity_contract':
        source[field] = {}
    else:
        source['model_config'][field] = source['model_config'][field][:-1]
    with pytest.raises(ValueError):
        preparation.validate_source_config(source, full_manifest(), vocab, 'A1')


def test_plan_uses_existing_strict_job_templates_and_disjoint_new_runs():
    template = preparation.read(ROOT / 'campaigns/corrected-v2.json')
    original = deepcopy(template)
    plan = preparation.campaign_plan(template)
    assert template == original
    assert len(plan['jobs']) == 8
    jobs = {job['id']: job for job in plan['jobs']}
    assert jobs['train:B0']['host'] == 'a30'
    assert jobs['train:A1']['host'] == jobs['h2:A1']['host'] == 'h100'
    for system in ('B0', 'A1'):
        run = preparation.NEW_RUNS[system]
        assert run + '/checkpoint.last.pth' in jobs['train:' + system]['outputs']
        for split in ('test', 'test_verified'):
            job = jobs[f'evaluate:{system}:{split}']
            assert job['depends_on'] == ['train:' + system]
            assert '--strict-global-metrics' in job['argv']
            assert '--per-constraint-csv' in job['argv']
            assert job['run_directory'] == run
    for host in ('a30', 'h100'):
        completed = set()
        for job in plan['jobs']:
            if job['host'] != host:
                continue
            if job['action'] == 'collect':
                completed.update(item['id'] for item in plan['jobs'] if item['host'] == 'h100')
            assert set(job['depends_on']) <= completed
            completed.add(job['id'])
    assert plan['bundles'] == {'a30': [preparation.NEW_RUNS['B0']], 'h100': [preparation.NEW_RUNS['A1']]}
    assert plan['remote_repository_subdir'] == '.runtime/stability-full-worktree'
    assert plan['input_paths'] == template['input_paths']


@pytest.fixture
def fixture_root(tmp_path, monkeypatch):
    source_bytes = {}
    for system, directory in preparation.SOURCE_RUNS.items():
        path = tmp_path / directory / 'config.json'
        path.parent.mkdir(parents=True)
        path.write_bytes((ROOT / directory / 'config.json').read_bytes())
        source_bytes[system] = path.read_bytes()
    template = tmp_path / 'campaigns/corrected-v2.json'
    template.parent.mkdir()
    template.write_bytes((ROOT / 'campaigns/corrected-v2.json').read_bytes())
    manifest = full_manifest()
    interim = tmp_path / 'data/interim' / preparation.VARIANT
    interim.mkdir(parents=True)
    (interim / 'dataset_manifest.json').write_text(json.dumps(manifest))
    source = canonical('A1')
    vocab = {key: source['model_config'][key] for key in ('entity_class_ids', 'predicate_class_ids')}
    monkeypatch.setattr(preparation, 'validate_full_inputs', lambda root: (manifest, vocab))
    return tmp_path, source_bytes


def test_preparation_writes_fresh_configs_plan_and_preserves_canonical_files(fixture_root):
    root, source_bytes = fixture_root
    plan_path = preparation.prepare(args('layer'), root=root)
    plan = preparation.read(plan_path)
    assert plan['preparation']['training_started'] is False
    assert plan['preparation']['comparison_protocol'] == 'user_requested_matched_backbone'
    assert plan['preparation']['model_roles'] == {'B0': 'backbone_matched_baseline', 'A1': 'factorized_model'}
    for system, item in plan['preparation']['initial_configs'].items():
        assert preparation.digest(root / item['path']) == item['sha256']
        config = preparation.read(root / item['path'])
        assert 'integration_sample' not in config
        assert config['model_config']['dataset_variant'] == preparation.VARIANT
        assert config['comparison_protocol']['matched_backbone'] == plan['preparation']['matched_backbone']
        assert (root / preparation.SOURCE_RUNS[system] / 'config.json').read_bytes() == source_bytes[system]
    with pytest.raises(FileExistsError, match='Refusing'):
        preparation.prepare(args('layer'), root=root)


def test_input_failure_writes_no_new_configs_or_plan(fixture_root, monkeypatch):
    root, _ = fixture_root
    def fail(root):
        raise ValueError('Full canonical manifest failed verification')
    monkeypatch.setattr(preparation, 'validate_full_inputs', fail)
    with pytest.raises(ValueError, match='manifest failed'):
        preparation.prepare(args(), root=root)
    assert not (root / args().plan).exists()
    assert all(not (root / directory).exists() for directory in preparation.NEW_RUNS.values())


def test_backbone_mismatch_fails_before_writing_artifacts(fixture_root, monkeypatch):
    root, _ = fixture_root
    original = preparation.fresh_configuration
    def mismatched(source, options, *, system):
        result = original(source, options, system=system)
        if system == 'B0':
            result['model_config']['num_layers'] = 40
        return result
    monkeypatch.setattr(preparation, 'fresh_configuration', mismatched)
    with pytest.raises(ValueError, match='B0 differs from the requested matched backbone'):
        preparation.prepare(args(), root=root)
    assert not (root / args().plan).exists()
    assert all(not (root / directory).exists() for directory in preparation.NEW_RUNS.values())


def test_existing_empty_run_directory_is_not_reused(fixture_root):
    root, _ = fixture_root
    (root / preparation.NEW_RUNS['A1']).mkdir(parents=True)
    with pytest.raises(FileExistsError, match='Refusing'):
        preparation.prepare(args(), root=root)
    assert not (root / preparation.NEW_RUNS['B0']).exists()
