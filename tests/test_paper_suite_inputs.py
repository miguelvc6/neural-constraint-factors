from copy import deepcopy
import json

import pytest

from modules import paper_suite as suite
from modules.identity_acceptance import CHECKS


@pytest.fixture
def input_reports(tmp_path, monkeypatch):
    variant = 'bounded_test'
    directory = tmp_path / 'data/interim' / variant
    processed = tmp_path / 'data/processed' / variant
    directory.mkdir(parents=True)
    processed.mkdir(parents=True)
    code = tmp_path / 'src/modules/identity_acceptance.py'
    code.parent.mkdir(parents=True)
    code.write_text('acceptance implementation')
    manifest = {'contract': {'identity': {'version':2}}, 'splits':{}}
    for split in ('train','val','test','test_verified'):
        path = directory / f'df_{split}.parquet'
        path.write_text(split)
        manifest['splits'][split] = {'path': str(path.relative_to(tmp_path)), 'sha256': suite.sha256_file(path),
                                    'size_bytes':path.stat().st_size, 'rows': 3 if split != 'test_verified' else 5}
    def save(path, value):
        path.write_text(json.dumps(value))
    save(directory / 'dataset_manifest.json', manifest)
    save(processed / 'generation_manifest.json', {'shards':[]})
    audit = {'status':'passed', 'dataset_manifest_sha256': suite.sha256_file(directory / 'dataset_manifest.json')}
    save(directory / 'row_verification.json', audit)
    save(processed / 'verification.json', {**audit, 'generation_manifest_sha256':suite.sha256_file(processed / 'generation_manifest.json')})
    acceptance = {'status':'passed', 'identity_contract':manifest['contract']['identity'],
                  'acceptance_code_sha256':suite.sha256_file(code), 'splits':{}}
    for split in ('train','val','test'):
        acceptance['splits'][split] = {'sha256':manifest['splits'][split]['sha256'],
            'counts': {'rows':3, 'failed_rows':0, **dict.fromkeys(CHECKS,3)}}
    save(directory / 'identity_acceptance_tests.json', acceptance)
    monkeypatch.setattr(suite, 'dataset_manifest', lambda *_: deepcopy(manifest))
    return tmp_path, variant, directory, acceptance


def test_paper_gate_uses_manifest_counts_including_broader_population(input_reports):
    root, variant, _, _ = input_reports
    assert suite.validate_input_reports(root, variant, verify_files=True)['splits']['test_verified']['rows'] == 5


def test_paper_gate_rejects_changed_input_even_when_byte_size_is_unchanged(input_reports):
    root, variant, directory, _ = input_reports
    (directory / 'df_test.parquet').write_text('fake')
    with pytest.raises(ValueError, match='input changed: test'):
        suite.validate_input_reports(root, variant, verify_files=True)


@pytest.mark.parametrize('condition', CHECKS)
def test_paper_gate_requires_every_acceptance_condition_for_every_row(input_reports, condition):
    root, variant, directory, acceptance = input_reports
    acceptance['splits']['test']['counts'][condition] -= 1
    (directory / 'identity_acceptance_tests.json').write_text(json.dumps(acceptance))
    with pytest.raises(ValueError, match='every core acceptance condition'):
        suite.validate_input_reports(root, variant)


def test_cuda_gate_fails_explicitly_without_gpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA is required'):
        suite.require_cuda()


def test_paper_gate_rejects_changed_graph_shard(input_reports):
    root, variant, _, _ = input_reports
    processed = root / 'data/processed' / variant
    shard = processed / 'shard.pt.gz'
    shard.write_bytes(b'old')
    generation = processed / 'generation_manifest.json'
    generation.write_text(json.dumps({'shards':[{'path':str(shard.relative_to(root)),
        'size_bytes':3,'sha256':suite.sha256_file(shard)}]}))
    path = processed / 'verification.json'
    report = json.loads(path.read_text())
    report['generation_manifest_sha256'] = suite.sha256_file(generation)
    path.write_text(json.dumps(report))
    shard.write_bytes(b'new')
    with pytest.raises(ValueError, match='graph shard changed'):
        suite.validate_input_reports(root, variant, verify_files=True)


def test_training_cannot_reuse_a_sample_checkpoint_with_the_same_vocabulary(tmp_path):
    from modules.data_encoders import graph_dataset_filename
    config = {'dataset_variant':'full_minocc100', 'encoding':'node_id'}
    provenance = {'graph_manifests':[]}
    for split, field in (('train','train_graph'),('val','validation_graph')):
        base = tmp_path / 'data/processed/full_minocc100' / graph_dataset_filename(split,'node_id')
        manifest = base.with_suffix(base.suffix + '.manifest.json')
        manifest.parent.mkdir(parents=True,exist_ok=True)
        manifest.write_text('{}')
        provenance[field] = str(base)
        provenance['graph_manifests'].append({'split':split,'path':str(manifest),'sha256':suite.sha256_file(manifest)})
    suite.validate_training_inputs(tmp_path, provenance, config)
    provenance['train_graph'] = provenance['train_graph'].replace('full_minocc100','sample_minocc100')
    with pytest.raises(ValueError, match='another train cohort'):
        suite.validate_training_inputs(tmp_path, provenance, config)
