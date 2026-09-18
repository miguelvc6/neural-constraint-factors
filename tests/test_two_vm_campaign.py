import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('campaign_tests', ROOT / 'scripts/two_vm_campaign.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_plan_topological_and_disjoint_ownership():
    plan = campaign.read(ROOT / 'campaigns/corrected-v2.json')
    jobs = {j['id']: j for j in plan['jobs']}
    assert len(jobs) == 33
    for host in ('h100', 'a30'):
        finished = set()
        for job in plan['jobs']:
            if job['host'] != host:
                continue
            if job['action'] == 'collect':
                finished.update(j['id'] for j in plan['jobs'] if j['host'] == 'h100')
            assert set(job['depends_on']) <= finished, job['id']
            finished.add(job['id'])
    assert jobs['train:G0']['depends_on'] == ['train:A1']
    assert not set(plan['bundles']['a30']) & set(plan['bundles']['h100'])


@pytest.mark.parametrize('value', ['/absolute', '..', '../outside', 'nested/../outside', '.',
    'nested/./child', 'space here', 'x;command', 'x$HOME', 'x:target', 'x\\child',
    'nested//child', 'trailing/', '--option', None, 2])
def test_remote_repository_prefix_rejects_unsafe_paths(value):
    with pytest.raises(ValueError, match='safe relative path'):
        campaign.remote_repository_subdir({'remote_repository_subdir': value})


@pytest.mark.parametrize('prefix', ['', '.runtime/stability-full-worktree'])
@pytest.mark.parametrize('export', [False, True])
def test_sync_destination_prefix_and_default_compatibility(tmp_path, monkeypatch, prefix, export):
    state = tmp_path / '.runtime/campaigns/full-test'
    plan = {'remote_repository_subdir': prefix} if prefix else {}
    campaign.write(state / 'manifest.json', {'plan': plan})
    calls = []
    monkeypatch.setattr(campaign.subprocess, 'run', lambda argv, **kwargs: calls.append((argv, kwargs)))
    bundle = state / 'export-h100' if export else None
    campaign.synchronize(state, export=bundle)
    expected = (prefix + '/' if prefix else '') + 'incoming/full-test/'
    expected += 'h100-bundle/' if export else 'h100-status/'
    assert len(calls) == (2 if export else 1)
    assert all(argv[-1] == 'a30-experiments:' + expected for argv, _ in calls)
    assert all(kwargs['check'] is True for _, kwargs in calls)
    if export:
        assert '--exclude=bundle.json' in calls[0][0]
        assert calls[1][0][-2] == str(bundle / 'bundle.json')


def test_worker_environment_enforces_worktree_imports():
    assert campaign.ENV['PYTHONPATH'] == 'src'
    assert campaign.ENV['OMP_NUM_THREADS'] == campaign.ENV['MKL_NUM_THREADS'] == '2'


def test_checksums_reject_partial_outputs_and_traversal(tmp_path):
    (tmp_path / 'artifact').write_text('complete')
    files = campaign.inventory(['artifact'], tmp_path)
    campaign.verify(files, tmp_path)
    (tmp_path / 'artifact').write_text('partial')
    with pytest.raises(ValueError, match='verification failed'):
        campaign.verify(files, tmp_path)
    with pytest.raises(ValueError, match='Unsafe'):
        campaign.safe_path('../other', tmp_path)
    (tmp_path / 'link').symlink_to(tmp_path / 'artifact')
    with pytest.raises(ValueError):
        campaign.inventory(['link'], tmp_path)


def test_collection_is_verified_refuses_conflicts_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, 'ROOT', tmp_path)
    # Functions with ROOT defaults are rebound because this tests an isolated archive.
    original_safe, original_verify = campaign.safe_path, campaign.verify
    monkeypatch.setattr(campaign, 'safe_path', lambda relative, root=None: original_safe(relative, root or tmp_path))
    monkeypatch.setattr(campaign, 'verify', lambda files, root=None: original_verify(files, root or tmp_path))
    monkeypatch.setattr(campaign, 'commit', lambda: 'source')
    state = tmp_path / '.runtime/campaigns/test'
    expected = ['models/A1', 'models/G0']
    campaign.write(state / 'manifest.json', {'plan': {'bundles': {'h100': expected}}})
    incoming = tmp_path / 'incoming/test/h100-bundle'
    for directory in expected:
        path = incoming / directory
        path.mkdir(parents=True)
        (path / 'config.json').write_text('{}')
        (path / 'checkpoint.pth').write_text(directory)
        target = tmp_path / directory
        target.mkdir(parents=True)
        (target / 'config.json').write_text('{}')
    files = campaign.inventory(expected, incoming)
    campaign.write(incoming / 'bundle.json', {'manifest_sha256': campaign.digest(state / 'manifest.json'),
        'source_commit': 'source', 'directories': expected, 'files': files})
    # A destination containing an earlier result cannot be silently overwritten.
    (tmp_path / 'models/A1/earlier-result').write_text('keep')
    with pytest.raises(FileExistsError, match='Refusing'):
        campaign.collect(state)
    (tmp_path / 'models/A1/earlier-result').unlink()
    # Simulate a crash just after the first run was promoted, before journaling.
    shutil.rmtree(tmp_path / 'models/A1')
    (incoming / 'models/A1').rename(tmp_path / 'models/A1')
    assert campaign.collect(state)
    assert campaign.collect(state)
    original_verify(files, tmp_path)


def test_source_edit_during_successful_command_blocks_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, 'ROOT', tmp_path)
    monkeypatch.setattr(campaign, 'commit', lambda: 'source')
    monkeypatch.setattr(campaign.subprocess, 'check_output', lambda *args, **kwargs: '')
    original_verify = campaign.verify
    monkeypatch.setattr(campaign, 'verify', lambda files: original_verify(files, tmp_path))
    source = tmp_path / 'source.py'
    source.write_text('frozen source')
    job = {'id': 'fixture:first', 'host': 'a30', 'action': 'fixture', 'depends_on': [],
           'argv': ['fixture'], 'outputs': ['result.json']}
    state = tmp_path / '.runtime/campaigns/source-change'
    campaign.write(state / 'manifest.json', {'source_commit': 'source',
        'source_files': campaign.inventory(['source.py'], tmp_path),
        'input_files': {}, 'initial_configs': {}, 'plan': {'config_paths': [], 'jobs': [job]}})
    def execute(*args):
        source.write_text('edited while the process ran')
        (tmp_path / 'result.json').write_text('{}')
        return 0
    monkeypatch.setattr(campaign, 'execute', execute)
    with pytest.raises(ValueError, match='verification failed'):
        campaign.run(state, 'a30')
    result = campaign.read(state / 'a30.json')
    assert result['status'] == 'failed'
    assert result['jobs']['fixture:first']['return_code'] == 0
    assert result['jobs']['fixture:first']['status'] == 'failed'
