"""Real stochastic training must continue exactly after an epoch boundary."""
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from modules.config import TrainingConfig
from modules.run_recovery import EpochRecovery, TrainingInterrupted, portable_provenance
from modules import run_recovery
from test_compact_factor_execution import _compact_model, _factor_graph


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def test_training_resume_matches_uninterrupted(tmp_path):
    spec = importlib.util.spec_from_file_location('recovery_train07', ROOT / 'src/07_train.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    torch.set_num_threads(1)
    cfg = TrainingConfig.from_mapping({'num_epochs': 3, 'batch_size': 2, 'num_workers': 0,
        'early_stopping_rounds': 10, 'save_last_checkpoint': True,
        'factor_loss': {'enabled': True}})
    graphs = [_factor_graph(0 if i % 2 else 2) for i in range(6)]
    def run(directory, resume=False, stop=None):
        model = _compact_model()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = .2
        recovery = EpochRecovery(directory, {'test': 'stochastic-training'},
                                 resume=resume, stop_after_epoch=stop)
        return trainer.train(model, graphs, graphs[:2], 16, cfg, recovery=recovery)
    seed(42)
    whole = run(tmp_path / 'whole')
    seed(42)
    with pytest.raises(TrainingInterrupted):
        run(tmp_path / 'resumed', stop=1)
    seed(978)
    resumed = run(tmp_path / 'resumed', resume=True)
    # Both selected scientific weights and last optimization weights must agree.
    for key, value in whole[0].state_dict().items():
        assert torch.equal(value, resumed[0].state_dict()[key]), key
    for key, value in whole[2].items():
        assert torch.equal(value, resumed[2][key]), key
    for field in ('train_loss', 'val_loss', 'best_epoch', 'completed_epochs'):
        assert whole[1][field] == resumed[1][field]
    assert len(resumed[1]['train_loss']) == 3


def test_recovery_rejects_overwrite_and_changed_contract(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    EpochRecovery(tmp_path, {'data': 'original'}).save(model, optimizer, scheduler,
        {'completed_epochs': 1, 'best_epoch': 0, 'stopped_early': False})
    with pytest.raises(ValueError, match='use --resume'):
        EpochRecovery(tmp_path, {'data': 'original'})
    with pytest.raises(ValueError, match='contract differs'):
        EpochRecovery(tmp_path, {'data': 'changed'}, resume=True).restore(model, optimizer, scheduler)


def test_portable_provenance_preserves_hash_and_external_paths():
    value = {'graphs': [{'path': str(ROOT / 'data/processed/manifest.json'), 'sha256': 'abc'}],
             'historical_source': '/somewhere/archived.json'}
    result = portable_provenance(value)
    assert result['graphs'] == [{'path': 'data/processed/manifest.json', 'sha256': 'abc'}]
    assert result['historical_source'] == value['historical_source']


@pytest.mark.parametrize('changed_module', ['data_encoders.py', 'config.py'])
def test_recovery_contract_rejects_loader_or_config_implementation_change(tmp_path, monkeypatch, changed_module):
    root = tmp_path / 'checkout'
    modules = root / 'src/modules'
    modules.mkdir(parents=True)
    trainer = root / 'src/07_train.py'
    trainer.write_text('# trainer fixture\n')
    for name in ('run_recovery.py', 'models.py', 'training_utils.py', 'reranker.py',
                 'data_encoders.py', 'config.py'):
        (modules / name).write_text(f'# original {name}\n')
    monkeypatch.setattr(run_recovery, 'ROOT', root)
    monkeypatch.setattr(run_recovery, '__file__', str(modules / 'run_recovery.py'))
    monkeypatch.setattr(run_recovery, 'repository_relative_path',
                        lambda path: Path(path).resolve().relative_to(root).as_posix())
    config_path = root / 'config.json'
    config_path.write_text(json.dumps({'training_config': {
        'seed': 42, 'stream_shuffle_buffer_size': 8192,
    }}))
    contract = run_recovery.recovery_contract(config_path, {'dataset': 'unchanged'}, trainer)
    for name in ('data_encoders.py', 'config.py'):
        assert contract['code'][f'src/modules/{name}'] == run_recovery.sha256_file(modules / name)

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    directory = root / 'run'
    EpochRecovery(directory, contract).save(model, optimizer, scheduler,
        {'completed_epochs': 1, 'best_epoch': 0, 'stopped_early': False})
    same_contract = run_recovery.recovery_contract(config_path, {'dataset': 'unchanged'}, trainer)
    progress = EpochRecovery(directory, same_contract, resume=True).restore(model, optimizer, scheduler)
    assert progress['completed_epochs'] == 1

    (modules / changed_module).write_text('# changed shuffle implementation or configuration defaults\n')
    changed_contract = run_recovery.recovery_contract(config_path, {'dataset': 'unchanged'}, trainer)
    assert changed_contract['config'] == contract['config']
    assert changed_contract['code'][f'src/modules/{changed_module}'] != contract['code'][f'src/modules/{changed_module}']
    with pytest.raises(ValueError, match='Recovery contract differs'):
        EpochRecovery(directory, changed_contract, resume=True).restore(model, optimizer, scheduler)
