"""Real stochastic training must continue exactly after an epoch boundary."""
import importlib.util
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
