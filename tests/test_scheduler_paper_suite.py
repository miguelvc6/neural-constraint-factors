from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_scheduler():
    path = ROOT / "src" / "10_scheduler.py"
    spec = importlib.util.spec_from_file_location("paper_scheduler_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_suite_dry_run_is_exact_and_has_no_side_effects(
    tmp_path, monkeypatch, capsys
) -> None:
    scheduler = _load_scheduler()
    monkeypatch.setattr(scheduler, "MODELS_ROOT", tmp_path / "models")
    monkeypatch.setattr(scheduler, "LOG_DIR", tmp_path / "logs")

    for name in scheduler.PAPER_RUN_DIRECTORIES:
        model = "RERANKER" if name.startswith("g0_") else "GIN"
        directory = scheduler.MODELS_ROOT / name
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "model_config": {"model": model},
                    "training_config": {},
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(sys, "argv", ["10_scheduler.py", "--paper-suite", "--dry-run"])
    assert scheduler.main() == 0

    lines = capsys.readouterr().out.strip().splitlines()
    steps = [line.split('\t') for line in lines]
    assert [name for name, action, _ in steps if action == 'train'] == list(scheduler.PAPER_RUN_DIRECTORIES)
    assert all('restore' != action for _, action, _ in steps)
    evaluations = [(name, command) for name, action, command in steps if action == 'evaluate']
    assert len(evaluations) == 12  # Five learned systems and four baselines, on both cohorts.
    for run in scheduler.PAPER_RUN_DIRECTORIES:
        for split in scheduler.EVALUATION_SPLITS:
            assert any(name == f'{run}:{split}' and f'--split {split}' in command for name, command in evaluations)
    predicts = [command for _, action, command in steps if action == 'predict']
    assert len(predicts) == 2
    assert all('--predict-only' in command for command in predicts)
    assert all('--predictions' not in command or 'predictions.parquet' in command for _, command in evaluations)
    assert not any('full_strat1m' in command or '143316' in command for _, _, command in steps)
    assert steps[-1][0] == 'suite_acceptance'
    assert not scheduler.LOG_DIR.exists()


def test_paper_suite_cannot_silently_become_partial(monkeypatch):
    import pytest
    scheduler = _load_scheduler()
    monkeypatch.setattr(sys, 'argv', ['10_scheduler.py', '--paper-suite', '--only', 'b0', '--dry-run'])
    with pytest.raises(ValueError, match='complete five-model'):
        scheduler.main()


def test_existing_checkpoint_skips_training_but_refreshes_both_sr_predictions(tmp_path):
    scheduler = _load_scheduler()
    directory = tmp_path / 'sr'
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps({'model_config': {'model':'RERANKER'}, 'training_config':{}}))
    (directory / 'checkpoint.pth').touch()
    plan = scheduler.build_plan([directory], paper_suite=False, variant='test',
                                splits=('test', 'test_verified'), batch_size=8, strict=True)
    assert [action for _, action, _ in plan] == ['predict', 'evaluate', 'predict', 'evaluate']
