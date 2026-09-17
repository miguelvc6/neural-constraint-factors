import importlib.util
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sr_selection_test', ROOT / 'scripts/report_sr_candidate_selection.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_sr_selection_uses_same_safety_and_non_vacuity_predicates():
    rows = []
    for pfr, srr, delta, disruption, eppf in (
        (1, 0, 0, 1, 0),  # deletion: safe but vacuous
        (1, 0, 1, 2, 1),  # safe and preserving
        (1, 1, 1, 1, 1),  # secondary regression
        (0, 0, 0, 1, 0),  # no primary fix
        (1, 0, -1, 1, 1), # local regression
        (1, 0, 1, 3, 1),  # excessive disruption
    ):
        rows.append({f'metric_{key}_numerator': value for key, value in zip(
            ('pfr','srr','delta_local_satisfaction','disruption','eppf'),
            (pfr,srr,delta,disruption,eppf))})
    result = report.selection_rates(pd.DataFrame(rows), 2)
    assert result['selected_safe_count'] == 2
    assert result['selected_non_vacuous_safe_count'] == 1
    assert result['selected_safe_rate'] == pytest.approx(1 / 3)


def test_sr_authentication_rejects_stale_source(tmp_path, monkeypatch):
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    (tmp_path / 'checkpoint').write_text('changed')
    with pytest.raises(ValueError, match='identity changed'):
        report.authenticate({'path': 'checkpoint', 'sha256': 'old'})
