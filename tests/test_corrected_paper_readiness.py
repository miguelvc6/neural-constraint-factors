import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_readiness_module():
    path = ROOT / "scripts" / "check_corrected_paper_readiness.py"
    spec = importlib.util.spec_from_file_location("corrected_paper_readiness_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selector_rerun_tolerance_accepts_ties_but_rejects_selector_drift() -> None:
    module = _load_readiness_module()
    expected = {"value": 0.6, "numerator": 60_000, "denominator": 100_000}
    tied_rerun = {"value": 0.6002, "numerator": 60_020, "denominator": 100_000}
    wrong_selector = {"value": 0.62, "numerator": 62_000, "denominator": 100_000}

    assert module._metric_within_selector_tolerance(expected, expected)
    assert module._metric_within_selector_tolerance(tied_rerun, expected)
    assert not module._metric_within_selector_tolerance(wrong_selector, expected)


def test_fidelity_counts_require_complete_exact_operations() -> None:
    module = _load_readiness_module()
    targets = np.array(
        [
            [1, 2, 3, 0, 0, 0],
            [0, 0, 0, 4, 5, 6],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=np.int64,
    )
    predictions = np.array(
        [
            [1, 2, 3, 0, 0, 0],
            [0, 0, 0, 4, 99, 6],
            [7, 8, 0, 10, 11, 12],
        ],
        dtype=np.int64,
    )

    assert module._fidelity_counts(predictions, targets) == (2, 1, 2)


def test_table_row_guard_accepts_whitespace_but_rejects_metric_drift() -> None:
    module = _load_readiness_module()
    table = module._normalise_tex(
        r"A1  & \textbf{0.6890} & \underline{0.6689} & 0.6788 \\"
    )

    module._require_table_row(
        table,
        "tab:main-results",
        ["A1", "0.6890", "0.6689", "0.6788"],
    )
    with pytest.raises(ValueError, match="does not match artifacts"):
        module._require_table_row(
            table,
            "tab:main-results",
            ["A1", "0.6890", "0.6689", "0.6787"],
        )


def test_readiness_fidelity_grounds_aliases_and_counts_partial_and_unexpressible_edits():
    from types import SimpleNamespace
    from modules.identity_encoding import IdentityEncoder, OutputVocabulary, SLOT_NAMES
    from modules.semantic_identity import ROLE_NAMES
    encoder = IdentityEncoder({'': 0, 'Q1': 1, 'P7': 2, 'Q2': 3, 'unknown':20,
                               **{role: 10 + i for i, role in enumerate(ROLE_NAMES)}})
    payload = {'fingerprint':'readiness-fixture', 'role_tokens':[{'encoder_id':10+i, 'role_index':i} for i in range(6)],
               'entity_constant_classes':[{'encoder_id':1, 'semantic_term':'wd:Q1'},
                                           {'encoder_id':3, 'semantic_term':'wd:Q2'}],
               'predicate_constant_classes':[{'encoder_id':2, 'semantic_term':'wd:P7'}],
               'per_slot':[{'class_ids':[0,2,11,14] if i in (1,4) else [0,1,3,10,12,13,15],
                            'role_indices':[1,4] if i in (1,4) else [0,2,3,5]} for i in range(6)]}
    vocab = OutputVocabulary(payload, encoder)
    roles = [encoder.encode(x, add_new=True) for x in ('wd:Q1','wd:P7','wd:Q2','','','')]
    base = {**dict(zip(ROLE_NAMES,roles)), **dict(zip(('historical_' + x for x in SLOT_NAMES), roles[:3] + [0]*3))}
    missing = {**base, 'historical_add_object':encoder.encode('wd:Q999', add_new=True)}
    predictions = np.array([[10,11,12,0,0,0], [1,2,3,0,0,0], [10,11,0,0,0,0], [0,0,0,0,0,0]])
    module = _load_readiness_module()
    counts = module._semantic_counts([SimpleNamespace(**r) for r in (base,base,base,missing)], predictions, vocab)
    assert counts.tolist() == [[1,0,0],[1,0,0],[0,1,1],[0,0,1]]
    with pytest.raises(ValueError):
        module._semantic_counts([SimpleNamespace(**base)] * 5, predictions, vocab)


def test_readiness_requires_unexpressible_stratum_without_filtering():
    import pandas as pd
    module = _load_readiness_module()
    rows = pd.DataFrame({'target_expressible':[True,False]})
    events = np.array([[1,0,0],[0,1,1]])
    analysis = {'prediction_filtering':False, 'strata': {
        'overall':{'rows':2,'micro_tp':1,'micro_fp':1,'micro_fn':1},
        'all_verified':{'rows':2,'micro_tp':1,'micro_fp':1,'micro_fn':1},
        'core':{'rows':1,'micro_tp':1},
        'verified_unexpressible':{'rows':1,'micro_fp':1,'micro_fn':1}}}
    module._check_identity_strata('A1', {'identity_analysis':analysis}, rows, events)
    del analysis['strata']['verified_unexpressible']
    with pytest.raises(ValueError, match='incomplete identity stratum'):
        module._check_identity_strata('A1', {'identity_analysis':analysis}, rows, events)
