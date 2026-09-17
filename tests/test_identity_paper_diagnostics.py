import importlib.util
from pathlib import Path
from types import SimpleNamespace


def test_deletion_diagnostic_uses_output_roles_for_lossless_semantic_ids():
    path = Path(__file__).resolve().parents[1] / 'scripts/analyze_deletion_degeneracy.py'
    spec = importlib.util.spec_from_file_location('identity_deletion_diagnostic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    row = SimpleNamespace(subject=1000001, predicate=2000002, object=3000003)
    vocabulary = SimpleNamespace(role_classes={0:10,1:11,2:12})
    assert module._h1_slots(row, vocabulary) == [0,0,0,10,11,12]
    assert module._h1_slots(row) == [0,0,0,1000001,2000002,3000003]
