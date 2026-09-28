"""Cache contracts that prevent label leakage, alignment mistakes and stale resume."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_factor_consequence_cache.py"
SPEC = importlib.util.spec_from_file_location("factor_consequence_cache_tested", SCRIPT)
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)
try:
    import torch
except ImportError:
    torch = None


def candidate(i):
    return (i, 1, 2, 0, 0, 0)


class CandidateContractTests(unittest.TestCase):
    def test_equal_model_budget_and_cap(self):
        values, origins = cache.merge_candidate_sources(
            [candidate(i) for i in (1, 2, 3)],
            [candidate(i) for i in range(10, 20)],
            [candidate(i) for i in range(20, 30)])
        self.assertEqual(len(values), 8)
        self.assertEqual({name: origins.count(name) for name in set(origins)},
                         {"deterministic": 2, "a1": 3, "b0": 3})

    def test_duplicates_do_not_exhaust_available_budget(self):
        values, origins = cache.merge_candidate_sources(
            [candidate(1)], [candidate(i) for i in range(1, 12)],
            [candidate(i) for i in range(1, 12)], reverse=True)
        self.assertEqual(len(values), 8)
        self.assertEqual(len(set(values)), 8)
        self.assertEqual(origins[1], "b0")

    def test_no_gold_or_validator_inputs_accepted(self):
        with self.assertRaises(TypeError):
            cache.merge_candidate_sources([], [], [], gold_slots=candidate(1))
        with self.assertRaises(TypeError):
            cache.merge_candidate_sources([], [], [], validator_scores=[])

    def test_unknown_is_not_satisfied_or_dropped(self):
        self.assertEqual(cache.encode_outcomes([True, True, False, False],
                                             [False, True, False, True]), [0, 1, 2, 2])
        with self.assertRaises(ValueError):
            cache.encode_outcomes([True], [])

    def test_entropy_detects_constant_labels(self):
        self.assertEqual(cache.entropy([100, 0, 0]), 0.0)
        self.assertAlmostEqual(cache.entropy([50, 50]), 1.0)


class ResumeContractTests(unittest.TestCase):
    def test_manifest_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            cache.ensure_manifest(path, {"source": "a"})
            cache.ensure_manifest(path, {"source": "a"})
            with self.assertRaises(ValueError):
                cache.ensure_manifest(path, {"source": "b"})

    def test_chunk_checksum_and_contract_verified_before_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "chunk-00000.pt"
            expected = {"begin": 0, "end": 10, "source": "fixed"}
            self.assertFalse(cache.valid_chunk(path, expected))
            path.write_bytes(b"complete chunk")
            self.assertFalse(cache.valid_chunk(path, expected))
            cache.atomic_json(path.with_suffix(".json"),
                              {**expected, "sha256": cache.sha256_file(path)})
            self.assertTrue(cache.valid_chunk(path, expected))
            with self.assertRaises(ValueError):
                cache.valid_chunk(path, {**expected, "source": "different"})
            path.write_bytes(b"corruption")
            with self.assertRaises(ValueError):
                cache.valid_chunk(path, expected)


@unittest.skipIf(torch is None, "Torch runtime required for tensor alignment tests")
class FrozenFeatureTests(unittest.TestCase):
    def graph(self):
        # Three base nodes and one factor; role edges reach only base nodes.
        return SimpleNamespace(x=torch.tensor([10, 20, 30, 40]),
            factor_node_index=torch.tensor([3]), role_flags=torch.tensor([1, 2, 4, 0]),
            edge_index=torch.tensor([[0, 1, 3, 3, 3], [1, 2, 1, 0, 2]]),
            edge_index_non_flattened=torch.tensor([[0], [2]]),
            edge_type=torch.tensor([0, 1, 4, 5, 6]))

    def test_b0_scopes_use_corresponding_base_embeddings(self):
        a, b = self.graph(), self.graph()
        self.assertEqual(cache.assert_base_alignment(a, b), 3)
        nodes = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [99., 99.]])
        features = cache.extract_scope_features(a, nodes, 3)
        torch.testing.assert_close(features[0, :6], torch.tensor([3., 4., 1., 2., 5., 6.]))
        b.x[0] = 11
        with self.assertRaises(ValueError):
            cache.assert_base_alignment(a, b)

    def test_scope_alignment_rejects_factor_destinations(self):
        graph = self.graph()
        graph.edge_index[1, -1] = 3
        with self.assertRaises(ValueError):
            cache.extract_scope_features(graph, torch.zeros(4, 2), 3)

    def test_hash_preserves_order_shape_and_value(self):
        self.assertNotEqual(cache.tensor_hash(torch.tensor([1, 2])),
                            cache.tensor_hash(torch.tensor([2, 1])))
        self.assertNotEqual(cache.tensor_hash(torch.tensor([1, 2])),
                            cache.tensor_hash(torch.tensor([[1, 2]])))


if __name__ == "__main__":
    unittest.main()
