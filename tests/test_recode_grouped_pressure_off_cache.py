"""Contract checks for fixed-candidate pressure-off feature recoding."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("RECODE_GROUPED_PRESSURE_OFF_SOURCE",
                             ROOT / "scripts/recode_grouped_pressure_off_cache.py"))
spec = importlib.util.spec_from_file_location("recode_grouped_pressure_off_cache", SOURCE)
recoder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = recoder
spec.loader.exec_module(recoder)


class FixedPoolContractTest(unittest.TestCase):
    def test_preserved_tensor_change_is_detected(self):
        before = {"candidates": torch.tensor([[0, 1, 2, 3, 4, 5]]),
                  "events": [{"safe": True, "reason": None}]}
        changed = {"events": before["events"], "candidates": before["candidates"].clone()}
        self.assertEqual(recoder.stable_digest(before), recoder.stable_digest(changed))
        changed["candidates"][0, 0] = 7
        self.assertNotEqual(recoder.stable_digest(before), recoder.stable_digest(changed))

    def test_source_chunk_tamper_rejected_before_recode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            split = root / "train"
            split.mkdir()
            contract = {"schema_version": 1, "parents": {"a1": {}, "b0": {}}}
            recoder.cache_builder.atomic_json(root / "manifest.json", contract)
            split_contract = {"schema_version": 1, "split": "train",
                "cache_contract_sha256": recoder.cache_builder.digest_json(contract)}
            recoder.cache_builder.atomic_json(split / "manifest.json", split_contract)
            chunk = split / "chunk-00000.pt"
            chunk.write_bytes(b"source chunk")
            chunk_hash = recoder.cache_builder.sha256_file(chunk)
            recoder.cache_builder.atomic_json(chunk.with_suffix(".json"), {
                "schema_version": 1,
                "split_manifest_sha256": recoder.cache_builder.digest_json(split_contract),
                "begin": 0, "end": 1, "bytes": chunk.stat().st_size,
                "sha256": chunk_hash})
            recoder.cache_builder.atomic_json(split / "summary.json", {
                "schema_version": 1, "split": "train", "status": "complete",
                "manifest_sha256": recoder.cache_builder.sha256_file(split / "manifest.json"),
                "rows": 1, "chunks": [{"path": chunk.name, "sha256": chunk_hash, "rows": 1}]})
            recoder.verified_source(root, "train")
            chunk.write_bytes(b"changed chunk")
            with self.assertRaisesRegex(ValueError, "chunk receipt mismatch"):
                recoder.verified_source(root, "train")


if __name__ == "__main__":
    unittest.main()
