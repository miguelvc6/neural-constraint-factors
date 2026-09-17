"""Compare existing blank scopes with consistent per-record labels in memory."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from modules.semantic_identity import SemanticEncoder, parse_raw_record
from modules.identity_encoding import SEMANTIC_COLUMNS, SLOT_NAMES
from modules.reranker_eval import CandidateConstraintEvaluator
from modules.evidence_state import build_pre_state

OUT = Path(__file__).resolve().parent
AUDIT = ROOT / "data/provenance/identity_v1/audits/decoder_verified_fix_2026-09-16"
REGISTRY = ROOT / "data/interim/constraint_registry_bounded_identity_v1_minocc100.parquet"


def main():
    started = time.monotonic()
    encoder = SemanticEncoder()
    evaluator = CandidateConstraintEvaluator(str(REGISTRY), encoder=encoder,
        assume_complete=True, constraint_scope="local", use_encoded_ids=True,
        hierarchy_path=None)
    counts = Counter()
    transitions = Counter()
    examples = []
    changed = []
    paths = sorted(path for path in (AUDIT / "semantic_chunks").glob("*.parquet")
                   if "-single." in path.name or "-oneOf." in path.name)
    for path in paths:
        file_rows = 0
        file_focus_blanks = 0
        ledger_path = ROOT / "data/interim/bounded_identity_v1_minocc100/labeled_chunks" / path.name.replace(".parquet", ".outcomes.parquet")
        ledger = {row["source_index"]: row for row in pq.read_table(ledger_path,
            columns=["source_index", "source_key", "split", "primary_pre_outcome", "primary_post_outcome",
                     "verified_fix", "target_expressible", "core_eligible"]).to_pylist()}
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            counts["parent_rows_examined"] += batch.num_rows
            file_rows += batch.num_rows
            selected = batch.filter(pc.starts_with(batch.column("object"), "bnode:"))
            for raw in selected.to_pylist():
                family, source = raw["family"], raw["source_key"]
                counts[f"focus_blank:{family}"] += 1
                file_focus_blanks += 1
                pattern = re.compile(r"^bnode:" + re.escape(source) + r":description:\d+:(.*)$")
                def normalize(value):
                    match = pattern.match(value)
                    return f"bnode:{source}:{match.group(1)}" if match else value

                duplicate = any(normalize(value) == raw["object"] and value != raw["object"]
                    for value in raw["subject_objects"])
                counts[f"focus_blank_repeated_in_subject_description:{family}"] += int(duplicate)
                native = {}
                consistent = {}
                for name in set(SEMANTIC_COLUMNS) | set(SLOT_NAMES):
                    if name not in raw:
                        continue
                    value = raw[name]
                    if isinstance(value, list):
                        native[name] = [encoder.encode(item) for item in value]
                        consistent[name] = [encoder.encode(normalize(item)) for item in value]
                    else:
                        native[name] = encoder.encode(value)
                        consistent[name] = encoder.encode(normalize(value))
                for row in (native, consistent):
                    row["local_constraint_ids"] = [row["constraint_id"]]
                    row["factor_constraint_ids"] = [row["constraint_id"]]
                    row["primary_factor_index"] = 0
                original = evaluator.evaluate_historical(SimpleNamespace(**native))
                unified = evaluator.evaluate_historical(SimpleNamespace(**consistent))
                key = lambda detail: f"{detail['pre_outcomes'][0]}->{detail['post_outcomes'][0]}"
                before, after = key(original), key(unified)
                current = ledger[raw["source_index"]]
                assert before == f"{current['primary_pre_outcome']}->{current['primary_post_outcome']}"
                counts["original_outcomes_matched_production_ledger"] += 1
                transitions[f"{family}:{before} => {after}"] += 1
                before_fix, after_fix = before == "violated->satisfied", after == "violated->satisfied"
                expressible = current["target_expressible"]
                old_core, new_core = before_fix and expressible, after_fix and expressible
                assert old_core == current["core_eligible"]
                counts[f"core_original:{family}:{current['split']}"] += int(old_core)
                counts[f"core_consistent_scope_frozen_V1:{family}:{current['split']}"] += int(new_core)
                counts[f"verified_fix_original:{family}"] += int(before_fix)
                counts[f"verified_fix_consistent_scope:{family}"] += int(after_fix)
                counts[f"primary_transition_changed:{family}"] += int(before != after)
                if before != after or len(examples) < 8:
                    states = []
                    for row in (native, consistent):
                        state, _ = build_pre_state(SimpleNamespace(**row), assume_complete=True, cast_int=True)
                        states.append(sorted(encoder.decode(value) for value in
                            state.values_for(row["subject"], row["predicate"])))
                    item = {"source_key": source, "source_index": raw["source_index"],
                            "split": current["split"], "target_expressible_frozen_V1": expressible,
                            "original_core": old_core, "consistent_scope_core": new_core,
                            "family": family, "constraint_id": raw["constraint_id"],
                            "focus": [raw[name] for name in ("subject", "predicate", "object")],
                            "historical_slots": [raw[name] for name in SLOT_NAMES],
                            "original_transition": before, "consistent_scope_transition": after,
                            "original_pre_values": states[0], "consistent_scope_pre_values": states[1]}
                    if len(examples) < 8:
                        examples.append(item)
                    if before != after:
                        changed.append(item)
        print(json.dumps({"path": path.name, "rows": file_rows, "focus_blanks": file_focus_blanks}), flush=True)
    # Inspect one actual exported row independently of the imported sidecar.
    example_path = ROOT / "data/raw/full/constraint-corrections-oneOf.tsv.gz.full.train.tsv.gz"
    with gzip.open(example_path, "rt") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number != 101:
                continue
            fields = line.rstrip("\n").split("\t")
            parsed = parse_raw_record(fields, source_key=f"{example_path.name}:101")
            description = json.loads(fields[17])
            raw_example = {"source_key": f"{example_path.name}:101", "focus": fields[2:5],
                "deletion": fields[9:12], "addition": fields[13:16],
                "description_owner": description["id"],
                "description_values_for_focus_property": description["facts"][fields[3]],
                "parsed_focus_object": parsed.roles[2],
                "parsed_description_values": [obj for pred, obj in parsed.facts_by_owner[parsed.roles[0]]
                                              if pred == parsed.roles[1]]}
            assert raw_example["focus"][2] == raw_example["deletion"][2] == raw_example["description_values_for_focus_property"][0]
            break
    payload = {"counts": dict(sorted(counts.items())), "transitions": dict(sorted(transitions.items())),
        "raw_example": raw_example, "examples": examples, "changed_rows": changed,
        "runtime_seconds": time.monotonic() - started,
        "scope": "Six oneOf/single semantic source shards; every focus-blank row among those families. Primary-only counterfactual, no production mutation, no new snak-kind assumptions, no secondary/full-corpus-change claim."}
    removed_core = {row["source_key"] for row in changed if row["original_core"] and not row["consistent_scope_core"]}
    materialized_membership = {}
    for split in ("train", "val", "test"):
        keys = pq.read_table(ROOT / f"data/interim/bounded_identity_v1_minocc100/df_{split}.parquet",
                             columns=["source_key"])["source_key"]
        materialized_membership[split] = keys.filter(pc.is_in(keys, value_set=__import__('pyarrow').array(sorted(removed_core)))).to_pylist()
    assert set().union(*(set(value) for value in materialized_membership.values())) == removed_core
    payload["removed_core_rows_confirmed_in_materialized_files"] = materialized_membership
    (OUT / "training_dataset_blank_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"counts": payload["counts"], "transitions": payload["transitions"],
                      "runtime_seconds": payload["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
