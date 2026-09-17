"""Read-only full-parent scan for blank-label splits across input/edit fields."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from modules.semantic_identity import SemanticEncoder, ROLE_NAMES
from modules.identity_encoding import SLOT_NAMES
from modules.reranker_eval import CandidateConstraintEvaluator

OUT = Path(__file__).resolve().parent
AUDIT = ROOT / "data/provenance/identity_v1/audits/decoder_verified_fix_2026-09-16"
INTERIM = ROOT / "data/interim/bounded_identity_v1_minocc100"
FACT_COLUMNS = ("subject_predicates", "subject_objects", "object_predicates", "object_objects",
                "other_entity_predicates", "other_entity_objects", "described_owners")
TERM_COLUMNS = (*ROLE_NAMES, *SLOT_NAMES, *FACT_COLUMNS)


def main():
    started = time.monotonic()
    encoder = SemanticEncoder()
    evaluator = CandidateConstraintEvaluator(str(ROOT / "data/interim/constraint_registry_bounded_identity_v1_minocc100.parquet"),
        encoder=encoder, assume_complete=True, constraint_scope="local", use_encoded_ids=True,
        hierarchy_path=ROOT / "data/static/wikidata-p279-2018-07-01.v2.json", require_hierarchy=True)
    counts = Counter()
    transitions = Counter()
    changed = []
    exposed = []
    columns = ["source_index", "source_key", "constraint_id", "family", "split", *TERM_COLUMNS]
    for path in sorted((AUDIT / "semantic_chunks").glob("*.parquet")):
        ledger = {row["source_index"]: row for row in pq.read_table(
            INTERIM / "labeled_chunks" / path.name.replace(".parquet", ".outcomes.parquet"),
            columns=["source_index", "source_key", "split", "primary_pre_outcome", "primary_post_outcome",
                     "verified_fix", "target_expressible", "core_eligible"]).to_pylist()}
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
            counts["parent_rows_scanned"] += batch.num_rows
            mask = np.zeros(batch.num_rows, dtype=bool)
            for name in TERM_COLUMNS:
                column = batch.column(name)
                if name in FACT_COLUMNS:
                    flat = pc.list_flatten(column)
                    if pa.types.is_null(flat.type):
                        continue
                    parent_indices = pc.list_parent_indices(column)
                    indexes = parent_indices.filter(pc.starts_with(flat, "bnode:")).to_numpy()
                    mask[indexes] = True
                else:
                    mask |= pc.starts_with(column, "bnode:").to_numpy(zero_copy_only=False)
            for raw in batch.filter(mask).to_pylist():
                source = raw["source_key"]
                counts["rows_containing_any_blank"] += 1
                prefix = f"bnode:{source}:"
                pattern = re.compile(r"^description:(\d+):(.*)$")
                by_label = defaultdict(set)
                source_domains = defaultdict(set)
                def normalize(value):
                    if not value.startswith(prefix):
                        return value
                    rest = value[len(prefix):]
                    match = pattern.match(rest)
                    return prefix + match.group(2) if match else value
                for name in TERM_COLUMNS:
                    values = raw[name] if isinstance(raw[name], list) else [raw[name]]
                    for value in values:
                        if not value.startswith(prefix):
                            continue
                        by_label[normalize(value)].add(value)
                        source_domains[normalize(value)].add(name)
                aliases = {label: values for label, values in by_label.items() if len(values) > 1}
                if not aliases:
                    continue
                family = raw["family"]
                counts["rows_with_split_blank_label"] += 1
                counts[f"split_blank_label_family:{family}"] += 1
                role_edit_alias = any(any(name in (*ROLE_NAMES, *SLOT_NAMES) for name in source_domains[label])
                                      for label in aliases)
                description_only = not role_edit_alias
                counts["rows_with_role_or_edit_description_alias"] += int(role_edit_alias)
                counts["rows_with_description_only_alias"] += int(description_only)
                native = {}
                consistent = {}
                for name in ("constraint_id", *TERM_COLUMNS):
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
                before = evaluator.evaluate_historical(SimpleNamespace(**native))
                after = evaluator.evaluate_historical(SimpleNamespace(**consistent))
                transition = lambda detail: f"{detail['pre_outcomes'][0]}->{detail['post_outcomes'][0]}"
                old, new = transition(before), transition(after)
                current = ledger[raw["source_index"]]
                assert old == f"{current['primary_pre_outcome']}->{current['primary_post_outcome']}", (source, old, current)
                counts["original_primary_outcomes_matched_production_ledger"] += 1
                old_fix, new_fix = old == "violated->satisfied", new == "violated->satisfied"
                old_core = old_fix and current["target_expressible"]
                new_core = new_fix and current["target_expressible"]
                assert old_core == current["core_eligible"]
                transitions[f"{family}:{old} => {new}"] += 1
                item = {"source_key": source, "source_index": raw["source_index"],
                    "family": family, "split": current["split"],
                    "role_or_edit_alias": role_edit_alias,
                    "original_transition": old, "consistent_scope_transition": new,
                    "target_expressible_frozen_V1": current["target_expressible"],
                    "original_core": old_core, "consistent_scope_core": new_core,
                    "split_blank_terms": {label: sorted(values) for label, values in aliases.items()}}
                exposed.append(item)
                if old != new:
                    changed.append(item)
                    counts["rows_with_changed_primary_transition"] += 1
                if old_fix != new_fix:
                    counts[f"verified_{'added' if new_fix else 'removed'}:{family}:{current['split']}"] += 1
                if old_core != new_core:
                    counts[f"core_{'added' if new_core else 'removed'}:{family}:{current['split']}"] += 1
        print(json.dumps({"file": path.name, "rows_scanned": counts["parent_rows_scanned"],
                          "split_blank_rows": counts["rows_with_split_blank_label"]}), flush=True)
    result = {"counts": dict(sorted(counts.items())), "transitions": dict(sorted(transitions.items())),
        "exposed_rows": exposed, "changed_rows": changed, "runtime_seconds": time.monotonic() - started,
        "scope": "Full 1,910,794 parent-row exposure scan, primary-only in-memory counterfactual for split labels. No snak-kind reinterpretation, V1 refit, production edits, or secondary-label rescan. Description-only equal-label identity requires separate source-producer verification."}
    (OUT / "training_dataset_blank_full_scan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"exposed_rows", "changed_rows"}}, indent=2))


if __name__ == "__main__":
    main()
