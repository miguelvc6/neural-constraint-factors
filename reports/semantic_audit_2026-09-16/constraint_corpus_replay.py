"""Replay the three primary subclass-reflexivity exposures without changing artifacts."""
from pathlib import Path
import importlib.util
import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.dataset as ds

from modules import constraint_checkers as cc
from modules.identity_encoding import IdentityEncoder, OutputVocabulary
from modules.identity_pipeline import prepare_registry, load_raw_registry, intern_record, encode_record, label_record

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
pa.set_cpu_count(2)
spec = importlib.util.spec_from_file_location("identity_builder_audit", ROOT / "scripts/build_identity_dataset.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
source_indices = [x["source_index"] for x in json.loads((OUT / "dataset_exposure_scan.json").read_text())["reflexive_primary_exposures"]]
raw_rows = ds.dataset(builder.AUDIT / "semantic_chunks", format="parquet").to_table(filter=ds.field("source_index").isin(source_indices)).to_pylist()
assert len(raw_rows) == len(source_indices)
ledger_paths = list((ROOT / "data/interim/bounded_identity_v1_minocc100/labeled_chunks").glob("*.outcomes.parquet"))
ledger = {r["source_index"]: r for r in ds.dataset(ledger_paths, format="parquet").to_table(filter=ds.field("source_index").isin(source_indices)).to_pylist()}

# A lossless small interner gives the identical semantic equalities without loading
# the complete 8-million-term table. Retained neural/V1 mappings remain frozen.
encoder = IdentityEncoder.from_feature_file(builder.FEATURES)
registry = prepare_registry(encoder, load_raw_registry(builder.REGISTRY))
for node in json.loads(builder.HIERARCHY.read_text())["records"]:
    encoder.encode(node, add_new=True)
for row in raw_rows:
    intern_record(encoder, row)
encoder.output_vocab_payload = json.loads((builder.FOLLOWUP / "verified_train_vocab.json").read_text())
encoder.freeze()
vocab = OutputVocabulary(encoder.output_vocab_payload, encoder)
evaluator = builder.make_evaluator(encoder)
original_type_relation = cc._type_relation


def strict_type_relation(state, entity, constraint, hierarchy):
    if constraint.selector == "instance":
        return original_type_relation(state, entity, constraint, hierarchy)
    allowed = set(constraint.allowed_classes)
    p279 = constraint.p279_predicate
    if not allowed or not p279 or hierarchy is None:
        return cc.ValidationOutcome.UNKNOWN
    # All fixed-background nodes are interned above. Use exactly the same
    # effective adjacency and completeness policy as ClassHierarchy.reachable.
    background = set(hierarchy.parents.get(entity, set()))
    deleted = {(s, p, o) for s, p, o in state.applied_deletions}
    background = {v for v in background if (entity, p279, v) not in deleted}
    parents = background | set(state.values_for(entity, p279))
    direct_complete = hierarchy.direct_complete.get(entity, False) or state.property_complete(entity, p279)
    traversals = [hierarchy.reachable(parent, allowed, state=state, p279_predicate=p279) for parent in parents]
    if cc.ValidationOutcome.SATISFIED in traversals:
        return cc.ValidationOutcome.SATISFIED
    subclass = cc.ValidationOutcome.VIOLATED if direct_complete and all(x == cc.ValidationOutcome.VIOLATED for x in traversals) else cc.ValidationOutcome.UNKNOWN
    if constraint.selector == "subclass":
        return subclass
    instance = original_type_relation(state, entity, replace(constraint, selector="instance"), hierarchy)
    if cc.ValidationOutcome.SATISFIED in {instance, subclass}:
        return cc.ValidationOutcome.SATISFIED
    return cc.ValidationOutcome.VIOLATED if instance == subclass == cc.ValidationOutcome.VIOLATED else cc.ValidationOutcome.UNKNOWN


results = []
for raw in sorted(raw_rows, key=lambda r: r["source_index"]):
    row = encode_record(raw, encoder, vocab, registry)
    before = label_record(row, evaluator)
    cc._type_relation = strict_type_relation
    try:
        after = label_record(row, evaluator)
    finally:
        cc._type_relation = original_type_relation
    fields = ["primary_pre_outcome", "primary_post_outcome", "verified_fix", "core_eligible", "target_expressible"]
    assert all(before[k] == ledger[raw["source_index"]][k] for k in fields), "Current evaluator must reproduce generated ledger"
    changed_factors = []
    for i, constraint_id in enumerate(row["factor_constraint_ids"]):
        old = (before["factor_outcome_pre"][i], before["factor_outcome_post_gold"][i])
        new = (after["factor_outcome_pre"][i], after["factor_outcome_post_gold"][i])
        if old != new:
            changed_factors.append({"constraint_id": encoder.decode(constraint_id), "position": i, "is_primary": i == row["primary_factor_index"], "current_pre_post": old, "strict_pre_post": new})
    results.append({"source_index": raw["source_index"], "source_key": raw["source_key"], "split": raw["split"], "raw": raw,
                    "current": {k: before[k] for k in fields}, "strict_subclass": {k: after[k] for k in fields},
                    "changed_factors": changed_factors})

payload = {"comparison": "Only substitute actual-first-P279-edge subclass relation; preserve local/fixed-background union, tombstones, completeness, whole-subject aggregation, all other validators, and frozen V1.",
           "current_outcomes_match_generated_ledger": True,
           "rows": results, "summary": {"replayed": len(results), "primary_pre_changes": sum(r["current"]["primary_pre_outcome"] != r["strict_subclass"]["primary_pre_outcome"] for r in results),
                                              "primary_post_changes": sum(r["current"]["primary_post_outcome"] != r["strict_subclass"]["primary_post_outcome"] for r in results),
                                              "verified_fix_membership_changes": sum(r["current"]["verified_fix"] != r["strict_subclass"]["verified_fix"] for r in results),
                                              "core_membership_changes": sum(r["current"]["core_eligible"] != r["strict_subclass"]["core_eligible"] for r in results)}}
(OUT / "constraint_corpus_replay.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"summary": payload["summary"], "rows": [{k: v for k, v in r.items() if k != "raw"} for r in results]}, indent=2))
