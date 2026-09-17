"""Read-only semantic probes; expected results derived from pinned WQC sources.

Run: TMPDIR=$PWD/data/tmp PYTHONPATH=src .venv/bin/python \
    reports/semantic_audit_2026-09-16/constraint_diagnostics.py

This is not an execution of the PHP checker. The independent graph oracle
implements its ordinary-value, rank-free rules, with the project's declared
whole-subject primary aggregation and closed-world represented-node boundary.
"""
from __future__ import annotations

import json
import argparse
import random
from pathlib import Path
from types import SimpleNamespace

from modules.class_hierarchy import ClassHierarchy
from modules.constraint_checkers import EvidenceState, evaluate_constraint_outcome, parse_constraint_instance
from modules.evidence_state import build_pre_state

OUT = Path(__file__).parent
P, INV, P31, P279 = 1100, 1200, 1031, 1279
SELECTORS = {"instance": "Q21503252", "subclass": "Q21514624", "either": "Q30208840"}


def resolve(raw):
    if raw.startswith("Q"):
        return int(raw[1:])
    if raw.startswith("P"):
        return 1000 + int(raw[1:])
    return 999999


def definition(family, selector="instance", extra=()):
    params = []
    if family in {"inverse", "conflictWith", "itemRequiresStatement", "valueRequiresStatement"}:
        params += [("P2306", "P200")]
    if family in {"conflictWith", "itemRequiresStatement", "valueRequiresStatement", "oneOf"}:
        params += [("P2305", "Q2"), ("P2305", "Q3")]
    if family in {"type", "valueType"}:
        params += [("P2308", "Q3"), ("P2309", SELECTORS[selector])]
    params += list(extra)
    return parse_constraint_instance(
        constraint_id=999, constraint_type=family, constraint_type_id=10000,
        constrained_property_raw="P100", param_predicates_raw=[p for p, _ in params],
        param_objects_raw=[o for _, o in params], resolve_id=resolve,
        p31_predicate=P31, p279_predicate=P279,
    )


def state(facts, *, subject=1, obj=2, term_kind=None):
    return EvidenceState(
        facts_by_entity=facts, predicates_present={s: set(f) for s, f in facts.items()},
        assume_complete=True, missing_edits=set(), focus_subject=subject,
        focus_predicate=P, focus_object=obj, other_subject=0, other_predicate=0, other_object=0,
        term_kind=term_kind,
    )


def oracle(facts, family, selector):
    values = facts[1].get(P, set())
    if not values:
        return "satisfied"

    def closure(start):
        seen, todo = set(), [start]
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            todo.extend(facts[node].get(P279, set()) - seen)
        return seen

    def typed(entity):
        relations = [P31] if selector == "instance" else [P279] if selector == "subclass" else [P31, P279]
        return any(3 in closure(cls) for relation in relations for cls in facts[entity].get(relation, set()))

    if family == "single":
        good = len(values) <= 1
    elif family == "oneOf":
        good = values <= {2, 3}
    elif family == "conflictWith":
        good = not (facts[1].get(INV, set()) & {2, 3})
    elif family == "itemRequiresStatement":
        good = bool(facts[1].get(INV, set()) & {2, 3})
    elif family == "valueRequiresStatement":
        good = all(facts[v].get(INV, set()) & {2, 3} for v in values)
    elif family in {"inverse", "symmetric"}:
        reverse = P if family == "symmetric" else INV
        good = all(1 in facts[v].get(reverse, set()) for v in values)
    elif family == "distinct":
        good = not any(values & facts[s].get(P, set()) for s in facts if s != 1)
    elif family == "type":
        good = typed(1)
    elif family == "valueType":
        good = all(typed(v) for v in values)
    else:
        raise ValueError(family)
    return "satisfied" if good else "violated"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT / "constraint_diagnostics_after_fixes.json")
    args = parser.parse_args()
    rng = random.Random(20260916)
    hierarchy = ClassHierarchy(parents={}, complete={})
    results = {"reference_revision": "e58668f5d76db19681c1f38e6a2f6d818da35faa", "scope": "Ordinary concrete values; every node represented; no ranks, qualifiers, snaks, multiplicity, external facts, or unresolved edits; whole-subject primary aggregation retained", "random_comparisons": {}, "focused_probes": []}
    families = ["conflictWith", "inverse", "symmetric", "itemRequiresStatement", "valueRequiresStatement", "oneOf", "single", "type", "valueType", "distinct"]
    for family in families:
        for selector in (SELECTORS if family in {"type", "valueType"} else ["instance"]):
            constraint = definition(family, selector)
            record = {"checks": 1000, "mismatches": 0, "examples": []}
            for _ in range(record["checks"]):
                facts = {s: {p: {o for o in range(1, 5) if rng.random() < 0.18} for p in [P, INV, P31, P279]} for s in range(1, 5)}
                got = evaluate_constraint_outcome(state(facts), constraint, hierarchy=hierarchy).value
                expected = oracle(facts, family, selector)
                if got != expected:
                    record["mismatches"] += 1
                    if len(record["examples"]) < 3:
                        record["examples"].append({"facts": {s: {p: sorted(v) for p, v in f.items()} for s, f in facts.items()}, "actual": got, "expected": expected})
            results["random_comparisons"][f"{family}/{selector}"] = record

    for family in ["type", "valueType"]:
        for selector in ["subclass", "either"]:
            facts = {3: {P: {3}}}
            got = evaluate_constraint_outcome(state(facts, subject=3, obj=3), definition(family, selector), hierarchy=hierarchy).value
            results["focused_probes"].append({"case": f"reflexive_{family}_{selector}", "facts": {"Q3": {"P100": ["Q3"]}}, "actual": got, "expected": "violated", "reference": "TypeCheckerHelper.php:166-198 requires an actual first P31/P279 edge"})

    for family in ["inverse", "symmetric", "valueRequiresStatement", "valueType"]:
        facts = {1: {P: {999999}}}  # known literal ID, deliberately no outgoing description
        got = evaluate_constraint_outcome(state(facts, obj=999999, term_kind=lambda value: "literal" if value == 999999 else "entity"), definition(family), hierarchy=hierarchy).value
        results["focused_probes"].append({"case": f"known_literal_{family}", "facts": {"Q1": {"P100": ['"literal"']}}, "actual": got, "expected": "violated", "reference": "Each WQC checker explicitly rejects non-EntityIdValue before entity lookup"})

    for scope, expected_valid in [("Q46466787", True), ("Q54828448", False)]:
        c = definition("single", extra=[("P4680", scope)])
        results["focused_probes"].append({"case": f"scope_{scope}", "actual_definition_valid": c.definition_valid, "expected_definition_valid": expected_valid, "invalid_reason": c.invalid_reason})
    c = definition("single", extra=[("P4680", "Q46466787"), ("P4680", "Q46466783")])
    results["focused_probes"].append({"case": "scope_main_and_qualifier", "actual_definition_valid": c.definition_valid, "expected_definition_valid": True, "invalid_reason": c.invalid_reason})
    c = definition("single", extra=[("P2303", "P999")])
    results["focused_probes"].append({"case": "property_entity_exception", "actual_definition_valid": c.definition_valid, "expected_definition_valid": True, "invalid_reason": c.invalid_reason})

    row = SimpleNamespace(subject=1, predicate=P, object=2, other_subject=0, other_predicate=0, other_object=0,
                          subject_predicates=[P, P], subject_objects=[2, 2], object_predicates=[], object_objects=[],
                          other_entity_predicates=[], other_entity_objects=[], described_owners=[1])
    projected, _ = build_pre_state(row, assume_complete=True, cast_int=True)
    results["focused_probes"].append({"case": "two_distinct_statements_same_main_value", "source_statement_ids": ["Q1-a", "Q1-b"],
                                      "source_main_values": [["Q1", "P100", "Q2"], ["Q1", "P100", "Q2"]],
                                      "projected_value_count": len(projected.values_for(1, P)),
                                      "actual": evaluate_constraint_outcome(projected, definition("single")).value,
                                      "expected_full_statement_semantics": "violated",
                                      "classification": "Declared source-projection limitation; statement IDs/ranks are not present in current data, so this is not an error-rate estimate"})

    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"random_comparisons": {k: {"checks": v["checks"], "mismatches": v["mismatches"]} for k, v in results["random_comparisons"].items()}, "focused_probes": results["focused_probes"]}, indent=2))


if __name__ == "__main__":
    main()
