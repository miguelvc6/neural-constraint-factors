"""Semantic fidelity and fixed-population strata for identity generations."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

from modules.identity_encoding import OutputVocabulary, SLOT_NAMES
from modules.semantic_identity import ROLE_NAMES


def semantic_fidelity(row, slots: Sequence[int], vocabulary: OutputVocabulary) -> dict:
    grounded = vocabulary.ground(slots, [getattr(row, name) for name in ROLE_NAMES])
    gold = [int(getattr(row, f"historical_{name}")) for name in SLOT_NAMES]
    result = {"actions": {}, "malformed_operations": 0, "ungrounded_operations": 0,
              "exact_semantic_action": True, "grounding_statuses": list(grounded.statuses)}
    for kind, offset in (("add", 0), ("del", 3)):
        predicted = tuple(grounded.semantic_slots[offset:offset + 3])
        target = tuple(gold[offset:offset + 3])
        raw = grounded.raw_slots[offset:offset + 3]
        requested = any(raw)
        target_present = any(target)
        if target_present and not all(target):
            raise ValueError("Historical source action is partial")
        statuses = grounded.statuses[offset:offset + 3]
        executable = all(predicted) and all(value in {"role", "constant"} for value in statuses)
        malformed = requested and not all(raw)
        ungrounded = requested and any(value in {"illegal_class", "missing_role"} for value in statuses)
        match = executable and predicted == target
        # A requested malformed/ungrounded operation cannot earn fidelity by
        # disappearing. It is one false positive; a missed target is also FN.
        result["actions"][kind] = {"tp": int(match), "fp": int(requested and not match),
                                    "fn": int(target_present and not match)}
        result["malformed_operations"] += int(malformed)
        result["ungrounded_operations"] += int(ungrounded)
        result["exact_semantic_action"] &= bool(match or (not requested and not target_present))
    return result


class IdentityReportAccumulator:
    """Pooled and per-type/action/cohort reporting without outcome selection."""

    def __init__(self, vocabulary: OutputVocabulary):
        self.vocabulary = vocabulary
        self.groups = defaultdict(Counter)

    def update(self, row, slots, instance):
        fidelity = semantic_fidelity(row, slots, self.vocabulary)
        strata = ["overall", f"type:{row.constraint_type}", f"historical_action:{getattr(row, 'edit_kind', 'unknown')}"]
        if getattr(row, "verified_fix", False):
            strata += ["all_verified", "core" if row.target_expressible else "verified_unexpressible"]
            strata.append(f"{'core' if row.target_expressible else 'verified_unexpressible'}:type:{row.constraint_type}")
        if getattr(row, "same_subject_property_replacement", False):
            strata.append("historical_replacement")
        if getattr(row, "historical_base_preserved", False):
            strata.append("historical_base_preserving")
            if getattr(row, "core_eligible", False):
                strata.append("core_historical_base_preserving")
        primary = instance["primary_factor_index"]
        for stratum in strata:
            counts = self.groups[stratum]
            counts["rows"] += 1
            counts["exact_semantic_action"] += int(fidelity["exact_semantic_action"])
            counts["malformed_operations"] += fidelity["malformed_operations"]
            counts["ungrounded_operations"] += fidelity["ungrounded_operations"]
            for action, values in fidelity["actions"].items():
                for name, value in values.items():
                    counts[f"{action}_{name}"] += value
                    counts[f"micro_{name}"] += value
            for name, event in instance["events"].items():
                counts[f"{name}_numerator"] += event["numerator"]
                counts[f"{name}_denominator"] += event["denominator"]
            counts["primary_post_unknown"] += int(not instance["post_checkable"][primary])
            counts[f"base_{instance['base_preservation_outcome']}"] += 1
            for i, (pre, post) in enumerate(zip(instance["pre_checkable"], instance["post_checkable"])):
                if i == primary:
                    continue
                counts["secondary_total"] += 1
                counts["secondary_pre_checkable"] += int(pre)
                counts["secondary_post_checkable"] += int(post)
                counts["secondary_common_support"] += int(pre and post)
                counts["secondary_became_unknown"] += int(pre and not post)
                counts["secondary_became_checkable"] += int(not pre and post)

    def report(self):
        result = {}
        for key, counts in sorted(self.groups.items()):
            values = dict(counts)
            for prefix in ("micro", "add", "del"):
                tp, fp, fn = (counts[f"{prefix}_{name}"] for name in ("tp", "fp", "fn"))
                values[f"{prefix}_precision"] = tp/(tp+fp) if tp+fp else None
                values[f"{prefix}_recall"] = tp/(tp+fn) if tp+fn else None
                values[f"{prefix}_f1"] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
            for name in ("pfr", "sir", "srr", "local_satisfaction", "eppf", "base_deletion_rate"):
                denom = counts[f"{name}_denominator"]
                values[name] = counts[f"{name}_numerator"]/denom if denom else None
            result[key] = values
        type_rows = [values for key, values in result.items() if key.startswith("type:")]
        macro = {}
        for metric in ("micro_f1", "pfr", "sir", "srr", "local_satisfaction", "eppf", "base_deletion_rate"):
            observed = [values[metric] for values in type_rows if values[metric] is not None]
            macro[metric] = {"mean": sum(observed)/len(observed) if observed else None, "types_with_support": len(observed)}
        return {"strata": result, "macro_by_type": macro,
                "fidelity_policy": "One FP per requested malformed/ungrounded operation; unresolved targets also count as FN",
                "prediction_filtering": False}
