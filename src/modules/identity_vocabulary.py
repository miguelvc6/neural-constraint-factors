"""Fit the existing no-copy output policy on verified parent-training rows."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Iterable, Mapping

from modules.identity_encoding import IdentityEncoder, SLOT_NAMES
from modules.semantic_identity import ROLE_NAMES


def fit_output_vocabulary(rows: Iterable[Mapping], encoder: IdentityEncoder) -> dict:
    """Use only verified training targets and the already frozen feature domain.

    No frequency cutoff is fitted here. A target first uses its lowest-index
    true role alias; otherwise only an existing concrete feature ID is eligible.
    Entity and predicate slot groups retain their shared class sets.
    """
    terms = {"entity": {}, "predicate": {}}
    roles = {"entity": set(), "predicate": set()}
    counts = Counter()
    fit_rows = 0
    for row in rows:
        if row["split"] != "train" or not row["verified_fix"]:
            continue
        fit_rows += 1
        bindings = [row[name] for name in ROLE_NAMES]
        for slot, name in enumerate(SLOT_NAMES):
            term = row[name]
            counts["all"] += 1
            if not term:
                counts["none"] += 1
                continue
            kind = "predicate" if slot in (1, 4) else "entity"
            aliases = [index for index, bound in enumerate(bindings) if bound == term]
            if aliases:
                roles[kind].add(aliases[0])
                counts["role"] += 1
            else:
                feature = encoder._features.get(term, 0)
                if feature and feature != encoder.unknown_feature_id:
                    terms[kind][term] = feature
                    counts["concrete"] += 1
                else:
                    counts["unrepresentable"] += 1
    role_ids = {index: encoder.encode(name, add_new=False) for index, name in enumerate(ROLE_NAMES)}
    if any(not role_ids[index] for used in roles.values() for index in used):
        raise ValueError("A required role token is absent from the frozen feature encoder")
    payload = {
        "profile": "verified_train_minocc100", "threshold": 100,
        "input_encoder_size": encoder.input_feature_count,
        "fit_population": "parent_pool/train/validator_v4_bounded:F",
        "fit_predicate": "split == train AND primary_pre == violated AND primary_post == satisfied",
        "fit_rows": fit_rows,
        "none": {"name": "NONE", "class_id": 0},
        "role_tokens": [{"role_index": index, "role_name": ROLE_NAMES[index], "encoder_id": role_ids[index]}
                        for index in sorted(roles["entity"] | roles["predicate"])],
        "fit_slot_counts": {key: counts[key] for key in ("all", "none", "role", "concrete", "unrepresentable")},
        "policy": {
            "input_feature_vocabulary": "fixed existing threshold-100 encoder",
            "semantic_equality": "lossless canonical terms; never neural UNK",
            "role_precedence": "lowest-index true semantic alias before concrete constant",
            "concrete_eligibility": "nonzero fixed encoder ID; no target-frequency refit",
            "validation_or_test_targets_used": False, "copy_references": False,
        },
    }
    for kind in ("entity", "predicate"):
        payload[f"{kind}_class_ids"] = sorted({0, *terms[kind].values(), *(role_ids[i] for i in roles[kind])})
        payload[f"{kind}_terms"] = sorted(terms[kind])
        payload[f"{kind}_constant_classes"] = [{"semantic_term": term, "encoder_id": value}
                                               for term, value in sorted(terms[kind].items())]
        payload[f"{kind}_role_indices"] = sorted(roles[kind])
    payload["per_slot"] = []
    for slot, name in enumerate(SLOT_NAMES):
        kind = "predicate" if slot in (1, 4) else "entity"
        payload["per_slot"].append({
            "slot_index": slot, "slot": name, "term_type": kind,
            "class_ids": payload[f"{kind}_class_ids"], "constant_terms": payload[f"{kind}_terms"],
            "role_indices": payload[f"{kind}_role_indices"],
            "role_tokens": [ROLE_NAMES[index] for index in payload[f"{kind}_role_indices"]],
            "none_class_id": 0,
        })
    identity = {key: value for key, value in payload.items() if key not in ("fit_rows", "fit_slot_counts")}
    payload["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload
