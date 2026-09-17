"""Read-only inventory of pinned registry exposure to the parser findings."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from modules.identity_pipeline import load_raw_registry
from modules.semantic_identity import canonical_term

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data/interim/constraint_registry_bounded_identity_v1_minocc100.parquet"
registry = load_raw_registry(PATH)
SUPPORTED = {"conflictWith", "distinct", "inverse", "symmetric", "itemRequiresStatement",
             "valueRequiresStatement", "oneOf", "single", "type", "valueType"}
families = Counter()
parameters = Counter()
scope_definitions = []
property_exception_definitions = []
supported_scope_definitions = []
supported_property_exception_definitions = []
for identity, entry in registry.items():
    families[entry["constraint_type"]] += 1
    pairs = [(canonical_term(p), canonical_term(o)) for p, o in zip(
        entry.get("param_predicates", []), entry.get("param_objects", []))]
    parameters.update(p for p, _ in pairs)
    if any(p == "wd:P4680" for p, _ in pairs):
        scope_definitions.append(identity)
        if entry["constraint_type"] in SUPPORTED:
            supported_scope_definitions.append(identity)
    if any(p == "wd:P2303" and o.startswith("wd:P") for p, o in pairs):
        property_exception_definitions.append(identity)
        if entry["constraint_type"] in SUPPORTED:
            supported_property_exception_definitions.append(identity)

result = {
    "registry": str(PATH.relative_to(ROOT)),
    "sha256": hashlib.sha256(PATH.read_bytes()).hexdigest(),
    "definitions": len(registry),
    "families": dict(sorted(families.items())),
    "parameter_occurrences": dict(sorted(parameters.items())),
    "definitions_with_P4680": scope_definitions,
    "definitions_with_property_entity_P2303": property_exception_definitions,
    "supported_definitions_with_P4680": supported_scope_definitions,
    "supported_definitions_with_property_entity_P2303": supported_property_exception_definitions,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in result.items()
                  if k not in {"families", "parameter_occurrences"}}))
