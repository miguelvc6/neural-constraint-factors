"""Separate lossless semantic IDs, fixed input features, and V1 output classes.

Semantic IDs are compact bookkeeping integers. Only ``feature_id`` results may
index node embeddings. Existing V1 class numbers remain stable, but executable
outputs must pass the slot-specific vocabulary and raw-role resolver.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import re
from typing import Any, Iterable, Mapping, Sequence

from modules.semantic_identity import ROLE_NAMES, canonical_term
from modules.semantic_versions import IDENTITY_REPRESENTATION_VERSION, OUTPUT_GROUNDING_VERSION

REPRESENTATION_VERSION = IDENTITY_REPRESENTATION_VERSION
GROUNDING_VERSION = OUTPUT_GROUNDING_VERSION
SEMANTIC_COLUMNS = (
    "constraint_id", *ROLE_NAMES,
    "subject_predicates", "subject_objects", "object_predicates", "object_objects",
    "other_entity_predicates", "other_entity_objects", "described_owners",
    "local_constraint_ids", "local_constraint_ids_focus", "factor_constraint_ids",
    "constraint_predicates", "constraint_objects",
)
SLOT_NAMES = tuple(f"{action}_{role}" for action in ("add", "del") for role in ("subject", "predicate", "object"))
IDENTITY_ROW_COLUMNS = ("representation_version", "source_index", "source_key", "described_owners",
                        "target_expressible", "verified_fix", "core_eligible", "edit_kind",
                        "same_subject_property_replacement", "historical_base_preserved",
                        *(f"historical_{name}" for name in SLOT_NAMES))


def identity_key(value: str | None) -> str:
    if value in ROLE_NAMES:
        return f"role:{value}"
    if value == "unknown":
        return "feature:UNK"
    if value and value.startswith("constraint_factor::"):
        return "factor:" + canonical_term(value.split("::", 1)[1])
    if value and value.startswith(("factor:", "feature:")):
        return value
    return canonical_term(value)


def _feature_priority(raw: str) -> int:
    # Exactly the audited threshold-100 alias precedence. No refit on a cohort.
    for prefix, priority in (("^<http://www.wikidata.org/entity/", 10),
                             ("<http://www.wikidata.org/entity/", 100),
                             ("http://www.wikidata.org/entity/", 90),
                             ("<http://www.wikidata.org/prop/direct/", 80),
                             ("http://www.wikidata.org/prop/direct/", 70)):
        if raw.strip().startswith(prefix):
            return priority
    return 50 if re.fullmatch(r"[PQ][1-9]\d*", raw.strip()) else 60


class IdentityEncoder:
    """Frozen feature table plus an independently extensible semantic interner."""

    def __init__(self, feature_encoding: Mapping[str, int]) -> None:
        priorities: dict[str, int] = {}
        self._encoding: dict[str, int] = {"": 0}
        for raw, index in feature_encoding.items():
            key = identity_key(raw)
            priority = _feature_priority(raw)
            if priority > priorities.get(key, -1):
                self._encoding[key] = int(index)
                priorities[key] = priority
        self._decoding = {index: key for key, index in self._encoding.items()}
        if len(self._decoding) != len(self._encoding):
            raise ValueError("Feature table assigns one ID to distinct semantic terms")
        self._features = {key: int(index) for key, index in self._encoding.items()}
        self.input_feature_count = max(feature_encoding.values(), default=0) + 1
        self.unknown_feature_id = int(feature_encoding["unknown"])
        self._next_id = self.input_feature_count
        self._frozen = False
        self._filtered_ids: set[int] = set()
        # Kept solely for older model shape readers; never extended by intern().
        self._global_id_to_unfiltered_global_id = dict.fromkeys(range(self.input_feature_count), 0)
        self.representation_version = REPRESENTATION_VERSION

    @classmethod
    def from_feature_file(cls, path: Path) -> "IdentityEncoder":
        with path.open("rb") as handle:
            encoding, _decoding, filtered, remapping = pickle.load(handle)
        if filtered or remapping:
            raise ValueError("Expected the audited, already compact threshold-100 feature table")
        return cls(encoding)

    def encode(self, value: str | None, add_new: bool | None = None) -> int:
        if value is not None and value in self._encoding:
            return self._encoding[value]
        key = identity_key(value)
        existing = self._encoding.get(key)
        if existing is not None:
            return existing
        if not (not self._frozen if add_new is None else add_new):
            return 0
        index = self._next_id
        self._next_id += 1
        self._encoding[key] = index
        self._decoding[index] = key
        return index

    def decode(self, index: int | None, use_filtered_id_mapping: bool = False) -> str:
        if index is None:
            raise ValueError("Semantic ID is None")
        if use_filtered_id_mapping:
            raise ValueError("Feature IDs cannot be decoded into semantic entities")
        return self._decoding[int(index)]

    def feature_id(self, semantic_id: int) -> int:
        return self._features.get(self.decode(semantic_id), self.unknown_feature_id)

    def get_unfiltered_global_id(self, semantic_id: int) -> int:
        return self.feature_id(semantic_id)

    def freeze(self) -> None:
        self._frozen = True

    def filter_ids(self, ids: Iterable[int]) -> None:
        raise ValueError("Semantic IDs must never be frequency filtered")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump({"identity_encoder_version": REPRESENTATION_VERSION, "state": self.__dict__},
                        handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "IdentityEncoder":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("identity_encoder_version") != REPRESENTATION_VERSION:
            raise ValueError("Missing or incompatible semantic interner contract")
        result = cls.__new__(cls)
        result.__dict__.update(payload["state"])
        result.freeze()
        return result


@dataclass(frozen=True)
class GroundedSlots:
    raw_slots: tuple[int, ...]
    semantic_slots: tuple[int, ...]
    statuses: tuple[str, ...]

    @property
    def fully_grounded(self) -> bool:
        return all(status in {"absent", "role", "constant"} for status in self.statuses)

    def operations(self) -> tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]:
        return tuple(tuple(self.semantic_slots[i:i + 3]) if all(self.semantic_slots[i:i + 3]) else None
                     for i in (0, 3))  # type: ignore[return-value]


class OutputVocabulary:
    """Immutable V1 class sets and one resolver for every prediction consumer."""

    def __init__(self, payload: dict[str, Any], encoder: IdentityEncoder) -> None:
        self.payload = payload
        self.encoder = encoder
        self.fingerprint = payload["fingerprint"]
        self.roles = {int(item["encoder_id"]): int(item["role_index"]) for item in payload["role_tokens"]}
        self.constants = {int(item["encoder_id"]): item["semantic_term"]
                          for name in ("entity_constant_classes", "predicate_constant_classes") for item in payload[name]}
        self.allowed = tuple(frozenset(map(int, slot["class_ids"])) for slot in payload["per_slot"])
        self.permitted_roles = tuple(frozenset(slot["role_indices"]) for slot in payload["per_slot"])
        self.term_classes = {term: index for index, term in self.constants.items()}
        self.role_classes = {index: class_id for class_id, index in self.roles.items()}
        if len(self.allowed) != 6 or any(encoder.unknown_feature_id in slot for slot in self.allowed):
            raise ValueError("V1 must have six legal masks excluding neural UNK")
        for index, term in self.constants.items():
            if encoder.encode(term, add_new=False) != index:
                raise ValueError(f"Constant {term} lost its audited identity {index}")

    @classmethod
    def load(cls, path: Path, encoder: IdentityEncoder) -> "OutputVocabulary":
        return cls(json.loads(path.read_text()), encoder)

    def encode_historical(self, terms: Sequence[str], roles: Sequence[str]) -> tuple[int | None, ...]:
        if len(terms) != 6 or len(roles) != 6:
            raise ValueError("Historical edits and pre-edit roles require six slots")
        result = []
        for slot, term in enumerate(terms):
            if not term:
                result.append(0)
                continue
            aliases = [i for i in sorted(self.permitted_roles[slot]) if roles[i] and roles[i] == term]
            reference = self.role_classes[aliases[0]] if aliases else self.term_classes.get(term)
            result.append(reference if reference in self.allowed[slot] else None)
        return tuple(result)

    def ground(self, slots: Sequence[int], roles: Sequence[int]) -> GroundedSlots:
        if len(slots) != 6 or len(roles) != 6:
            raise ValueError("Predictions and raw pre-edit roles require exactly six slots")
        raw = tuple(int(value) for value in slots)
        semantic, statuses = [], []
        for slot, class_id in enumerate(raw):
            if class_id == 0:
                semantic.append(0)
                statuses.append("absent")
            elif class_id not in self.allowed[slot]:
                semantic.append(0)
                statuses.append("illegal_class")
            elif class_id in self.roles:
                value = int(roles[self.roles[class_id]])
                semantic.append(value)
                statuses.append("role" if value else "missing_role")
            elif class_id in self.constants:
                semantic.append(self.encoder.encode(self.constants[class_id], add_new=False))
                statuses.append("constant")
            else:
                raise ValueError(f"V1 class {class_id} has no grounding definition")
        return GroundedSlots(raw, tuple(semantic), tuple(statuses))


def load_pipeline_encoder(path: str | Path):
    """Load either a versioned identity generation or an explicitly legacy file."""
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        if payload.get("identity_encoder_version") != REPRESENTATION_VERSION:
            raise ValueError("Unsupported identity encoder version")
        result = IdentityEncoder.__new__(IdentityEncoder)
        result.__dict__.update(payload["state"])
        result.freeze()
        return result
    from modules.data_encoders import GlobalIntEncoder
    result = GlobalIntEncoder()
    result.load(path)
    result.freeze()
    return result
