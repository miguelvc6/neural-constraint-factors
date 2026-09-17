"""Lossless raw parsing and semantic term normalization.

Derived from the checksummed coverage audit at 8582c541; see the import manifest.

This module deliberately keeps semantic terms as canonical strings.  Neural
encoder IDs are annotations on those strings; they are never used for
equality.  The production validators are called in isolated processes through
``SemanticEncoder``, whose integer representation is a reversible encoding of
the canonical string rather than a frequency-pruned model index.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ADD = "<http://wikiba.se/history/ontology#addition>"
DELETE = "<http://wikiba.se/history/ontology#deletion>"
PAGE_STATUS = "<http://wikiba.se/history/ontology#pageStatusCode>"
PAGE_CONTAINS_LABEL = "<http://wikiba.se/history/ontology#pageContainsLabel>"
ROLE_NAMES: tuple[str, ...] = (
    "subject",
    "predicate",
    "object",
    "other_subject",
    "other_predicate",
    "other_object",
)
ENTITY_SLOT_INDICES = (0, 2, 3, 5)
PREDICATE_SLOT_INDICES = (1, 4)
EMPTY = ""

_ENTITY_RE = re.compile(r"^(?:https?://www\.wikidata\.org/entity/)?([PQ][1-9]\d*)$")
_DIRECT_RE = re.compile(r"^https?://www\.wikidata\.org/prop/direct/([P][1-9]\d*)$")


def strip_brackets(value: str) -> str:
    value = value.strip()
    if value.startswith("<") and value.endswith(">"):
        return value[1:-1].strip()
    return value


def canonical_term(raw: Any, *, blank_scope: str | None = None) -> str:
    """Return a lossless, type-explicit semantic spelling.

    Wikidata entity and direct-property aliases are normalized to ``wd:Q…``
    and ``wd:P…``.  Literals retain their complete RDF spelling, including
    datatype/language.  Blank nodes are scoped to their source record or
    constraint definition.
    """

    if raw is None:
        return EMPTY
    value = str(raw).strip()
    if not value:
        return EMPTY
    if value.startswith(("wd:", "iri:", "lit:", "bnode:", "special:", "role:")):
        return value
    unwrapped = strip_brackets(value)
    direct = _DIRECT_RE.match(unwrapped)
    if direct:
        return f"wd:{direct.group(1)}"
    entity = _ENTITY_RE.match(unwrapped)
    if entity:
        return f"wd:{entity.group(1)}"
    if unwrapped.startswith("_:"):
        return f"bnode:{blank_scope or 'unscoped'}:{unwrapped[2:]}"
    if value.startswith(('"', "'")):
        return f"lit:{value}"
    if unwrapped.startswith(("http://", "https://")):
        return f"iri:{unwrapped}"
    # The flattened registry represents special snaks with non-Q/P tokens.
    if blank_scope and ("somevalue" in unwrapped.lower() or "novalue" in unwrapped.lower()):
        return f"special:{blank_scope}:{unwrapped}"
    return f"lit:{value}"


def semantic_id(raw_or_canonical: Any, *, blank_scope: str | None = None) -> int:
    """Reversibly encode one canonical term as a positive Python integer."""

    term = canonical_term(raw_or_canonical, blank_scope=blank_scope)
    if not term:
        return 0
    # The leading non-zero byte makes int.from_bytes injective over UTF-8
    # strings, including strings with leading NUL bytes.
    return int.from_bytes(b"\x01" + term.encode("utf-8"), "big", signed=False)


def semantic_id_to_term(value: int) -> str:
    if not value:
        return EMPTY
    payload = int(value).to_bytes((int(value).bit_length() + 7) // 8, "big")
    if not payload.startswith(b"\x01"):
        raise ValueError("not an identity-audit semantic ID")
    return payload[1:].decode("utf-8")


class SemanticEncoder:
    """Minimal GlobalIntEncoder-compatible lossless identity adapter."""

    def __init__(self) -> None:
        self._filtered_ids: set[int] = set()
        self._frozen = True

    def encode(self, value: str | None, add_new: bool | None = None) -> int:
        del add_new
        if value in ROLE_NAMES:
            return semantic_id(f"role:{value}")
        return semantic_id(value)

    def decode(self, value: int | None, use_filtered_id_mapping: bool = False) -> str | None:
        del use_filtered_id_mapping
        if value is None:
            raise ValueError("semantic ID is None")
        return semantic_id_to_term(value)

    def freeze(self) -> None:
        self._frozen = True


def stable_record_key(path: str | Path, line_number: int) -> str:
    return f"{Path(path).name}:{int(line_number)}"


def is_json_blob(value: str) -> bool:
    stripped = value.strip()
    return stripped.startswith("{") and stripped.endswith("}")


def split_description_tail(elements: Sequence[str]) -> tuple[int, list[str]]:
    """Return the exclusive operation boundary and up to three descriptions."""

    idx = len(elements) - 1
    tail: list[str] = []
    while idx >= 0:
        value = elements[idx]
        if value.strip() == "" or is_json_blob(value):
            tail.append(value)
            idx -= 1
            continue
        break
    tail.reverse()
    return len(elements) - len(tail), tail[-3:] if tail else []


@dataclass(frozen=True)
class ParsedOperation:
    kind: str
    subject: str
    predicate: str
    object: str
    source_position: int

    @property
    def complete(self) -> bool:
        return bool(self.subject and self.predicate and self.object)

    def triple(self) -> tuple[str, str, str]:
        return self.subject, self.predicate, self.object


@dataclass
class ParsedRecord:
    source_key: str
    constraint_id: str
    revision: str
    roles: tuple[str, str, str, str, str, str]
    facts_by_owner: dict[str, list[tuple[str, str]]]
    described_owners: set[str]
    operations: list[ParsedOperation]
    compatible: bool
    exclusion_reason: str
    parse_warnings: list[str]

    @property
    def additions(self) -> list[ParsedOperation]:
        return [operation for operation in self.operations if operation.kind == "add"]

    @property
    def deletions(self) -> list[ParsedOperation]:
        return [operation for operation in self.operations if operation.kind == "del"]

    def six_slots(self) -> tuple[str, str, str, str, str, str]:
        add = self.additions[0].triple() if len(self.additions) == 1 else (EMPTY,) * 3
        delete = self.deletions[0].triple() if len(self.deletions) == 1 else (EMPTY,) * 3
        return (*add, *delete)


def _status_iri(code: Any) -> str:
    try:
        phrase = HTTPStatus(int(code)).phrase
    except Exception:
        phrase = f"Status{code}"
    name = phrase.title().replace(" ", "").replace("-", "")
    return canonical_term(f"<http://www.w3.org/2011/http-statusCodes#{name}>")


def _description_payload(raw: str, *, source_key: str) -> tuple[dict[str, Any] | None, str | None]:
    if not raw.strip():
        return None, None
    if not is_json_blob(raw):
        return None, "non-json description field"
    try:
        value = json.loads(raw)
    except ValueError:
        return None, "invalid description JSON"
    if not isinstance(value, dict):
        return None, "description JSON is not an object"
    kind = value.get("type")
    if kind not in {"entity", "page"}:
        return value, f"unsupported description type {kind!r}"
    return value, None


def _entity_facts(desc: Mapping[str, Any], *, blank_scope: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    facts = desc.get("facts") or {}
    if not isinstance(facts, Mapping):
        return result
    for predicate, objects in facts.items():
        pred = canonical_term(predicate, blank_scope=blank_scope)
        if not isinstance(objects, (list, tuple)):
            objects = [objects]
        for obj in objects:
            result.append((pred, canonical_term(obj, blank_scope=blank_scope)))
    return result


def parse_raw_record(elements: Sequence[str], *, source_key: str) -> ParsedRecord:
    """Parse one accepted raw correction row without neural-ID compression."""

    warnings: list[str] = []
    if len(elements) < 9:
        return ParsedRecord(
            source_key,
            canonical_term(elements[0], blank_scope=source_key) if elements else EMPTY,
            canonical_term(elements[1]) if len(elements) > 1 else EMPTY,
            (EMPTY,) * 6,
            {},
            set(),
            [],
            False,
            "malformed_tsv_short",
            [f"expected at least 9 fields, got {len(elements)}"],
        )

    constraint_id = canonical_term(elements[0], blank_scope=f"constraint:{elements[0]}")
    revision = canonical_term(elements[1])
    roles = tuple(canonical_term(value, blank_scope=source_key) for value in elements[2:8])
    op_end, desc_fields = split_description_tail(elements)
    operations: list[ParsedOperation] = []
    bad_layout = op_end < 9 or (op_end - 9) % 4 != 0
    if bad_layout:
        warnings.append(f"operation field layout 9:{op_end} is not divisible into four-field groups")
    else:
        for pos in range(9, op_end, 4):
            subject, predicate, obj, raw_kind = elements[pos : pos + 4]
            if raw_kind == ADD:
                kind = "add"
            elif raw_kind == DELETE:
                kind = "del"
            else:
                kind = "unsupported"
            operations.append(
                ParsedOperation(
                    kind=kind,
                    subject=canonical_term(subject, blank_scope=source_key),
                    predicate=canonical_term(predicate, blank_scope=source_key),
                    object=canonical_term(obj, blank_scope=source_key),
                    source_position=pos,
                )
            )

    subject, _predicate, obj, other_subject, _other_predicate, other_obj = roles
    facts_by_owner: dict[str, list[tuple[str, str]]] = {}
    described_owners: set[str] = set()
    labels_by_owner: dict[str, list[str]] = {}
    page_descriptions: list[dict[str, Any]] = []

    for desc_index, raw_desc in enumerate(desc_fields):
        desc, warning = _description_payload(raw_desc, source_key=source_key)
        if warning:
            warnings.append(f"description[{desc_index}]: {warning}")
        if not desc:
            continue
        if desc.get("type") == "entity":
            owner = canonical_term(desc.get("id"), blank_scope=source_key)
            if not owner:
                warnings.append(f"description[{desc_index}] entity has no id")
                continue
            described_owners.add(owner)
            facts_by_owner.setdefault(owner, []).extend(
                # These are descriptions of terms in the same exported correction
                # graph. Repeated labels must agree with roles and edit operands;
                # source_key still keeps unrelated records' blank nodes apart.
                _entity_facts(desc, blank_scope=source_key)
            )
            labels = desc.get("labels") or {}
            if isinstance(labels, Mapping):
                labels_by_owner.setdefault(owner, []).extend(str(label) for label in labels.values())
        else:
            page_descriptions.append(desc)

    # A page description has no semantic owner in the source.  The corpus
    # schema places it in the focus-object evidence slot, which is the only
    # ownership assertion we can preserve without invention.
    for page in page_descriptions:
        if not obj:
            warnings.append("page description has no focus-object owner")
            continue
        described_owners.add(obj)
        facts_by_owner.setdefault(obj, []).append((canonical_term(PAGE_STATUS), _status_iri(page.get("statusCode"))))
        content = str(page.get("content") or "")
        for owner in (subject, other_subject, obj, other_obj):
            if not owner:
                continue
            if any(label and label in content for label in labels_by_owner.get(owner, ())):
                facts_by_owner[obj].append((canonical_term(PAGE_CONTAINS_LABEL), owner))

    additions = [operation for operation in operations if operation.kind == "add"]
    deletions = [operation for operation in operations if operation.kind == "del"]
    unsupported = [operation for operation in operations if operation.kind == "unsupported"]
    incomplete = [operation for operation in operations if not operation.complete]
    reasons: list[str] = []
    if bad_layout:
        reasons.append("malformed_operation_layout")
    if unsupported:
        reasons.append("unsupported_operation_kind")
    if incomplete:
        reasons.append("incomplete_operation")
    if len(additions) > 1:
        reasons.append("multiple_additions")
    if len(deletions) > 1:
        reasons.append("multiple_deletions")
    compatible = not reasons
    return ParsedRecord(
        source_key=source_key,
        constraint_id=constraint_id,
        revision=revision,
        roles=roles,  # type: ignore[arg-type]
        facts_by_owner=facts_by_owner,
        described_owners=described_owners,
        operations=operations,
        compatible=compatible,
        exclusion_reason=";".join(reasons),
        parse_warnings=warnings,
    )


def role_alias_mask(term: str, roles: Sequence[str]) -> int:
    mask = 0
    if not term:
        return mask
    for index, role_term in enumerate(roles):
        if role_term and role_term == term:
            mask |= 1 << index
    return mask


def choose_role_reference(mask: int, permitted_roles: Iterable[int]) -> int | None:
    permitted = set(int(value) for value in permitted_roles)
    for index in range(len(ROLE_NAMES)):
        if mask & (1 << index) and index in permitted:
            return index
    return None


def other_entity(roles: Sequence[str]) -> str:
    subject, _predicate, obj, other_subject, _other_predicate, other_obj = roles
    if other_subject and other_subject == subject and other_obj:
        return other_obj
    if other_obj and other_obj == obj and other_subject:
        return other_subject
    if other_subject:
        return other_subject
    if other_obj:
        return other_obj
    return EMPTY


def represented_fact_triples(record: ParsedRecord) -> list[tuple[str, str, str]]:
    """Return the exact pre-edit triples supplied to graph/state construction."""

    subject, predicate, obj, other_subject, other_predicate, other_obj = record.roles
    triples: list[tuple[str, str, str]] = []
    if subject and predicate and obj:
        triples.append((subject, predicate, obj))
    if other_subject and other_predicate and other_obj:
        triples.append((other_subject, other_predicate, other_obj))
    owners = {subject, obj, other_entity(record.roles)} - {EMPTY}
    for owner in owners:
        for pred, value in record.facts_by_owner.get(owner, ()):
            if owner and pred and value:
                triples.append((owner, pred, value))
    return triples


def local_predicates(record: ParsedRecord) -> set[str]:
    return {predicate for _subject, predicate, _object in represented_fact_triples(record)}


def definition_terms(
    constraint_ids: Iterable[str],
    registry: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Return factor IDs, parameter pairs, and malformed-definition reasons."""

    factors: list[str] = []
    pairs: list[tuple[str, str]] = []
    reasons: list[str] = []
    for constraint_id in constraint_ids:
        factors.append(constraint_id)
        entry = registry.get(constraint_id)
        if entry is None:
            reasons.append(f"missing registry definition: {constraint_id}")
            continue
        predicates = list(entry.get("param_predicates") or ())
        objects = list(entry.get("param_objects") or ())
        if len(predicates) != len(objects):
            reasons.append(f"parameter length mismatch: {constraint_id}")
        scope = f"constraint:{constraint_id}"
        for pred, obj in zip(predicates, objects):
            pairs.append(
                (
                    canonical_term(pred, blank_scope=scope),
                    canonical_term(obj, blank_scope=scope),
                )
            )
    return factors, pairs, reasons


def copy_domain(record: ParsedRecord, parameter_pairs: Iterable[tuple[str, str]]) -> set[str]:
    terms: set[str] = set()
    for subject, predicate, obj in represented_fact_triples(record):
        terms.update((subject, predicate, obj))
    for predicate, obj in parameter_pairs:
        if predicate:
            terms.add(predicate)
        if obj:
            terms.add(obj)
    return terms


def feature_known(term: str, canonical_to_encoder_id: Mapping[str, int]) -> bool:
    return bool(term and canonical_to_encoder_id.get(term, 0))
