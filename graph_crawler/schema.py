from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from .errors import KGValidationError

SCHEMA_VERSION = "ske.local_kg.v7"
LEGACY_SCHEMA_VERSIONS = frozenset({
    "ske.local_kg.v1",
    "ske.local_kg.v2",
    "ske.local_kg.v3",
    "ske.local_kg.v4",
    "ske.local_kg.v5",
    "ske.local_kg.v6",
})

GuidanceMode = Literal["edit_only", "question_guided"]
Direction = Literal["outgoing", "incoming"]
EdgeStatus = Literal["active", "superseded"]
EdgeOrigin = Literal["edit_new", "edit_old", "llm_probe"]
CoveMode = Literal["off", "audit", "enforce"]
CoveOutcome = Literal[
    "not_run",
    "supported",
    "contradicted",
    "abstained",
    "unclear",
    "direction_error",
    "relation_error",
]
EvidenceStage = Literal[
    "candidate", "cove", "fact_cove", "dynamic_cove", "direction_conflict", "functional_conflict",
    "pair_reconciliation",
]
EvidenceOutcome = Literal[
    "proposed",
    "supported",
    "contradicted",
    "abstained",
    "rejected",
    "unclear",
    "direction_error",
    "relation_error",
    "equivalent_same_direction",
    "equivalent_inverse",
    "left_entails_right",
    "right_entails_left",
    "related_but_distinct",
    "distinct",
]
CandidateState = Literal["proposed", "provisionally_supported", "accepted", "rejected"]
TruncationReason = Literal["max_nodes", "max_active_edges", "max_probe_calls"]


def normalize_text(value: str) -> str:
    if not isinstance(value, str):
        raise KGValidationError(f"expected string, got {type(value).__name__}")
    normalized = " ".join(unicodedata.normalize("NFC", value).strip().split())
    if not normalized:
        raise KGValidationError("string must be non-empty after normalization")
    return normalized


def normalize_relation_surface(value: str) -> str:
    """Normalize spelling variants without importing an ontology or synonyms."""
    normalized = unicodedata.normalize("NFKC", normalize_text(value))
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", normalized)
    normalized = re.sub(r"[_\-]+", " ", normalized)
    normalized = " ".join(normalized.split()).casefold()
    return normalized


def _strict_keys(data: Mapping[str, Any], *, required: set[str], optional: set[str], field_name: str) -> None:
    if not isinstance(data, Mapping):
        raise KGValidationError(f"{field_name} must be an object")
    keys = set(data)
    missing = required - keys
    unknown = keys - required - optional
    if missing or unknown:
        raise KGValidationError(
            f"invalid {field_name} keys: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )


def _tuple_of_strings(value: Any, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise KGValidationError(f"{field_name} must be a list")
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        normalized = normalize_text(item)
        if normalized not in seen:
            result.append(normalized)
            seen.add(normalized)
    return tuple(result)


@dataclass(frozen=True)
class EntityRef:
    label: str
    external_id: str | None = None
    aliases: tuple[str, ...] = ()
    coarse_type: str | None = None
    simple_description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", normalize_text(self.label))
        if self.external_id is not None:
            object.__setattr__(self, "external_id", normalize_text(self.external_id))
        object.__setattr__(self, "aliases", _tuple_of_strings(self.aliases, field_name="aliases"))
        if self.coarse_type is not None:
            object.__setattr__(self, "coarse_type", normalize_text(self.coarse_type))
        if self.simple_description is not None:
            object.__setattr__(self, "simple_description", normalize_text(self.simple_description))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "external_id": self.external_id,
            "aliases": list(self.aliases),
            "coarse_type": self.coarse_type,
            "simple_description": self.simple_description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, allow_external_id: bool = True) -> "EntityRef":
        _strict_keys(
            data,
            required={"label"},
            optional={"external_id", "aliases", "coarse_type", "simple_description"},
            field_name="entity",
        )
        external_id = data.get("external_id")
        if external_id is not None and not allow_external_id:
            raise KGValidationError("probe-generated entities must not contain external_id")
        return cls(
            label=data["label"],
            external_id=external_id,
            aliases=_tuple_of_strings(data.get("aliases", ()), field_name="entity.aliases"),
            coarse_type=data.get("coarse_type"),
            simple_description=data.get("simple_description"),
        )


@dataclass(frozen=True)
class RelationRef:
    label: str
    external_id: str | None = None
    detailed_label: str | None = None
    canonical_label: str | None = None
    inverse_label: str | None = None
    forward_multiplicity: str = "unknown"
    inverse_multiplicity: str = "unknown"
    multiplicity_status: str = "not_assessed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "label", normalize_text(self.label))
        if self.external_id is not None:
            object.__setattr__(self, "external_id", normalize_text(self.external_id))
        if self.detailed_label is not None:
            object.__setattr__(self, "detailed_label", normalize_text(self.detailed_label))
        if self.canonical_label is not None:
            object.__setattr__(self, "canonical_label", normalize_text(self.canonical_label))
        if self.inverse_label is not None:
            object.__setattr__(self, "inverse_label", normalize_text(self.inverse_label))
        if self.forward_multiplicity not in {"single", "multiple", "unknown"}:
            raise KGValidationError("invalid forward_multiplicity")
        if self.inverse_multiplicity not in {"single", "multiple", "unknown"}:
            raise KGValidationError("invalid inverse_multiplicity")
        if self.multiplicity_status not in {"not_assessed", "agreed", "disagreed", "unavailable"}:
            raise KGValidationError("invalid multiplicity_status")

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "external_id": self.external_id,
            "detailed_label": self.detailed_label,
            "canonical_label": self.canonical_label,
            "inverse_label": self.inverse_label,
            "forward_multiplicity": self.forward_multiplicity,
            "inverse_multiplicity": self.inverse_multiplicity,
            "multiplicity_status": self.multiplicity_status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, allow_external_id: bool = True) -> "RelationRef":
        _strict_keys(
            data,
            required={"label"},
            optional={
                "external_id", "detailed_label", "canonical_label", "inverse_label",
                "forward_multiplicity", "inverse_multiplicity", "multiplicity_status",
            },
            field_name="relation",
        )
        external_id = data.get("external_id")
        if external_id is not None and not allow_external_id:
            raise KGValidationError("probe-generated relations must not contain external_id")
        return cls(
            label=data["label"],
            external_id=external_id,
            detailed_label=data.get("detailed_label"),
            canonical_label=data.get("canonical_label"),
            inverse_label=data.get("inverse_label"),
            forward_multiplicity=data.get("forward_multiplicity", "unknown"),
            inverse_multiplicity=data.get("inverse_multiplicity", "unknown"),
            multiplicity_status=data.get("multiplicity_status", "not_assessed"),
        )


@dataclass(frozen=True)
class KnowledgeEdit:
    edit_id: str
    subject: EntityRef
    relation: RelationRef
    old_object: EntityRef
    new_object: EntityRef

    def __post_init__(self) -> None:
        object.__setattr__(self, "edit_id", normalize_text(self.edit_id))
        if not isinstance(self.subject, EntityRef) or not isinstance(self.relation, RelationRef):
            raise KGValidationError("edit subject/relation have invalid types")
        if not isinstance(self.old_object, EntityRef) or not isinstance(self.new_object, EntityRef):
            raise KGValidationError("edit objects have invalid types")
        if entity_refs_equal(self.old_object, self.new_object):
            raise KGValidationError(f"edit {self.edit_id} has identical old and new objects")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "subject": self.subject.to_dict(),
            "relation": self.relation.to_dict(),
            "old_object": self.old_object.to_dict(),
            "new_object": self.new_object.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KnowledgeEdit":
        required = {"edit_id", "subject", "relation", "old_object", "new_object"}
        _strict_keys(data, required=required, optional=set(), field_name="edit")
        return cls(
            edit_id=data["edit_id"],
            subject=EntityRef.from_dict(data["subject"]),
            relation=RelationRef.from_dict(data["relation"]),
            old_object=EntityRef.from_dict(data["old_object"]),
            new_object=EntityRef.from_dict(data["new_object"]),
        )


@dataclass(frozen=True)
class CrawlSeed:
    case_id: int | str
    edits: tuple[KnowledgeEdit, ...]
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.case_id, bool) or not isinstance(self.case_id, (int, str)):
            raise KGValidationError("case_id must be an int or string")
        if isinstance(self.case_id, str):
            object.__setattr__(self, "case_id", normalize_text(self.case_id))
        if not isinstance(self.edits, tuple) or not self.edits:
            raise KGValidationError("seed must contain at least one edit")
        if any(not isinstance(edit, KnowledgeEdit) for edit in self.edits):
            raise KGValidationError("seed edits must be KnowledgeEdit values")
        edit_ids = [edit.edit_id for edit in self.edits]
        if len(set(edit_ids)) != len(edit_ids):
            raise KGValidationError("seed edit_id values must be unique")
        if self.guidance_mode not in {"edit_only", "question_guided"}:
            raise KGValidationError(f"unsupported guidance_mode={self.guidance_mode}")
        questions = _tuple_of_strings(self.guidance_questions, field_name="guidance_questions")
        object.__setattr__(self, "guidance_questions", questions)
        if self.guidance_mode == "edit_only" and questions:
            raise KGValidationError("edit_only seed must not contain guidance questions")
        if self.guidance_mode == "question_guided" and not questions:
            raise KGValidationError("question_guided seed requires guidance questions")


@dataclass(frozen=True)
class ProbeEvidence:
    evidence_id: str
    edge_id: str
    stage: EvidenceStage
    outcome: EvidenceOutcome
    request_ids: tuple[str, ...]
    prompt_variants: tuple[str, ...]
    answers: tuple[EntityRef, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", normalize_text(self.evidence_id))
        object.__setattr__(self, "edge_id", normalize_text(self.edge_id))
        if self.stage not in {
            "candidate", "cove", "fact_cove", "dynamic_cove", "direction_conflict", "functional_conflict",
            "pair_reconciliation",
        }:
            raise KGValidationError(f"invalid evidence stage={self.stage}")
        if self.outcome not in {
            "proposed",
            "supported",
            "contradicted",
            "abstained",
            "rejected",
            "unclear",
            "direction_error",
            "relation_error",
            "functional_conflict",
            "equivalent_same_direction",
            "equivalent_inverse",
            "left_entails_right",
            "right_entails_left",
            "related_but_distinct",
            "distinct",
        }:
            raise KGValidationError(f"invalid evidence outcome={self.outcome}")
        object.__setattr__(self, "request_ids", _tuple_of_strings(self.request_ids, field_name="request_ids"))
        object.__setattr__(
            self, "prompt_variants", _tuple_of_strings(self.prompt_variants, field_name="prompt_variants")
        )
        if any(not isinstance(answer, EntityRef) for answer in self.answers):
            raise KGValidationError("evidence answers must be EntityRef values")
        if not isinstance(self.details, Mapping):
            raise KGValidationError("evidence details must be an object")
        if any(not isinstance(key, str) for key in self.details):
            raise KGValidationError("evidence detail keys must be strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "edge_id": self.edge_id,
            "stage": self.stage,
            "outcome": self.outcome,
            "request_ids": list(self.request_ids),
            "prompt_variants": list(self.prompt_variants),
            "answers": [answer.to_dict() for answer in self.answers],
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProbeEvidence":
        required = {"evidence_id", "edge_id", "stage", "outcome", "request_ids", "prompt_variants", "answers"}
        _strict_keys(data, required=required, optional={"details"}, field_name="evidence")
        if not isinstance(data["answers"], list):
            raise KGValidationError("evidence.answers must be a list")
        return cls(
            evidence_id=data["evidence_id"],
            edge_id=data["edge_id"],
            stage=data["stage"],
            outcome=data["outcome"],
            request_ids=_tuple_of_strings(data["request_ids"], field_name="request_ids"),
            prompt_variants=_tuple_of_strings(data["prompt_variants"], field_name="prompt_variants"),
            answers=tuple(EntityRef.from_dict(item) for item in data["answers"]),
            details=dict(data.get("details", {})),
        )


@dataclass(frozen=True)
class BeliefCandidate:
    candidate_id: str
    edge_id: str
    subject: EntityRef
    relation: RelationRef
    object: EntityRef
    depth: int
    direction: Direction
    state: CandidateState
    support_count: int
    sample_count: int
    request_ids: tuple[str, ...]
    prompt_variants: tuple[str, ...]
    relation_sources: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    rejection_reason: str | None = None
    cove_outcome: CoveOutcome = "not_run"

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", normalize_text(self.candidate_id))
        object.__setattr__(self, "edge_id", normalize_text(self.edge_id))
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("candidate subject/object have invalid types")
        if not isinstance(self.relation, RelationRef):
            raise KGValidationError("candidate relation has invalid type")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise KGValidationError("candidate depth must be a positive integer")
        if self.direction not in {"outgoing", "incoming"}:
            raise KGValidationError(f"invalid candidate direction={self.direction}")
        if self.state not in {"proposed", "provisionally_supported", "accepted", "rejected"}:
            raise KGValidationError(f"invalid candidate state={self.state}")
        if (
            isinstance(self.support_count, bool)
            or isinstance(self.sample_count, bool)
            or not isinstance(self.support_count, int)
            or not isinstance(self.sample_count, int)
            or not 1 <= self.support_count <= self.sample_count
        ):
            raise KGValidationError("candidate support must be between one and sample_count")
        object.__setattr__(self, "request_ids", _tuple_of_strings(self.request_ids, field_name="request_ids"))
        object.__setattr__(
            self, "prompt_variants", _tuple_of_strings(self.prompt_variants, field_name="prompt_variants")
        )
        object.__setattr__(
            self, "relation_sources", _tuple_of_strings(self.relation_sources, field_name="relation_sources")
        )
        object.__setattr__(self, "evidence_ids", _tuple_of_strings(self.evidence_ids, field_name="evidence_ids"))
        if not self.request_ids or not self.prompt_variants or not self.relation_sources:
            raise KGValidationError("candidate provenance must be non-empty")
        if self.rejection_reason is not None:
            object.__setattr__(self, "rejection_reason", normalize_text(self.rejection_reason))
        if self.state == "rejected" and self.rejection_reason is None:
            raise KGValidationError("rejected candidate requires rejection_reason")
        if self.state != "rejected" and self.rejection_reason is not None:
            raise KGValidationError("only rejected candidates may have rejection_reason")
        if self.cove_outcome not in {
            "not_run", "supported", "contradicted", "abstained",
            "unclear", "direction_error", "relation_error",
        }:
            raise KGValidationError(f"invalid cove_outcome={self.cove_outcome}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "edge_id": self.edge_id,
            "subject": self.subject.to_dict(),
            "relation": self.relation.to_dict(),
            "object": self.object.to_dict(),
            "depth": self.depth,
            "direction": self.direction,
            "state": self.state,
            "support_count": self.support_count,
            "sample_count": self.sample_count,
            "request_ids": list(self.request_ids),
            "prompt_variants": list(self.prompt_variants),
            "relation_sources": list(self.relation_sources),
            "evidence_ids": list(self.evidence_ids),
            "rejection_reason": self.rejection_reason,
            "cove_outcome": self.cove_outcome,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BeliefCandidate":
        required = {
            "candidate_id", "edge_id", "subject", "relation", "object", "depth", "direction",
            "state", "support_count", "sample_count", "request_ids", "prompt_variants",
            "relation_sources", "evidence_ids", "rejection_reason", "cove_outcome",
        }
        _strict_keys(data, required=required, optional=set(), field_name="candidate")
        return cls(
            candidate_id=data["candidate_id"],
            edge_id=data["edge_id"],
            subject=EntityRef.from_dict(data["subject"]),
            relation=RelationRef.from_dict(data["relation"]),
            object=EntityRef.from_dict(data["object"]),
            depth=data["depth"],
            direction=data["direction"],
            state=data["state"],
            support_count=data["support_count"],
            sample_count=data["sample_count"],
            request_ids=_tuple_of_strings(data["request_ids"], field_name="request_ids"),
            prompt_variants=_tuple_of_strings(data["prompt_variants"], field_name="prompt_variants"),
            relation_sources=_tuple_of_strings(data["relation_sources"], field_name="relation_sources"),
            evidence_ids=_tuple_of_strings(data["evidence_ids"], field_name="evidence_ids"),
            rejection_reason=data["rejection_reason"],
            cove_outcome=data["cove_outcome"],
        )


@dataclass(frozen=True)
class KGEdge:
    edge_id: str
    subject: EntityRef
    relation: RelationRef
    object: EntityRef
    status: EdgeStatus
    origin: EdgeOrigin
    depth: int
    probe_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    support_count: int | None = None
    sample_count: int | None = None
    cove_outcome: CoveOutcome = "not_run"

    def __post_init__(self) -> None:
        object.__setattr__(self, "edge_id", normalize_text(self.edge_id))
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("edge subject/object have invalid types")
        if not isinstance(self.relation, RelationRef):
            raise KGValidationError("edge relation has invalid type")
        if self.status not in {"active", "superseded"}:
            raise KGValidationError(f"invalid edge status={self.status}")
        if self.origin not in {"edit_new", "edit_old", "llm_probe"}:
            raise KGValidationError(f"invalid edge origin={self.origin}")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 0:
            raise KGValidationError("edge depth must be a non-negative integer")
        if self.cove_outcome not in {
            "not_run", "supported", "contradicted", "abstained",
            "unclear", "direction_error", "relation_error",
        }:
            raise KGValidationError(f"invalid cove_outcome={self.cove_outcome}")
        object.__setattr__(self, "probe_ids", _tuple_of_strings(self.probe_ids, field_name="probe_ids"))
        object.__setattr__(self, "evidence_ids", _tuple_of_strings(self.evidence_ids, field_name="evidence_ids"))
        if (self.support_count is None) != (self.sample_count is None):
            raise KGValidationError("support_count and sample_count must both be set or both be null")
        if self.support_count is not None:
            if (
                isinstance(self.support_count, bool)
                or isinstance(self.sample_count, bool)
                or not isinstance(self.support_count, int)
                or not isinstance(self.sample_count, int)
            ):
                raise KGValidationError("support counts must be integers")
            if not 0 <= self.support_count <= self.sample_count:
                raise KGValidationError("support_count must be between zero and sample_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "subject": self.subject.to_dict(),
            "relation": self.relation.to_dict(),
            "object": self.object.to_dict(),
            "status": self.status,
            "origin": self.origin,
            "depth": self.depth,
            "probe_ids": list(self.probe_ids),
            "evidence_ids": list(self.evidence_ids),
            "support_count": self.support_count,
            "sample_count": self.sample_count,
            "cove_outcome": self.cove_outcome,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KGEdge":
        required = {"edge_id", "subject", "relation", "object", "status", "origin", "depth"}
        optional = {"probe_ids", "evidence_ids", "support_count", "sample_count", "cove_outcome"}
        _strict_keys(data, required=required, optional=optional, field_name="edge")
        return cls(
            edge_id=data["edge_id"],
            subject=EntityRef.from_dict(data["subject"]),
            relation=RelationRef.from_dict(data["relation"]),
            object=EntityRef.from_dict(data["object"]),
            status=data["status"],
            origin=data["origin"],
            depth=data["depth"],
            probe_ids=_tuple_of_strings(data.get("probe_ids", ()), field_name="probe_ids"),
            evidence_ids=_tuple_of_strings(data.get("evidence_ids", ()), field_name="evidence_ids"),
            support_count=data.get("support_count"),
            sample_count=data.get("sample_count"),
            cove_outcome=data.get("cove_outcome", "not_run"),
        )


@dataclass(frozen=True)
class CrawlMetadata:
    backend_type: str
    model_name: str
    prompt_versions: Mapping[str, str]
    config: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend_type", normalize_text(self.backend_type))
        object.__setattr__(self, "model_name", normalize_text(self.model_name))
        if not isinstance(self.prompt_versions, Mapping) or not self.prompt_versions:
            raise KGValidationError("prompt_versions must be a non-empty object")
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in self.prompt_versions.items()):
            raise KGValidationError("prompt_versions keys and values must be strings")
        if not isinstance(self.config, Mapping):
            raise KGValidationError("metadata.config must be an object")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "model_name": self.model_name,
            "prompt_versions": dict(self.prompt_versions),
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CrawlMetadata":
        required = {"backend_type", "model_name", "prompt_versions", "config"}
        _strict_keys(data, required=required, optional=set(), field_name="metadata")
        return cls(**{key: data[key] for key in required})


@dataclass(frozen=True)
class LocalKnowledgeGraph:
    case_id: int | str
    guidance_mode: GuidanceMode
    edits: tuple[KnowledgeEdit, ...]
    edges: tuple[KGEdge, ...]
    evidence: tuple[ProbeEvidence, ...]
    metadata: CrawlMetadata
    probe_count: int
    truncated: bool
    truncation_reason: TruncationReason | None = None
    candidates: tuple[BeliefCandidate, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        if self.schema_version not in {SCHEMA_VERSION, *LEGACY_SCHEMA_VERSIONS}:
            raise KGValidationError(f"unsupported schema_version={self.schema_version}")
        if isinstance(self.case_id, bool) or not isinstance(self.case_id, (int, str)):
            raise KGValidationError("graph case_id must be an int or string")
        if self.guidance_mode not in {"edit_only", "question_guided"}:
            raise KGValidationError(f"unsupported guidance_mode={self.guidance_mode}")
        if isinstance(self.probe_count, bool) or not isinstance(self.probe_count, int) or self.probe_count < 0:
            raise KGValidationError("probe_count must be a non-negative integer")
        if not isinstance(self.truncated, bool):
            raise KGValidationError("truncated must be boolean")
        if self.truncated != (self.truncation_reason is not None):
            raise KGValidationError("truncated and truncation_reason disagree")
        if self.truncation_reason not in {None, "max_nodes", "max_active_edges", "max_probe_calls"}:
            raise KGValidationError(f"invalid truncation_reason={self.truncation_reason}")
        if not self.edits:
            raise KGValidationError("graph must contain at least one edit")
        if any(not isinstance(edit, KnowledgeEdit) for edit in self.edits):
            raise KGValidationError("graph edits must be KnowledgeEdit values")
        if any(not isinstance(edge, KGEdge) for edge in self.edges):
            raise KGValidationError("graph edges must be KGEdge values")
        if any(not isinstance(item, ProbeEvidence) for item in self.evidence):
            raise KGValidationError("graph evidence must be ProbeEvidence values")
        if any(not isinstance(item, BeliefCandidate) for item in self.candidates):
            raise KGValidationError("graph candidates must be BeliefCandidate values")
        if not isinstance(self.metadata, CrawlMetadata):
            raise KGValidationError("graph metadata must be CrawlMetadata")
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(set(edge_ids)) != len(edge_ids):
            raise KGValidationError("graph edge_id values must be unique")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise KGValidationError("graph evidence_id values must be unique")
        candidate_ids = [item.candidate_id for item in self.candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise KGValidationError("graph candidate_id values must be unique")
        known_evidence = set(evidence_ids)
        dangling = {
            evidence_id
            for edge in self.edges
            for evidence_id in edge.evidence_ids
            if evidence_id not in known_evidence
        }
        if dangling:
            raise KGValidationError(f"graph contains dangling evidence IDs: {sorted(dangling)}")
        candidate_dangling = {
            evidence_id
            for candidate in self.candidates
            for evidence_id in candidate.evidence_ids
            if evidence_id not in known_evidence
        }
        if candidate_dangling:
            raise KGValidationError(
                f"graph candidates contain dangling evidence IDs: {sorted(candidate_dangling)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "guidance_mode": self.guidance_mode,
            "edits": [edit.to_dict() for edit in self.edits],
            "edges": [edge.to_dict() for edge in self.edges],
            "evidence": [item.to_dict() for item in self.evidence],
            "candidates": [item.to_dict() for item in self.candidates],
            "metadata": self.metadata.to_dict(),
            "probe_count": self.probe_count,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LocalKnowledgeGraph":
        required = {
            "schema_version", "case_id", "guidance_mode", "edits", "edges", "evidence",
            "metadata", "probe_count", "truncated", "truncation_reason",
        }
        _strict_keys(data, required=required, optional={"candidates"}, field_name="graph")
        for name in ("edits", "edges", "evidence"):
            if not isinstance(data[name], list):
                raise KGValidationError(f"graph.{name} must be a list")
        if "candidates" in data and not isinstance(data["candidates"], list):
            raise KGValidationError("graph.candidates must be a list")
        return cls(
            schema_version=data["schema_version"],
            case_id=data["case_id"],
            guidance_mode=data["guidance_mode"],
            edits=tuple(KnowledgeEdit.from_dict(item) for item in data["edits"]),
            edges=tuple(KGEdge.from_dict(item) for item in data["edges"]),
            evidence=tuple(ProbeEvidence.from_dict(item) for item in data["evidence"]),
            metadata=CrawlMetadata.from_dict(data["metadata"]),
            probe_count=data["probe_count"],
            truncated=data["truncated"],
            truncation_reason=data["truncation_reason"],
            candidates=tuple(BeliefCandidate.from_dict(item) for item in data.get("candidates", ())),
        )


def canonical_entity_key(entity: EntityRef) -> str:
    if entity.external_id is not None:
        return f"id:{normalize_text(entity.external_id).casefold()}"
    return f"label:{normalize_text(entity.label).casefold()}"


def canonical_relation_key(relation: RelationRef) -> str:
    if relation.external_id is not None:
        return f"id:{normalize_text(relation.external_id).casefold()}"
    return f"label:{normalize_relation_surface(relation_surface_label(relation))}"


def relation_surface_label(relation: RelationRef, *, prefer_detailed: bool = True) -> str:
    if prefer_detailed:
        if relation.canonical_label is not None:
            return relation.canonical_label
        if relation.detailed_label is not None:
            return relation.detailed_label
    return relation.label


def entity_refs_equal(left: EntityRef, right: EntityRef) -> bool:
    if left.external_id is not None and right.external_id is not None:
        return left.external_id.casefold() == right.external_id.casefold()
    return normalize_text(left.label).casefold() == normalize_text(right.label).casefold()


def relation_refs_equal(left: RelationRef, right: RelationRef) -> bool:
    if left.external_id is not None and right.external_id is not None:
        return left.external_id.casefold() == right.external_id.casefold()
    return normalize_relation_surface(relation_surface_label(left)) == normalize_relation_surface(
        relation_surface_label(right)
    )


def edge_refs_equal(left: KGEdge, right: KGEdge) -> bool:
    return (
        entity_refs_equal(left.subject, right.subject)
        and relation_refs_equal(left.relation, right.relation)
        and entity_refs_equal(left.object, right.object)
    )


def canonical_edge_key(edge: KGEdge) -> tuple[str, str, str]:
    return canonical_entity_key(edge.subject), canonical_relation_key(edge.relation), canonical_entity_key(edge.object)


def stable_edge_id(subject: EntityRef, relation: RelationRef, object_: EntityRef) -> str:
    payload = json.dumps(
        [canonical_entity_key(subject), canonical_relation_key(relation), canonical_entity_key(object_)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "edge:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def active_edges(graph: LocalKnowledgeGraph) -> tuple[KGEdge, ...]:
    return tuple(edge for edge in graph.edges if edge.status == "active")


def superseded_edges(graph: LocalKnowledgeGraph) -> tuple[KGEdge, ...]:
    return tuple(edge for edge in graph.edges if edge.status == "superseded")
