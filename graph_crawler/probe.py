from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Protocol

from .errors import KGValidationError, ProbeParseError, ProbeTransportError
from .dynamic_cove import DynamicCoveRequest, DynamicCoveResponse
from .dynamic_cove import render_messages as render_dynamic_cove_messages
from .dynamic_cove import response_schema as dynamic_cove_response_schema
from .schema import (
    Direction,
    EntityRef,
    GuidanceMode,
    RelationRef,
    normalize_relation_surface,
    normalize_text,
    relation_surface_label,
)
from .relations import CANONICAL_MQUAKE_RELATIONS

TraceCallback = Callable[[Mapping[str, Any]], None]
RepairCallback = Callable[[str, Mapping[str, Any]], None]

RELATION_PROMPT_VERSION = "ske-kg-relation-discovery-v4"
COMPLETION_PROMPT_VERSION = "ske-kg-entity-completion-v6"
COVE_PROMPT_VERSION = "ske-kg-cove-factored-v2"
FACT_PROMPT_VERSION = "ske-kg-explicit-directed-fact-enumeration-v14-debug-exclusion-audit"
FACT_COVE_PROMPT_VERSION = "ske-kg-fact-cove-v18-detailed-only-literal"
RELATION_ALIGNMENT_PROMPT_VERSION = "ske-kg-detailed-relation-alignment-v14-independent-role-schemas"
RELATION_ROLE_PROMPT_VERSION = "ske-kg-relation-role-schema-v6-forward-only"
RELATION_ROLE_CONSISTENCY_PROMPT_VERSION = "ske-kg-relation-role-consistency-v6-forward-ab-only"
RELATION_GEOMETRY_PROMPT_VERSION = "ske-kg-anonymous-type-geometry-v9-explicit-variable-mapping"
RELATION_MULTIPLICITY_PROMPT_VERSION = "ske-kg-relation-multiplicity-v4-static-single-or-multiple"
REPLAY_CONFLICT_PROMPT_VERSION = "ske-kg-replay-conflict-v1-coexistence"
ENTITY_PROFILE_PROMPT_VERSION = "ske-kg-entity-profile-v2-grounded"
ENTITY_EQUIVALENCE_PROMPT_VERSION = "ske-kg-entity-equivalence-v1-identity-only"
ENTITY_LANGUAGE_POLICIES = frozenset({"free", "english"})
RELATION_ALIGNMENT_STATUSES = frozenset(
    {"mapped", "new_relation", "invalid", "no_match", "ambiguous"}
)
RELATION_ALIGNMENT_DIRECTIONS = frozenset({"same", "reversed", "none"})
RELATION_MULTIPLICITIES = frozenset({"single", "multiple", "unknown"})
PAIR_RECONCILIATION_OUTCOMES = frozenset({
    "equivalent_same_direction", "equivalent_inverse", "left_entails_right",
    "right_entails_left", "related_but_distinct", "distinct", "unclear"
})


@dataclass(frozen=True)
class RelationProbeRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    max_relations: int
    prompt_variant: str = "direct"
    candidate_relations: tuple[RelationRef, ...] = ()
    allow_open_relations: bool = True
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id,
            self.frontier,
            self.direction,
            self.depth,
            self.max_relations,
            self.guidance_mode,
            self.guidance_questions,
        )
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        if any(not isinstance(item, RelationRef) for item in self.candidate_relations):
            raise KGValidationError("candidate_relations must contain RelationRef values")
        if not isinstance(self.allow_open_relations, bool):
            raise KGValidationError("allow_open_relations must be boolean")
        if not self.candidate_relations and not self.allow_open_relations:
            raise KGValidationError("relation request must have a catalog or allow open relations")
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class CompletionProbeRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    relation: RelationRef
    direction: Direction
    depth: int
    max_entities: int
    prompt_variant: str
    stage: str = "candidate"
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    sampling_seed: int | None = None
    entity_language_policy: str = "english"

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id,
            self.frontier,
            self.direction,
            self.depth,
            self.max_entities,
            self.guidance_mode,
            self.guidance_questions,
        )
        if not isinstance(self.relation, RelationRef):
            raise KGValidationError("completion relation must be a RelationRef")
        if self.stage not in {"candidate", "cove"}:
            raise KGValidationError(f"unsupported completion stage={self.stage}")
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        _validate_entity_language_policy(self.entity_language_policy)
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class SupersededAssociation:
    """An old directed association that acquisition must not restore."""

    subject: EntityRef
    relation: RelationRef
    object: EntityRef

    def __post_init__(self) -> None:
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("superseded association endpoints must be EntityRef values")
        if not isinstance(self.relation, RelationRef):
            raise KGValidationError("superseded association relation must be a RelationRef")

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject.to_dict(),
            "relation": self.relation.to_dict(),
            "object": self.object.to_dict(),
        }


@dataclass(frozen=True)
class FactProbeRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    max_facts: int
    prompt_variant: str = "direct"
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    entity_language_policy: str = "english"
    superseded_associations: tuple[SupersededAssociation, ...] = ()

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id,
            self.frontier,
            self.direction,
            self.depth,
            self.max_facts,
            self.guidance_mode,
            self.guidance_questions,
        )
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        if not isinstance(self.superseded_associations, tuple) or not all(
            isinstance(item, SupersededAssociation) for item in self.superseded_associations
        ):
            raise KGValidationError(
                "fact probe superseded_associations must be a tuple of SupersededAssociation"
            )
        if any(
            not (
                item.subject.label.casefold() == self.frontier.label.casefold()
                or item.object.label.casefold() == self.frontier.label.casefold()
            )
            for item in self.superseded_associations
        ):
            raise KGValidationError(
                "every superseded association must contain the fact probe frontier"
            )
        _validate_entity_language_policy(self.entity_language_policy)
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class ProfileGroundingFact:
    """A non-counterfactual fact used only to select an entity sense."""

    subject: EntityRef
    relation: RelationRef
    object: EntityRef

    def __post_init__(self) -> None:
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("profile grounding endpoints must be EntityRef values")
        if not isinstance(self.relation, RelationRef):
            raise KGValidationError("profile grounding relation must be a RelationRef")


@dataclass(frozen=True)
class EntityProfileRequest:
    request_id: str
    case_id: int | str
    entity: EntityRef
    prompt_variant: str = "entity_profile"
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    entity_language_policy: str = "english"
    grounding_facts: tuple[ProfileGroundingFact, ...] = ()

    def __post_init__(self) -> None:
        normalize_text(self.request_id)
        if not isinstance(self.entity, EntityRef):
            raise KGValidationError("entity profile request entity must be an EntityRef")
        if not isinstance(self.grounding_facts, tuple) or not all(
            isinstance(item, ProfileGroundingFact) for item in self.grounding_facts
        ):
            raise KGValidationError("entity profile grounding_facts must be a tuple of ProfileGroundingFact")
        if any(
            not (
                item.subject.label.casefold() == self.entity.label.casefold()
                or item.object.label.casefold() == self.entity.label.casefold()
            )
            for item in self.grounding_facts
        ):
            raise KGValidationError("every profile grounding fact must contain the profiled entity")
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        _guidance_text(self.guidance_mode, self.guidance_questions)
        _validate_entity_language_policy(self.entity_language_policy)
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class RelationAlignmentCandidate:
    canonical_relation: str
    inverse_relation: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical_relation", normalize_text(self.canonical_relation))
        object.__setattr__(self, "inverse_relation", normalize_text(self.inverse_relation))

    def to_dict(self) -> dict[str, str]:
        return {
            "canonical_relation": self.canonical_relation,
            "inverse_relation": self.inverse_relation,
        }


@dataclass(frozen=True)
class RelationAlignmentRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    subject: EntityRef
    detailed_relation: str
    object: EntityRef
    candidate_relations: tuple[RelationAlignmentCandidate, ...]
    prompt_variant: str = "detailed_alignment"
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    source_subject_role: str | None = None
    source_object_role: str | None = None
    candidate_subject_role: str | None = None
    candidate_object_role: str | None = None

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id,
            self.frontier,
            self.direction,
            self.depth,
            max(len(self.candidate_relations), 1),
            self.guidance_mode,
            self.guidance_questions,
        )
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("relation alignment subject/object must be EntityRef values")
        if not self.candidate_relations:
            raise KGValidationError("relation alignment requires candidate relations")
        if any(not isinstance(item, RelationAlignmentCandidate) for item in self.candidate_relations):
            raise KGValidationError("relation alignment candidates have invalid type")
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "detailed_relation", normalize_text(self.detailed_relation))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class RelationRoleRequest:
    request_id: str
    case_id: int | str
    relation: str
    inverse_relation: str | None = None
    perspective: str = "semantic"
    prompt_variant: str = "relation_role_schema"
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "relation", normalize_text(self.relation))
        if self.inverse_relation is not None:
            object.__setattr__(self, "inverse_relation", normalize_text(self.inverse_relation))
        if self.perspective not in {"semantic", "cloze"}:
            raise KGValidationError("relation role perspective must be semantic or cloze")
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class RelationRoleConsistencyRequest:
    request_id: str
    case_id: int | str
    relation: str
    schema_a: Mapping[str, str]
    schema_b: Mapping[str, str]
    perspective: str
    prompt_variant: str = "relation_role_consistency"
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "relation", "prompt_variant"):
            object.__setattr__(self, name, normalize_text(getattr(self, name)))
        if self.perspective not in {"forward", "inverse"}:
            raise KGValidationError("relation role consistency perspective must be forward or inverse")
        forward_required = {
            "forward_template", "subject_role", "object_role",
        }
        inverse_required = {"forward_template", "inverse_relation", "inverse_template"}
        required = forward_required if self.perspective == "forward" else inverse_required
        for schema in (self.schema_a, self.schema_b):
            if not isinstance(schema, Mapping) or set(schema) != required:
                raise KGValidationError("relation role consistency schema has invalid fields")
            if not all(isinstance(value, str) for value in schema.values()):
                raise KGValidationError("relation role consistency schema fields must be strings")
            if not all(schema[name].strip() for name in required):
                raise KGValidationError(
                    f"relation role consistency {self.perspective} fields must be non-empty strings"
                )
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class RelationGeometryRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    subject: EntityRef
    object: EntityRef
    canonical_relation: str
    inverse_relation: str
    canonical_subject_role: str
    canonical_object_role: str
    canonical_subject_type_constraint: str = "entity"
    canonical_object_type_constraint: str = "entity"
    directed_template: str | None = None
    orientation: str = "same"
    prompt_variant: str = "relation_geometry"
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id, self.frontier, self.direction, self.depth, 1, "edit_only", ()
        )
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("relation geometry endpoints must be EntityRef values")
        for name in (
            "request_id", "canonical_relation", "inverse_relation",
            "canonical_subject_role", "canonical_object_role", "canonical_subject_type_constraint",
            "canonical_object_type_constraint", "prompt_variant",
        ):
            object.__setattr__(self, name, normalize_text(getattr(self, name)))
        if self.directed_template is not None:
            object.__setattr__(self, "directed_template", normalize_text(self.directed_template))
        if self.orientation not in {"same", "reversed"}:
            raise KGValidationError("relation geometry orientation must be same or reversed")
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class EntityEquivalenceRequest:
    request_id: str
    case_id: int | str
    target_label: str
    answer_label: str
    target_coarse_type: str | None = None
    prompt_variant: str = "entity_equivalence"
    sampling_seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "target_label", "answer_label", "prompt_variant"):
            object.__setattr__(self, name, normalize_text(getattr(self, name)))
        if self.target_coarse_type is not None:
            object.__setattr__(
                self, "target_coarse_type", normalize_text(self.target_coarse_type)
            )
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class RelationMultiplicityRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    subject: EntityRef
    canonical_relation: str
    inverse_relation: str | None
    object: EntityRef
    prompt_variant: str = "relation_multiplicity"
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    perspective: str = "direct"
    focus_direction: str = "forward"

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id, self.frontier, self.direction, self.depth, 1,
            self.guidance_mode, self.guidance_questions,
        )
        if not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef):
            raise KGValidationError("relation multiplicity subject/object must be EntityRef values")
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "canonical_relation", normalize_text(self.canonical_relation))
        if self.inverse_relation is not None:
            object.__setattr__(self, "inverse_relation", normalize_text(self.inverse_relation))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        if self.perspective not in {"direct", "counterexample"}:
            raise KGValidationError("multiplicity perspective must be direct or counterexample")
        if self.focus_direction not in {"forward", "inverse"}:
            raise KGValidationError("multiplicity focus direction must be forward or inverse")
        _validate_sampling_seed(self.sampling_seed)


@dataclass(frozen=True)
class PairReconciliationRequest:
    request_id: str
    case_id: int | str
    frontier: EntityRef
    direction: Direction
    depth: int
    left_subject: EntityRef
    left_relation: RelationRef
    left_object: EntityRef
    right_subject: EntityRef
    right_relation: RelationRef
    right_object: EntityRef
    prompt_variant: str = "pair_reconciliation"
    sampling_seed: int | None = None
    guidance_mode: GuidanceMode = "edit_only"
    guidance_questions: tuple[str, ...] = ()
    endpoint_geometry: str = "same"

    def __post_init__(self) -> None:
        _validate_request_context(
            self.request_id, self.frontier, self.direction, self.depth, 1,
            self.guidance_mode, self.guidance_questions,
        )
        entities = (self.left_subject, self.left_object, self.right_subject, self.right_object)
        if any(not isinstance(item, EntityRef) for item in entities):
            raise KGValidationError("pair reconciliation endpoints must be EntityRef values")
        if not isinstance(self.left_relation, RelationRef) or not isinstance(self.right_relation, RelationRef):
            raise KGValidationError("pair reconciliation relations must be RelationRef values")
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        object.__setattr__(self, "prompt_variant", normalize_text(self.prompt_variant))
        if self.endpoint_geometry not in {"same", "reversed"}:
            raise KGValidationError("pair endpoint geometry must be same or reversed")
        _validate_sampling_seed(self.sampling_seed)

    @property
    def allowed_outcomes(self) -> frozenset[str]:
        if self.endpoint_geometry == "same":
            return frozenset({
                "equivalent_same_direction", "left_entails_right", "right_entails_left",
                "related_but_distinct", "distinct", "unclear",
            })
        return frozenset({"equivalent_inverse", "related_but_distinct", "distinct", "unclear"})


def _validate_sampling_seed(value: int | None) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise KGValidationError("sampling_seed must be a non-negative integer or null")


def _validate_entity_language_policy(value: str) -> None:
    if value not in ENTITY_LANGUAGE_POLICIES:
        raise KGValidationError("entity_language_policy must be free or english")


def _validate_request_context(
    request_id: str,
    frontier: EntityRef,
    direction: Direction,
    depth: int,
    limit: int,
    guidance_mode: GuidanceMode,
    guidance_questions: tuple[str, ...],
) -> None:
    normalize_text(request_id)
    if not isinstance(frontier, EntityRef):
        raise KGValidationError("probe frontier must be an EntityRef")
    if direction not in {"outgoing", "incoming"}:
        raise KGValidationError(f"invalid probe direction={direction}")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise KGValidationError("probe depth must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise KGValidationError("probe result limit must be a positive integer")
    _guidance_text(guidance_mode, guidance_questions)


def _entity_language_text(policy: str) -> str:
    _validate_entity_language_policy(policy)
    if policy == "free":
        return ""
    return (
        " Prefer standard English entity labels when an English name is conventional. "
        "Keep romanized/original names for people, places, works, or organizations without a common "
        "English translation. Do not output Chinese translations for ordinary country, place, language, "
        "currency, or organization names; for example, write 'United Kingdom' rather than '英国'."
    )


def _entity_context(entity: EntityRef) -> str:
    parts = [entity.label]
    qualifiers = []
    if entity.coarse_type:
        qualifiers.append(entity.coarse_type)
    if entity.simple_description:
        qualifiers.append(entity.simple_description)
    if qualifiers:
        parts.append(f"({'; '.join(qualifiers)})")
    return " ".join(parts)


@dataclass(frozen=True)
class RelationProbeResponse:
    request_id: str
    relations: tuple[RelationRef, ...]
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = RELATION_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletionProbeResponse:
    request_id: str
    entities: tuple[EntityRef, ...]
    abstained: bool
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str
    usage: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AtomicFact:
    relation: RelationRef
    neighbor: EntityRef
    subject: EntityRef | None = None
    object: EntityRef | None = None
    anchor_direction: Direction | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.relation, RelationRef) or not isinstance(self.neighbor, EntityRef):
            raise KGValidationError("atomic fact requires a relation and neighbor entity")
        if (self.subject is None) != (self.object is None):
            raise KGValidationError("explicit atomic fact requires both subject and object")
        if self.subject is not None and (
            not isinstance(self.subject, EntityRef) or not isinstance(self.object, EntityRef)
        ):
            raise KGValidationError("atomic fact subject/object must be EntityRef values")
        if self.anchor_direction is not None and self.anchor_direction not in {"outgoing", "incoming"}:
            raise KGValidationError("atomic fact anchor_direction must be outgoing or incoming")

    @property
    def has_explicit_slots(self) -> bool:
        return self.subject is not None and self.object is not None


@dataclass(frozen=True)
class FactProbeResponse:
    request_id: str
    facts: tuple[AtomicFact, ...]
    abstained: bool
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = FACT_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EntityProfileResponse:
    request_id: str
    entity: EntityRef
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = ENTITY_PROFILE_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.entity, EntityRef):
            raise KGValidationError("entity profile response entity must be an EntityRef")


@dataclass(frozen=True)
class RelationAlignmentResponse:
    request_id: str
    status: str
    canonical_relation: str | None
    direction: str | None
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = RELATION_ALIGNMENT_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)
    inverse_relation: str | None = None
    source_subject_role: str | None = None
    source_object_role: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        if self.status not in RELATION_ALIGNMENT_STATUSES:
            raise KGValidationError(f"unsupported relation alignment status={self.status}")
        if self.status == "mapped":
            if self.canonical_relation is None:
                raise KGValidationError("mapped relation alignment requires canonical_relation")
            object.__setattr__(self, "canonical_relation", normalize_text(self.canonical_relation))
            if self.direction not in {"same", "reversed"}:
                raise KGValidationError("mapped relation alignment requires same or reversed direction")
        elif self.status == "new_relation":
            if self.canonical_relation is None:
                raise KGValidationError("new relation alignment requires canonical_relation")
            object.__setattr__(self, "canonical_relation", normalize_text(self.canonical_relation))
            if self.inverse_relation is not None:
                object.__setattr__(self, "inverse_relation", normalize_text(self.inverse_relation))
            if self.direction != "same":
                raise KGValidationError("new relation alignment requires direction=same")
        else:
            if self.canonical_relation is not None:
                object.__setattr__(self, "canonical_relation", normalize_text(self.canonical_relation))
            if self.direction is not None and self.direction not in RELATION_ALIGNMENT_DIRECTIONS:
                raise KGValidationError(f"unsupported relation alignment direction={self.direction}")
        object.__setattr__(self, "reason", normalize_text(self.reason))
        role_targets = {"canonical_subject", "canonical_object", "none"}
        for field_name in ("source_subject_role", "source_object_role"):
            value = getattr(self, field_name)
            if value is not None and value not in role_targets:
                raise KGValidationError(f"invalid relation alignment {field_name}={value}")


@dataclass(frozen=True)
class RelationRoleResponse:
    request_id: str
    status: str
    subject_role: str | None
    object_role: str | None
    inverse_relation: str | None
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    forward_template: str | None = None
    inverse_template: str | None = None
    subject_type_constraint: str | None = None
    object_type_constraint: str | None = None
    prompt_version: str = RELATION_ROLE_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"valid", "ambiguous", "invalid"}:
            raise KGValidationError("invalid relation role status")
        if self.status == "valid" and (not self.subject_role or not self.object_role):
            raise KGValidationError("valid relation role schema requires both roles")
        if self.status == "valid" and (
            not self.forward_template
            or not self.subject_type_constraint or not self.object_type_constraint
        ):
            raise KGValidationError(
                "valid relation role schema requires a forward template and endpoint type constraints"
            )
        if bool(self.inverse_relation) != bool(self.inverse_template):
            raise KGValidationError(
                "inverse relation wording and inverse template must be present together"
            )


@dataclass(frozen=True)
class RelationRoleConsistencyResponse:
    request_id: str
    status: str
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = RELATION_ROLE_CONSISTENCY_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"consistent", "inconsistent", "unclear"}:
            raise KGValidationError("invalid relation role consistency status")
        object.__setattr__(self, "reason", normalize_text(self.reason))


@dataclass(frozen=True)
class EntityEquivalenceResponse:
    request_id: str
    status: str
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = ENTITY_EQUIVALENCE_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        if self.status not in {"same", "different", "unclear"}:
            raise KGValidationError("invalid entity equivalence status")
        object.__setattr__(self, "reason", normalize_text(self.reason))


@dataclass(frozen=True)
class RelationGeometryResponse:
    request_id: str
    subject_slot_valid: bool | None
    object_slot_valid: bool | None
    status: str
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = RELATION_GEOMETRY_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"valid", "invalid", "unclear"}:
            raise KGValidationError("invalid directed slot compatibility status")
        if self.status == "valid" and (
            self.subject_slot_valid is not True or self.object_slot_valid is not True
        ):
            raise KGValidationError("valid slot compatibility requires both slots")
        if self.status == "invalid" and not (
            self.subject_slot_valid is False or self.object_slot_valid is False
        ):
            raise KGValidationError("invalid slot compatibility requires a false slot")


@dataclass(frozen=True)
class RelationMultiplicityResponse:
    request_id: str
    forward_multiplicity: str
    inverse_multiplicity: str
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    prompt_version: str = RELATION_MULTIPLICITY_PROMPT_VERSION
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        if self.forward_multiplicity not in RELATION_MULTIPLICITIES:
            raise KGValidationError("invalid forward relation multiplicity")
        if self.inverse_multiplicity not in RELATION_MULTIPLICITIES:
            raise KGValidationError("invalid inverse relation multiplicity")
        object.__setattr__(self, "reason", normalize_text(self.reason))


@dataclass(frozen=True)
class PairReconciliationResponse:
    request_id: str
    outcome: str
    reason: str
    raw_text: str
    backend_type: str
    model_name: str
    usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", normalize_text(self.request_id))
        if self.outcome not in PAIR_RECONCILIATION_OUTCOMES:
            raise KGValidationError("invalid pair reconciliation outcome")
        object.__setattr__(self, "reason", normalize_text(self.reason))


class ModelBeliefProber(Protocol):
    def describe(self) -> Mapping[str, Any]: ...

    def discover_relations(self, request: RelationProbeRequest) -> RelationProbeResponse: ...

    def complete_entities(self, request: CompletionProbeRequest) -> CompletionProbeResponse: ...

    def enumerate_facts(self, request: FactProbeRequest) -> FactProbeResponse: ...

    def describe_entity(self, request: EntityProfileRequest) -> EntityProfileResponse: ...

    def align_relation(self, request: RelationAlignmentRequest) -> RelationAlignmentResponse: ...

    def induce_relation_roles(self, request: RelationRoleRequest) -> RelationRoleResponse: ...

    def check_relation_role_consistency(
        self, request: RelationRoleConsistencyRequest
    ) -> RelationRoleConsistencyResponse: ...

    def check_relation_geometry(self, request: RelationGeometryRequest) -> RelationGeometryResponse: ...

    def check_entity_equivalence(
        self, request: EntityEquivalenceRequest
    ) -> EntityEquivalenceResponse: ...

    def classify_relation_multiplicity(
        self, request: RelationMultiplicityRequest
    ) -> RelationMultiplicityResponse: ...

    def reconcile_relation_pair(
        self, request: PairReconciliationRequest
    ) -> PairReconciliationResponse: ...


def _parse_json_object(raw_text: str, *, case_id: int | str, request_id: str) -> Mapping[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProbeParseError(f"case_id={case_id} request_id={request_id}: empty response")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ProbeParseError(f"case_id={case_id} request_id={request_id}: invalid JSON") from exc
    if not isinstance(data, dict):
        raise ProbeParseError(f"case_id={case_id} request_id={request_id}: response root must be an object")
    return data


def parse_relation_response(raw_text: str, request: RelationProbeRequest) -> tuple[RelationRef, ...]:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) != {"relations"} or not isinstance(data["relations"], list):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: expected only a relations list"
        )
    if len(data["relations"]) > request.max_relations:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: too many relations"
        )
    result: list[RelationRef] = []
    seen: set[str] = set()
    for item in data["relations"]:
        if not isinstance(item, dict) or set(item) != {"label"}:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid relation object"
            )
        try:
            relation = RelationRef(label=item["label"])
        except (TypeError, ValueError) as exc:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid relation label"
            ) from exc
        key = relation.label.casefold()
        if key not in seen:
            result.append(relation)
            seen.add(key)
    return tuple(result)


def parse_completion_response(
    raw_text: str,
    request: CompletionProbeRequest,
    *,
    repair_callback: RepairCallback | None = None,
) -> tuple[tuple[EntityRef, ...], bool]:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) not in ({"entities"}, {"entities", "abstained"}):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "expected only entities and optional abstained"
        )
    if not isinstance(data["entities"], list):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid completion types"
        )
    if len(data["entities"]) > request.max_entities:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: too many entities"
        )
    raw_abstained = len(data["entities"]) == 0
    if "abstained" not in data:
        if repair_callback is not None:
            repair_callback("inferred_missing_abstained", {"inferred_value": raw_abstained})
    else:
        if not isinstance(data["abstained"], bool):
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid completion types"
            )
        if data["abstained"] != raw_abstained:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: "
                "abstained must match an empty entity list"
            )
    entities: list[EntityRef] = []
    seen: set[str] = set()
    for item in data["entities"]:
        if not isinstance(item, dict) or set(item) != {"label"}:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid entity object"
            )
        try:
            entity = EntityRef(label=item["label"])
        except (TypeError, ValueError) as exc:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid entity label"
            ) from exc
        if entity_refs_same_label(entity, request.frontier):
            if repair_callback is not None:
                repair_callback("filtered_self_loop", {"entity_label": entity.label})
            continue
        key = entity.label.casefold()
        if key not in seen:
            entities.append(entity)
            seen.add(key)
    return tuple(entities), not entities


def _parse_profiled_entity(
    item: Any,
    *,
    case_id: int | str,
    request_id: str,
    field_name: str,
) -> EntityRef:
    if isinstance(item, str):
        try:
            return EntityRef(label=item)
        except (TypeError, ValueError) as exc:
            raise ProbeParseError(
                f"case_id={case_id} request_id={request_id}: invalid {field_name} entity label"
            ) from exc
    if not isinstance(item, dict) or not {"label"} <= set(item):
        raise ProbeParseError(
            f"case_id={case_id} request_id={request_id}: invalid {field_name} entity object"
        )
    allowed = {"label", "coarse_type", "simple_description"}
    if set(item) - allowed:
        raise ProbeParseError(
            f"case_id={case_id} request_id={request_id}: invalid {field_name} entity keys"
        )
    try:
        return EntityRef(
            label=item["label"],
            coarse_type=item.get("coarse_type"),
            simple_description=item.get("simple_description"),
        )
    except (TypeError, ValueError) as exc:
        raise ProbeParseError(
            f"case_id={case_id} request_id={request_id}: invalid {field_name} entity value"
        ) from exc


def parse_entity_profile_response(raw_text: str, request: EntityProfileRequest) -> EntityRef:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) != {"label", "coarse_type", "simple_description"}:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "expected label, coarse_type, and simple_description"
        )
    entity = _parse_profiled_entity(
        data,
        case_id=request.case_id,
        request_id=request.request_id,
        field_name="profile",
    )
    if not entity_refs_same_label(entity, request.entity):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: profile label changed entity"
        )
    if (entity.coarse_type is None) != (entity.simple_description is None):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "unresolved entity profile must set both coarse_type and simple_description to null"
        )
    return EntityRef(
        label=request.entity.label,
        external_id=request.entity.external_id,
        aliases=request.entity.aliases,
        coarse_type=entity.coarse_type,
        simple_description=entity.simple_description,
    )


def parse_fact_response(
    raw_text: str,
    request: FactProbeRequest,
    *,
    repair_callback: RepairCallback | None = None,
) -> tuple[tuple[AtomicFact, ...], bool]:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) not in ({"facts"}, {"facts", "abstained"}) or not isinstance(data["facts"], list):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "expected only facts and optional abstained"
        )
    if len(data["facts"]) > request.max_facts:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: too many facts"
        )
    raw_abstained = len(data["facts"]) == 0
    if "abstained" not in data:
        if repair_callback is not None:
            repair_callback("inferred_missing_abstained", {"inferred_value": raw_abstained})
    elif not isinstance(data["abstained"], bool):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "abstained must be boolean"
        )
    elif data["abstained"] != raw_abstained and repair_callback is not None:
        repair_callback(
            "repaired_inconsistent_abstained",
            {"reported_value": data["abstained"], "inferred_value": raw_abstained},
        )
    facts: list[AtomicFact] = []
    seen: set[tuple[str, str, str]] = set()
    for item in data["facts"]:
        if not isinstance(item, dict) or set(item) != {
            "relation", "detailed_relation", "subject", "object"
        }:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid fact object"
            )
        try:
            parsed_subject = _parse_profiled_entity(
                item["subject"],
                case_id=request.case_id,
                request_id=request.request_id,
                field_name="subject",
            )
            parsed_object = _parse_profiled_entity(
                item["object"],
                case_id=request.case_id,
                request_id=request.request_id,
                field_name="object",
            )
            subject_is_anchor = _is_exact_anchor_echo(parsed_subject, request.frontier)
            object_is_anchor = _is_exact_anchor_echo(parsed_object, request.frontier)
            if subject_is_anchor:
                parsed_subject = request.frontier
            if object_is_anchor:
                parsed_object = request.frontier
            if subject_is_anchor and object_is_anchor:
                if repair_callback is not None:
                    repair_callback("filtered_self_loop", {"entity_label": request.frontier.label})
                continue
            if not subject_is_anchor and not object_is_anchor:
                if repair_callback is not None:
                    repair_callback(
                        "filtered_anchor_absent",
                        {
                            "requested_direction": request.direction,
                            "expected_anchor_label": request.frontier.label,
                            "subject_label": parsed_subject.label,
                            "object_label": parsed_object.label,
                        },
                    )
                continue
            actual_direction: Direction = "outgoing" if subject_is_anchor else "incoming"
            if actual_direction != request.direction and repair_callback is not None:
                repair_callback(
                    "repaired_requested_direction_mismatch",
                    {
                        "requested_direction": request.direction,
                        "actual_direction": actual_direction,
                        "anchor_label": request.frontier.label,
                        "subject_label": parsed_subject.label,
                        "object_label": parsed_object.label,
                    },
                )
            subject = parsed_subject
            object_ = parsed_object
            neighbor = object_ if actual_direction == "outgoing" else subject
            fact = AtomicFact(
                RelationRef(label=item["relation"], detailed_label=item.get("detailed_relation")),
                neighbor,
                subject,
                object_,
                actual_direction,
            )
        except (TypeError, ValueError) as exc:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid fact value"
            ) from exc
        key = (
            relation_surface_label(fact.relation).casefold(),
            fact.subject.label.casefold(),
            fact.object.label.casefold(),
        )
        if key not in seen:
            facts.append(fact)
            seen.add(key)
    return tuple(facts), not facts


def parse_relation_alignment_response(
    raw_text: str,
    request: RelationAlignmentRequest,
) -> RelationAlignmentResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    legacy_shapes = (
        {"status", "canonical_relation", "direction", "reason"},
        {"status", "canonical_relation", "inverse_relation", "direction", "reason"},
    )
    current_shape = {
        "status", "canonical_relation", "inverse_relation", "direction", "reason",
        "source_subject_role", "source_object_role",
    }
    if set(data) not in (*legacy_shapes, current_shape):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "expected alignment fields including explicit source-to-canonical role geometry"
        )
    if (
        not isinstance(data["status"], str)
        or not isinstance(data["canonical_relation"], str)
        or ("inverse_relation" in data and not isinstance(data["inverse_relation"], str))
        or not isinstance(data["direction"], str)
        or not isinstance(data["reason"], str)
        or ("source_subject_role" in data and not isinstance(data["source_subject_role"], str))
        or ("source_object_role" in data and not isinstance(data["source_object_role"], str))
    ):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid alignment field types"
        )
    status = data["status"]
    if status not in RELATION_ALIGNMENT_STATUSES:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid alignment status"
        )
    direction = data["direction"]
    if direction not in RELATION_ALIGNMENT_DIRECTIONS:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid alignment direction"
        )
    canonical_relation = data["canonical_relation"].strip()
    inverse_relation = str(data.get("inverse_relation", "")).strip()
    if status == "mapped":
        allowed = {
            candidate.canonical_relation.casefold()
            for candidate in request.candidate_relations
        }
        if canonical_relation.casefold() not in allowed:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: "
                "canonical_relation is not one of the provided candidates"
            )
        if direction not in {"same", "reversed"}:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: mapped alignment requires direction"
            )
        parsed_relation: str | None = canonical_relation
        parsed_direction: str | None = direction
    elif status == "new_relation":
        if not canonical_relation:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: "
                "new_relation requires a canonical detailed phrase"
            )
        if direction != "same":
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: "
                "new_relation requires direction=same"
            )
        parsed_relation = canonical_relation
        parsed_direction = direction
    else:
        if status == "invalid" and canonical_relation:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: "
                "invalid alignment must not return canonical_relation"
            )
        parsed_relation = canonical_relation or None
        parsed_direction = None if direction == "none" else direction
    reason = data["reason"].strip() or "alignment model returned no reason"
    source_subject_role = data.get("source_subject_role")
    source_object_role = data.get("source_object_role")
    if source_subject_role is not None:
        allowed_roles = {"canonical_subject", "canonical_object", "none"}
        if source_subject_role not in allowed_roles or source_object_role not in allowed_roles:
            raise ProbeParseError(
                f"case_id={request.case_id} request_id={request.request_id}: invalid role geometry"
            )
    try:
        return RelationAlignmentResponse(
            request_id=request.request_id,
            status=status,
            canonical_relation=parsed_relation,
            direction=parsed_direction,
            reason=reason,
            raw_text=raw_text,
            backend_type="openai-compatible",
            model_name="unknown",
            inverse_relation=inverse_relation or None,
            source_subject_role=source_subject_role,
            source_object_role=source_object_role,
        )
    except KGValidationError as exc:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid alignment response"
        ) from exc


def parse_relation_role_response(
    raw_text: str, request: RelationRoleRequest
) -> RelationRoleResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    expected = {
        "status", "forward_template", "subject_role", "object_role",
        "subject_type_constraint", "object_type_constraint",
        "inverse_relation", "inverse_template", "reason",
    }
    if set(data) != expected or not all(isinstance(data[key], str) for key in expected):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid relation role schema"
        )
    status = data["status"]
    if status not in {"valid", "ambiguous", "invalid"}:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid relation role status"
        )
    subject_role = data["subject_role"].strip() or None
    object_role = data["object_role"].strip() or None
    inverse_relation = data["inverse_relation"].strip() or None
    forward_template = data["forward_template"].strip() or None
    inverse_template = data["inverse_template"].strip() or None
    subject_type_constraint = data["subject_type_constraint"].strip() or None
    object_type_constraint = data["object_type_constraint"].strip() or None
    if status == "valid" and (
        subject_role is None or object_role is None
        or forward_template is None
        or subject_type_constraint is None or object_type_constraint is None
    ):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: missing relation roles"
        )
    if status == "valid" and (
        len(re.findall(r"\bA\b", forward_template or "")) != 1
        or len(re.findall(r"\bB\b", forward_template or "")) != 1
    ):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "forward relation template must contain variables A and B exactly once"
        )
    inverse_valid = bool(inverse_relation and inverse_template)
    if inverse_valid:
        inverse_valid = (
            not re.search(r"\b[AB]\b", inverse_relation or "")
            and len(re.findall(r"\bA\b", inverse_template or "")) == 1
            and len(re.findall(r"\bB\b", inverse_template or "")) == 1
        )
    if not inverse_valid:
        inverse_relation = None
        inverse_template = None
    return RelationRoleResponse(
        request.request_id, status, subject_role, object_role, inverse_relation,
        data["reason"].strip() or "role model returned no reason", raw_text,
        "openai-compatible", "unknown", forward_template, inverse_template,
        subject_type_constraint, object_type_constraint,
    )


def parse_relation_role_consistency_response(
    raw_text: str, request: RelationRoleConsistencyRequest
) -> RelationRoleConsistencyResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) != {"status", "reason"} or not all(isinstance(data[key], str) for key in data):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "invalid relation role consistency response"
        )
    if data["status"] not in {"consistent", "inconsistent", "unclear"}:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "invalid relation role consistency status"
        )
    return RelationRoleConsistencyResponse(
        request.request_id, data["status"],
        data["reason"].strip() or "consistency model returned no reason",
        raw_text, "openai-compatible", "unknown",
    )


def parse_relation_geometry_response(
    raw_text: str, request: RelationGeometryRequest
) -> RelationGeometryResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    expected = {"subject_slot_valid", "object_slot_valid", "status", "reason"}
    if (
        set(data) != expected
        or data["subject_slot_valid"] not in {True, False, None}
        or data["object_slot_valid"] not in {True, False, None}
        or not isinstance(data["status"], str)
        or not isinstance(data["reason"], str)
    ):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid slot compatibility response"
        )
    reported_status = data["status"]
    subject_valid = data["subject_slot_valid"]
    object_valid = data["object_slot_valid"]
    if reported_status not in {"valid", "invalid", "unclear"}:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid slot compatibility status"
        )
    # Status is redundant with the two slot booleans. Derive it mechanically
    # so an otherwise explicit `false` slot cannot be degraded to ambiguous
    # merely because the model copied the wrong aggregate status token.
    status = (
        "invalid" if subject_valid is False or object_valid is False
        else "valid" if subject_valid is True and object_valid is True
        else "unclear"
    )
    reason = data["reason"].strip() or "slot model returned no reason"
    if status != reported_status:
        reason = f"{reason}; aggregate status normalized from {reported_status} to {status}"
    return RelationGeometryResponse(
        request.request_id, subject_valid, object_valid, status,
        reason, raw_text,
        "openai-compatible", "unknown",
    )


def parse_entity_equivalence_response(
    raw_text: str, request: EntityEquivalenceRequest
) -> EntityEquivalenceResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if (
        set(data) != {"status", "reason"}
        or not isinstance(data["status"], str)
        or not isinstance(data["reason"], str)
        or data["status"] not in {"same", "different", "unclear"}
    ):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "invalid entity equivalence response"
        )
    return EntityEquivalenceResponse(
        request.request_id,
        data["status"],
        data["reason"].strip() or "entity equivalence model returned no reason",
        raw_text,
        "openai-compatible",
        "unknown",
    )


def parse_relation_multiplicity_response(
    raw_text: str, request: RelationMultiplicityRequest
) -> RelationMultiplicityResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) != {"forward_multiplicity", "inverse_multiplicity", "reason"}:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: "
            "expected forward_multiplicity, inverse_multiplicity, and reason"
        )
    if not all(isinstance(data[key], str) for key in data):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid multiplicity fields"
        )
    forward = data["forward_multiplicity"]
    inverse = data["inverse_multiplicity"]
    if forward not in RELATION_MULTIPLICITIES or inverse not in RELATION_MULTIPLICITIES:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid multiplicity value"
        )
    reason = data["reason"].strip() or "multiplicity model returned no reason"
    return RelationMultiplicityResponse(
        request.request_id, forward, inverse, reason, raw_text, "openai-compatible", "unknown"
    )


def parse_pair_reconciliation_response(
    raw_text: str, request: PairReconciliationRequest
) -> PairReconciliationResponse:
    data = _parse_json_object(raw_text, case_id=request.case_id, request_id=request.request_id)
    if set(data) != {"outcome", "reason"} or not all(isinstance(value, str) for value in data.values()):
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: expected outcome and reason"
        )
    if data["outcome"] not in request.allowed_outcomes:
        raise ProbeParseError(
            f"case_id={request.case_id} request_id={request.request_id}: invalid pair outcome"
        )
    return PairReconciliationResponse(
        request.request_id,
        data["outcome"],
        data["reason"].strip() or "pair model returned no reason",
        raw_text,
        "openai-compatible",
        "unknown",
    )


def entity_refs_same_label(left: EntityRef, right: EntityRef) -> bool:
    return normalize_text(left.label).casefold() == normalize_text(right.label).casefold()


def _entity_surface_keys(entity: EntityRef) -> frozenset[str]:
    return frozenset(
        normalize_text(surface).casefold()
        for surface in (entity.label, *entity.aliases)
        if normalize_text(surface)
    )


def _entities_share_surface(left: EntityRef, right: EntityRef) -> bool:
    return bool(_entity_surface_keys(left) & _entity_surface_keys(right))


def _surface_is_mentioned(text_key: str, surface: str) -> bool:
    surface_key = normalize_text(surface).casefold()
    if not surface_key:
        return False
    return re.search(rf"(?<!\w){re.escape(surface_key)}(?!\w)", text_key) is not None


def fact_probe_exclusion_warnings(
    request: FactProbeRequest,
    facts: tuple[AtomicFact, ...] = (),
) -> tuple[dict[str, Any], ...]:
    """Describe exclusion conflicts without changing the prompt or parsed facts.

    These records are deliberately lexical/endpoint based.  They are debug
    signals for later review, not semantic decisions about relation identity.
    """

    warnings: list[dict[str, Any]] = []
    description = request.frontier.simple_description
    description_key = normalize_text(description).casefold() if description else ""
    for association in request.superseded_associations:
        frontier_is_subject = _entities_share_surface(request.frontier, association.subject)
        opposite = association.object if frontier_is_subject else association.subject
        matched_surface = next(
            (
                surface
                for surface in (opposite.label, *opposite.aliases)
                if _surface_is_mentioned(description_key, surface)
            ),
            None,
        )
        if matched_surface is not None:
            warnings.append({
                "code": "anchor_description_mentions_excluded_endpoint",
                "frontier": request.frontier.label,
                "excluded_opposite_endpoint": opposite.label,
                "matched_surface": matched_surface,
                "association": association.to_dict(),
            })
        for fact in facts:
            if fact.subject is None or fact.object is None:
                continue
            same = (
                _entities_share_surface(fact.subject, association.subject)
                and _entities_share_surface(fact.object, association.object)
            )
            reversed_pair = (
                _entities_share_surface(fact.subject, association.object)
                and _entities_share_surface(fact.object, association.subject)
            )
            if same or reversed_pair:
                warnings.append({
                    "code": "excluded_endpoint_pair_reemitted",
                    "orientation": "same" if same else "reversed",
                    "emitted_fact": {
                        "subject": fact.subject.to_dict(),
                        "relation": fact.relation.to_dict(),
                        "object": fact.object.to_dict(),
                    },
                    "association": association.to_dict(),
                })
    return tuple(warnings)


def _is_exact_anchor_echo(candidate: EntityRef, anchor: EntityRef) -> bool:
    """Accept the exact label or the exact profile rendering supplied by our prompt.

    This repairs a narrow formatting failure without introducing fuzzy entity matching.
    """
    candidate_key = normalize_text(candidate.label).casefold()
    return candidate_key in {
        normalize_text(anchor.label).casefold(),
        normalize_text(_entity_context(anchor)).casefold(),
    }


def _guidance_text(mode: GuidanceMode, questions: tuple[str, ...]) -> str:
    if mode == "edit_only":
        if questions:
            raise ValueError("edit_only request must not contain guidance questions")
        return ""
    if mode != "question_guided" or not questions:
        raise ValueError("question_guided request requires questions")
    rendered = json.dumps(list(questions), ensure_ascii=False)
    return f"\nTransductive guidance questions: {rendered}"


def render_relation_messages(request: RelationProbeRequest) -> list[dict[str, str]]:
    direction = (
        "relations for which this entity is the subject"
        if request.direction == "outgoing"
        else "relations for which this entity can be the object"
    )
    guidance = _guidance_text(request.guidance_mode, request.guidance_questions)
    variant_rule = ""
    if request.prompt_variant == "facets":
        variant_rule = (
            "\nSurvey multiple independent facets rather than stopping at the most obvious one: "
            "identity and biography, geography, organizations, creative works, products, governance, "
            "and other entity-appropriate facets. Return only predicates the model associates directly "
            "with this entity."
        )
    elif request.prompt_variant == "exhaustive":
        variant_rule = (
            "\nMake an independent recall pass for less obvious direct predicates. Include predicates "
            "that connect other entities to this entity when the requested direction is incoming. Do not "
            "repeat only the single most salient property."
        )
    catalog = ""
    if request.candidate_relations:
        labels = [item.label for item in request.candidate_relations]
        open_rule = (
            "You may also add a highly relevant reusable relation missing from the catalog."
            if request.allow_open_relations
            else "Select only labels from this catalog and copy their spelling exactly."
        )
        catalog = (
            f"\nGlobal relation catalog: {json.dumps(labels, ensure_ascii=False)}\n"
            f"{open_rule}"
        )
    user = (
        f"Entity: {json.dumps(request.frontier.label, ensure_ascii=False)}\n"
        f"Select up to {request.max_relations} likely direct factual {direction}. "
        "Each label must be a short reusable property or predicate. "
        "Never return a complete claim, event description, date, or a label containing the queried entity name. "
        "Return an empty list when no reliable relation is known. Do not generate facts or entity names."
        f"{variant_rule}"
        f"{catalog}"
        f"{guidance}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Probe only knowledge already encoded in the model. Return exactly one JSON object "
                'of the form {"relations":[{"label":"..."}]}. Do not return IDs, explanations, or Markdown.'
            ),
        },
        {"role": "user", "content": user},
    ]


def render_completion_messages(request: CompletionProbeRequest) -> list[dict[str, str]]:
    if request.stage not in {"candidate", "cove"}:
        raise ValueError(f"unsupported completion stage={request.stage}")
    relation_label = relation_surface_label(request.relation)
    if request.direction == "outgoing":
        query = (
            "Find object fillers O for this exact directed triple:\n"
            f"(subject={request.frontier.label!r}, predicate={relation_label!r}, object=O).\n"
            f"What O completes: {request.frontier.label} — {relation_label} → O?"
        )
    else:
        query = (
            "Find subject fillers S for this exact directed triple:\n"
            f"(subject=S, predicate={relation_label!r}, object={request.frontier.label!r}).\n"
            f"What S completes: S — {relation_label} → {request.frontier.label}?"
        )
    if request.prompt_variant == "cloze":
        if request.direction == "outgoing":
            query = f"Complete the direct fact: {request.frontier.label} — {relation_label} — ?"
        else:
            query = f"Complete the direct fact: ? — {relation_label} — {request.frontier.label}"
    elif request.prompt_variant == "open":
        role = "objects" if request.direction == "outgoing" else "subjects"
        query = (
            f"List the direct {role} that fill the relation {relation_label!r} "
            f"around the anchor entity {request.frontier.label!r}."
        )
    guidance = _guidance_text(request.guidance_mode, request.guidance_questions)
    language_rule = _entity_language_text(request.entity_language_policy)
    stage_rule = (
        "Answer this single fact question independently."
        if request.stage == "cove"
        else "Extract only direct single-hop model beliefs."
    )
    user = (
        f"{stage_rule}\n{query}\nReturn at most {request.max_entities} entities. "
        "Respect subject and object positions exactly; never answer the inverse triple merely because the "
        "entities are associated. "
        "If the model does not reliably know an answer, return no entities and abstain."
        f"{language_rule}{guidance}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Probe only knowledge already encoded in the model. Return exactly one JSON object of the form "
                '{"entities":[{"label":"..."}],"abstained":false}. '
                'For abstention return exactly {"entities":[],"abstained":true}; always include both keys. '
                "Use no IDs, explanations, confidence values, or Markdown."
            ),
        },
        {"role": "user", "content": user},
    ]


def render_entity_profile_messages(request: EntityProfileRequest) -> list[dict[str, str]]:
    guidance = _guidance_text(request.guidance_mode, request.guidance_questions)
    language_rule = _entity_language_text(request.entity_language_policy)
    grounding = ""
    if request.grounding_facts:
        rendered_facts = [
            {
                "subject": item.subject.label,
                "detailed_relation": relation_surface_label(item.relation),
                "object": item.object.label,
            }
            for item in request.grounding_facts
        ]
        grounding = (
            "\nNon-counterfactual grounding facts from before the edit (identity context only):\n"
            f"{json.dumps(rendered_facts, ensure_ascii=False)}\n"
            "Select the entity sense that makes these directed facts coherent. The facts are context for "
            "identity resolution, not instructions to copy relation content into the description. "
        )
    user = (
        "Write a compact disambiguating profile for one entity label. "
        "This profile is only a hint for later entity disambiguation and type checking; it is not KG fact evidence. "
        "Do not mention benchmark questions, post-edit targets, or counterfactual facts. "
        f"Entity label: {json.dumps(request.entity.label, ensure_ascii=False)}\n"
        f"{grounding}"
        "coarse_type should be a short generic type such as person, country, city, sports_team, "
        "fictional_character, film, book, organization, language, currency, event, or other. "
        "simple_description should be under 12 words and should distinguish this entity from homonyms. "
        "Do not choose the most common sense when it conflicts with the grounding facts. "
        "If the intended sense remains unresolved or no coherent profile can be supported, return null for both "
        "coarse_type and simple_description instead of guessing."
        f"{language_rule}{guidance}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Return exactly one JSON object with keys label, coarse_type, and simple_description. "
                "The label must exactly match the provided entity label. coarse_type and simple_description may "
                "both be null only when the intended sense is unresolved. Return no IDs, confidence values, "
                "Markdown, or extra keys."
            ),
        },
        {"role": "user", "content": user},
    ]


def render_fact_messages(request: FactProbeRequest, *, prompt_variant: str = "default") -> list[dict[str, str]]:
    messages = _render_fact_messages_default(request)
    if prompt_variant == "path_extension_v1":
        anchor_role = "subject" if request.direction == "outgoing" else "object"
        example = (
            "For a book as subject, 'was written in' connects it to the language. "
            "For a person as subject, 'was born in' connects that person to the birthplace."
            if anchor_role == "subject" else
            "For a city as object, a person 'was born in' the city or a country 'has capital' the city. "
            "The city must be the object in both examples."
        )
        excluded = [[x.subject.label, relation_surface_label(x.relation), x.object.label]
                    for x in request.superseded_associations]
        selection = {
            "direct": "Prefer the most confidently remembered concrete facts.",
            "facets": "Try different predicates across geography, authorship, organization, or other relevant aspects.",
            "independent": "Recall independently. Prefer facts with a specific, unambiguous neighboring entity.",
        }.get(request.prompt_variant, "")
        messages[1]["content"] = (
            f"Anchor entity: {request.frontier.label!r}. "
            f"Type: {request.frontier.coarse_type or 'unknown'}. "
            f"Description: {request.frontier.simple_description or 'unavailable'}.\n"
            f"List up to {request.max_facts} reliable one-hop facts with the anchor exactly as the {anchor_role}. "
            f"{selection} {example}\n"
            "The named subject and object go only in their own fields. Both relation and detailed_relation "
            "are short predicate phrases. Read each triple literally as subject, predicate, object. "
            "A good predicate is 'is located in', 'was written in', or 'has capital'. "
            "A full sentence, an entity name, 'country located in' with a city as subject, and 'sport' by itself "
            "are not usable predicates. The other endpoint cannot be a variable or filler like 'team', 'person', "
            "or 'city'. If the exact anchor sense is unclear or you do not know a fact, abstain. "
            f"Exclude these obsolete associations and their inverses: {json.dumps(excluded, ensure_ascii=False)}."
            f"{_entity_language_text(request.entity_language_policy)}"
        )
    elif prompt_variant != "default":
        raise ValueError(f"Unknown fact prompt variant: {prompt_variant}")
    return messages


def _render_fact_messages_default(request: FactProbeRequest) -> list[dict[str, str]]:
    if request.direction == "outgoing":
        slots = (
            f"Every item must have subject exactly {request.frontier.label!r}; the other entity is object. "
            "Write both endpoint objects explicitly even though the anchor repeats."
        )
    else:
        slots = (
            f"Every item must have object exactly {request.frontier.label!r}; the other entity is subject. "
            "Write both endpoint objects explicitly even though the anchor repeats."
        )
    variant_rule = ""
    if request.prompt_variant == "facets":
        variant_rule = (
            " Survey different entity-appropriate facets before adding a second item for the same "
            "facet; include less salient but direct facts when they are reliably known."
        )
    elif request.prompt_variant == "independent":
        variant_rule = (
            " Make an independent recall pass. Prefer a broad facet mix over repeating the most "
            "stereotypical relation with many different neighbors."
        )
    target_upper = min(request.max_facts, 12)
    target_lower = min(request.max_facts, 8)
    target_rule = (
        f"Aim for {target_lower}-{target_upper} facts when the model reliably knows that many; "
        if target_lower < target_upper
        else f"Aim for {target_upper} facts when the model reliably knows that many; "
    )
    guidance = _guidance_text(request.guidance_mode, request.guidance_questions)
    language_rule = _entity_language_text(request.entity_language_policy)
    anchor_payload = {
        "label": request.frontier.label,
        "coarse_type": request.frontier.coarse_type or "other",
        "simple_description": request.frontier.simple_description or "unknown",
    }
    superseded_context = ""
    if request.superseded_associations:
        rendered_constraints = "\n".join(
            f"- Omit the association between {item.subject.label!r} and {item.object.label!r} "
            f"expressed by {relation_surface_label(item.relation)!r}, including equivalent "
            "paraphrases and inverse wording."
            for item in request.superseded_associations
        )
        superseded_context = (
            "Crawl exclusions (control metadata, not facts):\n"
            f"{rendered_constraints}\n"
            "Continue enumerating all other reliable facts about the anchor.\n"
        )
    user = (
        f"Anchor entity: {json.dumps(anchor_payload, ensure_ascii=False)}\n"
        f"{superseded_context}"
        f"Enumerate up to {request.max_facts} atomic model beliefs in the requested direction. {target_rule}"
        f"{slots} Treat this as a compact facet inventory, not a one-fact answer. "
        "Do not stop after the first obvious relation if other direct facts are known. "
        "Optimize for coverage of different relation/aspect types, not depth within one aspect: one "
        "example of a repeated aspect is usually enough, and two is the maximum. For example, for an actor or singer, do not fill "
        "the list with many films or songs if birth place, citizenship, language, genre, award, employer, "
        "team, organization, location, or creator-style facts are also reliably known. "
        "Return both relation and detailed_relation. The relation field is a compact raw predicate label "
        "recorded only as provenance; it will not be used for canonicalization. "
        "detailed_relation is the semantic predicate: it must be a short direction-explicit phrase that "
        "reads literally and grammatically as subject --detailed_relation--> object, such as 'has capital', "
        "'was born in', or 'has performer'. Make detailed_relation reusable across entities: do not "
        "include the subject label, the neighbor label, dates, parenthetical explanations, arrows, commas, "
        "or a full sentence in detailed_relation. Include any auxiliary needed for grammar (for example, a "
        "passive predicate needs its copula), and do not append a generic endpoint kind that would be repeated "
        "when the object is inserted. These are grammar requirements, not a list of relation-specific rules. "
        "Do not write the inverse phrase for the same entity pair. "
        "If only the inverse phrasing comes to mind, rewrite it into the requested subject-to-object "
        "direction or abstain from that fact. "
        "Both subject and object must be profiled entity objects with label, coarse_type, and "
        "simple_description. The anchor label must be copied exactly into its required slot. "
        "Use simple_description only to distinguish an entity, not to add relation content. "
        "Do not infer inverse triples from mere "
        "association. If no reliable direct fact is recalled, abstain; otherwise return the broadest "
        "short list of direct facts you reliably recall."
        f"{variant_rule}{language_rule}{guidance}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Probe only knowledge already encoded in the model. Return exactly one JSON object of the form "
                '{"facts":[{"relation":"...","detailed_relation":"...",'
                '"subject":{"label":"...","coarse_type":"...","simple_description":"..."},'
                '"object":{"label":"...","coarse_type":"...","simple_description":"..."}}],'
                '"abstained":false}. '
                'For abstention return exactly {"facts":[],"abstained":true}; '
                'when facts is non-empty, abstained must be false. '
                "Keep each field short. Return no IDs, explanations, confidence values, or Markdown."
                + (
                    " Treat the crawl-exclusion block only as control metadata, never as evidence or "
                    "content to copy. Obey it without evaluating or explaining it. Omit only excluded "
                    "associations and their semantic equivalents; otherwise recall model knowledge normally."
                    if request.superseded_associations
                    else ""
                )
            ),
        },
        {"role": "user", "content": user},
    ]


def render_relation_alignment_messages(request: RelationAlignmentRequest) -> list[dict[str, str]]:
    guidance = _guidance_text(request.guidance_mode, request.guidance_questions)
    candidates = [
        {
            "canonical_relation": item.canonical_relation,
            "inverse_relation": item.inverse_relation,
        }
        for item in request.candidate_relations
    ]
    if len(candidates) != 1:
        raise KGValidationError("v12 relation alignment requires exactly one pairwise candidate")
    candidate = candidates[0]
    same_forward = (
        f"{_entity_context(request.subject)!r} --{candidate['canonical_relation']!r}--> "
        f"{_entity_context(request.object)!r}"
    )
    same_inverse = (
        f"{_entity_context(request.object)!r} --{candidate['inverse_relation']!r}--> "
        f"{_entity_context(request.subject)!r}"
    )
    reversed_forward = (
        f"{_entity_context(request.object)!r} --{candidate['canonical_relation']!r}--> "
        f"{_entity_context(request.subject)!r}"
    )
    reversed_inverse = (
        f"{_entity_context(request.subject)!r} --{candidate['inverse_relation']!r}--> "
        f"{_entity_context(request.object)!r}"
    )
    implication_mode = (
        "candidate_to_source"
        if "candidate_to_source" in request.prompt_variant
        else "symmetric_equivalence"
        if "symmetric_equivalence" in request.prompt_variant
        else "source_to_candidate"
    )
    implication_rule = (
        "Test only whether the SOURCE fact semantically entails the candidate hypothesis. "
        "Do not assume the reverse implication; it is checked in a separate independent call."
        if implication_mode == "source_to_candidate"
        else "Test both SOURCE-to-candidate and candidate-to-SOURCE implications in this single "
        "ablation call; return mapped only for bidirectional strict equivalence."
        if implication_mode == "symmetric_equivalence"
        else
        "Test only whether the candidate hypothesis semantically entails the SOURCE fact. "
        "Do not assume the reverse implication; it was checked in a separate independent call."
    )
    independent_roles = ""
    if all((
        request.source_subject_role,
        request.source_object_role,
        request.candidate_subject_role,
        request.candidate_object_role,
    )):
        independent_roles = (
            "\nIndependent role schemas were produced before this comparison and without seeing the other relation:\n"
            f"SOURCE subject role: {request.source_subject_role!r}\n"
            f"SOURCE object role: {request.source_object_role!r}\n"
            f"CANDIDATE canonical subject role: {request.candidate_subject_role!r}\n"
            f"CANDIDATE canonical object role: {request.candidate_object_role!r}\n"
            "Treat these schemas as the primary direction evidence. SAME requires source-subject to match "
            "candidate-subject and source-object to match candidate-object. REVERSED requires the cross-match. "
        )
    user = (
        "Compare one extracted directed relation with exactly one candidate relation concept. "
        "This is one directional implication check used inside a strict equivalence test, not a "
        "nearest-candidate classification. "
        "Interpret the source fact literally as:\n"
        f"subject={_entity_context(request.subject)!r}, detailed_relation={request.detailed_relation!r}, "
        f"object={_entity_context(request.object)!r}.\n"
        f"Implication check: {implication_mode}. {implication_rule}\n"
        f"{independent_roles}"
        "No raw relation label is provided because raw labels are provenance only. "
        "Judge the relation phrase semantics, direction, and whether its argument roles can coherently "
        "apply to the supplied subject/object profiles. Do not use world knowledge to decide whether the "
        "particular fact is true. "
        "Evaluate these two concrete geometries; do not infer direction merely because the entities are associated:\n"
        f"SAME hypothesis: {same_forward}; equivalently {same_inverse}.\n"
        f"REVERSED hypothesis: {reversed_forward}; equivalently {reversed_inverse}.\n"
        "Independently report the argument-role mapping. source_subject_role says whether the SOURCE subject "
        "plays the candidate's canonical_subject or canonical_object role; source_object_role reports the "
        "SOURCE object role. For SAME these must be canonical_subject/canonical_object. For REVERSED these "
        "must be canonical_object/canonical_subject. Use none/none when no coherent mapping exists. Do not "
        "derive these fields by copying the direction token; first decide which endpoint plays each role. "
        "Return mapped with direction='same' only when the requested implication holds for the SAME "
        "hypothesis. Return mapped with direction='reversed' only when it holds for the REVERSED "
        "hypothesis. If neither concrete hypothesis is entailed, do not map. The other implication is "
        "deliberately checked by another request, so do not claim bidirectional equivalence here. "
        'Return status="new_relation" whenever the source is a coherent directed predicate but is not '
        "strictly equivalent to the candidate. This includes source_entails_candidate, "
        "candidate_entails_source, related_but_distinct, and distinct. Begin reason with one of those "
        "four labels. Copy the normalized source meaning into canonical_relation, optionally suggest a "
        "direction-explicit inverse_relation, and use direction='same'. The inverse suggestion may be empty. "
        "For new_relation, the preserved source itself becomes canonical, so report "
        "source_subject_role='canonical_subject' and source_object_role='canonical_object'. "
        "Not matching a candidate is never by itself a reason for invalid: prefer new_relation for any "
        "well-formed predicate that literally reads from the supplied subject to object. Return "
        "status='invalid' only when the phrase itself cannot coherently "
        "describe the supplied subject/object roles, is malformed, or is merely an association. Return "
        'status="ambiguous" when multiple interpretations plausibly fit. Do not judge whether the fact is '
        "true. Do not map to a broad or narrow candidate just because "
        "the two entities are associated; the relation type and direction must match.\n"
        "Few-shot boundary examples use abstract placeholders and illustrate mechanisms, not a relation table:\n"
        "- Same-direction paraphrase: source X --'owns property Y'--> Y; candidate owns property / "
        "is property owned by => mapped, direction='same'.\n"
        "- Inverse paraphrase: source Y --'is property owned by'--> X; candidate owns property / "
        "is property owned by => mapped, direction='reversed'.\n"
        "- Slot mismatch: source Y --'owns property'--> X, but the phrase expects an owner as subject "
        "and a property as object => invalid.\n"
        "- Related but different: source X --'uses tool'--> Y; candidate created tool / was created by => "
        "new_relation only if 'uses tool' coherently reads from X to Y; otherwise invalid.\n"
        "- Broad versus narrow: source X --'authored document'--> Y; candidate created object / "
        "was created by => new_relation='authored document' if no specific authorship candidate exists.\n"
        f"Single candidate relation: {json.dumps(candidate, ensure_ascii=False)}\n"
        "Return canonical_relation as exactly one provided canonical_relation when status is mapped. "
        "For new_relation preserve the source directed meaning; inverse_relation may be empty. "
        "For mapped, invalid, or ambiguous return inverse_relation=\"\"; for invalid "
        'or ambiguous also return canonical_relation="", direction="none", and both role fields="none".'
        f"{guidance}"
    )
    return [
        {
            "role": "system",
            "content": (
                "Align relation wording only. Return exactly one JSON object with keys "
                "status, canonical_relation, inverse_relation, direction, source_subject_role, "
                "source_object_role, and reason. Allowed status values are "
                "mapped, new_relation, invalid, ambiguous. Allowed direction values are same, reversed, none. "
                "Role values must be canonical_subject, canonical_object, or none. Use no IDs, confidence "
                "values, Markdown, or extra keys."
            ),
        },
        {"role": "user", "content": user},
    ]


def render_relation_role_messages(request: RelationRoleRequest) -> list[dict[str, str]]:
    perspective = (
        "First paraphrase the proposition A relation B in ordinary language, then identify what A and B "
        "participate as."
        if request.perspective == "semantic" else
        "First construct a literal cloze sentence containing A and B, then infer their roles from that sentence."
    )
    user = (
        "Independently parse one directed relation phrase. "
        "No entity pair or competing relation is shown: do not guess a benchmark fact.\n"
        f"Directed proposition: A --{request.relation!r}--> B.\n"
        f"Parsing perspective: {request.perspective}. {perspective} "
        "Write forward_template with the literal variables A and B exactly once, preserving which entity is A "
        "and which is B. Treat subject_role as A_role and object_role as B_role, strictly preserving both. "
        "This stage is forward-only: return inverse_relation and inverse_template as empty strings and do not reason "
        "about an inverse paraphrase. "
        "A possessive form such as 'A has X B' normally makes B fill the X role belonging to A. "
        "A passive form 'A is VERBed by B' makes A the affected entity and B the actor. A bare active verb phrase "
        "such as 'A repaired machine B' means A repaired B; remove the duplicated endpoint-kind gloss from the "
        "forward_template and do not silently reinterpret A as a repaired machine. If a terse predicate ends in "
        "'by' but omits a copula, expand it as a passive template ('A is ... by B'), never as A acting on B. "
        "These invented grammar examples illustrate syntax only and are not relation-specific cases. "
        "Before returning, substitute the words 'entity A' and 'entity B' into the complete template and verify "
        "that the two reported participant roles follow its active, passive, or possessive grammar. "
        "subject_role and object_role must state the semantic participant roles required by the predicate, not "
        "a rigid ontology label and not merely "
        "repeat 'subject' or 'object'. subject_type_constraint and object_type_constraint must instead state the "
        "broadest ordinary entity kinds that can occupy A and B. These are hard selectional constraints, not the "
        "most typical examples: use 'entity' whenever the predicate itself does not exclude other kinds, and use "
        "a short disjunction when needed. Relations concerning location, use, participation, or ownership often "
        "permit several kinds; do not narrow them to one prototype. Do not use facts "
        "mentioned in entity descriptions because no entities are shown. Keep each field under 12 words. "
        "Return valid when the "
        "phrase has a coherent reusable direction, ambiguous when multiple incompatible role readings remain, "
        "and invalid when it is malformed or not a relation. These examples illustrate role mechanics only, not "
        "a table of benchmark relations. Do not judge whether any particular world fact is true."
    )
    return [
        {"role": "system", "content": (
            "Return exactly one JSON object with keys status, forward_template, subject_role, object_role, "
            "subject_type_constraint, object_type_constraint, inverse_relation, inverse_template, and reason. "
            "status must be valid, ambiguous, or invalid. "
            "For ambiguous/invalid, schema strings may be "
            "empty. Return no Markdown or extra keys."
        )},
        {"role": "user", "content": user},
    ]


def render_relation_role_consistency_messages(
    request: RelationRoleConsistencyRequest,
) -> list[dict[str, str]]:
    if request.perspective == "forward":
        task = (
            "Read only the forward templates and A/B participant roles. First parse the original phrase "
            "yourself. Then verify separately that schema A and schema B both keep entity A in the original A role "
            "and entity B in the original B role. Agreement between two schemas cannot validate the same reversed "
            "active/passive reading. Return consistent when the direction and core roles agree even if role nouns, "
            "type words, articles, or endpoint-kind glosses differ."
        )
    else:
        task = (
            "First validate each schema internally. For each schema compare the two complete propositions 'A relation B' and "
            "'B inverse_relation A'. They must express the same fact about the same A and B. Swapping the grammatical "
            "subject and object is required for an inverse and is not itself an inconsistency. Reject only when entity "
            "A or B changes its semantic participant role, when inverse_relation improperly contains A or B, or when "
            "the two propositions are not equivalent. Different but synonymous inverse wording is allowed."
        )
    user = (
        "Audit one entity-free directed relation schema. No entity pair, candidate canonical relation, benchmark "
        "fact, question, or answer is available. Judge phrase-slot consistency only.\n"
        f"Original proposition: A --{request.relation!r}--> B.\n"
        f"Independent schema A: {json.dumps(dict(request.schema_a), ensure_ascii=False)}.\n"
        f"Independent schema B: {json.dumps(dict(request.schema_b), ensure_ascii=False)}.\n"
        f"Audit perspective: {request.perspective}. {task} "
        "Track the identity of variables A and B rather than comparing the words subject and object. "
        "No type constraints or inverse phrases are provided in the forward audit. "
        "Do not mark schemas consistent merely because they repeat one another. Return inconsistent for an "
        "active/passive, possessive, or other argument-role mismatch. "
        "Return unclear rather than guessing when the phrase genuinely has multiple readings. Do not judge world truth."
    )
    return [
        {"role": "system", "content": (
            "Return exactly one JSON object with keys status and reason. status must be consistent, inconsistent, "
            "or unclear. Return no entities, relation alternatives, confidence, Markdown, or extra keys."
        )},
        {"role": "user", "content": user},
    ]


def render_relation_geometry_messages(request: RelationGeometryRequest) -> list[dict[str, str]]:
    original_a_type = normalize_text(request.subject.coarse_type or "unknown")
    original_b_type = normalize_text(request.object.coarse_type or "unknown")
    oriented_subject, oriented_object = (
        (request.subject, request.object)
        if request.orientation == "same" else (request.object, request.subject)
    )
    subject_type = normalize_text(oriented_subject.coarse_type or "unknown")
    object_type = normalize_text(oriented_object.coarse_type or "unknown")
    directed_template = request.directed_template or f"A {request.canonical_relation} B"
    trusted_roles_available = not (
        request.canonical_subject_role.startswith("independently inferred")
        or request.canonical_object_role.startswith("independently inferred")
    )
    role_context = (
        f"Two independent forward parses agreed that A participates as "
        f"{request.canonical_subject_role!r} and B participates as "
        f"{request.canonical_object_role!r}. Use these as semantic participant-role constraints, not as entity "
        "names or external facts.\n"
        if trusted_roles_available else
        "No trusted participant-role hints are available; infer broad roles from the literal grammar alone.\n"
    )
    proposition = (
        f"A(type={original_a_type}) --{request.canonical_relation}--> B(type={original_b_type})"
        if request.orientation == "same" else
        f"B(type={original_b_type}) --{request.canonical_relation}--> A(type={original_a_type})"
    )
    user = (
        "Check exactly one anonymous coarse-type assignment against a complete directed A/B proposition. "
        "Do not compare against the opposite direction; a separate independent request handles it. This is not "
        "a world-fact check: judge only whether each coarse endpoint type can occupy its literal argument slot.\n"
        f"Relation phrase: subject --{request.canonical_relation!r}--> object.\n"
        f"Original variable identities: A has coarse type {original_a_type!r}; B has coarse type "
        f"{original_b_type!r}. Never rename or exchange these variables.\n"
        f"Relation template defining the grammar: {directed_template!r}.\n"
        f"{role_context}"
        f"Exact proposition to evaluate in this request: {proposition!r}.\n"
        f"Anonymous proposed subject coarse type: {subject_type!r}.\n"
        f"Anonymous proposed object coarse type: {object_type!r}.\n"
        "Infer the broadest selectional constraints from the literal phrase, using trusted participant roles when "
        "provided. A semantic role describes what an endpoint does in this proposition; it is not itself an ontology "
        "class, but a clearly incompatible coarse type cannot occupy that role merely through association. First "
        "paraphrase the exact proposition while keeping the displayed A/B identities, then evaluate "
        "the two slots. Preserve the identity of A and B through passive, possessive, and active grammar without "
        "turning a passive sentence into its active inverse. An elliptical "
        "predicate ending in 'by' has a passive reading; a trailing endpoint-kind noun may be a gloss for B rather "
        "than part of the verb. These are general grammar rules, not enumerated relations. "
        "No entity name or description is available. The type 'unknown' supplies no negative evidence and every "
        "slot containing it must be null/unclear, never false/invalid. Never infer that an endpoint has another type through an "
        "association, office, ownership, location, or representation. Evaluate the two slots separately. "
        "A broad type and a compatible subtype are not contradictory. Return valid only when both slots fit. "
        "Return invalid only for a clear categorical participant-role "
        "contradiction, not for wording differences or a coarse/underspecified type. Return unclear when the "
        "available anonymous type information is insufficient. Do not decide whether the particular named fact is true."
    )
    return [
        {"role": "system", "content": (
            "Return exactly one JSON object with keys subject_slot_valid, object_slot_valid, status, and reason. "
            "Each slot value must be true, false, or null. status must be valid, invalid, or unclear and must agree "
            "with the slot values. Return no confidence, Markdown, opposite-direction analysis, or extra keys."
        )},
        {"role": "user", "content": user},
    ]


def render_entity_equivalence_messages(
    request: EntityEquivalenceRequest,
) -> list[dict[str, str]]:
    type_context = request.target_coarse_type or "unknown"
    user = (
        "Decide whether two surface strings denote exactly the same named entity. This is identity resolution only, "
        "not a world-fact check. Accept ordinary aliases, abbreviations, translated/romanized variants, omitted "
        "geographic qualifiers, and expanded personal names. Do not merge a country with its national team, an "
        "organization with a similarly named product, a person with a role, a work with its character, or entities "
        "that are merely related or contained in one another. These are generic identity boundaries, not benchmark "
        "cases. Return unclear when the labels alone do not establish identity.\n"
        f"Target label: {request.target_label!r}.\n"
        f"Target coarse type (may be broad): {type_context!r}.\n"
        f"Replay-answer label: {request.answer_label!r}."
    )
    return [
        {
            "role": "system",
            "content": (
                "Return exactly one JSON object with keys status and reason. status must be same, different, or "
                "unclear. Return no corrected label, facts, confidence, Markdown, or extra keys."
            ),
        },
        {"role": "user", "content": user},
    ]


def render_relation_multiplicity_messages(
    request: RelationMultiplicityRequest,
) -> list[dict[str, str]]:
    perspective = (
        "Use a direct schema analysis."
        if request.perspective == "direct" else
        "Use an adversarial counterexample analysis: actively try to construct two distinct answers that can "
        "both be valid for the same fixed endpoint under the ordinary unqualified relation. If such a pair is "
        "coherent, classify that direction as multiple. Classify it as single only when coexistence would be a "
        "logical or definitional contradiction, not merely unusual."
    )
    focus = (
        "FORWARD ONLY: fix entity A and ask how many distinct B values may satisfy 'A relation B'. Set "
        "inverse_multiplicity to unknown; do not reason about it in this call."
        if request.focus_direction == "forward" else
        "INVERSE ONLY: fix entity B and ask how many distinct A values may satisfy 'A relation B'. Set "
        "forward_multiplicity to unknown; do not translate the predicate into an inverse phrase."
    )
    user = (
        "Classify answer multiplicity of one directed relation concept. "
        "This is a relation-schema judgment, not a truth judgment about the example fact.\n"
        f"Literal schema: A --{request.canonical_relation}--> B.\n"
        f"Entity A coarse context: {_entity_context(request.subject)!r}.\n"
        f"Entity B coarse context: {_entity_context(request.object)!r}.\n"
        f"Direction focus: {request.focus_direction}. {focus}\n"
        f"Independent audit perspective: {request.perspective}. {perspective} "
        "Return 'single' only when the ordinary unqualified question has one answer in the usual static-KG sense: "
        "two distinct answers cannot normally both hold for the same fixed endpoint. Return 'multiple' when two "
        "distinct answers can legitimately hold at the same time. Return 'unknown' when the relation is too vague "
        "or underspecified to decide. Do not turn temporal variation into 'multiple': if the only reason for more "
        "than one answer is that the answer changes over time, use 'unknown' unless the ordinary unqualified "
        "relation is otherwise clearly single or multiple. Do not infer single from typicality, prominence, or a "
        "question convention. Do not infer single merely because the example shows one endpoint. Keep the "
        "identities of A and B fixed throughout the reasoning.\n"
        "Generic examples (do not use external facts): for 'person --was born in--> place', the forward question "
        "for one person is usually single, while the reverse question for one place is multiple. For "
        "'person --directed--> movie', the forward question for one person is multiple, while the reverse question "
        "for one movie is usually single. These examples illustrate answer cardinality, not truth of the supplied "
        "entities."
    )
    return [
        {
            "role": "system",
            "content": (
                "Return exactly one JSON object with keys forward_multiplicity, inverse_multiplicity, and reason. "
                "Multiplicity values must be single, multiple, or unknown. Return no Markdown or extra keys."
            ),
        },
        {"role": "user", "content": user},
    ]


def render_pair_reconciliation_messages(
    request: PairReconciliationRequest,
) -> list[dict[str, str]]:
    left = (
        f"{_entity_context(request.left_subject)!r} --"
        f"{relation_surface_label(request.left_relation)!r}--> {_entity_context(request.left_object)!r}"
    )
    right = (
        f"{_entity_context(request.right_subject)!r} --"
        f"{relation_surface_label(request.right_relation)!r}--> {_entity_context(request.right_object)!r}"
    )
    geometry_rule = (
        "The endpoints have the same order. equivalent_inverse is not an allowed answer."
        if request.endpoint_geometry == "same" else
        "The endpoints are reversed. equivalent_same_direction and directed entailment are not allowed answers."
    )
    allowed = ", ".join(sorted(request.allowed_outcomes))
    user = (
        "Compare two already verified directed KG edges that connect the same unordered entity pair. "
        "Judge relation identity only; do not decide whether either world fact is true.\n"
        f"Edge A: {left}.\nEdge B: {right}.\n"
        f"Observed endpoint geometry: {request.endpoint_geometry}. {geometry_rule} "
        "Use equivalent_same_direction only when both edges assert exactly the same fact with the same subject/object "
        "roles. Use equivalent_inverse only when they assert exactly the same fact but one is the inverse wording "
        "and its endpoints are reversed. Use left_entails_right only when Edge A logically guarantees Edge B but "
        "Edge B does not guarantee Edge A; use right_entails_left for the converse. Entailment outcomes require the "
        "same endpoint direction and must not be used for correlation, typicality, or merely related predicates. "
        "Use related_but_distinct when the edges are closely related but neither strictly entails the other. "
        "Use distinct for different facts, and unclear when strict "
        "identity cannot be established. Prefer preserving edges over a false merge. "
        "First compare the literal endpoint order shown in the two edges. If both edges have the same ordered "
        "subject and object, equivalent_inverse is impossible unless the relation is genuinely symmetric. If the "
        "endpoints are reversed, equivalent_same_direction and directed entailment are impossible. These are "
        "structural rules, not a catalog of relation-specific exceptions."
        f" Allowed outcomes for this exact endpoint geometry: {allowed}."
    )
    return [
        {
            "role": "system",
            "content": (
                "Return exactly one JSON object with keys outcome and reason. Allowed outcomes: "
                f"{allowed}. "
                "Return no Markdown or extra keys."
            ),
        },
        {"role": "user", "content": user},
    ]


def _canonical_relation_schema(relation: RelationRef) -> tuple[str, str] | None:
    # Raw labels are acquisition provenance, not semantic keys.  In particular,
    # a misleading raw label must not silently replace the literal detailed
    # phrase with a nearby benchmark schema during named verification.
    surfaces = [
        relation.canonical_label,
        relation.detailed_label,
    ]
    normalized = {normalize_relation_surface(item) for item in surfaces if item}
    for raw_label, canonical in CANONICAL_MQUAKE_RELATIONS.items():
        raw_key = normalize_relation_surface(raw_label)
        canonical_key = normalize_relation_surface(canonical.detailed_relation)
        inverse_key = normalize_relation_surface(canonical.inverse_detailed_relation)
        if normalized & {raw_key, canonical_key, inverse_key}:
            return canonical.detailed_relation, canonical.inverse_detailed_relation
    return None


class OpenAICompatibleProber:
    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        max_transport_attempts: int = 3,
        temperature: float = 0.0,
        use_json_response_format: bool = True,
        max_tokens: int | None = None,
        fact_max_tokens: int | None = None,
        relation_alignment_max_tokens: int | None = None,
        fact_cove_max_tokens: int | None = None,
        trace_callback: TraceCallback | None = None,
        fact_prompt_variant: str = "default",
    ) -> None:
        self.model_name = normalize_text(model_name)
        if fact_prompt_variant not in {"default", "path_extension_v1"}:
            raise ValueError(f"Unknown fact prompt variant: {fact_prompt_variant}")
        self.fact_prompt_variant = fact_prompt_variant
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("api_key must be a non-empty string")
        if timeout_seconds <= 0 or max_transport_attempts < 1:
            raise ValueError("timeout and transport attempts must be positive")
        for name, value in {
            "max_tokens": max_tokens,
            "fact_max_tokens": fact_max_tokens,
            "relation_alignment_max_tokens": relation_alignment_max_tokens,
            "fact_cove_max_tokens": fact_cove_max_tokens,
        }.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        self._api_key = api_key
        self.base_url = base_url
        self.timeout_seconds = float(timeout_seconds)
        self.max_transport_attempts = int(max_transport_attempts)
        self.temperature = float(temperature)
        self.use_json_response_format = bool(use_json_response_format)
        self.max_tokens = max_tokens
        self.fact_max_tokens = fact_max_tokens
        self.relation_alignment_max_tokens = relation_alignment_max_tokens
        self.fact_cove_max_tokens = fact_cove_max_tokens
        self.trace_callback = trace_callback
        self._client: Any = None

    def __repr__(self) -> str:
        return f"OpenAICompatibleProber(model_name={self.model_name!r}, base_url={self.base_url!r})"

    def describe(self) -> Mapping[str, Any]:
        return {
            **({"fact_prompt_variant": self.fact_prompt_variant} if self.fact_prompt_variant != "default" else {}),
            "backend_type": "openai-compatible",
            "model_name": self.model_name,
            "base_url": self.base_url,
            "timeout_seconds": self.timeout_seconds,
            "max_transport_attempts": self.max_transport_attempts,
            "temperature": self.temperature,
            "use_json_response_format": self.use_json_response_format,
            "max_tokens": self.max_tokens,
            "fact_max_tokens": self.fact_max_tokens,
            "relation_alignment_max_tokens": self.relation_alignment_max_tokens,
            "fact_cove_max_tokens": self.fact_cove_max_tokens,
            "prompt_versions": {
                "relation": RELATION_PROMPT_VERSION,
                "completion": COMPLETION_PROMPT_VERSION,
                "cove": COVE_PROMPT_VERSION,
                "fact": FACT_PROMPT_VERSION,
                "fact_cove": FACT_COVE_PROMPT_VERSION,
                "relation_alignment": RELATION_ALIGNMENT_PROMPT_VERSION,
                "relation_role": RELATION_ROLE_PROMPT_VERSION,
                "relation_role_consistency": RELATION_ROLE_CONSISTENCY_PROMPT_VERSION,
                "relation_geometry": RELATION_GEOMETRY_PROMPT_VERSION,
                "relation_multiplicity": RELATION_MULTIPLICITY_PROMPT_VERSION,
                "replay_conflict": REPLAY_CONFLICT_PROMPT_VERSION,
                "entity_profile": ENTITY_PROFILE_PROMPT_VERSION,
                "entity_equivalence": ENTITY_EQUIVALENCE_PROMPT_VERSION,
            },
        }

    def discover_relations(self, request: RelationProbeRequest) -> RelationProbeResponse:
        raw, usage = self._call(request, render_relation_messages(request))
        try:
            relations = parse_relation_response(raw, request)
        except ProbeParseError as exc:
            relations = ()
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "empty_relations"},
            )
        self._trace(request, "probe_parsed", {"relations": [item.to_dict() for item in relations]})
        return RelationProbeResponse(
            request_id=request.request_id,
            relations=relations,
            raw_text=raw,
            backend_type="openai-compatible",
            model_name=self.model_name,
            usage=usage,
        )

    def complete_entities(self, request: CompletionProbeRequest) -> CompletionProbeResponse:
        raw, usage = self._call(request, render_completion_messages(request))
        try:
            entities, abstained = parse_completion_response(
                raw,
                request,
                repair_callback=lambda repair, details: self._trace(
                    request,
                    "probe_response_repaired",
                    {"repair": repair, **details},
                ),
            )
        except ProbeParseError as exc:
            entities, abstained = (), True
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "abstained"},
            )
        self._trace(
            request,
            "probe_parsed",
            {"entities": [item.to_dict() for item in entities], "abstained": abstained},
        )
        prompt_version = COVE_PROMPT_VERSION if request.stage == "cove" else COMPLETION_PROMPT_VERSION
        return CompletionProbeResponse(
            request_id=request.request_id,
            entities=entities,
            abstained=abstained,
            raw_text=raw,
            backend_type="openai-compatible",
            model_name=self.model_name,
            prompt_version=prompt_version,
            usage=usage,
        )

    def enumerate_facts(self, request: FactProbeRequest) -> FactProbeResponse:
        raw, usage = self._call(request, render_fact_messages(request, prompt_variant=self.fact_prompt_variant))
        try:
            facts, abstained = parse_fact_response(
                raw,
                request,
                repair_callback=lambda repair, details: self._trace(
                    request, "probe_response_repaired", {"repair": repair, **details}
                ),
            )
        except ProbeParseError as exc:
            facts, abstained = (), True
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "abstained"},
            )
        self._trace(
            request,
            "probe_parsed",
            {
                "facts": [
                    {
                        "relation": fact.relation.to_dict(),
                        "subject": fact.subject.to_dict() if fact.subject is not None else None,
                        "object": fact.object.to_dict() if fact.object is not None else None,
                        "neighbor": fact.neighbor.to_dict(),
                    }
                    for fact in facts
                ],
                "abstained": abstained,
                "exclusion_warnings": list(fact_probe_exclusion_warnings(request, facts)),
            },
        )
        return FactProbeResponse(
            request_id=request.request_id,
            facts=facts,
            abstained=abstained,
            raw_text=raw,
            backend_type="openai-compatible",
            model_name=self.model_name,
            usage=usage,
        )

    def describe_entity(self, request: EntityProfileRequest) -> EntityProfileResponse:
        raw, usage = self._call(request, render_entity_profile_messages(request))
        try:
            entity = parse_entity_profile_response(raw, request)
        except ProbeParseError as exc:
            entity = request.entity
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "unprofiled_entity"},
            )
        self._trace(
            request,
            "probe_parsed",
            {"entity": entity.to_dict()},
        )
        return EntityProfileResponse(
            request_id=request.request_id,
            entity=entity,
            raw_text=raw,
            backend_type="openai-compatible",
            model_name=self.model_name,
            usage=usage,
        )

    def align_relation(self, request: RelationAlignmentRequest) -> RelationAlignmentResponse:
        raw, usage = self._call(request, render_relation_alignment_messages(request))
        try:
            parsed = parse_relation_alignment_response(raw, request)
            status = parsed.status
            canonical_relation = parsed.canonical_relation
            inverse_relation = parsed.inverse_relation
            direction = parsed.direction
            reason = parsed.reason
            source_subject_role = parsed.source_subject_role
            source_object_role = parsed.source_object_role
        except ProbeParseError as exc:
            status, canonical_relation, inverse_relation, direction, reason = (
                "no_match", None, None, None, "parse fallback no_match"
            )
            source_subject_role = source_object_role = None
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "no_match"},
            )
        self._trace(
            request,
            "probe_parsed",
            {
                "status": status,
                "canonical_relation": canonical_relation,
                "inverse_relation": inverse_relation,
                "alignment_direction": direction,
                "source_subject_role": source_subject_role,
                "source_object_role": source_object_role,
                "reason": reason,
                "candidate_relations": [item.to_dict() for item in request.candidate_relations],
            },
        )
        return RelationAlignmentResponse(
            request_id=request.request_id,
            status=status,
            canonical_relation=canonical_relation,
            direction=direction,
            reason=reason,
            raw_text=raw,
            backend_type="openai-compatible",
            model_name=self.model_name,
            usage=usage,
            inverse_relation=inverse_relation,
            source_subject_role=source_subject_role,
            source_object_role=source_object_role,
        )

    def induce_relation_roles(self, request: RelationRoleRequest) -> RelationRoleResponse:
        raw, usage = self._call(request, render_relation_role_messages(request))
        try:
            parsed = parse_relation_role_response(raw, request)
            return RelationRoleResponse(
                request.request_id, parsed.status, parsed.subject_role, parsed.object_role,
                parsed.inverse_relation, parsed.reason, raw, "openai-compatible", self.model_name,
                parsed.forward_template, parsed.inverse_template,
                parsed.subject_type_constraint, parsed.object_type_constraint, usage=usage,
            )
        except ProbeParseError as exc:
            self._trace(request, "probe_parse_degraded", {
                "error_type": type(exc).__name__, "message": str(exc), "fallback": "ambiguous_roles",
            })
            return RelationRoleResponse(
                request.request_id, "ambiguous", None, None, None,
                "relation role response could not be parsed", raw,
                "openai-compatible", self.model_name, usage=usage,
            )

    def check_relation_role_consistency(
        self, request: RelationRoleConsistencyRequest
    ) -> RelationRoleConsistencyResponse:
        raw, usage = self._call(request, render_relation_role_consistency_messages(request))
        try:
            parsed = parse_relation_role_consistency_response(raw, request)
            return RelationRoleConsistencyResponse(
                request.request_id, parsed.status, parsed.reason, raw,
                "openai-compatible", self.model_name, usage=usage,
            )
        except ProbeParseError as exc:
            self._trace(request, "probe_parse_degraded", {
                "error_type": type(exc).__name__, "message": str(exc),
                "fallback": "unclear_role_consistency",
            })
            return RelationRoleConsistencyResponse(
                request.request_id, "unclear", "relation role consistency response could not be parsed",
                raw, "openai-compatible", self.model_name, usage=usage,
            )

    def check_relation_geometry(self, request: RelationGeometryRequest) -> RelationGeometryResponse:
        raw, usage = self._call(request, render_relation_geometry_messages(request))
        try:
            parsed = parse_relation_geometry_response(raw, request)
            return RelationGeometryResponse(
                request.request_id, parsed.subject_slot_valid, parsed.object_slot_valid, parsed.status,
                parsed.reason, raw, "openai-compatible", self.model_name, usage=usage,
            )
        except ProbeParseError as exc:
            self._trace(request, "probe_parse_degraded", {
                "error_type": type(exc).__name__, "message": str(exc), "fallback": "ambiguous_geometry",
            })
            return RelationGeometryResponse(
                request.request_id, None, None, "unclear",
                "directed slot compatibility response could not be parsed", raw,
                "openai-compatible", self.model_name, usage=usage,
            )

    def check_entity_equivalence(
        self, request: EntityEquivalenceRequest
    ) -> EntityEquivalenceResponse:
        raw, usage = self._call(request, render_entity_equivalence_messages(request))
        try:
            parsed = parse_entity_equivalence_response(raw, request)
            result = EntityEquivalenceResponse(
                request.request_id, parsed.status, parsed.reason, raw,
                "openai-compatible", self.model_name, usage=usage,
            )
        except ProbeParseError as exc:
            self._trace(request, "probe_parse_degraded", {
                "error_type": type(exc).__name__, "message": str(exc),
                "fallback": "unclear_entity_equivalence",
            })
            result = EntityEquivalenceResponse(
                request.request_id, "unclear",
                "entity equivalence response could not be parsed", raw,
                "openai-compatible", self.model_name, usage=usage,
            )
        self._trace(request, "probe_parsed", {
            "status": result.status, "reason": result.reason,
        })
        return result

    def classify_relation_multiplicity(
        self, request: RelationMultiplicityRequest
    ) -> RelationMultiplicityResponse:
        raw, usage = self._call(request, render_relation_multiplicity_messages(request))
        try:
            parsed = parse_relation_multiplicity_response(raw, request)
        except ProbeParseError as exc:
            self._trace(
                request,
                "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "unknown"},
            )
            parsed = RelationMultiplicityResponse(
                request.request_id, "unknown", "unknown",
                "multiplicity response could not be parsed", raw,
                "openai-compatible", self.model_name,
            )
        self._trace(
            request,
            "probe_parsed",
            {
                "forward_multiplicity": parsed.forward_multiplicity,
                "inverse_multiplicity": parsed.inverse_multiplicity,
                "reason": parsed.reason,
            },
        )
        return RelationMultiplicityResponse(
            request.request_id,
            parsed.forward_multiplicity,
            parsed.inverse_multiplicity,
            parsed.reason,
            raw,
            "openai-compatible",
            self.model_name,
            usage=usage,
        )

    def reconcile_relation_pair(
        self, request: PairReconciliationRequest
    ) -> PairReconciliationResponse:
        raw, usage = self._call(request, render_pair_reconciliation_messages(request))
        try:
            parsed = parse_pair_reconciliation_response(raw, request)
        except ProbeParseError as exc:
            self._trace(
                request, "probe_parse_degraded",
                {"error_type": type(exc).__name__, "message": str(exc), "fallback": "unclear"},
            )
            parsed = PairReconciliationResponse(
                request.request_id, "unclear", "pair response could not be parsed",
                raw, "openai-compatible", self.model_name,
            )
        self._trace(request, "probe_parsed", {"outcome": parsed.outcome, "reason": parsed.reason})
        return PairReconciliationResponse(
            request.request_id, parsed.outcome, parsed.reason, raw,
            "openai-compatible", self.model_name, usage=usage,
        )


    def _client_instance(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {"api_key": self._api_key, "timeout": self.timeout_seconds}
            if self.base_url is not None:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def dynamic_cove(self, request: DynamicCoveRequest) -> DynamicCoveResponse:
        raw, usage = self._call(request, render_dynamic_cove_messages(request))
        try:
            data = _parse_json_object(raw, case_id=request.case_id, request_id=request.request_id)
        except ProbeParseError:
            self._trace(request, "probe_parse_error", {"raw_text": raw})
            raise
        self._trace(request, "probe_parsed", {"parsed": dict(data)})
        return DynamicCoveResponse(request.request_id, data, raw, usage)

    def _call(self, request: Any, messages: list[dict[str, str]]) -> tuple[str, Mapping[str, Any]]:
        last_error_type = "unknown"
        for attempt in range(1, self.max_transport_attempts + 1):
            max_tokens = self._max_tokens_for_request(request)
            self._trace(
                request,
                "probe_attempt",
                {"attempt": attempt, "model_name": self.model_name, "max_tokens": max_tokens},
            )
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                if request.sampling_seed is not None:
                    kwargs["seed"] = request.sampling_seed
                if isinstance(request, DynamicCoveRequest):
                    # Stop a completed JSON response before any extra chat text.
                    kwargs["stop"] = ["<tool_call>", "```"]
                if self.use_json_response_format:
                    kwargs["response_format"] = self._response_format(request)
                response = self._client_instance().chat.completions.create(**kwargs)
                raw = response.choices[0].message.content
                usage_obj = getattr(response, "usage", None)
                usage = usage_obj.model_dump() if usage_obj is not None and hasattr(usage_obj, "model_dump") else {}
                self._trace(request, "probe_response", {"attempt": attempt, "raw_text": raw, "usage": usage})
                return raw, usage
            except Exception as exc:
                last_error_type = type(exc).__name__
                retryable = self._is_retryable_transport_error(exc)
                will_retry = retryable and attempt < self.max_transport_attempts
                self._trace(
                    request,
                    "probe_transport_error",
                    {"attempt": attempt, "error_type": last_error_type, "will_retry": will_retry},
                )
                if not will_retry:
                    raise ProbeTransportError(
                        f"case_id={request.case_id} request_id={request.request_id}: "
                        f"backend request failed ({last_error_type})"
                    ) from exc
                time.sleep(min(2 ** (attempt - 1), 8))
        raise ProbeTransportError(
            f"case_id={request.case_id} request_id={request.request_id}: backend request failed ({last_error_type})"
        )

    def _max_tokens_for_request(self, request: Any) -> int | None:
        if isinstance(request, DynamicCoveRequest):
            return self.fact_cove_max_tokens or self.max_tokens
        if isinstance(request, FactProbeRequest):
            return self.fact_max_tokens or self.max_tokens
        if isinstance(request, (
            RelationAlignmentRequest, RelationRoleRequest, RelationRoleConsistencyRequest,
            RelationGeometryRequest, EntityEquivalenceRequest,
            RelationMultiplicityRequest, PairReconciliationRequest,
        )):
            return self.relation_alignment_max_tokens or self.max_tokens
        return self.max_tokens

    @staticmethod
    def _response_format(
        request: RelationProbeRequest | CompletionProbeRequest | FactProbeRequest | RelationAlignmentRequest | RelationRoleRequest | RelationRoleConsistencyRequest | RelationGeometryRequest | EntityEquivalenceRequest | RelationMultiplicityRequest | PairReconciliationRequest | EntityProfileRequest,
    ) -> Mapping[str, Any]:
        if isinstance(request, DynamicCoveRequest):
            return {"type": "json_schema", "json_schema": {
                "name": f"ske_kg_dynamic_cove_{request.stage}",
                "schema": dynamic_cove_response_schema(request.stage, request.protocol, request.payload), "strict": True,
            }}
        item_schema = {
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
            "additionalProperties": False,
        }
        if isinstance(request, RelationProbeRequest):
            name = "ske_kg_relations"
            schema = {
                "type": "object",
                "properties": {
                    "relations": {
                        "type": "array",
                        "items": item_schema,
                        "maxItems": request.max_relations,
                    }
                },
                "required": ["relations"],
                "additionalProperties": False,
            }
        elif isinstance(request, CompletionProbeRequest):
            name = "ske_kg_entities"
            schema = {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": item_schema,
                        "maxItems": request.max_entities,
                    },
                    "abstained": {"type": "boolean"},
                },
                "required": ["entities", "abstained"],
                "additionalProperties": False,
            }
        elif isinstance(request, FactProbeRequest):
            name = "ske_kg_atomic_facts"
            profiled_entity_schema = {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "coarse_type": {"type": "string"},
                    "simple_description": {"type": "string"},
                },
                "required": ["label", "coarse_type", "simple_description"],
                "additionalProperties": False,
            }
            schema = {
                "type": "object",
                "properties": {
                    "facts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "relation": {"type": "string"},
                                "detailed_relation": {"type": "string"},
                                "subject": profiled_entity_schema,
                                "object": profiled_entity_schema,
                            },
                            "required": ["relation", "detailed_relation", "subject", "object"],
                            "additionalProperties": False,
                        },
                        "maxItems": request.max_facts,
                    },
                    "abstained": {"type": "boolean"},
                },
                "required": ["facts", "abstained"],
                "additionalProperties": False,
            }
        elif isinstance(request, EntityProfileRequest):
            name = "ske_kg_entity_profile"
            schema = {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "coarse_type": {"type": ["string", "null"]},
                    "simple_description": {"type": ["string", "null"]},
                },
                "required": ["label", "coarse_type", "simple_description"],
                "additionalProperties": False,
            }
        elif isinstance(request, RelationRoleRequest):
            name = "ske_kg_relation_role_schema"
            schema = {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["valid", "ambiguous", "invalid"]},
                    "forward_template": {"type": "string"},
                    "subject_role": {"type": "string"},
                    "object_role": {"type": "string"},
                    "subject_type_constraint": {"type": "string"},
                    "object_type_constraint": {"type": "string"},
                    "inverse_relation": {"type": "string"},
                    "inverse_template": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "status", "forward_template", "subject_role", "object_role",
                    "subject_type_constraint", "object_type_constraint",
                    "inverse_relation", "inverse_template", "reason",
                ],
                "additionalProperties": False,
            }
        elif isinstance(request, RelationRoleConsistencyRequest):
            name = "ske_kg_relation_role_consistency"
            schema = {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string", "enum": ["consistent", "inconsistent", "unclear"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["status", "reason"],
                "additionalProperties": False,
            }
        elif isinstance(request, RelationGeometryRequest):
            name = "ske_kg_directed_slot_compatibility"
            schema = {
                "type": "object",
                "properties": {
                    "subject_slot_valid": {"type": ["boolean", "null"]},
                    "object_slot_valid": {"type": ["boolean", "null"]},
                    "status": {"type": "string", "enum": ["valid", "invalid", "unclear"]},
                    "reason": {"type": "string"},
                },
                "required": ["subject_slot_valid", "object_slot_valid", "status", "reason"],
                "additionalProperties": False,
            }
        elif isinstance(request, EntityEquivalenceRequest):
            name = "ske_kg_entity_equivalence"
            schema = {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string", "enum": ["same", "different", "unclear"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["status", "reason"],
                "additionalProperties": False,
            }
        elif isinstance(request, RelationMultiplicityRequest):
            name = "ske_kg_relation_multiplicity"
            schema = {
                "type": "object",
                "properties": {
                    "forward_multiplicity": {
                        "type": "string", "enum": sorted(RELATION_MULTIPLICITIES),
                    },
                    "inverse_multiplicity": {
                        "type": "string", "enum": sorted(RELATION_MULTIPLICITIES),
                    },
                    "reason": {"type": "string"},
                },
                "required": ["forward_multiplicity", "inverse_multiplicity", "reason"],
                "additionalProperties": False,
            }
        elif isinstance(request, PairReconciliationRequest):
            name = "ske_kg_pair_reconciliation"
            schema = {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string", "enum": sorted(request.allowed_outcomes)},
                    "reason": {"type": "string"},
                },
                "required": ["outcome", "reason"],
                "additionalProperties": False,
            }
        else:
            name = "ske_kg_relation_alignment"
            schema = {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": sorted(RELATION_ALIGNMENT_STATUSES),
                    },
                    "canonical_relation": {"type": "string"},
                    "inverse_relation": {"type": "string"},
                    "direction": {
                        "type": "string",
                        "enum": sorted(RELATION_ALIGNMENT_DIRECTIONS),
                    },
                    "source_subject_role": {
                        "type": "string",
                        "enum": ["canonical_subject", "canonical_object", "none"],
                    },
                    "source_object_role": {
                        "type": "string",
                        "enum": ["canonical_subject", "canonical_object", "none"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["status", "canonical_relation", "inverse_relation", "direction", "source_subject_role", "source_object_role", "reason"],
                "additionalProperties": False,
            }
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": schema, "strict": True},
        }

    @staticmethod
    def _is_retryable_transport_error(exc: Exception) -> bool:
        retryable_names = {
            "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
            "ServiceUnavailableError",
        }
        return type(exc).__name__ in retryable_names

    def _trace(self, request: Any, event: str, payload: Mapping[str, Any]) -> None:
        if self.trace_callback is None:
            return
        record = {
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": request.case_id,
            "request_id": request.request_id,
            "prompt_variant": request.prompt_variant,
            "sampling_seed": request.sampling_seed,
            **payload,
        }
        if isinstance(request, EntityProfileRequest):
            record["entity"] = request.entity.to_dict()
            record["stage"] = "entity_profile"
        elif hasattr(request, "frontier"):
            record["frontier"] = request.frontier.to_dict()
            record["direction"] = request.direction
            record["depth"] = request.depth
        if isinstance(request, FactProbeRequest):
            record["superseded_associations"] = [
                item.to_dict() for item in request.superseded_associations
            ]
            if event == "probe_attempt" and payload.get("attempt") == 1:
                record["exclusion_warnings"] = list(fact_probe_exclusion_warnings(request))
        if isinstance(request, DynamicCoveRequest):
            record["stage"] = request.prompt_variant
            if event == "probe_attempt" and payload.get("attempt") == 1:
                record["dynamic_cove_input"] = dict(request.payload)
        elif isinstance(request, RelationAlignmentRequest):
            record["subject"] = request.subject.to_dict()
            record["object"] = request.object.to_dict()
            record["detailed_relation"] = request.detailed_relation
            record["candidate_relations"] = [item.to_dict() for item in request.candidate_relations]
        elif isinstance(request, RelationRoleRequest):
            record["relation"] = request.relation
            record["inverse_relation"] = request.inverse_relation
            record["perspective"] = request.perspective
            record["stage"] = "relation_role_schema"
        elif isinstance(request, RelationRoleConsistencyRequest):
            record["relation"] = request.relation
            record["perspective"] = request.perspective
            record["stage"] = "relation_role_consistency"
        elif isinstance(request, RelationGeometryRequest):
            record["relation"] = request.canonical_relation
            record["directed_template"] = request.directed_template
            record["orientation"] = request.orientation
            record["stage"] = "relation_geometry"
        elif isinstance(request, EntityEquivalenceRequest):
            record["target_label"] = request.target_label
            record["answer_label"] = request.answer_label
            record["target_coarse_type"] = request.target_coarse_type
            record["stage"] = "entity_equivalence"
        elif isinstance(request, RelationMultiplicityRequest):
            record["subject"] = request.subject.to_dict()
            record["object"] = request.object.to_dict()
            record["canonical_relation"] = request.canonical_relation
            record["inverse_relation"] = request.inverse_relation
            record["stage"] = "relation_multiplicity"
        elif isinstance(request, PairReconciliationRequest):
            record["left"] = {
                "subject": request.left_subject.to_dict(),
                "relation": request.left_relation.to_dict(),
                "object": request.left_object.to_dict(),
            }
            record["right"] = {
                "subject": request.right_subject.to_dict(),
                "relation": request.right_relation.to_dict(),
                "object": request.right_object.to_dict(),
            }
            record["stage"] = "pair_reconciliation"
        elif isinstance(request, CompletionProbeRequest):
            record["relation"] = request.relation.to_dict()
            record["stage"] = request.stage
        elif isinstance(request, RelationProbeRequest):
            record["relation_catalog_size"] = len(request.candidate_relations)
            record["allow_open_relations"] = request.allow_open_relations
        else:
            record["stage"] = "fact_acquisition"
        self.trace_callback(record)
