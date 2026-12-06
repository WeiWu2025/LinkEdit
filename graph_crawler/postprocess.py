from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .errors import KGValidationError, ProbeParseError, ProbeTransportError
from .relations import CANONICAL_MQUAKE_RELATIONS
from .schema import (
    BeliefCandidate,
    EntityRef,
    KGEdge,
    KnowledgeEdit,
    LocalKnowledgeGraph,
    RelationRef,
    canonical_entity_key,
    entity_refs_equal,
    normalize_relation_surface,
    normalize_text,
    relation_surface_label,
)


VIEW_SCHEMA_VERSION = "ske.kg_views.v7"
RELATION_SCHEMA_PROMPT_VERSION = "ske-kg-independent-relation-schema-v1"
SEMANTIC_COMPILER_PROMPT_VERSION = "ske-kg-role-geometry-v7-fixed-schema-description"
RELATION_PAIR_PROMPT_VERSION = "ske-kg-relation-pair-v3-surface-variation"
CARDINALITY_PROMPT_VERSION = "ske-kg-cardinality-v2-directional-static-kg"


def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{prefix}:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def _relation_label(relation: RelationRef) -> str:
    return relation_surface_label(relation)


def _relation_surface_variation_key(surface: str) -> str:
    """Normalize only a final inflectional noun variant for safe deduplication.

    This is intentionally not a synonym table or a relation ontology.  It
    handles the common KG surface mismatch ``created work``/``created works``
    while leaving direction, auxiliaries, modifiers, and all non-final words
    untouched.  Semantic paraphrases still go through the independent pair
    judge.
    """
    tokens = normalize_relation_surface(surface).split()
    if not tokens:
        return ""
    final = tokens[-1]
    if final in {"is", "has", "was", "as", "this"} or len(final) <= 3:
        return " ".join(tokens)
    if final.endswith("ies") and len(final) > 4:
        final = final[:-3] + "y"
    elif final.endswith(("sses", "shes", "ches", "xes", "zes")):
        final = final[:-2]
    elif final.endswith("s") and not final.endswith("ss"):
        final = final[:-1]
    tokens[-1] = final
    return " ".join(tokens)


def _anonymous_entity_description(entity: EntityRef) -> str | None:
    """Keep type evidence while removing labels from generated descriptions."""
    description = entity.simple_description
    if not description:
        return None
    redacted = description
    labels = sorted(
        {entity.label, *entity.aliases}, key=len, reverse=True
    )
    for label in labels:
        if label.strip():
            redacted = re.sub(re.escape(label), "the entity", redacted, flags=re.IGNORECASE)
    return normalize_text(redacted)


def _trusted_case_inverse(graph: LocalKnowledgeGraph, relation: RelationRef) -> str | None:
    """Return an inverse only when the relation belongs to this case's edit schema."""
    relation_key = normalize_relation_surface(_relation_label(relation))
    edit_keys = {
        normalize_relation_surface(_relation_label(edit.relation))
        for edit in graph.edits
    }
    if relation_key not in edit_keys:
        return relation.inverse_label
    if relation.inverse_label:
        return relation.inverse_label
    for schema in CANONICAL_MQUAKE_RELATIONS.values():
        if normalize_relation_surface(schema.detailed_relation) == relation_key:
            return schema.inverse_detailed_relation
    return None


def _edge_payload(edge: KGEdge) -> dict[str, Any]:
    return {
        "edge_id": edge.edge_id,
        "subject": edge.subject.to_dict(),
        "relation": edge.relation.to_dict(),
        "object": edge.object.to_dict(),
        "origin": edge.origin,
        "depth": edge.depth,
        "status": edge.status,
        "cove_outcome": edge.cove_outcome,
        "support_count": edge.support_count,
        "sample_count": edge.sample_count,
        "evidence_ids": list(edge.evidence_ids),
    }


@dataclass(frozen=True)
class SemanticCompileRequest:
    detailed_relation: str
    subject_type: str | None
    object_type: str | None
    perspective: str
    subject_description: str | None = None
    object_description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "detailed_relation", normalize_text(self.detailed_relation))
        for name in (
            "subject_type", "object_type", "subject_description", "object_description"
        ):
            value = getattr(self, name)
            object.__setattr__(
                self, name,
                normalize_text(value) if isinstance(value, str) and value.strip() else None,
            )
        if self.perspective not in {"literal", "adversarial", "tie_break"}:
            raise KGValidationError(
                "semantic compiler perspective must be literal, adversarial, or tie_break"
            )

    def cache_payload(self) -> dict[str, Any]:
        return {
            "prompt_version": SEMANTIC_COMPILER_PROMPT_VERSION,
            "detailed_relation": normalize_relation_surface(self.detailed_relation),
            "subject_type": self.subject_type.casefold() if self.subject_type else None,
            "object_type": self.object_type.casefold() if self.object_type else None,
            "subject_description": (
                self.subject_description.casefold() if self.subject_description else None
            ),
            "object_description": (
                self.object_description.casefold() if self.object_description else None
            ),
            "perspective": self.perspective,
        }


@dataclass(frozen=True)
class RelationSchemaRequest:
    detailed_relation: str
    perspective: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "detailed_relation", normalize_text(self.detailed_relation))
        if self.perspective not in {"literal", "adversarial"}:
            raise KGValidationError(
                "relation-schema perspective must be literal or adversarial"
            )

    def cache_payload(self) -> dict[str, Any]:
        return {
            "prompt_version": RELATION_SCHEMA_PROMPT_VERSION,
            "detailed_relation": normalize_relation_surface(self.detailed_relation),
            "perspective": self.perspective,
        }


@dataclass(frozen=True)
class RelationSchemaVote:
    status: str
    forward_template: str
    subject_role: str
    object_role: str
    reason: str

    def __post_init__(self) -> None:
        if self.status not in {"valid", "unclear"}:
            raise ProbeParseError("invalid relation-schema status")
        for name in ("forward_template", "subject_role", "object_role", "reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ProbeParseError(f"relation-schema {name} must be non-empty")
        template = self.forward_template
        if len(re.findall(r"\bA\b", template)) != 1 or len(
            re.findall(r"\bB\b", template)
        ) != 1:
            raise ProbeParseError(
                "relation-schema forward_template must contain A and B exactly once"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "forward_template": self.forward_template,
            "subject_role": self.subject_role,
            "object_role": self.object_role,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelationSchemaVote":
        required = {"status", "forward_template", "subject_role", "object_role", "reason"}
        if set(data) != required:
            raise ProbeParseError("invalid relation-schema response keys")
        return cls(**{key: data[key] for key in required})


@dataclass(frozen=True)
class SemanticCompileVote:
    status: str
    forward_template: str
    subject_role: str
    object_role: str
    forward_slots_valid: bool | None
    swapped_slots_valid: bool | None
    reason: str

    def __post_init__(self) -> None:
        if self.status not in {"valid", "invalid", "unclear"}:
            raise ProbeParseError("invalid semantic compiler status")
        for name in ("forward_template", "subject_role", "object_role", "reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ProbeParseError(f"semantic compiler {name} must be non-empty")
        expected_status = (
            "valid" if self.forward_slots_valid is True
            else "invalid" if self.forward_slots_valid is False
            else "unclear"
        )
        if self.status != expected_status:
            raise ProbeParseError(
                "semantic compiler status must match forward_slots_valid"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "forward_template": self.forward_template,
            "subject_role": self.subject_role,
            "object_role": self.object_role,
            "forward_slots_valid": self.forward_slots_valid,
            "swapped_slots_valid": self.swapped_slots_valid,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SemanticCompileVote":
        required = {
            "status", "forward_template", "subject_role", "object_role",
            "forward_slots_valid", "swapped_slots_valid", "reason",
        }
        if set(data) != required:
            raise ProbeParseError(
                f"invalid semantic compiler keys: expected={sorted(required)}, got={sorted(data)}"
            )
        values = {key: data[key] for key in required}
        for key in ("forward_slots_valid", "swapped_slots_valid"):
            if isinstance(values[key], str):
                normalized = values[key].strip().casefold()
                values[key] = (
                    True if normalized == "true" else False if normalized == "false"
                    else None if normalized in {"null", "none", "unknown"} else values[key]
                )
            if values[key] is not None and not isinstance(values[key], bool):
                raise ProbeParseError(f"{key} must be boolean or null")
        reported_status = values["status"]
        derived_status = (
            "valid" if values["forward_slots_valid"] is True
            else "invalid" if values["forward_slots_valid"] is False
            else "unclear"
        )
        values["status"] = derived_status
        if reported_status != derived_status and isinstance(values.get("reason"), str):
            values["reason"] = (
                f"{values['reason']}; aggregate status normalized from "
                f"{reported_status} to {derived_status}"
            )
        return cls(**values)


@dataclass(frozen=True)
class RelationPairRequest:
    relation_a: str
    relation_b: str
    subject_type: str | None
    object_type: str | None
    geometry: str
    perspective: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "relation_a", normalize_text(self.relation_a))
        object.__setattr__(self, "relation_b", normalize_text(self.relation_b))
        for name in ("subject_type", "object_type"):
            value = getattr(self, name)
            object.__setattr__(
                self, name,
                normalize_text(value) if isinstance(value, str) and value.strip() else None,
            )
        if self.geometry not in {"same", "reversed"}:
            raise KGValidationError("relation-pair geometry must be same or reversed")
        if self.perspective not in {"literal", "adversarial", "adjudication"}:
            raise KGValidationError(
                "relation-pair perspective must be literal, adversarial, or adjudication"
            )

    def cache_payload(self) -> dict[str, Any]:
        return {
            "prompt_version": RELATION_PAIR_PROMPT_VERSION,
            "relation_a": normalize_relation_surface(self.relation_a),
            "relation_b": normalize_relation_surface(self.relation_b),
            "subject_type": self.subject_type.casefold() if self.subject_type else None,
            "object_type": self.object_type.casefold() if self.object_type else None,
            "geometry": self.geometry,
            "perspective": self.perspective,
        }


@dataclass(frozen=True)
class RelationPairVote:
    verdict: str
    preferred: str
    reason: str

    def __post_init__(self) -> None:
        if self.verdict not in {
            "equivalent", "a_entails_b", "b_entails_a", "distinct", "unclear"
        }:
            raise ProbeParseError("invalid relation-pair verdict")
        if self.preferred not in {"a", "b", "both"}:
            raise ProbeParseError("invalid relation-pair preferred value")
        if self.verdict in {"equivalent", "a_entails_b", "b_entails_a"}:
            if self.preferred not in {"a", "b"}:
                raise ProbeParseError("mergeable relation-pair verdict must prefer a or b")
            if self.verdict == "a_entails_b" and self.preferred != "a":
                raise ProbeParseError("a_entails_b must prefer a")
            if self.verdict == "b_entails_a" and self.preferred != "b":
                raise ProbeParseError("b_entails_a must prefer b")
        elif self.preferred != "both":
            raise ProbeParseError("distinct/unclear relation-pair verdict must preserve both")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ProbeParseError("relation-pair reason must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "preferred": self.preferred, "reason": self.reason}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelationPairVote":
        if set(data) != {"verdict", "preferred", "reason"}:
            raise ProbeParseError("invalid relation-pair response keys")
        return cls(
            verdict=data["verdict"], preferred=data["preferred"], reason=data["reason"]
        )


@dataclass(frozen=True)
class CardinalityRequest:
    detailed_relation: str
    subject_type: str | None
    object_type: str | None
    perspective: str
    focus_direction: str = "forward"

    def __post_init__(self) -> None:
        object.__setattr__(self, "detailed_relation", normalize_text(self.detailed_relation))
        for name in ("subject_type", "object_type"):
            value = getattr(self, name)
            object.__setattr__(
                self, name,
                normalize_text(value) if isinstance(value, str) and value.strip() else None,
            )
        if self.perspective not in {"direct", "counterexample"}:
            raise KGValidationError("cardinality perspective must be direct or counterexample")
        if self.focus_direction not in {"forward", "inverse"}:
            raise KGValidationError("cardinality focus_direction must be forward or inverse")

    def cache_payload(self) -> dict[str, Any]:
        return {
            "prompt_version": CARDINALITY_PROMPT_VERSION,
            "detailed_relation": normalize_relation_surface(self.detailed_relation),
            "subject_type": self.subject_type.casefold() if self.subject_type else None,
            "object_type": self.object_type.casefold() if self.object_type else None,
            "perspective": self.perspective,
            "focus_direction": self.focus_direction,
        }


@dataclass(frozen=True)
class CardinalityVote:
    multiplicity: str
    inverse_relation: str | None
    reason: str

    def __post_init__(self) -> None:
        if self.multiplicity not in {"single", "multiple", "unknown"}:
            raise ProbeParseError("invalid cardinality multiplicity")
        if self.inverse_relation is not None:
            value = normalize_text(self.inverse_relation)
            object.__setattr__(
                self, "inverse_relation",
                None if re.search(r"\b[AB]\b", value) else value,
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ProbeParseError("cardinality reason must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "multiplicity": self.multiplicity,
            "inverse_relation": self.inverse_relation,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CardinalityVote":
        required = {"multiplicity", "inverse_relation", "reason"}
        if set(data) != required:
            raise ProbeParseError("invalid cardinality response keys")
        values = {key: data[key] for key in required}
        if isinstance(values["inverse_relation"], str) and not values["inverse_relation"].strip():
            values["inverse_relation"] = None
        if values["inverse_relation"] is not None and not isinstance(
            values["inverse_relation"], str
        ):
            raise ProbeParseError("cardinality inverse_relation must be string or null")
        return cls(**values)


class SemanticCompiler(Protocol):
    model_name: str

    def induce_relation_schema(
        self, request: RelationSchemaRequest
    ) -> RelationSchemaVote: ...

    def compile(self, request: SemanticCompileRequest) -> SemanticCompileVote: ...

    def reconcile(self, request: RelationPairRequest) -> RelationPairVote: ...

    def assess_cardinality(self, request: CardinalityRequest) -> CardinalityVote: ...


class JsonSemanticCompilerCache:
    """Content-addressed memoization; entries never depend on case or run order."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"semantic cache must be a JSON object: {path}")
            self._items: dict[str, Any] = value
        else:
            self._items = {}

    def key(self, request: SemanticCompileRequest, *, model_name: str) -> str:
        return _stable_id("semantic", {"model": model_name, **request.cache_payload()})

    def schema_key(self, request: RelationSchemaRequest, *, model_name: str) -> str:
        return _stable_id("relation-schema", {"model": model_name, **request.cache_payload()})

    def get_schema(
        self, request: RelationSchemaRequest, *, model_name: str
    ) -> RelationSchemaVote | None:
        with self._lock:
            value = self._items.get(self.schema_key(request, model_name=model_name))
        return RelationSchemaVote.from_dict(value) if isinstance(value, Mapping) else None

    def put_schema(
        self, request: RelationSchemaRequest, vote: RelationSchemaVote, *, model_name: str
    ) -> None:
        with self._lock:
            self._items[self.schema_key(request, model_name=model_name)] = vote.to_dict()
            self._write_locked()

    def _write_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._items, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def get(self, request: SemanticCompileRequest, *, model_name: str) -> SemanticCompileVote | None:
        with self._lock:
            value = self._items.get(self.key(request, model_name=model_name))
        return SemanticCompileVote.from_dict(value) if isinstance(value, Mapping) else None

    def put(
        self, request: SemanticCompileRequest, vote: SemanticCompileVote, *, model_name: str
    ) -> None:
        with self._lock:
            self._items[self.key(request, model_name=model_name)] = vote.to_dict()
            self._write_locked()

    def pair_key(self, request: RelationPairRequest, *, model_name: str) -> str:
        return _stable_id("relation-pair", {"model": model_name, **request.cache_payload()})

    def get_pair(
        self, request: RelationPairRequest, *, model_name: str
    ) -> RelationPairVote | None:
        with self._lock:
            value = self._items.get(self.pair_key(request, model_name=model_name))
        return RelationPairVote.from_dict(value) if isinstance(value, Mapping) else None

    def put_pair(
        self, request: RelationPairRequest, vote: RelationPairVote, *, model_name: str
    ) -> None:
        with self._lock:
            self._items[self.pair_key(request, model_name=model_name)] = vote.to_dict()
            self._write_locked()

    def cardinality_key(self, request: CardinalityRequest, *, model_name: str) -> str:
        return _stable_id("cardinality", {"model": model_name, **request.cache_payload()})

    def get_cardinality(
        self, request: CardinalityRequest, *, model_name: str
    ) -> CardinalityVote | None:
        with self._lock:
            value = self._items.get(self.cardinality_key(request, model_name=model_name))
        return CardinalityVote.from_dict(value) if isinstance(value, Mapping) else None

    def put_cardinality(
        self, request: CardinalityRequest, vote: CardinalityVote, *, model_name: str
    ) -> None:
        with self._lock:
            self._items[self.cardinality_key(request, model_name=model_name)] = vote.to_dict()
            self._write_locked()


class OpenAICompatibleSemanticCompiler:
    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        base_url: str,
        cache: JsonSemanticCompilerCache,
        timeout_seconds: float = 120.0,
        max_attempts: int = 3,
        max_tokens: int = 1024,
        enable_thinking: bool | None = None,
        workers: int = 8,
    ) -> None:
        self.model_name = normalize_text(model_name)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.cache = cache
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.workers = workers
        self._client: Any | None = None

    def _client_instance(self) -> Any:
        if self._client is None:
            try:
                import certifi
                import httpx
                from openai import OpenAI
            except ImportError as exc:
                raise ProbeTransportError(
                    "semantic compilation requires openai, httpx, and certifi"
                ) from exc
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=0,
                http_client=httpx.Client(
                    verify=certifi.where(), timeout=self.timeout_seconds, trust_env=False
                ),
            )
        return self._client

    def _cache_model_name(self) -> str:
        thinking_mode = (
            "server_default" if self.enable_thinking is None
            else str(self.enable_thinking).lower()
        )
        return f"{self.model_name}|thinking={thinking_mode}"

    def induce_relation_schema(
        self, request: RelationSchemaRequest
    ) -> RelationSchemaVote:
        cache_model = self._cache_model_name()
        cached = self.cache.get_schema(request, model_name=cache_model)
        if cached is not None:
            return cached
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": render_relation_schema_messages(request),
        }
        if self.enable_thinking is not None:
            payload["extra_body"] = {"enable_thinking": self.enable_thinking}
        failure: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                response = self._client_instance().chat.completions.create(**payload)
                raw = response.choices[0].message.content
                if not isinstance(raw, str) or not raw.strip():
                    raise ProbeParseError("relation-schema response content is empty")
                vote = parse_relation_schema_response(raw)
                self.cache.put_schema(request, vote, model_name=cache_model)
                return vote
            except Exception as exc:
                failure = exc
        raise ProbeTransportError(
            f"relation-schema compiler failed after {self.max_attempts} attempts: "
            f"{type(failure).__name__}: {failure}"
        )

    def compile(self, request: SemanticCompileRequest) -> SemanticCompileVote:
        cache_model = self._cache_model_name()
        cached = self.cache.get(request, model_name=cache_model)
        if cached is not None:
            return cached
        schema = self.induce_relation_schema(RelationSchemaRequest(
            detailed_relation=request.detailed_relation,
            perspective=(
                request.perspective
                if request.perspective in {"literal", "adversarial"}
                else "literal"
            ),
        ))
        if schema.status == "unclear":
            vote = SemanticCompileVote(
                status="unclear",
                forward_template=schema.forward_template,
                subject_role=schema.subject_role,
                object_role=schema.object_role,
                forward_slots_valid=None,
                swapped_slots_valid=None,
                reason=f"independent relation schema unclear: {schema.reason}",
            )
            self.cache.put(request, vote, model_name=cache_model)
            return vote
        messages = render_semantic_compile_messages(request, schema=schema)
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        if self.enable_thinking is not None:
            payload["extra_body"] = {"enable_thinking": self.enable_thinking}
        failure: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                response = self._client_instance().chat.completions.create(**payload)
                raw = response.choices[0].message.content
                if not isinstance(raw, str) or not raw.strip():
                    finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
                    reasoning = getattr(response.choices[0].message, "reasoning_content", None)
                    raise ProbeParseError(
                        "semantic compiler response content is empty "
                        f"(finish_reason={finish_reason}, reasoning_chars="
                        f"{len(reasoning) if isinstance(reasoning, str) else 0})"
                    )
                vote = parse_semantic_compile_response(raw)
                if (
                    vote.forward_template != schema.forward_template
                    or vote.subject_role != schema.subject_role
                    or vote.object_role != schema.object_role
                ):
                    raise ProbeParseError(
                        "endpoint checker changed the independently induced relation schema"
                    )
                self.cache.put(request, vote, model_name=cache_model)
                return vote
            except Exception as exc:
                failure = exc
        raise ProbeTransportError(
            f"semantic compiler failed after {self.max_attempts} attempts: "
            f"{type(failure).__name__}: {failure}"
        )

    def reconcile(self, request: RelationPairRequest) -> RelationPairVote:
        cache_model = self._cache_model_name()
        cached = self.cache.get_pair(request, model_name=cache_model)
        if cached is not None:
            return cached
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": render_relation_pair_messages(request),
        }
        if self.enable_thinking is not None:
            payload["extra_body"] = {"enable_thinking": self.enable_thinking}
        failure: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                response = self._client_instance().chat.completions.create(**payload)
                raw = response.choices[0].message.content
                if not isinstance(raw, str) or not raw.strip():
                    raise ProbeParseError("relation-pair response content is empty")
                vote = parse_relation_pair_response(raw)
                self.cache.put_pair(request, vote, model_name=cache_model)
                return vote
            except Exception as exc:
                failure = exc
        raise ProbeTransportError(
            f"relation-pair compiler failed after {self.max_attempts} attempts: "
            f"{type(failure).__name__}: {failure}"
        )

    def assess_cardinality(self, request: CardinalityRequest) -> CardinalityVote:
        cache_model = self._cache_model_name()
        cached = self.cache.get_cardinality(request, model_name=cache_model)
        if cached is not None:
            return cached
        payload = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": render_cardinality_messages(request),
        }
        if self.enable_thinking is not None:
            payload["extra_body"] = {"enable_thinking": self.enable_thinking}
        failure: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                response = self._client_instance().chat.completions.create(**payload)
                raw = response.choices[0].message.content
                if not isinstance(raw, str) or not raw.strip():
                    raise ProbeParseError("cardinality response content is empty")
                vote = parse_cardinality_response(raw)
                self.cache.put_cardinality(request, vote, model_name=cache_model)
                return vote
            except Exception as exc:
                failure = exc
        raise ProbeTransportError(
            f"cardinality compiler failed after {self.max_attempts} attempts: "
            f"{type(failure).__name__}: {failure}"
        )

    def compile_many(self, requests: Sequence[SemanticCompileRequest]) -> None:
        unique: dict[str, SemanticCompileRequest] = {}
        for request in requests:
            key = json.dumps(request.cache_payload(), sort_keys=True)
            unique.setdefault(key, request)
        schema_unique: dict[str, RelationSchemaRequest] = {}
        for request in unique.values():
            schema_request = RelationSchemaRequest(
                detailed_relation=request.detailed_relation,
                perspective=(
                    request.perspective
                    if request.perspective in {"literal", "adversarial"}
                    else "literal"
                ),
            )
            key = json.dumps(schema_request.cache_payload(), sort_keys=True)
            schema_unique.setdefault(key, schema_request)
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            schema_futures = [
                executor.submit(self.induce_relation_schema, request)
                for request in schema_unique.values()
            ]
            for future in schema_futures:
                try:
                    future.result()
                except Exception:
                    pass
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            # Exceptions are intentionally consumed here. The edge-level call
            # below retries and records an explicit unclear/error result, while
            # successful requests are now cache hits.
            futures = [executor.submit(self.compile, request) for request in unique.values()]
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass

    def reconcile_many(self, requests: Sequence[RelationPairRequest]) -> None:
        unique: dict[str, RelationPairRequest] = {}
        for request in requests:
            key = json.dumps(request.cache_payload(), sort_keys=True)
            unique.setdefault(key, request)
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [executor.submit(self.reconcile, request) for request in unique.values()]
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass

    def cardinality_many(self, requests: Sequence[CardinalityRequest]) -> None:
        unique: dict[str, CardinalityRequest] = {}
        for request in requests:
            key = json.dumps(request.cache_payload(), sort_keys=True)
            unique.setdefault(key, request)
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [
                executor.submit(self.assess_cardinality, request)
                for request in unique.values()
            ]
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass


def render_relation_schema_messages(request: RelationSchemaRequest) -> list[dict[str, str]]:
    focus = (
        "Read the phrase literally from left to right."
        if request.perspective == "literal" else
        "Independently check whether grammar such as passive voice or possession changes the A/B roles."
    )
    return [
        {
            "role": "system",
            "content": (
                "Infer the argument schema of one directed relation phrase. Entity names, endpoint "
                "types, and facts are intentionally absent: never invent them. A is always the "
                "grammatical subject before the phrase and B its object after the phrase. Describe "
                "the ordinary semantic role required in each slot. If the phrase itself is too "
                "ambiguous to determine roles, return unclear. Do not judge whether any fact is "
                "true, do not canonicalize, and do not generate an inverse. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Perspective: {request.perspective}. {focus}\n"
                f"Directed expression: A --{request.detailed_relation}--> B\n\n"
                "Return exactly these fields:\n"
                "status: valid or unclear\n"
                "forward_template: one grammatical proposition containing A and B exactly once\n"
                "subject_role: semantic category or role required for A\n"
                "object_role: semantic category or role required for B\n"
                "reason: short phrase-level explanation"
            ),
        },
    ]


def parse_relation_schema_response(raw_text: str) -> RelationSchemaVote:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProbeParseError("empty relation-schema response")
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProbeParseError("relation-schema compiler returned invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise ProbeParseError("relation-schema response must be an object")
    return RelationSchemaVote.from_dict(value)


def render_semantic_compile_messages(
    request: SemanticCompileRequest, *, schema: RelationSchemaVote
) -> list[dict[str, str]]:
    subject_type = request.subject_type or "unknown"
    object_type = request.object_type or "unknown"
    subject_description = request.subject_description or "not provided"
    object_description = request.object_description or "not provided"
    focus = (
        "Check both endpoints directly against the fixed slot roles."
        if request.perspective == "literal" else
        "Actively look for an endpoint-category mismatch, without changing the fixed slot roles."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are an anonymous endpoint-role compatibility checker, not a relation interpreter "
                "or fact checker. The relation template and roles below were inferred independently "
                "without endpoints and are authoritative for this check: never rewrite, swap, or broaden "
                "them to fit the endpoints. Short descriptions are type evidence only; they are not claims "
                "that the named relation holds. Do not judge cardinality or real-world truth. A missing or "
                "broad endpoint description yields null/unclear when compatibility cannot be established. "
                "Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Perspective: {request.perspective}. {focus}\n"
                f"Detailed relation: {request.detailed_relation}\n"
                f"Fixed template: {schema.forward_template}\n"
                f"Fixed A role: {schema.subject_role}\n"
                f"Fixed B role: {schema.object_role}\n"
                f"A(type={subject_type}, description={subject_description})\n"
                f"B(type={object_type}, description={object_description})\n\n"
                "Return exactly these fields:\n"
                "status: valid, invalid, or unclear\n"
                "forward_template: copy Fixed template exactly\n"
                "subject_role: copy Fixed A role exactly\n"
                "object_role: copy Fixed B role exactly\n"
                "forward_slots_valid: whether A fits Fixed A role AND B fits Fixed B role; true, false, or null\n"
                "swapped_slots_valid: whether B fits Fixed A role AND A fits Fixed B role; true, false, or null\n"
                "reason: short structural explanation"
            ),
        },
    ]


def parse_semantic_compile_response(raw_text: str) -> SemanticCompileVote:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProbeParseError("empty semantic compiler response")
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProbeParseError("semantic compiler returned invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise ProbeParseError("semantic compiler response must be an object")
    return SemanticCompileVote.from_dict(value)


def render_relation_pair_messages(request: RelationPairRequest) -> list[dict[str, str]]:
    subject_type = request.subject_type or "unknown"
    object_type = request.object_type or "unknown"
    proposition_b = (
        f"A --{request.relation_b}--> B"
        if request.geometry == "same"
        else f"B --{request.relation_b}--> A"
    )
    focus = {
        "literal": "Interpret both predicates literally and compare their complete propositions.",
        "adversarial": "Try to disprove equivalence or entailment; related predicates are not enough.",
        "adjudication": (
            "Independently decide the exact A/B truth conditions. A proposed distinction counts only "
            "if it can change truth for these endpoint categories; do not invent unstated scope."
        ),
    }[request.perspective]
    return [
        {
            "role": "system",
            "content": (
                "You compare two anonymous directed relation propositions. You are not a fact checker. "
                "Entity names and benchmark facts are intentionally hidden. Equivalence requires the same "
                "truth conditions in this endpoint geometry. Entailment is one-way logical implication, not "
                "mere association. Treat inflectional and grammatical surface variation as equivalent when "
                "the directed predicate, argument roles, and asserted fact are unchanged: this includes "
                "ordinary singular/plural noun changes and a harmless auxiliary or voice variant. Do not "
                "infer a quantity limit from a plural noun. A short paraphrase that adds no temporal, "
                "modal, type, scope, or specificity restriction may also be equivalent. Preserve both when "
                "a word changes the relation's direction or adds/removes a substantive restriction. Prefer "
                "the more specific proposition when one genuinely entails the other. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Perspective: {request.perspective}. {focus}\n"
                f"Endpoint types: A={subject_type}; B={object_type}\n"
                f"Proposition a: A --{request.relation_a}--> B\n"
                f"Proposition b: {proposition_b}\n\n"
                "Return exactly:\n"
                "verdict: equivalent, a_entails_b, b_entails_a, distinct, or unclear\n"
                "preferred: a or b for equivalent/entailment; both for distinct/unclear\n"
                "reason: one short semantic explanation"
            ),
        },
    ]


def parse_relation_pair_response(raw_text: str) -> RelationPairVote:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProbeParseError("empty relation-pair response")
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProbeParseError("relation-pair compiler returned invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise ProbeParseError("relation-pair response must be an object")
    return RelationPairVote.from_dict(value)


def render_cardinality_messages(request: CardinalityRequest) -> list[dict[str, str]]:
    subject_type = request.subject_type or "unknown"
    object_type = request.object_type or "unknown"
    focus = (
        "Classify the requested direction directly from the schema."
        if request.perspective == "direct" else
        "Try to construct two distinct answers under exactly the same static-KG interpretation; do not change temporal scope."
    )
    direction = (
        "FORWARD: fix A and count distinct B values satisfying A relation B."
        if request.focus_direction == "forward" else
        "INVERSE: fix B and count distinct A values satisfying A relation B."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are an anonymous relation-cardinality analyst, not a fact checker. Analyze exactly one "
                "query direction. Use the ordinary unqualified static-KG meaning in both perspectives. Return "
                "single only when two distinct answers cannot ordinarily coexist for the fixed endpoint; return "
                "multiple when several answers are legitimate. A relation whose answer depends on an unstated "
                "time point is unknown, not single. Do not infer uniqueness from prominence or from the example "
                "showing one value. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Perspective: {request.perspective}. {focus}\n"
                f"Proposition: A(type={subject_type}) --{request.detailed_relation}--> "
                f"B(type={object_type})\n"
                f"Direction: {direction}\n\n"
                "Return exactly:\n"
                "multiplicity: single, multiple, or unknown\n"
                "inverse_relation: when Direction is INVERSE, a short phrase for B-to-A traversal; otherwise null\n"
                "reason: short explanation under the fixed static-KG interpretation"
            ),
        },
    ]


def parse_cardinality_response(raw_text: str) -> CardinalityVote:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProbeParseError("empty cardinality response")
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProbeParseError("cardinality compiler returned invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise ProbeParseError("cardinality response must be an object")
    return CardinalityVote.from_dict(value)


def _cardinality_consensus(
    compiler: SemanticCompiler | None,
    *,
    relation: RelationRef,
    subject: EntityRef,
    object_: EntityRef,
    trusted_inverse_relation: str | None = None,
) -> dict[str, Any]:
    assess = getattr(compiler, "assess_cardinality", None) if compiler is not None else None
    if not callable(assess):
        return {
            "status": "not_run",
            "forward_status": "not_run",
            "inverse_status": "not_run",
            "forward_multiplicity": relation.forward_multiplicity,
            "inverse_multiplicity": relation.inverse_multiplicity,
            "inverse_relation": relation.inverse_label,
            "votes": [],
            "errors": [],
        }
    votes: dict[str, list[CardinalityVote]] = {"forward": [], "inverse": []}
    errors: list[str] = []
    for direction in ("forward", "inverse"):
        for perspective in ("direct", "counterexample"):
            try:
                votes[direction].append(assess(CardinalityRequest(
                    detailed_relation=_relation_label(relation),
                    subject_type=subject.coarse_type,
                    object_type=object_.coarse_type,
                    perspective=perspective,
                    focus_direction=direction,
                )))
            except Exception as exc:
                errors.append(
                    f"{direction}/{perspective}:{type(exc).__name__}:{str(exc)[:240]}"
                )

    def direction_consensus(direction: str) -> tuple[str, str]:
        direction_votes = votes[direction]
        if not direction_votes:
            return "error", "unknown"
        if len(direction_votes) == 1:
            return "partial", "unknown"
        values = [vote.multiplicity for vote in direction_votes]
        if values[0] != values[1]:
            return "disagreed", "unknown"
        return f"agreed_{values[0]}", values[0]

    forward_status, forward = direction_consensus("forward")
    inverse_status, inverse = direction_consensus("inverse")
    inverse_relation = normalize_text(trusted_inverse_relation) if trusted_inverse_relation else None
    if inverse_relation is None and len(votes["inverse"]) == 2:
        inverse_labels = [vote.inverse_relation for vote in votes["inverse"]]
        if all(inverse_labels) and normalize_relation_surface(inverse_labels[0]) == normalize_relation_surface(
            inverse_labels[1]
        ):
            inverse_relation = inverse_labels[0]
    return {
        "status": "directional",
        "forward_status": forward_status,
        "inverse_status": inverse_status,
        "forward_multiplicity": forward,
        "inverse_multiplicity": inverse,
        "inverse_relation": inverse_relation,
        "votes": {
            direction: [vote.to_dict() for vote in direction_votes]
            for direction, direction_votes in votes.items()
        },
        "errors": errors,
    }


def _compile_consensus(
    compiler: SemanticCompiler | None,
    *,
    relation: RelationRef,
    subject: EntityRef,
    object_: EntityRef,
) -> dict[str, Any]:
    if compiler is None:
        return {
            "mode": "evidence_only",
            "status": "not_run",
            "forward_slots_valid": None,
            "swapped_slots_valid": None,
            "votes": [],
        }
    votes: list[SemanticCompileVote] = []
    errors: list[str] = []
    for perspective in ("literal", "adversarial"):
        try:
            votes.append(compiler.compile(
                SemanticCompileRequest(
                    detailed_relation=_relation_label(relation),
                    subject_type=subject.coarse_type,
                    object_type=object_.coarse_type,
                    perspective=perspective,
                    subject_description=_anonymous_entity_description(subject),
                    object_description=_anonymous_entity_description(object_),
                )
            ))
        except Exception as exc:
            errors.append(f"{perspective}:{type(exc).__name__}:{str(exc)[:240]}")

    if len(votes) < 2:
        return {
            "mode": "auxiliary",
            "model_name": compiler.model_name,
            "prompt_version": SEMANTIC_COMPILER_PROMPT_VERSION,
            "relation_schema_prompt_version": RELATION_SCHEMA_PROMPT_VERSION,
            "status": "unclear",
            "forward_slots_valid": None,
            "swapped_slots_valid": None,
            "votes": [vote.to_dict() for vote in votes],
            "errors": errors,
        }

    def consensus(name: str) -> Any:
        values = [getattr(vote, name) for vote in votes]
        for value in values:
            if value is not None and values.count(value) >= 2:
                return value
        return None

    forward_values = [vote.forward_slots_valid for vote in votes]
    if all(value is True for value in forward_values):
        forward_slots_valid = True
    elif forward_values.count(False) >= 2:
        forward_slots_valid = False
    else:
        # One explicit role/category objection vetoes acceptance, but does not
        # become a hard invalid without independent confirmation.
        forward_slots_valid = None
    swapped_slots_valid = consensus("swapped_slots_valid")
    status = (
        "valid" if forward_slots_valid is True
        else "invalid" if forward_slots_valid is False
        else "unclear"
    )
    return {
        "mode": "auxiliary",
        "model_name": compiler.model_name,
        "prompt_version": SEMANTIC_COMPILER_PROMPT_VERSION,
        "relation_schema_prompt_version": RELATION_SCHEMA_PROMPT_VERSION,
        "status": status,
        "forward_slots_valid": forward_slots_valid,
        "swapped_slots_valid": swapped_slots_valid,
        "votes": [vote.to_dict() for vote in votes],
        "errors": errors,
    }


def _candidate_fact_evidence(graph: LocalKnowledgeGraph, candidate: BeliefCandidate) -> list[Mapping[str, Any]]:
    wanted = set(candidate.evidence_ids)
    records: list[Mapping[str, Any]] = []
    for evidence in graph.evidence:
        if evidence.evidence_id not in wanted or evidence.stage != "candidate":
            continue
        alignment = evidence.details.get("relation_alignment")
        if isinstance(alignment, list):
            records.extend(item for item in alignment if isinstance(item, Mapping))
    return records


def _raw_fact_records(graph: LocalKnowledgeGraph) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for candidate in graph.candidates:
        traces = _candidate_fact_evidence(graph, candidate)
        facts: list[tuple[EntityRef, str, EntityRef, str]] = []
        for trace in traces:
            subject_data = trace.get("original_subject")
            object_data = trace.get("original_object")
            detailed = trace.get("cleaned_detailed_relation")
            direction = trace.get("original_direction", candidate.direction)
            if (
                isinstance(subject_data, Mapping)
                and isinstance(object_data, Mapping)
                and isinstance(detailed, str)
                and direction in {"outgoing", "incoming"}
            ):
                facts.append(
                    (
                        EntityRef.from_dict(subject_data),
                        normalize_text(detailed),
                        EntityRef.from_dict(object_data),
                        direction,
                    )
                )
        if not facts:
            facts.append((candidate.subject, _relation_label(candidate.relation), candidate.object, candidate.direction))
        for subject, detailed, object_, direction in facts:
            key = (
                canonical_entity_key(subject),
                normalize_relation_surface(detailed),
                canonical_entity_key(object_),
            )
            record = grouped.setdefault(
                key,
                {
                    "raw_fact_id": _stable_id("raw", [graph.case_id, *key]),
                    "subject": subject.to_dict(),
                    "detailed_relation": detailed,
                    "object": object_.to_dict(),
                    "directions_requested": set(),
                    "candidate_ids": set(),
                    "candidate_edge_ids": set(),
                    "relation_sources": set(),
                    "max_support_count": 0,
                    "max_sample_count": 0,
                    "candidate_states": set(),
                    "belief_outcomes": set(),
                    "rejection_reasons": set(),
                    "candidate_decisions": {},
                },
            )
            record["directions_requested"].add(direction)
            record["candidate_ids"].add(candidate.candidate_id)
            record["candidate_edge_ids"].add(candidate.edge_id)
            record["relation_sources"].update(candidate.relation_sources)
            record["max_support_count"] = max(record["max_support_count"], candidate.support_count)
            record["max_sample_count"] = max(record["max_sample_count"], candidate.sample_count)
            record["candidate_states"].add(candidate.state)
            record["belief_outcomes"].add(candidate.cove_outcome)
            if candidate.rejection_reason:
                record["rejection_reasons"].add(candidate.rejection_reason)
            record["candidate_decisions"][candidate.candidate_id] = {
                "candidate_id": candidate.candidate_id,
                "materialized_subject": candidate.subject.to_dict(),
                "materialized_relation": candidate.relation.to_dict(),
                "materialized_object": candidate.object.to_dict(),
                "state": candidate.state,
                "belief_outcome": candidate.cove_outcome,
                "rejection_reason": candidate.rejection_reason,
                "canonicalization_changed": (
                    canonical_entity_key(subject) != canonical_entity_key(candidate.subject)
                    or normalize_relation_surface(detailed)
                    != normalize_relation_surface(_relation_label(candidate.relation))
                    or canonical_entity_key(object_) != canonical_entity_key(candidate.object)
                ),
            }
    result: list[dict[str, Any]] = []
    minimum_support = int(graph.metadata.config.get("min_candidate_support", 2))
    for record in grouped.values():
        for name in (
            "directions_requested", "candidate_ids", "candidate_edge_ids", "relation_sources",
            "candidate_states", "belief_outcomes", "rejection_reasons",
        ):
            record[name] = sorted(record[name])
        record["candidate_decisions"] = [
            record["candidate_decisions"][candidate_id]
            for candidate_id in sorted(record["candidate_decisions"])
        ]
        outcomes = set(record["belief_outcomes"])
        acquisition_supported = record["max_support_count"] >= minimum_support
        verification_supported = "supported" in outcomes
        negative_outcomes = sorted(
            outcomes & {"contradicted", "direction_error", "relation_error"}
        )
        verification_negative = bool(negative_outcomes)
        verification_unclear = bool(outcomes & {"unclear", "abstained"})
        if verification_negative and (acquisition_supported or verification_supported):
            belief_status = "disputed"
        elif verification_supported:
            belief_status = "supported"
        elif acquisition_supported:
            belief_status = "acquisition_supported"
        elif verification_negative:
            belief_status = "unsupported"
        elif verification_unclear:
            belief_status = "unclear"
        else:
            belief_status = "not_verified"
        bases = []
        if acquisition_supported:
            bases.append("independent_acquisition_consensus")
        if verification_supported:
            bases.append("verification_supported")
        if verification_negative:
            bases.append("verification_negative:" + ",".join(negative_outcomes))
        if verification_unclear:
            bases.append("verification_unclear")
        record["belief_status"] = belief_status
        record["belief_basis"] = bases or ["not_verified"]
        record["belief_signals"] = {
            "acquisition_supported": acquisition_supported,
            "verification_supported": verification_supported,
            "verification_negative": verification_negative,
            "verification_unclear": verification_unclear,
        }
        result.append(record)
    return sorted(result, key=lambda item: item["raw_fact_id"])


def _fact_cove_details(graph: LocalKnowledgeGraph, edge_id: str) -> list[Mapping[str, Any]]:
    return [
        evidence.details
        for evidence in graph.evidence
        if evidence.edge_id == edge_id and evidence.stage == "fact_cove"
        and isinstance(evidence.details, Mapping)
    ]


def _relation_pair_request(
    left: KGEdge, right: KGEdge, *, perspective: str
) -> RelationPairRequest | None:
    left_subject = canonical_entity_key(left.subject)
    left_object = canonical_entity_key(left.object)
    right_subject = canonical_entity_key(right.subject)
    right_object = canonical_entity_key(right.object)
    if (left_subject, left_object) == (right_subject, right_object):
        geometry = "same"
    elif (left_subject, left_object) == (right_object, right_subject):
        geometry = "reversed"
    else:
        return None
    return RelationPairRequest(
        relation_a=_relation_label(left.relation),
        relation_b=_relation_label(right.relation),
        subject_type=left.subject.coarse_type,
        object_type=left.object.coarse_type,
        geometry=geometry,
        perspective=perspective,
    )


def _canonicalize_edges(
    graph: LocalKnowledgeGraph,
    *,
    compiler: SemanticCompiler | None,
    structural_by_edge: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[KGEdge], list[dict[str, Any]]]:
    active = sorted(
        (edge for edge in graph.edges if edge.status == "active"),
        key=lambda edge: (0 if edge.origin == "edit_new" else 1, edge.edge_id),
    )
    groups: dict[tuple[str, str], list[KGEdge]] = {}
    for edge in active:
        if edge.origin != "llm_probe":
            continue
        endpoints = tuple(sorted((
            canonical_entity_key(edge.subject), canonical_entity_key(edge.object)
        )))
        groups.setdefault(endpoints, []).append(edge)

    pairs: list[tuple[KGEdge, KGEdge]] = []
    for edges in groups.values():
        for left_index, left in enumerate(edges):
            for right in edges[left_index + 1:]:
                pairs.append((left, right))

    reconcile = getattr(compiler, "reconcile", None) if compiler is not None else None
    reconcile_many = (
        getattr(compiler, "reconcile_many", None) if compiler is not None else None
    )
    def pair_is_structurally_valid(left: KGEdge, right: KGEdge) -> bool:
        if structural_by_edge is None:
            return True
        return (
            structural_by_edge.get(left.edge_id, {}).get("status") == "valid"
            and structural_by_edge.get(right.edge_id, {}).get("status") == "valid"
        )

    requests = [
        request
        for left, right in pairs
        if pair_is_structurally_valid(left, right)
        for perspective in ("literal", "adversarial")
        if (request := _relation_pair_request(left, right, perspective=perspective))
        is not None
    ]
    if callable(reconcile_many):
        reconcile_many(requests)

    removed: set[str] = set()
    relation_aliases: dict[str, RelationRef] = {}
    audits: list[dict[str, Any]] = []
    for left, right in pairs:
        geometry_request = _relation_pair_request(left, right, perspective="literal")
        if geometry_request is None:
            continue
        left_relation = normalize_relation_surface(_relation_label(left.relation))
        right_relation = normalize_relation_surface(_relation_label(right.relation))
        audit: dict[str, Any] = {
            "left_edge_id": left.edge_id,
            "right_edge_id": right.edge_id,
            "geometry": geometry_request.geometry,
            "left_relation": _relation_label(left.relation),
            "right_relation": _relation_label(right.relation),
            "decision": "preserve_both",
            "votes": [],
            "errors": [],
        }
        if not pair_is_structurally_valid(left, right):
            audit.update({
                "agreed": False,
                "verdict": "not_run",
                "decision": "preserve_both_structural_abstention",
                "structural_statuses": {
                    "left": structural_by_edge.get(left.edge_id, {}).get("status"),
                    "right": structural_by_edge.get(right.edge_id, {}).get("status"),
                } if structural_by_edge is not None else {},
            })
            audits.append(audit)
            continue
        preferred: str | None = None
        if (
            _relation_surface_variation_key(left_relation)
            == _relation_surface_variation_key(right_relation)
            and geometry_request.geometry == "same"
        ):
            preferred = "a"
            audit.update({
                "decision": "exact_duplicate",
                "agreed": True,
                "verdict": "equivalent",
                "reason": "same directed relation up to a final inflectional surface variant",
            })
        elif callable(reconcile):
            votes: list[RelationPairVote] = []
            for perspective in ("literal", "adversarial"):
                request = _relation_pair_request(left, right, perspective=perspective)
                assert request is not None
                try:
                    votes.append(reconcile(request))
                except Exception as exc:
                    audit["errors"].append(
                        f"{perspective}:{type(exc).__name__}:{str(exc)[:240]}"
                    )
            audit["votes"] = [vote.to_dict() for vote in votes]
            agreed = (
                len(votes) == 2
                and votes[0].verdict == votes[1].verdict
                and votes[0].preferred == votes[1].preferred
            )
            if len(votes) == 2 and not agreed:
                request = _relation_pair_request(
                    left, right, perspective="adjudication"
                )
                assert request is not None
                try:
                    adjudication = reconcile(request)
                    votes.append(adjudication)
                    audit["adjudication_used"] = True
                    audit["votes"] = [vote.to_dict() for vote in votes]
                    corroborated = [
                        vote for vote in votes[:2]
                        if vote.verdict == adjudication.verdict
                        and vote.preferred == adjudication.preferred
                    ]
                    agreed = bool(corroborated) and adjudication.verdict in {
                        "equivalent", "a_entails_b", "b_entails_a"
                    }
                except Exception as exc:
                    audit["adjudication_used"] = True
                    audit["errors"].append(
                        f"adjudication:{type(exc).__name__}:{str(exc)[:240]}"
                    )
            else:
                audit["adjudication_used"] = False
            audit["agreed"] = agreed
            if agreed:
                decisive = votes[-1] if len(votes) == 3 else votes[0]
                audit["verdict"] = decisive.verdict
                if decisive.verdict in {"equivalent", "a_entails_b", "b_entails_a"}:
                    preferred = decisive.preferred
                    audit["decision"] = "merge"
                else:
                    audit["decision"] = "preserve_both"
            else:
                audit["verdict"] = "disagreed"
        else:
            audit.update({"agreed": False, "verdict": "not_run"})

        if preferred is not None and left.edge_id not in removed and right.edge_id not in removed:
            loser = right if preferred == "a" else left
            winner = left if preferred == "a" else right
            if loser.origin == "edit_new":
                audit["decision"] = "preserve_both_edit_anchor_protected"
            else:
                removed.add(loser.edge_id)
                audit["kept_edge_id"] = winner.edge_id
                audit["removed_edge_id"] = loser.edge_id
                if (
                    audit.get("verdict") == "equivalent"
                    and geometry_request.geometry == "same"
                ):
                    relation_aliases[
                        normalize_relation_surface(_relation_label(loser.relation))
                    ] = winner.relation
                    audit["relation_alias_propagated"] = True
                elif audit.get("verdict") == "equivalent":
                    # The winner already carries a valid directed proposition.
                    # Copying its inverse-facing surface onto other edges would
                    # change their meaning unless their endpoints were swapped.
                    audit["relation_alias_propagated"] = False
                    audit["relation_alias_reason"] = (
                        "reversed endpoint geometry: deduplicate the pair without "
                        "propagating a predicate surface across directions"
                    )
        elif preferred is not None:
            audit["decision"] = "superseded_by_prior_decision"
        audits.append(audit)
    canonical_edges: list[KGEdge] = []
    for edge in active:
        if edge.edge_id in removed:
            continue
        relation = edge.relation
        seen: set[str] = set()
        key = normalize_relation_surface(_relation_label(relation))
        while key in relation_aliases and key not in seen:
            seen.add(key)
            relation = relation_aliases[key]
            key = normalize_relation_surface(_relation_label(relation))
        canonical_edges.append(
            edge if relation is edge.relation else replace(edge, relation=relation)
        )
    rewritten = {
        edge.edge_id: _relation_label(edge.relation)
        for edge in canonical_edges
        if normalize_relation_surface(_relation_label(edge.relation))
        != normalize_relation_surface(_relation_label(
            next(original for original in active if original.edge_id == edge.edge_id).relation
        ))
    }
    for audit in audits:
        audit["case_relation_rewrites"] = rewritten
    return canonical_edges, audits


def _task_safety(
    graph: LocalKnowledgeGraph,
    edge: KGEdge,
    *,
    compiler: SemanticCompiler | None,
    semantic_override: Mapping[str, Any] | None = None,
    cardinality_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    is_edit = edge.origin == "edit_new"
    if edge.origin not in {"edit_new", "llm_probe"} or edge.status != "active":
        return {
            "eligible": False,
            "forward_safe": False,
            "reverse_safe": False,
            "reasons": ["not_active_belief_edge"],
            "inverse_relation": None,
            "semantic_compiler": {"mode": "not_applicable", "status": "not_run"},
        }
    details = _fact_cove_details(graph, edge.edge_id) if not is_edit else []
    supported = is_edit or edge.cove_outcome == "supported"
    legacy_geometry = {
        item.get("anonymous_geometry")
        for item in details
        if item.get("anonymous_geometry_authoritative") is True
    }
    role_constrained = any(
        item.get("role_constraints_sent_to_named_audit") is True
        and item.get("role_constraint_source") not in {None, "none_untrusted_or_missing"}
        for item in details
    )
    semantic = (
        {
            "mode": "requested_edit_schema",
            "status": "valid",
            "forward_slots_valid": True,
            "swapped_slots_valid": None,
            "votes": [],
            "errors": [],
        }
        if is_edit else
        dict(semantic_override) if semantic_override is not None else _compile_consensus(
            compiler, relation=edge.relation, subject=edge.subject, object_=edge.object
        )
    )
    cardinality = (
        dict(cardinality_override)
        if cardinality_override is not None
        else _cardinality_consensus(
            compiler, relation=edge.relation, subject=edge.subject, object_=edge.object,
            trusted_inverse_relation=_trusted_case_inverse(graph, edge.relation),
        )
    )
    reasons: list[str] = []
    if not supported:
        reasons.append("belief_not_supported")
    if compiler is None:
        structural_valid = is_edit or (
            legacy_geometry == {"same"} and role_constrained
        )
        if is_edit:
            reasons.append("edit_structure_asserted_without_semantic_compiler")
        else:
            if legacy_geometry != {"same"}:
                reasons.append("legacy_geometry_not_authoritative_same")
            if not role_constrained:
                reasons.append("legacy_role_constraints_not_enforced")
        forward_multiplicity = edge.relation.forward_multiplicity
        inverse_multiplicity = edge.relation.inverse_multiplicity
        inverse_relation = edge.relation.inverse_label
    else:
        broad_types = {"entity", "other", "unknown", "location", "organization"}
        endpoint_types = {
            normalize_text(value).casefold()
            for value in (edge.subject.coarse_type, edge.object.coarse_type)
            if isinstance(value, str) and value.strip()
        }
        if semantic["status"] == "invalid" and (
            not edge.subject.coarse_type
            or not edge.object.coarse_type
            or bool(endpoint_types & broad_types)
        ):
            semantic = {
                **semantic,
                "status": "unclear",
                "hard_invalid_downgraded": True,
                "downgrade_reason": "one or more endpoint coarse types are broad or missing",
            }
        structural_valid = semantic["status"] == "valid"
        if not structural_valid:
            reasons.append(f"auxiliary_structure_{semantic['status']}")
        forward_multiplicity = cardinality["forward_multiplicity"]
        inverse_multiplicity = cardinality["inverse_multiplicity"]
        inverse_relation = cardinality.get("inverse_relation")
    forward_safe = structural_valid and forward_multiplicity == "single"
    reverse_safe = (
        structural_valid and inverse_multiplicity == "single" and bool(inverse_relation)
    )
    if structural_valid and not (forward_safe or reverse_safe):
        reasons.append("no_confident_single_answer_orientation")
    eligible = supported and (forward_safe or reverse_safe)
    if eligible:
        reasons.append("edited_anchor_eligible" if is_edit else "eligible")
    return {
        "eligible": eligible,
        "forward_safe": forward_safe,
        "reverse_safe": reverse_safe,
        "reasons": reasons,
        "inverse_relation": inverse_relation,
        "legacy_audit": {
            "authoritative_geometries": sorted(legacy_geometry),
            "role_constraints_enforced": role_constrained,
        },
        "semantic_compiler": semantic,
        "cardinality": cardinality,
    }


def _exact_edit_old_match(
    graph: LocalKnowledgeGraph, edit: KnowledgeEdit, edge: KGEdge
) -> dict[str, Any] | None:
    """Match one explicitly superseded edit triple in either wording direction."""
    edge_relation = normalize_relation_surface(_relation_label(edge.relation))
    edit_relation = normalize_relation_surface(_relation_label(edit.relation))
    if (
        entity_refs_equal(edge.subject, edit.subject)
        and entity_refs_equal(edge.object, edit.old_object)
        and edge_relation == edit_relation
    ):
        return {"edit_id": edit.edit_id, "geometry": "forward"}
    inverse = _trusted_case_inverse(graph, edit.relation)
    if (
        inverse
        and entity_refs_equal(edge.subject, edit.old_object)
        and entity_refs_equal(edge.object, edit.subject)
        and edge_relation == normalize_relation_surface(inverse)
    ):
        return {"edit_id": edit.edit_id, "geometry": "reverse"}
    return None


def _rediscovered_edit_old(
    graph: LocalKnowledgeGraph, edge: KGEdge
) -> dict[str, Any] | None:
    """Match any explicitly superseded edit triple, in either wording direction."""
    return next(
        (
            match
            for edit in graph.edits
            if (match := _exact_edit_old_match(graph, edit, edge)) is not None
        ),
        None,
    )


def _edit_old_pair_request(
    edit: KnowledgeEdit,
    edge: KGEdge,
    *,
    perspective: str,
) -> RelationPairRequest | None:
    """Build an anonymous relation comparison only for the exact old endpoints."""
    if (
        entity_refs_equal(edge.subject, edit.subject)
        and entity_refs_equal(edge.object, edit.old_object)
    ):
        geometry = "same"
    elif (
        entity_refs_equal(edge.subject, edit.old_object)
        and entity_refs_equal(edge.object, edit.subject)
    ):
        geometry = "reversed"
    else:
        return None
    return RelationPairRequest(
        relation_a=_relation_label(edge.relation),
        relation_b=_relation_label(edit.relation),
        subject_type=edge.subject.coarse_type,
        object_type=edge.object.coarse_type,
        geometry=geometry,
        perspective=perspective,
    )


def _edit_old_shadow_audits(
    graph: LocalKnowledgeGraph,
    edges: Sequence[KGEdge],
    *,
    compiler: SemanticCompiler | None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Audit semantic rediscoveries without changing belief/canonical layers."""
    pairs = [
        (edge, edit)
        for edge in edges
        if edge.origin == "llm_probe"
        for edit in graph.edits
        if _edit_old_pair_request(edit, edge, perspective="literal") is not None
    ]
    reconcile = getattr(compiler, "reconcile", None) if compiler is not None else None
    reconcile_many = (
        getattr(compiler, "reconcile_many", None) if compiler is not None else None
    )
    requests = [
        request
        for edge, edit in pairs
        if _exact_edit_old_match(graph, edit, edge) is None
        for perspective in ("literal", "adversarial")
        if (request := _edit_old_pair_request(
            edit, edge, perspective=perspective
        )) is not None
    ]
    if callable(reconcile_many):
        reconcile_many(requests)

    by_edge: dict[str, list[dict[str, Any]]] = {}
    audits: list[dict[str, Any]] = []
    related_verdicts = {"equivalent", "a_entails_b", "b_entails_a"}
    for edge, edit in pairs:
        request = _edit_old_pair_request(edit, edge, perspective="literal")
        assert request is not None
        exact = _exact_edit_old_match(graph, edit, edge)
        audit: dict[str, Any] = {
            "edge_id": edge.edge_id,
            "edit_id": edit.edit_id,
            "geometry": request.geometry,
            "candidate_relation": _relation_label(edge.relation),
            "edit_relation": _relation_label(edit.relation),
            "endpoint_match": "edit_subject_and_old_object",
            "votes": [],
            "errors": [],
            "agreed": False,
            "verdict": "not_run",
            "decision": "preserve",
        }
        if exact is not None:
            audit.update({
                "mode": "exact",
                "agreed": True,
                "verdict": "equivalent",
                "decision": "shadow",
                "reason": "exact edit-old relation and endpoint geometry",
            })
        elif callable(reconcile):
            votes: list[RelationPairVote] = []
            for perspective in ("literal", "adversarial"):
                pair_request = _edit_old_pair_request(
                    edit, edge, perspective=perspective
                )
                assert pair_request is not None
                try:
                    votes.append(reconcile(pair_request))
                except Exception as exc:
                    audit["errors"].append(
                        f"{perspective}:{type(exc).__name__}:{str(exc)[:240]}"
                    )
            audit["mode"] = "semantic"
            audit["votes"] = [vote.to_dict() for vote in votes]
            agreed = len(votes) == 2 and votes[0].verdict == votes[1].verdict
            audit["agreed"] = agreed
            if agreed:
                audit["verdict"] = votes[0].verdict
                if votes[0].verdict in related_verdicts:
                    audit["decision"] = "shadow"
                    audit["reason"] = "two votes agree candidate is semantically edit-old related"
                else:
                    audit["reason"] = "two votes preserve a semantically distinct or unclear fact"
            else:
                audit["reason"] = "semantic votes did not agree; preserve conservatively"
        else:
            audit.update({
                "mode": "exact_only",
                "reason": "no semantic compiler; non-exact candidate preserved",
            })
        audits.append(audit)
        by_edge.setdefault(edge.edge_id, []).append(audit)
    return by_edge, audits


def _relation_task_assessment(
    graph: LocalKnowledgeGraph,
    edge: KGEdge,
    *,
    compiler: SemanticCompiler | None,
    belief_usable: bool,
    semantic_override: Mapping[str, Any] | None,
    edit_old_shadow_audits: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Judge fact usability without making any single-answer/cardinality claim.

    Relation-role compilation is deliberately audit-only.  It is useful for
    diagnosing suspicious facts, but the target model's abstract role votes
    are not calibrated well enough to act as a positive whitelist.
    """
    is_edit = edge.origin == "edit_new"
    reasons: list[str] = []
    if edge.status != "active" or edge.origin not in {"edit_new", "llm_probe"}:
        return {
            "eligible": False,
            "reasons": ["not_active_relation_fact"],
            "semantic_compiler": {"mode": "not_applicable", "status": "not_run"},
            "belief_usable": False,
            "rediscovered_edit_old": None,
        }
    semantic = (
        {
            "mode": "requested_edit_schema",
            "status": "valid",
            "forward_slots_valid": True,
            "swapped_slots_valid": None,
            "votes": [],
            "errors": [],
        }
        if is_edit else
        dict(semantic_override) if semantic_override is not None else _compile_consensus(
            compiler, relation=edge.relation, subject=edge.subject, object_=edge.object
        )
    )
    if compiler is None and not is_edit:
        details = _fact_cove_details(graph, edge.edge_id)
        legacy_geometry = {
            item.get("anonymous_geometry")
            for item in details
            if item.get("anonymous_geometry_authoritative") is True
        }
        role_constrained = any(
            item.get("role_constraints_sent_to_named_audit") is True
            and item.get("role_constraint_source") not in {
                None, "none_untrusted_or_missing"
            }
            for item in details
        )
        structural_valid = legacy_geometry == {"same"} and role_constrained
        semantic = {
            **semantic,
            "legacy_authoritative_geometries": sorted(legacy_geometry),
            "legacy_role_constraints_enforced": role_constrained,
        }
    else:
        structural_valid = semantic.get("status") == "valid"
    if not is_edit and not belief_usable:
        reasons.append("belief_not_usable")
    if not structural_valid:
        reasons.append(
            f"relation_structure_{semantic.get('status', 'unclear')}_audit_only"
        )
    shadow = next(
        (
            dict(audit)
            for audit in edit_old_shadow_audits
            if audit.get("decision") == "shadow"
        ),
        None,
    )
    if shadow is not None:
        reasons.append("rediscovered_edit_old")
    eligible = (is_edit or belief_usable) and shadow is None
    if eligible:
        reasons.append("requested_edit" if is_edit else "eligible_relation_fact")
    return {
        "eligible": eligible,
        "reasons": reasons,
        "semantic_compiler": semantic,
        "belief_usable": is_edit or belief_usable,
        "rediscovered_edit_old": shadow,
        "edit_old_shadow_audits": [dict(audit) for audit in edit_old_shadow_audits],
        "cardinality_required": False,
        "semantic_gate": "audit_only",
    }


def _root_reachable_edge_ids(edges: Sequence[KGEdge]) -> set[str]:
    """Return edges reachable from at least one requested-edit anchor.

    Crawl expansion is rooted at edit endpoints.  A derived view may apply a
    small number of genuine hard gates (belief usability and edit-old
    shadowing), so it must not retain descendants whose only bridge was
    removed.  Multiple edits may intentionally form multiple components; each
    retained component merely needs to contain an edit edge.
    """
    roots = {
        canonical_entity_key(entity)
        for edge in edges
        if edge.origin == "edit_new"
        for entity in (edge.subject, edge.object)
    }
    if not roots:
        # The normal crawler contract always includes an edit edge. Preserve a
        # legacy/non-edit graph rather than silently deleting all of it.
        return {edge.edge_id for edge in edges}
    incident: dict[str, list[KGEdge]] = {}
    for edge in edges:
        incident.setdefault(canonical_entity_key(edge.subject), []).append(edge)
        incident.setdefault(canonical_entity_key(edge.object), []).append(edge)
    reachable_entities = set(roots)
    reachable_edges: set[str] = set()
    frontier = list(roots)
    while frontier:
        entity_key = frontier.pop()
        for edge in incident.get(entity_key, ()):
            if edge.edge_id in reachable_edges:
                continue
            reachable_edges.add(edge.edge_id)
            for endpoint in (edge.subject, edge.object):
                endpoint_key = canonical_entity_key(endpoint)
                if endpoint_key not in reachable_entities:
                    reachable_entities.add(endpoint_key)
                    frontier.append(endpoint_key)
    return reachable_edges


def _edge_component_count(edges: Sequence[KGEdge]) -> int:
    """Count undirected reachability components in a directed-fact graph."""
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        subject = canonical_entity_key(edge.subject)
        object_ = canonical_entity_key(edge.object)
        adjacency.setdefault(subject, set()).add(object_)
        adjacency.setdefault(object_, set()).add(subject)
    remaining = set(adjacency)
    components = 0
    while remaining:
        components += 1
        frontier = [remaining.pop()]
        while frontier:
            entity = frontier.pop()
            for neighbor in adjacency.get(entity, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    frontier.append(neighbor)
    return components


def _connectivity_arc(
    graph: LocalKnowledgeGraph,
    edge: KGEdge,
    *,
    orientation: str,
) -> dict[str, Any]:
    if orientation == "forward":
        source, target = edge.subject, edge.object
        relation = _relation_label(edge.relation)
        surface_status = "canonical_forward"
    elif orientation == "reverse":
        source, target = edge.object, edge.subject
        relation = _trusted_case_inverse(graph, edge.relation)
        surface_status = "inverse_available" if relation else "original_fact_only"
    else:
        raise KGValidationError(f"unsupported connectivity orientation={orientation!r}")
    return {
        "arc_id": _stable_id("connectivity", [graph.case_id, edge.edge_id, orientation]),
        "source_edge_id": edge.edge_id,
        "orientation": orientation,
        "source_entity": source.to_dict(),
        "target_entity": target.to_dict(),
        "relation": relation,
        "relation_surface_status": surface_status,
        "origin": edge.origin,
        "directed_fact": {
            "subject": edge.subject.to_dict(),
            "relation": _relation_label(edge.relation),
            "object": edge.object.to_dict(),
        },
    }


def _query_arc(
    graph: LocalKnowledgeGraph,
    edge: KGEdge,
    *,
    orientation: str,
    relation: str,
) -> dict[str, Any]:
    if orientation == "forward":
        query_entity, answer_entity = edge.subject, edge.object
    elif orientation == "reverse":
        query_entity, answer_entity = edge.object, edge.subject
    else:
        raise KGValidationError(f"unsupported query orientation={orientation!r}")
    return {
        "traversal_id": _stable_id(
            "traversal", [graph.case_id, edge.edge_id, orientation]
        ),
        "source_edge_id": edge.edge_id,
        "orientation": orientation,
        "query_entity": query_entity.to_dict(),
        "relation": normalize_text(relation),
        "answer_entity": answer_entity.to_dict(),
        "origin": edge.origin,
        "overlay_status": "candidate",
        "overlay_reasons": [],
    }


def _query_relation_equivalence(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    compiler: SemanticCompiler | None,
) -> dict[str, Any]:
    left_relation = normalize_text(str(left["relation"]))
    right_relation = normalize_text(str(right["relation"]))
    audit: dict[str, Any] = {
        "left_traversal_id": left["traversal_id"],
        "right_traversal_id": right["traversal_id"],
        "left_relation": left_relation,
        "right_relation": right_relation,
        "votes": [],
        "errors": [],
        "equivalent": False,
        "basis": "not_run",
    }
    if normalize_relation_surface(left_relation) == normalize_relation_surface(
        right_relation
    ):
        audit.update({"equivalent": True, "basis": "exact_detailed_relation"})
        return audit
    reconcile = getattr(compiler, "reconcile", None) if compiler is not None else None
    if not callable(reconcile):
        return audit
    votes: list[RelationPairVote] = []
    for perspective in ("literal", "adversarial"):
        try:
            votes.append(reconcile(_query_relation_pair_request(
                left, right, perspective=perspective
            )))
        except Exception as exc:
            audit["errors"].append(
                f"{perspective}:{type(exc).__name__}:{str(exc)[:240]}"
            )
    audit["votes"] = [vote.to_dict() for vote in votes]
    audit["equivalent"] = (
        len(votes) == 2
        and all(vote.verdict == "equivalent" for vote in votes)
    )
    audit["basis"] = (
        "two_vote_equivalence" if audit["equivalent"] else "not_equivalent_or_unclear"
    )
    return audit


def _query_relation_pair_request(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    perspective: str,
) -> RelationPairRequest:
    left_answer = left["answer_entity"]
    right_answer = right["answer_entity"]
    return RelationPairRequest(
        relation_a=normalize_text(str(left["relation"])),
        relation_b=normalize_text(str(right["relation"])),
        subject_type=left["query_entity"].get("coarse_type"),
        object_type=(
            left_answer.get("coarse_type")
            if left_answer.get("coarse_type") == right_answer.get("coarse_type")
            else None
        ),
        geometry="same",
        perspective=perspective,
    )


def _apply_edit_task_overlay(
    query_arcs: Sequence[Mapping[str, Any]],
    *,
    compiler: SemanticCompiler | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep belief facts intact while compiling an edited-world query view."""
    arcs = [dict(item) for item in query_arcs]
    by_query: dict[str, list[dict[str, Any]]] = {}
    for arc in arcs:
        by_query.setdefault(canonical_entity_key(EntityRef.from_dict(
            arc["query_entity"]
        )), []).append(arc)

    priorities = {
        "candidate": 0,
        "duplicate_of_edit": 1,
        "answer_conflict": 2,
        "superseded_by_edit": 3,
        "edit_answer_conflict": 4,
    }

    def suppress(arc: dict[str, Any], status: str, reason: str) -> None:
        if priorities[status] >= priorities.get(arc["overlay_status"], 0):
            arc["overlay_status"] = status
        if reason not in arc["overlay_reasons"]:
            arc["overlay_reasons"].append(reason)

    reconcile_many = (
        getattr(compiler, "reconcile_many", None) if compiler is not None else None
    )
    if callable(reconcile_many):
        prewarm: list[RelationPairRequest] = []
        for query_group in by_query.values():
            for left_index, left in enumerate(query_group):
                for right in query_group[left_index + 1:]:
                    answers_differ = canonical_entity_key(EntityRef.from_dict(
                        left["answer_entity"]
                    )) != canonical_entity_key(EntityRef.from_dict(
                        right["answer_entity"]
                    ))
                    should_compare = (
                        left["origin"] == "edit_new"
                        or right["origin"] == "edit_new"
                        or answers_differ
                    )
                    relations_differ = normalize_relation_surface(
                        str(left["relation"])
                    ) != normalize_relation_surface(str(right["relation"]))
                    if should_compare and relations_differ:
                        prewarm.extend(
                            _query_relation_pair_request(
                                left, right, perspective=perspective
                            )
                            for perspective in ("literal", "adversarial")
                        )
        reconcile_many(prewarm)

    audits: list[dict[str, Any]] = []
    for query_group in by_query.values():
        for left_index, left in enumerate(query_group):
            for right in query_group[left_index + 1:]:
                answers_differ = canonical_entity_key(EntityRef.from_dict(
                    left["answer_entity"]
                )) != canonical_entity_key(EntityRef.from_dict(right["answer_entity"]))
                if not answers_differ and left["origin"] == right["origin"]:
                    continue
                if left["origin"] != "edit_new" and right["origin"] != "edit_new" \
                        and not answers_differ:
                    continue
                audit = _query_relation_equivalence(left, right, compiler=compiler)
                audit["answers_differ"] = answers_differ
                audit["decision"] = "preserve_distinct_queries"
                if not audit["equivalent"]:
                    audits.append(audit)
                    continue
                edit_arcs = [
                    arc for arc in (left, right) if arc["origin"] == "edit_new"
                ]
                belief_arcs = [
                    arc for arc in (left, right) if arc["origin"] == "llm_probe"
                ]
                if len(edit_arcs) == 2 and answers_differ:
                    for arc in edit_arcs:
                        suppress(
                            arc, "edit_answer_conflict",
                            "equivalent single-answer edit queries disagree",
                        )
                    audit["decision"] = "abstain_conflicting_edits"
                elif edit_arcs and belief_arcs:
                    belief = belief_arcs[0]
                    if answers_differ:
                        suppress(
                            belief, "superseded_by_edit",
                            "equivalent single-answer query has an edited answer",
                        )
                        audit["decision"] = "shadow_old_belief_query"
                    else:
                        suppress(
                            belief, "duplicate_of_edit",
                            "equivalent query and answer already supplied by edit",
                        )
                        audit["decision"] = "prefer_edit_query_provenance"
                elif answers_differ:
                    suppress(
                        left, "answer_conflict",
                        "equivalent single-answer belief queries disagree",
                    )
                    suppress(
                        right, "answer_conflict",
                        "equivalent single-answer belief queries disagree",
                    )
                    audit["decision"] = "abstain_conflicting_beliefs"
                audits.append(audit)
    final = []
    for arc in arcs:
        arc["overlay_reasons"] = sorted(arc["overlay_reasons"])
        if arc["overlay_status"] == "candidate":
            arc["overlay_status"] = "eligible"
            final.append(dict(arc))
    return arcs, final, audits


def build_layered_views(
    graph: LocalKnowledgeGraph,
    *,
    compiler: SemanticCompiler | None = None,
    include_legacy_task_safe: bool = False,
) -> dict[str, Any]:
    """Derive non-destructive fact and traversal views from one crawl case."""
    raw = _raw_fact_records(graph)
    belief = [
        item for item in raw
        if item["belief_status"] in {"supported", "acquisition_supported"}
    ]
    disputed = [item for item in raw if item["belief_status"] == "disputed"]
    belief_usable_edge_ids = {
        edge_id
        for item in belief
        for edge_id in item["candidate_edge_ids"]
    }
    compile_many = getattr(compiler, "compile_many", None)
    # Same-endpoint canonicalization is topologically safe and has its own
    # conservative semantic votes. Do not let the uncalibrated endpoint-role
    # audit block canonicalization or consume a duplicate pre-canonical pass.
    canonical_edges, canonicalization_audits = _canonicalize_edges(
        graph, compiler=compiler
    )
    canonical = [_edge_payload(edge) for edge in canonical_edges]
    canonical_query_edges = [
        edge for edge in canonical_edges
        if edge.origin in {"edit_new", "llm_probe"}
    ]
    canonical_llm_edges = [
        edge for edge in canonical_query_edges if edge.origin == "llm_probe"
    ]
    if callable(compile_many):
        compile_many([
            SemanticCompileRequest(
                detailed_relation=_relation_label(edge.relation),
                subject_type=edge.subject.coarse_type,
                object_type=edge.object.coarse_type,
                perspective=perspective,
                subject_description=_anonymous_entity_description(edge.subject),
                object_description=_anonymous_entity_description(edge.object),
            )
            for edge in canonical_llm_edges
            for perspective in ("literal", "adversarial")
        ])
    canonical_structural_by_edge = {
        edge.edge_id: _compile_consensus(
            compiler, relation=edge.relation, subject=edge.subject, object_=edge.object
        )
        for edge in canonical_llm_edges
    }
    edit_old_shadows_by_edge, edit_old_shadow_audits = _edit_old_shadow_audits(
        graph, canonical_edges, compiler=compiler
    )

    relation_task_assessments: list[dict[str, Any]] = []
    initially_eligible_edges: list[KGEdge] = []
    for edge in canonical_edges:
        assessment = _relation_task_assessment(
            graph,
            edge,
            compiler=compiler,
            belief_usable=edge.edge_id in belief_usable_edge_ids,
            semantic_override=canonical_structural_by_edge.get(edge.edge_id),
            edit_old_shadow_audits=edit_old_shadows_by_edge.get(edge.edge_id, ()),
        )
        relation_task_assessments.append({
            **_edge_payload(edge), "relation_task": assessment,
        })
        if assessment["eligible"]:
            initially_eligible_edges.append(edge)

    # Enforce the crawler's rooted graph contract after the two genuine hard
    # gates.  If a belief-disputed or edit-old bridge is removed, its retained
    # descendants must not survive as a detached island.
    reachable_edge_ids = _root_reachable_edge_ids(initially_eligible_edges)
    orphaned_edge_ids = {
        edge.edge_id for edge in initially_eligible_edges
        if edge.edge_id not in reachable_edge_ids
    }
    if orphaned_edge_ids:
        for item in relation_task_assessments:
            if item["edge_id"] not in orphaned_edge_ids:
                continue
            task = item["relation_task"]
            task["eligible"] = False
            task["reasons"] = [
                *task["reasons"], "orphaned_from_edit_anchor"
            ]
            task["connectivity_gate"] = "pruned_orphan"
    relation_task_edges = [
        edge for edge in initially_eligible_edges
        if edge.edge_id in reachable_edge_ids
    ]
    relation_assessment_by_edge = {
        item["edge_id"]: item["relation_task"]
        for item in relation_task_assessments
    }
    relation_task_graph = [
        {
            **_edge_payload(edge),
            "relation_task": relation_assessment_by_edge[edge.edge_id],
        }
        for edge in relation_task_edges
    ]
    connectivity_arcs = [
        _connectivity_arc(graph, edge, orientation=orientation)
        for edge in relation_task_edges
        for orientation in ("forward", "reverse")
    ]

    # The old entity-filling QA view remains available only as an ablation.
    # It is deliberately excluded from the default path so cardinality cannot
    # remove relation-path facts or consume target-model calls.
    safe_query_arcs: list[dict[str, Any]] = []
    task_safety_assessments: list[dict[str, Any]] = []
    annotated_query_arcs: list[dict[str, Any]] = []
    task_traversals: list[dict[str, Any]] = []
    task_overlay_audits: list[dict[str, Any]] = []
    if include_legacy_task_safe:
        cardinality_many = getattr(compiler, "cardinality_many", None)
        cardinality_requests = [
            CardinalityRequest(
                detailed_relation=_relation_label(edge.relation),
                subject_type=edge.subject.coarse_type,
                object_type=edge.object.coarse_type,
                perspective=perspective,
                focus_direction=focus_direction,
            )
            for edge in canonical_query_edges
            for focus_direction in ("forward", "inverse")
            for perspective in ("direct", "counterexample")
        ]
        if callable(cardinality_many):
            cardinality_many(cardinality_requests)
        cardinality_by_edge = {
            edge.edge_id: _cardinality_consensus(
                compiler,
                relation=edge.relation,
                subject=edge.subject,
                object_=edge.object,
                trusted_inverse_relation=_trusted_case_inverse(graph, edge.relation),
            )
            for edge in canonical_query_edges
        }
        for edge in canonical_edges:
            assessment = _task_safety(
                graph,
                edge,
                compiler=compiler,
                semantic_override=canonical_structural_by_edge.get(edge.edge_id),
                cardinality_override=cardinality_by_edge.get(edge.edge_id),
            )
            item = {**_edge_payload(edge), "task_safety": assessment}
            task_safety_assessments.append(item)
            if assessment["eligible"] and assessment["forward_safe"]:
                safe_query_arcs.append(_query_arc(
                    graph, edge, orientation="forward",
                    relation=_relation_label(edge.relation),
                ))
            if assessment["eligible"] and assessment["reverse_safe"]:
                safe_query_arcs.append(_query_arc(
                    graph, edge, orientation="reverse",
                    relation=assessment["inverse_relation"],
                ))
        annotated_query_arcs, task_traversals, task_overlay_audits = (
            _apply_edit_task_overlay(safe_query_arcs, compiler=compiler)
        )
    final_edge_ids = {item["source_edge_id"] for item in task_traversals}
    statuses_by_edge: dict[str, set[str]] = {}
    for arc in annotated_query_arcs:
        statuses_by_edge.setdefault(arc["source_edge_id"], set()).add(
            arc["overlay_status"]
        )
    task_safe: list[dict[str, Any]] = []
    for item in task_safety_assessments:
        edge_id = item["edge_id"]
        item["task_overlay"] = {
            "eligible": edge_id in final_edge_ids,
            "query_statuses": sorted(statuses_by_edge.get(edge_id, ())),
        }
        if edge_id in final_edge_ids:
            task_safe.append(item)
    offline_removed_edge_ids = {
        audit["removed_edge_id"]
        for audit in canonicalization_audits
        if isinstance(audit.get("removed_edge_id"), str)
    }
    for item in raw:
        related = [
            relation_assessment_by_edge[edge_id]
            for edge_id in item["candidate_edge_ids"]
            if edge_id in relation_assessment_by_edge
        ]
        item["postprocess_prediction"] = {
            "belief_supported": item["belief_status"] == "supported",
            "belief_usable": item["belief_status"] in {
                "supported", "acquisition_supported"
            },
            "canonicalization_applied": any(
                decision["canonicalization_changed"]
                for decision in item["candidate_decisions"]
            ) or bool(set(item["candidate_edge_ids"]) & offline_removed_edge_ids),
            "offline_canonicalization_removed": bool(
                set(item["candidate_edge_ids"]) & offline_removed_edge_ids
            ),
            "relation_task_usable": any(
                decision.get("eligible") is True for decision in related
            ),
            "task_safe": (
                bool(set(item["candidate_edge_ids"]) & final_edge_ids)
                if include_legacy_task_safe else None
            ),
            "structural_statuses": sorted({
                decision.get("semantic_compiler", {}).get("status", "not_run")
                for decision in related
            }),
        }
    return {
        "schema_version": VIEW_SCHEMA_VERSION,
        "case_id": graph.case_id,
        "source_graph_schema_version": graph.schema_version,
        "source_probe_count": graph.probe_count,
        "views": {
            "raw": raw,
            "belief_supported": belief,
            "belief_disputed": disputed,
            "canonical": canonical,
            "relation_task_graph": relation_task_graph,
            "connectivity_arcs": connectivity_arcs,
            "safe_query_arcs": annotated_query_arcs,
            "task_safe": task_safe,
            "task_traversals": task_traversals,
        },
        "canonicalization_audits": canonicalization_audits,
        "edit_old_shadow_audits": edit_old_shadow_audits,
        "connectivity_audit": {
            "policy": "every_retained_component_contains_edit_edge",
            "initially_eligible_edges": len(initially_eligible_edges),
            "retained_edges": len(relation_task_edges),
            "orphaned_edge_ids": sorted(orphaned_edge_ids),
            "invariant_satisfied": not orphaned_edge_ids or all(
                edge.edge_id not in orphaned_edge_ids
                for edge in relation_task_edges
            ),
        },
        "relation_task_assessments": relation_task_assessments,
        "task_overlay_audits": task_overlay_audits,
        "task_safety_assessments": task_safety_assessments,
        "legacy_task_safe_enabled": include_legacy_task_safe,
        "summary": {
            "raw_facts": len(raw),
            "belief_supported_facts": len(belief),
            "belief_disputed_facts": len(disputed),
            "canonical_active_edges": len(canonical),
            "canonical_removed_edges": sum(
                "removed_edge_id" in audit for audit in canonicalization_audits
            ),
            "relation_task_edges": len(relation_task_graph),
            "relation_task_llm_edges": sum(
                item["origin"] == "llm_probe" for item in relation_task_graph
            ),
            "relation_task_components": _edge_component_count(relation_task_edges),
            "orphan_relation_task_edges_pruned": len(orphaned_edge_ids),
            "structural_audit_nonvalid_edges_retained": sum(
                item["origin"] == "llm_probe"
                and item["relation_task"].get("eligible") is True
                and item["relation_task"].get("semantic_compiler", {}).get("status")
                != "valid"
                for item in relation_task_assessments
            ),
            "connectivity_arcs": len(connectivity_arcs),
            "reverse_connectivity_arcs": sum(
                item["orientation"] == "reverse" for item in connectivity_arcs
            ),
            "missing_inverse_surface_arcs": sum(
                item["orientation"] == "reverse" and item["relation"] is None
                for item in connectivity_arcs
            ),
            "rediscovered_edit_old_edges": sum(
                any(
                    audit.get("decision") == "shadow"
                    for audit in item["relation_task"].get(
                        "edit_old_shadow_audits", ()
                    )
                )
                for item in relation_task_assessments
            ),
            "shadowed_edit_old_edges": sum(
                item["relation_task"].get("rediscovered_edit_old") is not None
                for item in relation_task_assessments
            ),
            "edit_old_shadow_candidates": len(edit_old_shadow_audits),
            "edit_old_shadow_errors": sum(
                len(audit.get("errors", ())) for audit in edit_old_shadow_audits
            ),
            "task_safe_edges": len(task_safe),
            "task_safe_llm_edges": sum(
                item["origin"] == "llm_probe" for item in task_safe
            ),
            "safe_query_arcs": len(annotated_query_arcs),
            "task_traversals": len(task_traversals),
            "edit_superseded_traversals": sum(
                item["overlay_status"] in {"superseded_by_edit", "duplicate_of_edit"}
                for item in annotated_query_arcs
            ),
            "answer_conflict_traversals": sum(
                item["overlay_status"] in {"answer_conflict", "edit_answer_conflict"}
                for item in annotated_query_arcs
            ),
            "reverse_task_traversals": sum(
                item["orientation"] == "reverse" for item in task_traversals
            ),
            "semantic_compile_errors": sum(
                len(item["relation_task"].get("semantic_compiler", {}).get("errors", ()))
                for item in relation_task_assessments
            ) + sum(
                len(item["task_safety"].get("cardinality", {}).get("errors", ()))
                for item in task_safety_assessments
            ) + sum(
                len(audit.get("errors", ())) for audit in edit_old_shadow_audits
            ),
        },
    }
