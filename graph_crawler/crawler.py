from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
import re
from typing import Any, Literal, Mapping
import unicodedata

from .errors import KGValidationError
from .dynamic_cove import (
    DynamicCoveBudgetExhausted, DynamicCoveRequest, DynamicCoveResponse, DynamicCoveVerifier, verification_key,
)
from .verification import REPAIR_VERSION
from .probe import (
    COMPLETION_PROMPT_VERSION,
    COVE_PROMPT_VERSION,
    FACT_COVE_PROMPT_VERSION,
    FACT_PROMPT_VERSION,
    ENTITY_PROFILE_PROMPT_VERSION,
    ENTITY_EQUIVALENCE_PROMPT_VERSION,
    RELATION_ALIGNMENT_PROMPT_VERSION,
    RELATION_ROLE_PROMPT_VERSION,
    RELATION_ROLE_CONSISTENCY_PROMPT_VERSION,
    RELATION_GEOMETRY_PROMPT_VERSION,
    RELATION_MULTIPLICITY_PROMPT_VERSION,
    REPLAY_CONFLICT_PROMPT_VERSION,
    RELATION_PROMPT_VERSION,
    EntityProfileRequest,
    EntityProfileResponse,
    EntityEquivalenceRequest,
    EntityEquivalenceResponse,
    ProfileGroundingFact,
    FactProbeRequest,
    FactProbeResponse,
    SupersededAssociation,
    RelationAlignmentCandidate,
    RelationAlignmentRequest,
    RelationAlignmentResponse,
    RelationRoleRequest,
    RelationRoleResponse,
    RelationRoleConsistencyRequest,
    RelationRoleConsistencyResponse,
    RelationGeometryRequest,
    RelationGeometryResponse,
    RelationMultiplicityRequest,
    RelationMultiplicityResponse,
    PairReconciliationRequest,
    PairReconciliationResponse,
    CompletionProbeRequest,
    CompletionProbeResponse,
    ModelBeliefProber,
    RelationProbeRequest,
    RelationProbeResponse,
    TraceCallback,
    render_fact_messages,
)
from .schema import (
    BeliefCandidate,
    CrawlMetadata,
    CrawlSeed,
    Direction,
    EntityRef,
    KGEdge,
    LocalKnowledgeGraph,
    ProbeEvidence,
    RelationRef,
    TruncationReason,
    canonical_entity_key,
    canonical_relation_key,
    edge_refs_equal,
    entity_refs_equal,
    normalize_relation_surface,
    normalize_text,
    relation_surface_label,
    stable_edge_id,
)
from .relations import CANONICAL_MQUAKE_RELATIONS, MQUAKE_CANONICAL_RELATION_VERSION, canonical_mquake_relation

RelationDiscoveryMode = Literal[
    "model_induced", "mquake_schema", "mquake_schema_hybrid",
    "open", "catalog", "hybrid",
]
CompletionSamplingMode = Literal["independent", "prompt_variants"]
RelationAlignmentMode = Literal["off", "deterministic", "llm", "llm_supported"]
CanonicalSchemaMode = Literal["mquake", "edit_relations_only", "none"]
EntityLanguagePolicy = Literal["free", "english"]
EntityProfileMode = Literal["off", "seed", "seed_and_generated"]
EdgeCompactionMode = Literal["off", "heuristic"]


@dataclass(frozen=True)
class _AlignedFact:
    relation: RelationRef
    neighbor: EntityRef
    direction: Direction
    details: dict[str, Any]
    skip_reason: str | None = None


@dataclass(frozen=True)
class _RoleGeometry:
    geometry: str
    same: tuple[RelationGeometryResponse, ...]
    reversed: tuple[RelationGeometryResponse, ...]

    @staticmethod
    def _consensus(items: tuple[RelationGeometryResponse, ...]) -> bool | None:
        if len(items) != 2:
            return None
        if all(item.status == "valid" for item in items):
            return True
        if all(item.status == "invalid" for item in items):
            return False
        return None

    @property
    def same_valid(self) -> bool | None:
        return self._consensus(self.same)

    @property
    def reversed_valid(self) -> bool | None:
        return self._consensus(self.reversed)


@dataclass(frozen=True)
class CrawlConfig:
    max_depth: int = 2
    max_facts_per_entity: int = 16
    max_relations_per_entity: int = 12
    max_entities_per_relation: int = 6
    max_nodes: int = 32
    max_active_edges: int = 64
    max_probe_calls: int = 700
    directions: tuple[Direction, ...] = ("outgoing", "incoming")
    completion_samples: int = 3
    min_candidate_support: int = 2
    completion_prompt_variants: tuple[str, ...] = ("direct", "cloze", "open")
    relation_discovery_mode: RelationDiscoveryMode = "model_induced"
    relation_catalog: tuple[RelationRef, ...] = ()
    relation_discovery_samples: int = 3
    relation_prompt_variants: tuple[str, ...] = ("direct", "facets", "exhaustive")
    completion_sampling_mode: CompletionSamplingMode = "prompt_variants"
    sampling_seed: int = 70
    fact_samples: int = 3
    fact_prompt_variants: tuple[str, ...] = ("direct", "facets", "independent")
    max_fact_neighbors_per_relation: int = 2
    relation_alignment_mode: RelationAlignmentMode = "llm_supported"
    relation_alignment_top_k: int = 8
    relation_alignment_pairwise_k: int = 3
    relation_alignment_min_similarity: float = 0.45
    canonical_schema_mode: CanonicalSchemaMode = "edit_relations_only"
    relation_alignment_votes: int = 2
    low_support_canonical_verification: bool = True
    max_singleton_verifications_per_frontier: int = 4
    entity_language_policy: EntityLanguagePolicy = "english"
    entity_profile_mode: EntityProfileMode = "seed_and_generated"
    edge_compaction_mode: EdgeCompactionMode = "off"
    enforce_functional_edges: bool = False
    pair_reconciliation: bool = True
    pair_reconciliation_votes: int = 2
    defer_semantic_postprocess: bool = True
    superseded_association_filter: bool = True
    # Record role geometry for diagnostics by default.
    role_geometry_mode: str = "audit"

    def __post_init__(self) -> None:
        integer_fields = (
            "max_depth", "max_facts_per_entity", "max_relations_per_entity", "max_entities_per_relation", "max_nodes",
            "max_active_edges", "max_probe_calls", "completion_samples", "min_candidate_support",
            "relation_discovery_samples", "fact_samples", "max_fact_neighbors_per_relation",
            "relation_alignment_top_k",
            "relation_alignment_pairwise_k",
            "max_singleton_verifications_per_frontier",
        )
        for name in integer_fields:
            value = getattr(self, name)
            minimum = 0 if name == "max_depth" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise KGValidationError(f"{name} must be an integer >= {minimum}")
        if not self.directions or len(set(self.directions)) != len(self.directions):
            raise KGValidationError("directions must be non-empty and unique")
        if any(item not in {"outgoing", "incoming"} for item in self.directions):
            raise KGValidationError("invalid crawl direction")
        if self.min_candidate_support > self.fact_samples:
            raise KGValidationError("min_candidate_support cannot exceed acquisition sample count")
        if not self.completion_prompt_variants:
            raise KGValidationError("completion_prompt_variants must be non-empty")
        if (
            self.completion_sampling_mode == "prompt_variants"
            and len(self.completion_prompt_variants) < self.completion_samples
        ):
            raise KGValidationError("not enough completion_prompt_variants for completion_samples")
        normalized_variants = tuple(normalize_text(item) for item in self.completion_prompt_variants)
        if len(set(normalized_variants)) != len(normalized_variants):
            raise KGValidationError("completion prompt variants must be unique")
        object.__setattr__(self, "completion_prompt_variants", normalized_variants)
        mode_aliases = {
            "open": "model_induced",
            "catalog": "mquake_schema",
            "hybrid": "mquake_schema_hybrid",
        }
        normalized_mode = mode_aliases.get(self.relation_discovery_mode, self.relation_discovery_mode)
        if normalized_mode not in {"model_induced", "mquake_schema", "mquake_schema_hybrid"}:
            raise KGValidationError(
                f"unsupported relation_discovery_mode={self.relation_discovery_mode}"
            )
        object.__setattr__(self, "relation_discovery_mode", normalized_mode)
        if any(not isinstance(item, RelationRef) for item in self.relation_catalog):
            raise KGValidationError("relation_catalog must contain RelationRef values")
        if normalized_mode == "model_induced" and self.relation_catalog:
            raise KGValidationError("model_induced relation discovery must not receive a relation catalog")
        if normalized_mode != "model_induced" and not self.relation_catalog:
            raise KGValidationError("MQuAKE schema modes require an explicit relation catalog")
        catalog_keys = [item.label.casefold() for item in self.relation_catalog]
        if len(set(catalog_keys)) != len(catalog_keys):
            raise KGValidationError("relation_catalog labels must be unique")
        if self.completion_sampling_mode not in {"independent", "prompt_variants"}:
            raise KGValidationError(
                f"unsupported completion_sampling_mode={self.completion_sampling_mode}"
            )
        if isinstance(self.sampling_seed, bool) or not isinstance(self.sampling_seed, int) or self.sampling_seed < 0:
            raise KGValidationError("sampling_seed must be a non-negative integer")
        if len(self.relation_prompt_variants) < self.relation_discovery_samples:
            raise KGValidationError("not enough relation_prompt_variants for relation_discovery_samples")
        normalized_relation_variants = tuple(
            normalize_text(item) for item in self.relation_prompt_variants
        )
        if len(set(normalized_relation_variants)) != len(normalized_relation_variants):
            raise KGValidationError("relation prompt variants must be unique")
        object.__setattr__(self, "relation_prompt_variants", normalized_relation_variants)
        if len(self.fact_prompt_variants) < self.fact_samples:
            raise KGValidationError("not enough fact_prompt_variants for fact_samples")
        normalized_fact_variants = tuple(normalize_text(item) for item in self.fact_prompt_variants)
        if len(set(normalized_fact_variants)) != len(normalized_fact_variants):
            raise KGValidationError("fact prompt variants must be unique")
        object.__setattr__(self, "fact_prompt_variants", normalized_fact_variants)
        if normalized_mode != "model_induced":
            raise KGValidationError("fact_first acquisition does not accept benchmark schema conditioning")
        if self.relation_alignment_mode not in {"off", "deterministic", "llm", "llm_supported"}:
            raise KGValidationError(f"unsupported relation_alignment_mode={self.relation_alignment_mode}")
        if self.canonical_schema_mode not in {"mquake", "edit_relations_only", "none"}:
            raise KGValidationError("canonical_schema_mode must be mquake, edit_relations_only, or none")
        if self.relation_alignment_votes not in {1, 2}:
            raise KGValidationError("relation_alignment_votes must be 1 or 2")
        if (
            isinstance(self.relation_alignment_min_similarity, bool)
            or not isinstance(self.relation_alignment_min_similarity, (int, float))
            or not 0 <= float(self.relation_alignment_min_similarity) <= 1
        ):
            raise KGValidationError("relation_alignment_min_similarity must be between 0 and 1")
        object.__setattr__(
            self,
            "relation_alignment_min_similarity",
            float(self.relation_alignment_min_similarity),
        )
        if not isinstance(self.low_support_canonical_verification, bool):
            raise KGValidationError("low_support_canonical_verification must be a boolean")
        if self.entity_language_policy not in {"free", "english"}:
            raise KGValidationError("entity_language_policy must be free or english")
        if self.entity_profile_mode not in {"off", "seed", "seed_and_generated"}:
            raise KGValidationError("entity_profile_mode must be off, seed, or seed_and_generated")
        if self.edge_compaction_mode not in {"off", "heuristic"}:
            raise KGValidationError("edge_compaction_mode must be off or heuristic")
        if not isinstance(self.enforce_functional_edges, bool):
            raise KGValidationError("enforce_functional_edges must be a boolean")
        if not isinstance(self.pair_reconciliation, bool):
            raise KGValidationError("pair_reconciliation must be a boolean")
        if self.pair_reconciliation_votes not in {1, 2}:
            raise KGValidationError("pair_reconciliation_votes must be 1 or 2")
        if not isinstance(self.defer_semantic_postprocess, bool):
            raise KGValidationError("defer_semantic_postprocess must be a boolean")
        if not isinstance(self.superseded_association_filter, bool):
            raise KGValidationError("superseded_association_filter must be a boolean")
        if self.role_geometry_mode not in {"off", "audit", "authoritative"}:
            raise KGValidationError("role_geometry_mode must be off, audit, or authoritative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquisition_mode": "fact_first",
            "max_depth": self.max_depth,
            "max_facts_per_entity": self.max_facts_per_entity,
            "max_relations_per_entity": self.max_relations_per_entity,
            "max_entities_per_relation": self.max_entities_per_relation,
            "max_nodes": self.max_nodes,
            "max_active_edges": self.max_active_edges,
            "max_probe_calls": self.max_probe_calls,
            "directions": list(self.directions),
            "completion_samples": self.completion_samples,
            "min_candidate_support": self.min_candidate_support,
            "completion_prompt_variants": list(self.completion_prompt_variants),
            "cove_mode": "off",
            "verification_mode": "supplement_cove_v4",
            "dynamic_cove_prompt_version": REPAIR_VERSION,
            "verification_policy": "supported_only",
            "fact_cove_max_answers": 4,
            "relation_discovery_mode": self.relation_discovery_mode,
            "relation_catalog": [item.to_dict() for item in self.relation_catalog],
            "schema_conditioning": (
                "none" if self.relation_discovery_mode == "model_induced" else "mquake_relation_catalog"
            ),
            "relation_discovery_samples": self.relation_discovery_samples,
            "relation_prompt_variants": list(self.relation_prompt_variants),
            "completion_sampling_mode": self.completion_sampling_mode,
            "sampling_seed": self.sampling_seed,
            "fact_samples": self.fact_samples,
            "fact_prompt_variants": list(self.fact_prompt_variants),
            "max_fact_neighbors_per_relation": self.max_fact_neighbors_per_relation,
            "relation_alignment_mode": self.relation_alignment_mode,
            "relation_alignment_top_k": self.relation_alignment_top_k,
            "relation_alignment_pairwise_k": self.relation_alignment_pairwise_k,
            "relation_alignment_min_similarity": self.relation_alignment_min_similarity,
            "canonical_schema_mode": self.canonical_schema_mode,
            "relation_alignment_votes": self.relation_alignment_votes,
            "relation_alignment_mapping_version": MQUAKE_CANONICAL_RELATION_VERSION,
            "low_support_canonical_verification": self.low_support_canonical_verification,
            "max_singleton_verifications_per_frontier": self.max_singleton_verifications_per_frontier,
            "entity_language_policy": self.entity_language_policy,
            "entity_profile_mode": self.entity_profile_mode,
            "edge_compaction_mode": self.edge_compaction_mode,
            "enforce_functional_edges": self.enforce_functional_edges,
            "pair_reconciliation": self.pair_reconciliation,
            "pair_reconciliation_votes": self.pair_reconciliation_votes,
            "defer_semantic_postprocess": self.defer_semantic_postprocess,
            "superseded_association_filter": self.superseded_association_filter,
            "role_geometry_mode": self.role_geometry_mode,
        }

    def completion_variant(self, sample_index: int) -> str:
        if self.completion_sampling_mode == "independent":
            return self.completion_prompt_variants[0]
        return self.completion_prompt_variants[sample_index]


class LocalKGCrawler:
    def __init__(
        self,
        *,
        prober: ModelBeliefProber,
        config: CrawlConfig,
        trace_callback: TraceCallback | None = None,
    ) -> None:
        self.prober = prober
        self.config = config
        self.trace_callback = trace_callback

    def crawl(self, seed: CrawlSeed) -> LocalKnowledgeGraph:
        if not callable(
            getattr(self.prober, "dynamic_cove", None)
        ):
            raise KGValidationError("dynamic_cove requires a backend with dynamic_cove support")
        seed = self._enrich_seed(seed)
        probe_count = 0
        request_sequence = 0
        candidate_sequence = 0
        dynamic_discovery: dict[str, Any] = {}
        supplement_result_cache: dict[tuple[str, str, str], Any] = {}

        def next_request_id(kind: str) -> str:
            nonlocal request_sequence
            request_sequence += 1
            return f"{seed.case_id}:{kind}:{request_sequence:06d}"

        def next_candidate_suffix() -> str:
            nonlocal candidate_sequence
            candidate_sequence += 1
            return f"{candidate_sequence:06d}"

        entity_profile_cache: dict[str, EntityRef] = {}
        profile_request_start = request_sequence
        seed = self._profile_seed_entities(seed, next_request_id, entity_profile_cache)
        trusted_seed_profiles = {
            canonical_entity_key(entity): entity
            for edit in seed.edits
            for entity in (edit.subject, edit.old_object, edit.new_object)
        }
        # An unresolved/degraded profile is still a model call and must count
        # against the probe budget and reported cost.
        probe_count += request_sequence - profile_request_start

        edges: list[KGEdge] = []
        evidence: list[ProbeEvidence] = []
        candidates_artifact: list[BeliefCandidate] = []
        input_entities: list[EntityRef] = []
        input_relations: list[RelationRef] = list(self.config.relation_catalog)
        for edit in seed.edits:
            input_entities.extend((edit.subject, edit.old_object, edit.new_object))
            input_relations.append(edit.relation)
            edges.append(
                KGEdge(
                    edge_id=f"{edit.edit_id}:new",
                    subject=edit.subject,
                    relation=edit.relation,
                    object=edit.new_object,
                    status="active",
                    origin="edit_new",
                    depth=0,
                )
            )
            edges.append(
                KGEdge(
                    edge_id=f"{edit.edit_id}:old",
                    subject=edit.subject,
                    relation=edit.relation,
                    object=edit.old_object,
                    status="superseded",
                    origin="edit_old",
                    depth=0,
                )
            )

        relation_alignment_candidates = self._relation_alignment_candidates(
            seed, self.config.canonical_schema_mode
        )
        relation_alignment_cache: dict[
            tuple[str, str, str, str], tuple[RelationAlignmentResponse, dict[str, Any]]
        ] = {}
        relation_role_cache: dict[str, tuple[RelationRoleResponse, ...]] = {}
        relation_role_consistency_cache: dict[
            tuple[str, str, str], dict[str, Any]
        ] = {}
        relation_geometry_cache: dict[tuple[str, ...], RelationGeometryResponse] = {}
        entity_equivalence_cache: dict[
            tuple[str, str, str], EntityEquivalenceResponse
        ] = {}
        # Semantic decisions are deliberately case-local. Running this case
        # alone or inside a differently sharded batch must not change it.
        relation_multiplicity_cache: dict[
            tuple[str, str], tuple[str, str, str, dict[str, Any]]
        ] = {}
        nodes = self._node_keys(edges)
        truncated = False
        truncation_reason: TruncationReason | None = None
        if len(nodes) > self.config.max_nodes:
            truncated, truncation_reason = True, "max_nodes"
        elif sum(edge.status == "active" for edge in edges) > self.config.max_active_edges:
            truncated, truncation_reason = True, "max_active_edges"

        queue: deque[tuple[EntityRef, Direction, int]] = deque()
        queued: set[tuple[str, Direction, int]] = set()
        for edit in seed.edits:
            for entity in (edit.subject, edit.new_object):
                for direction in self.config.directions:
                    item = (canonical_entity_key(entity), direction, 0)
                    if item not in queued:
                        queue.append((entity, direction, 0))
                        queued.add(item)

        def superseded_associations_for(frontier: EntityRef) -> tuple[SupersededAssociation, ...]:
            """Return only old associations whose endpoints contain this frontier.

            The payload intentionally omits every edit-new object.  It filters
            acquisition around an old edge without asking the model to infer
            consequences of the replacement.
            """

            if not self.config.superseded_association_filter:
                return ()
            return tuple(
                SupersededAssociation(edit.subject, edit.relation, edit.old_object)
                for edit in seed.edits
                if entity_refs_equal(frontier, edit.subject)
                or entity_refs_equal(frontier, edit.old_object)
            )

        def entity_equivalence_match(
            target: EntityRef,
            answers: tuple[EntityRef, ...],
            slot: str,
        ) -> tuple[bool, list[dict[str, Any]], tuple[str, ...]]:
            nonlocal probe_count
            check = getattr(self.prober, "check_entity_equivalence", None)
            if not callable(check):
                return False, [], ()
            audit: list[dict[str, Any]] = []
            request_ids: list[str] = []
            ranked = sorted(
                (
                    answer for answer in answers
                    if self._entity_surfaces_near(target, answer)
                ),
                key=lambda answer: self._entity_surface_similarity(target, answer),
                reverse=True,
            )
            # One narrowly gated comparison per slot bounds both cost and the
            # risk of searching until some answer is accepted.
            for answer in ranked[:1]:
                key = (
                    self._entity_surface(target.label),
                    self._entity_surface(answer.label),
                    normalize_text(target.coarse_type or "unknown").casefold(),
                )
                response = entity_equivalence_cache.get(key)
                if response is None:
                    if probe_count + 1 > self.config.max_probe_calls:
                        break
                    request = EntityEquivalenceRequest(
                        request_id=next_request_id("entity-equivalence"),
                        case_id=seed.case_id,
                        target_label=target.label,
                        answer_label=answer.label,
                        target_coarse_type=target.coarse_type,
                        prompt_variant=f"fact_cove_{slot}_entity_equivalence",
                        sampling_seed=self.config.sampling_seed + request_sequence,
                    )
                    response = check(request)
                    probe_count += 1
                    if not isinstance(response, EntityEquivalenceResponse):
                        raise KGValidationError(
                            f"case_id={seed.case_id}: invalid entity equivalence response type"
                        )
                    self._validate_response_id(
                        request.request_id, response.request_id, seed.case_id
                    )
                    entity_equivalence_cache[key] = response
                request_ids.append(response.request_id)
                audit.append({
                    "target": target.to_dict(),
                    "answer": answer.to_dict(),
                    "status": response.status,
                    "reason": response.reason,
                    "request_id": response.request_id,
                    "prompt_version": response.prompt_version,
                })
                return response.status == "same", audit, tuple(request_ids)
            return False, audit, tuple(request_ids)

        def align_fact(
            fact_request: FactProbeRequest,
            fact: Any,
            *,
            allow_llm_alignment: bool,
        ) -> _AlignedFact:
            nonlocal probe_count, truncated, truncation_reason, relation_alignment_candidates
            raw_subject, raw_object = (
                (fact.subject, fact.object)
                if getattr(fact, "has_explicit_slots", False)
                else (
                    (fact_request.frontier, fact.neighbor)
                    if fact_request.direction == "outgoing"
                    else (fact.neighbor, fact_request.frontier)
                )
            )
            source_direction = fact_request.direction
            requested_direction_mismatch = False
            if getattr(fact, "has_explicit_slots", False):
                subject_is_anchor = self._entity_refs_match(raw_subject, fact_request.frontier)
                object_is_anchor = self._entity_refs_match(raw_object, fact_request.frontier)
                if subject_is_anchor and object_is_anchor:
                    details = {
                        "status": "structural_conflict",
                        "source": "self_loop",
                        "skip_reason": "structural_conflict:self_loop",
                        "requested_direction": fact_request.direction,
                        "original_subject": raw_subject.to_dict(),
                        "original_object": raw_object.to_dict(),
                    }
                    return _AlignedFact(
                        fact.relation,
                        fact.neighbor,
                        fact_request.direction,
                        details,
                        skip_reason="structural_conflict:self_loop",
                    )
                if not subject_is_anchor and not object_is_anchor:
                    details = {
                        "status": "structural_conflict",
                        "source": "anchor_absent",
                        "skip_reason": "structural_conflict:anchor_absent",
                        "requested_direction": fact_request.direction,
                        "original_subject": raw_subject.to_dict(),
                        "original_object": raw_object.to_dict(),
                        "expected_anchor": fact_request.frontier.to_dict(),
                    }
                    return _AlignedFact(
                        fact.relation,
                        fact.neighbor,
                        fact_request.direction,
                        details,
                        skip_reason="structural_conflict:anchor_absent",
                    )
                source_direction = getattr(fact, "anchor_direction", None) or (
                    "outgoing" if subject_is_anchor else "incoming"
                )
                requested_direction_mismatch = source_direction != fact_request.direction
            cleaned_relation, detailed_relation, relation_cleanup, skip_reason = self._clean_fact_relation(
                fact.relation,
                raw_subject,
                raw_object,
            )
            base_details: dict[str, Any] = {
                "alignment_mode": self.config.relation_alignment_mode,
                "requested_direction": fact_request.direction,
                "original_direction": source_direction,
                "requested_direction_mismatch": requested_direction_mismatch,
                "original_subject": raw_subject.to_dict(),
                "original_object": raw_object.to_dict(),
                "original_raw_relation": fact.relation.label,
                "original_detailed_relation": fact.relation.detailed_label,
                "cleaned_detailed_relation": detailed_relation,
                "relation_cleanup": relation_cleanup,
            }
            if skip_reason is not None:
                base_details.update(
                    {
                        "status": "no_match",
                        "direction": "none",
                        "source": skip_reason,
                        "effective_direction": source_direction,
                    }
                )
                return _AlignedFact(
                    cleaned_relation,
                    fact.neighbor,
                    source_direction,
                    base_details,
                    skip_reason=skip_reason,
                )

            if self.config.defer_semantic_postprocess:
                # Preserve the model-emitted directed triple and its cleaned
                # detailed predicate.  Relation roles, canonical identity,
                # endpoint swaps, and multiplicity belong to the replayable
                # offline layer in this mode.
                base_details.update({
                    "status": "deferred",
                    "identity_status": "deferred",
                    "direction": "none",
                    "source": "offline_semantic_postprocess",
                    "effective_direction": source_direction,
                    "final_anonymous_geometry": None,
                    "source_geometry_authoritative": False,
                })
                return _AlignedFact(
                    cleaned_relation, fact.neighbor, source_direction, base_details
                )

            def relation_roles(
                relation_label: str, inverse_label: str | None = None
            ) -> tuple[RelationRoleResponse, ...]:
                nonlocal probe_count, truncated, truncation_reason
                induce = getattr(self.prober, "induce_relation_roles", None)
                if not callable(induce):
                    return ()
                # Forward role induction is intentionally independent of any
                # proposed inverse wording. The optional argument remains only
                # for call-site compatibility and is not a semantic cache key.
                key = normalize_relation_surface(relation_label)
                if key in relation_role_cache:
                    return relation_role_cache[key]
                results: list[RelationRoleResponse] = []
                for vote_index, perspective in enumerate(("semantic", "cloze")):
                    if probe_count + 1 > self.config.max_probe_calls:
                        truncated, truncation_reason = True, "max_probe_calls"
                        break
                    request = RelationRoleRequest(
                        request_id=next_request_id("relation-role"),
                        case_id=seed.case_id,
                        relation=relation_label,
                        inverse_relation=None,
                        perspective=perspective,
                        prompt_variant=f"relation_role_{perspective}_vote_{vote_index + 1}",
                        sampling_seed=self.config.sampling_seed + request_sequence + vote_index,
                    )
                    result = induce(request)
                    probe_count += 1
                    if not isinstance(result, RelationRoleResponse):
                        raise KGValidationError(
                            f"case_id={seed.case_id}: invalid relation role response type"
                        )
                    self._validate_response_id(request.request_id, result.request_id, seed.case_id)
                    results.append(result)
                relation_role_cache[key] = tuple(results)
                return tuple(results)

            def relation_role_consistency(
                relation_label: str,
                role_votes: tuple[RelationRoleResponse, ...],
            ) -> dict[str, Any]:
                nonlocal probe_count, truncated, truncation_reason
                if len(role_votes) != 2 or any(vote.status != "valid" for vote in role_votes):
                    return {
                        "status": "untrusted", "trusted": False,
                        "forward_trusted": False, "inverse_trusted": False, "votes": [],
                        "reason": "two valid independent role inductions are required",
                    }
                def schema_dict(role: RelationRoleResponse) -> dict[str, str]:
                    values = {
                        "forward_template": role.forward_template,
                        "subject_role": role.subject_role,
                        "object_role": role.object_role,
                    }
                    return {
                        key: normalize_text(value) if isinstance(value, str) and value.strip() else ""
                        for key, value in values.items()
                    }
                schema_a, schema_b = (schema_dict(role) for role in role_votes)
                forward_fields = (
                    "forward_template", "subject_role", "object_role",
                )
                if not all(schema[name] for schema in (schema_a, schema_b) for name in forward_fields):
                    return {
                        "status": "untrusted", "trusted": False,
                        "forward_trusted": False, "inverse_trusted": False, "votes": [],
                        "reason": "independent forward role inductions were incomplete",
                    }
                key = (
                    normalize_relation_surface(relation_label),
                    repr(sorted(schema_a.items())),
                    repr(sorted(schema_b.items())),
                )
                cached = relation_role_consistency_cache.get(key)
                if cached is not None:
                    return cached
                check = getattr(self.prober, "check_relation_role_consistency", None)
                if not callable(check):
                    result = {
                        "status": "untrusted", "trusted": False,
                        "forward_trusted": False, "inverse_trusted": False, "votes": [],
                        "reason": "backend does not implement independent role-schema consistency",
                    }
                    relation_role_consistency_cache[key] = result
                    return result
                votes: list[RelationRoleConsistencyResponse] = []
                perspectives = ["forward"]
                for vote_index, perspective in enumerate(perspectives):
                    if probe_count + 1 > self.config.max_probe_calls:
                        truncated, truncation_reason = True, "max_probe_calls"
                        break
                    request = RelationRoleConsistencyRequest(
                        request_id=next_request_id("relation-role-check"),
                        case_id=seed.case_id,
                        relation=relation_label,
                        schema_a=schema_a,
                        schema_b=schema_b,
                        perspective=perspective,
                        prompt_variant=f"role_schema_{perspective}_vote_{vote_index + 1}",
                        sampling_seed=self.config.sampling_seed + request_sequence + vote_index,
                    )
                    response = check(request)
                    probe_count += 1
                    if not isinstance(response, RelationRoleConsistencyResponse):
                        raise KGValidationError(
                            f"case_id={seed.case_id}: invalid relation role consistency response type"
                        )
                    self._validate_response_id(request.request_id, response.request_id, seed.case_id)
                    votes.append(response)
                vote_by_perspective = dict(zip(perspectives, votes))
                forward_trusted = (
                    vote_by_perspective.get("forward") is not None
                    and vote_by_perspective["forward"].status == "consistent"
                )
                inverse_trusted = False
                trusted = False
                status = (
                    "inconsistent" if any(vote.status == "inconsistent" for vote in votes)
                    else "forward_trusted" if forward_trusted
                    else "untrusted"
                )
                result = {
                    "status": status,
                    "trusted": trusted,
                    "forward_trusted": forward_trusted,
                    "inverse_trusted": inverse_trusted,
                    "reason": (
                        "forward template passed; inverse schema is unavailable or untrusted"
                        if forward_trusted else
                        "forward role schema did not pass its independent check"
                    ),
                    "votes": [
                        {
                            "perspective": perspective,
                            "status": vote.status, "reason": vote.reason,
                            "request_id": vote.request_id, "prompt_version": vote.prompt_version,
                        }
                        for perspective, vote in zip(perspectives, votes)
                    ],
                    "induction_request_ids": [vote.request_id for vote in role_votes],
                }
                relation_role_consistency_cache[key] = result
                return result

            def role_geometry(
                relation_label: str,
                inverse_label: str | None,
                directed_template: str | None = None,
                subject_role: str | None = None,
                object_role: str | None = None,
            ) -> _RoleGeometry | None:
                nonlocal probe_count, truncated, truncation_reason
                check = getattr(self.prober, "check_relation_geometry", None)
                if (
                    self.config.role_geometry_mode == "off"
                    or not callable(check)
                    or not normalize_relation_surface(relation_label)
                ):
                    return None
                results: dict[str, list[RelationGeometryResponse]] = {
                    "same": [], "reversed": [],
                }
                for orientation in ("same", "reversed"):
                    for vote_index in range(2):
                        key = (
                            normalize_relation_surface(relation_label),
                            normalize_relation_surface(inverse_label) if inverse_label else "",
                            (
                                normalize_text(directed_template).casefold()
                                if directed_template else ""
                            ),
                            normalize_text(subject_role).casefold() if subject_role else "",
                            normalize_text(object_role).casefold() if object_role else "",
                            normalize_text(raw_subject.coarse_type or "unknown").casefold(),
                            normalize_text(raw_object.coarse_type or "unknown").casefold(),
                            orientation,
                            vote_index,
                        )
                        cached = relation_geometry_cache.get(key)
                        if cached is not None:
                            results[orientation].append(cached)
                            continue
                        if probe_count + 1 > self.config.max_probe_calls:
                            truncated, truncation_reason = True, "max_probe_calls"
                            continue
                        request = RelationGeometryRequest(
                            request_id=next_request_id("relation-slot"),
                            case_id=seed.case_id,
                            frontier=fact_request.frontier,
                            direction=source_direction,
                            depth=fact_request.depth,
                            subject=raw_subject,
                            object=raw_object,
                            canonical_relation=relation_label,
                            inverse_relation=inverse_label or f"inverse direction of {relation_label}",
                            canonical_subject_role=(
                                subject_role or "independently inferred from literal predicate"
                            ),
                            canonical_object_role=(
                                object_role or "independently inferred from literal predicate"
                            ),
                            canonical_subject_type_constraint="independently inferred",
                            canonical_object_type_constraint="independently inferred",
                            directed_template=directed_template,
                            orientation=orientation,
                            prompt_variant=f"directed_slot_{orientation}_vote_{vote_index + 1}",
                            sampling_seed=self.config.sampling_seed + request_sequence + vote_index,
                        )
                        result = check(request)
                        probe_count += 1
                        if not isinstance(result, RelationGeometryResponse):
                            raise KGValidationError(
                                f"case_id={seed.case_id}: invalid slot compatibility response type"
                            )
                        self._validate_response_id(request.request_id, result.request_id, seed.case_id)
                        oriented_subject, oriented_object = (
                            (raw_subject, raw_object)
                            if orientation == "same" else (raw_object, raw_subject)
                        )
                        subject_type_unknown = self._coarse_type_is_unresolved(
                            oriented_subject.coarse_type
                        )
                        object_type_unknown = self._coarse_type_is_unresolved(
                            oriented_object.coarse_type
                        )
                        if subject_type_unknown or object_type_unknown:
                            subject_slot = (
                                None if subject_type_unknown else result.subject_slot_valid
                            )
                            object_slot = None if object_type_unknown else result.object_slot_valid
                            status = (
                                "invalid"
                                if subject_slot is False or object_slot is False else "unclear"
                            )
                            result = replace(
                                result,
                                subject_slot_valid=subject_slot,
                                object_slot_valid=object_slot,
                                status=status,
                                reason=(
                                    f"{result.reason}; unresolved anonymous coarse types are "
                                    "non-negative evidence"
                                ),
                            )
                        relation_geometry_cache[key] = result
                        results[orientation].append(result)
                same = tuple(results["same"])
                reversed_ = tuple(results["reversed"])
                if not same and not reversed_:
                    return None
                same_consensus = _RoleGeometry._consensus(same)
                reversed_consensus = _RoleGeometry._consensus(reversed_)
                geometry = (
                    "same" if same_consensus is True and reversed_consensus is False
                    else "reversed" if same_consensus is False and reversed_consensus is True
                    else "neither" if same_consensus is False and reversed_consensus is False
                    else "ambiguous"
                )
                return _RoleGeometry(geometry, same, reversed_)

            # Two entity-free inductions first establish a complete A/B
            # proposition. Anonymous geometry may become a hard guard only
            # when the independent template audit trusts that proposition.
            source_role_votes = relation_roles(detailed_relation) if detailed_relation else ()
            source_roles = source_role_votes[0] if source_role_votes else None
            source_role_consistency = relation_role_consistency(
                detailed_relation, source_role_votes
            ) if detailed_relation else {"status": "untrusted", "trusted": False, "votes": []}
            source_template_trusted = bool(
                self.config.role_geometry_mode == "authoritative"
                and
                source_roles is not None
                and source_roles.status == "valid"
                and source_roles.forward_template
                and source_role_consistency.get("forward_trusted") is True
            )
            source_geometry = (
                role_geometry(
                    detailed_relation,
                    (
                        source_roles.inverse_relation
                        if source_roles and source_roles.inverse_relation else None
                    ),
                    source_roles.forward_template if source_template_trusted else None,
                    source_roles.subject_role if source_template_trusted else None,
                    source_roles.object_role if source_template_trusted else None,
                )
                if detailed_relation else None
            )
            base_details["source_role_schema"] = self._relation_role_details(source_roles)
            base_details["source_role_induction_votes"] = [
                self._relation_role_details(vote) for vote in source_role_votes
            ]
            base_details["source_role_consistency"] = source_role_consistency
            base_details["source_role_geometry"] = self._relation_geometry_details(source_geometry)
            base_details["source_geometry_authoritative"] = source_template_trusted
            if (
                source_template_trusted
                and source_geometry is not None
                and source_geometry.geometry == "neither"
            ):
                base_details.update({
                    "status": "invalid",
                    "identity_status": "invalid_role_geometry",
                    "direction": "none",
                    "source": "source_role_geometry",
                    "effective_direction": source_direction,
                    "skip_reason": "structural_conflict:source_role_geometry",
                })
                return _AlignedFact(
                    cleaned_relation, fact.neighbor, source_direction, base_details,
                    skip_reason="structural_conflict:source_role_geometry",
                )
            if (
                source_template_trusted
                and source_geometry is not None
                and source_geometry.geometry == "reversed"
            ):
                source_surface = normalize_relation_surface(detailed_relation)
                frozen_schema_match = any(
                    source_surface in {
                        normalize_relation_surface(item.canonical_relation),
                        normalize_relation_surface(item.inverse_relation),
                    }
                    for item in relation_alignment_candidates
                )
                if frozen_schema_match:
                    raw_subject, raw_object = raw_object, raw_subject
                    source_direction = (
                        "incoming" if source_direction == "outgoing" else "outgoing"
                    )
                    base_details.update({
                        "corrected_subject": raw_subject.to_dict(),
                        "corrected_object": raw_object.to_dict(),
                        "corrected_direction": source_direction,
                        "requested_direction_mismatch": (
                            source_direction != fact_request.direction
                        ),
                        "source_geometry_repair": {
                            "action": "swapped_endpoints_frozen_schema",
                            "schema_status": source_role_consistency.get("status"),
                            "relation_phrase_preserved": detailed_relation,
                        },
                    })
                else:
                    # A unique reversed reading proves that the emitted open
                    # triple does not literally read from its stated subject to
                    # object. Without a frozen inverse identity we reject it
                    # instead of inventing a rewritten fact.
                    base_details["source_geometry_repair"] = {
                        "action": "rejected_reversed_open_predicate",
                        "schema_status": source_role_consistency.get("status"),
                        "relation_phrase_preserved": detailed_relation,
                        "reason": "open-relation geometry has no endpoint rewrite authority",
                    }
                    base_details.update({
                        "status": "invalid",
                        "identity_status": "invalid_role_direction",
                        "direction": "none",
                        "source": "source_role_geometry",
                        "effective_direction": source_direction,
                        "skip_reason": "structural_conflict:source_role_geometry",
                    })
                    return _AlignedFact(
                        cleaned_relation, fact.neighbor, source_direction, base_details,
                        skip_reason="structural_conflict:source_role_geometry",
                    )
            if self.config.relation_alignment_mode == "off" or detailed_relation is None:
                reason = "alignment_off" if self.config.relation_alignment_mode == "off" else "missing_detailed_relation"
                base_details.update(
                    {
                        "status": "no_match",
                        "direction": "none",
                        "source": reason,
                        "effective_direction": source_direction,
                    }
                )
                return _AlignedFact(cleaned_relation, fact.neighbor, source_direction, base_details)

            deterministic = self._deterministic_relation_alignment(
                detailed_relation,
                relation_alignment_candidates,
                allow_aliases=self.config.relation_alignment_mode == "deterministic",
            )
            response: RelationAlignmentResponse | None = deterministic
            source = "deterministic" if deterministic.status == "mapped" else "no_match"
            if (
                deterministic.status != "mapped"
                and self.config.relation_alignment_mode in {"llm", "llm_supported"}
                and relation_alignment_candidates
            ):
                top_candidates, best_similarity = self._top_relation_alignment_candidates(
                    detailed_relation,
                    relation_alignment_candidates,
                    limit=self.config.relation_alignment_top_k,
                )
                if self.config.relation_alignment_mode == "llm_supported" and not allow_llm_alignment:
                    response = RelationAlignmentResponse(
                        request_id=fact_request.request_id,
                        status="no_match",
                        canonical_relation=None,
                        direction=None,
                        reason="LLM relation alignment skipped until the neighbor is supported across prompt samples",
                        raw_text="",
                        backend_type="local",
                        model_name="local",
                    )
                    source = "llm_skipped_low_support"
                else:
                    # The candidate universe is frozen for the whole case. We
                    # retrieve a few candidates, then compare them one at a
                    # time. A sparse edit-only schema must never become a
                    # forced-choice nearest-relation classifier.
                    top_candidates = top_candidates[: self.config.relation_alignment_pairwise_k]
                    cache_key = (
                        normalize_relation_surface(detailed_relation),
                        normalize_text(raw_subject.coarse_type or "unknown").casefold(),
                        normalize_text(raw_object.coarse_type or "unknown").casefold(),
                        source_direction,
                    )
                    cached = relation_alignment_cache.get(cache_key)
                    if cached is not None:
                        response, consensus_details = cached
                        base_details["alignment_consensus"] = consensus_details
                        source = "llm_cache"
                    elif (
                        probe_count
                        + self.config.relation_alignment_votes * len(top_candidates)
                        > self.config.max_probe_calls
                    ):
                        truncated, truncation_reason = True, "max_probe_calls"
                        response = RelationAlignmentResponse(
                            request_id=fact_request.request_id,
                            status="no_match",
                            canonical_relation=None,
                            direction=None,
                            reason="relation alignment skipped because max_probe_calls was exhausted",
                            raw_text="",
                            backend_type="local",
                            model_name="local",
                        )
                        source = "budget_exhausted"
                    else:
                        comparisons: list[dict[str, Any]] = []
                        mapped_responses: list[RelationAlignmentResponse] = []
                        new_relation_responses: list[RelationAlignmentResponse] = []
                        invalid_responses: list[RelationAlignmentResponse] = []
                        ambiguous_responses: list[RelationAlignmentResponse] = []
                        for candidate_index, candidate in enumerate(top_candidates):
                            # Role induction and materialized geometry are extra calls compared
                            # with the legacy alignment path.  Never begin a vote group unless
                            # all of its votes still fit; optional role/geometry calls retain
                            # their own one-call guards.
                            if (
                                probe_count + self.config.relation_alignment_votes
                                > self.config.max_probe_calls
                            ):
                                truncated, truncation_reason = True, "max_probe_calls"
                                break
                            candidate_role_votes = (
                                relation_roles(candidate.canonical_relation, candidate.inverse_relation)
                                if probe_count + 2 + self.config.relation_alignment_votes
                                <= self.config.max_probe_calls
                                else ()
                            )
                            candidate_roles = (
                                candidate_role_votes[0] if candidate_role_votes else None
                            )
                            candidate_role_consistency = relation_role_consistency(
                                candidate.canonical_relation, candidate_role_votes
                            )
                            if (
                                probe_count + self.config.relation_alignment_votes
                                > self.config.max_probe_calls
                            ):
                                truncated, truncation_reason = True, "max_probe_calls"
                                break
                            votes: list[RelationAlignmentResponse] = []
                            implication_modes: list[str] = []
                            for vote_index in range(self.config.relation_alignment_votes):
                                implication_mode = (
                                    "symmetric_equivalence"
                                    if self.config.relation_alignment_votes == 1
                                    else "source_to_candidate"
                                    if vote_index % 2 == 0 else "candidate_to_source"
                                )
                                alignment_request = RelationAlignmentRequest(
                                    request_id=next_request_id("relation-align"),
                                    case_id=seed.case_id,
                                    frontier=fact_request.frontier,
                                    direction=source_direction,
                                    depth=fact_request.depth,
                                    subject=raw_subject,
                                    detailed_relation=detailed_relation,
                                    object=raw_object,
                                    candidate_relations=(candidate,),
                                    source_subject_role=(
                                        source_roles.subject_role
                                        if source_roles and source_role_consistency.get("forward_trusted") else None
                                    ),
                                    source_object_role=(
                                        source_roles.object_role
                                        if source_roles and source_role_consistency.get("forward_trusted") else None
                                    ),
                                    candidate_subject_role=(
                                        candidate_roles.subject_role
                                        if candidate_roles and candidate_role_consistency.get("forward_trusted") else None
                                    ),
                                    candidate_object_role=(
                                        candidate_roles.object_role
                                        if candidate_roles and candidate_role_consistency.get("forward_trusted") else None
                                    ),
                                    prompt_variant=(
                                        f"pairwise_candidate_{candidate_index + 1}_"
                                        f"{implication_mode}_vote_{vote_index + 1}"
                                    ),
                                    guidance_mode=fact_request.guidance_mode,
                                    guidance_questions=fact_request.guidance_questions,
                                    sampling_seed=self.config.sampling_seed + request_sequence + vote_index,
                                )
                                vote = self.prober.align_relation(alignment_request)
                                probe_count += 1
                                if not isinstance(vote, RelationAlignmentResponse):
                                    raise KGValidationError(
                                        f"case_id={seed.case_id}: invalid relation alignment response type"
                                    )
                                self._validate_response_id(
                                    alignment_request.request_id, vote.request_id, seed.case_id
                                )
                                votes.append(vote)
                                implication_modes.append(implication_mode)
                            pair_response, pair_details = self._relation_alignment_consensus(
                                votes,
                                fallback_request_id=fact_request.request_id,
                                source_relation=detailed_relation,
                                implication_modes=(
                                    implication_modes
                                    if self.config.relation_alignment_votes > 1 else None
                                ),
                            )
                            pair_details["source_role_schema"] = self._relation_role_details(source_roles)
                            pair_details["source_role_consistency"] = source_role_consistency
                            pair_details["candidate_role_schema"] = self._relation_role_details(candidate_roles)
                            pair_details["candidate_role_induction_votes"] = [
                                self._relation_role_details(vote) for vote in candidate_role_votes
                            ]
                            pair_details["candidate_role_consistency"] = candidate_role_consistency
                            if pair_response.status == "mapped":
                                candidate_template_trusted = bool(
                                    self.config.role_geometry_mode == "authoritative"
                                    and
                                    candidate_roles is not None
                                    and candidate_roles.status == "valid"
                                    and candidate_roles.forward_template
                                    and candidate_role_consistency.get("forward_trusted") is True
                                )
                                geometry = role_geometry(
                                    candidate.canonical_relation,
                                    candidate.inverse_relation,
                                    (
                                        candidate_roles.forward_template
                                        if candidate_template_trusted else None
                                    ),
                                    (
                                        candidate_roles.subject_role
                                        if candidate_template_trusted else None
                                    ),
                                    (
                                        candidate_roles.object_role
                                        if candidate_template_trusted else None
                                    ),
                                )
                                pair_details["materialized_role_geometry"] = (
                                    self._relation_geometry_details(geometry)
                                )
                                pair_details["materialized_geometry_authoritative"] = (
                                    candidate_template_trusted
                                )
                                if geometry is not None and candidate_template_trusted:
                                    if geometry.geometry in {"same", "reversed"}:
                                        pair_response = replace(
                                            pair_response,
                                            direction=geometry.geometry,
                                            reason=(
                                                f"{pair_response.reason}; independent role geometry "
                                                f"requires direction={geometry.geometry}"
                                            ),
                                        )
                                    elif geometry.geometry == "neither":
                                        pair_response = RelationAlignmentResponse(
                                            request_id=fact_request.request_id,
                                            status="new_relation",
                                            canonical_relation=detailed_relation,
                                            direction="same",
                                            reason=(
                                                "canonical mapping withheld because independently induced "
                                                "directed template and endpoint types are incompatible"
                                            ),
                                            raw_text="",
                                            backend_type="role_geometry_guard",
                                            model_name=pair_response.model_name,
                                        )
                                    elif not (
                                        source_template_trusted
                                        and candidate_template_trusted
                                    ):
                                        pair_response = RelationAlignmentResponse(
                                            request_id=fact_request.request_id,
                                            status="new_relation",
                                            canonical_relation=detailed_relation,
                                            direction="same",
                                            reason=(
                                                "canonical mapping withheld because anonymous geometry was "
                                                "ambiguous and the two directed templates were not both trusted"
                                            ),
                                            raw_text="",
                                            backend_type="directed_template_guard",
                                            model_name=pair_response.model_name,
                                        )
                                elif geometry is not None and not (
                                    source_template_trusted and candidate_template_trusted
                                ):
                                    pair_response = RelationAlignmentResponse(
                                        request_id=fact_request.request_id,
                                        status="new_relation",
                                        canonical_relation=detailed_relation,
                                        direction="same",
                                        reason=(
                                            "canonical mapping withheld because no authoritative endpoint "
                                            "geometry or two trusted directed templates were available"
                                        ),
                                        raw_text="",
                                        backend_type="directed_template_guard",
                                        model_name=pair_response.model_name,
                                    )
                            comparisons.append(
                                {
                                    "candidate": {
                                        "canonical_relation": candidate.canonical_relation,
                                        "inverse_relation": candidate.inverse_relation,
                                    },
                                    "consensus": pair_details,
                                    "outcome": pair_response.status,
                                    "direction": pair_response.direction or "none",
                                }
                            )
                            if pair_response.status == "mapped":
                                mapped_responses.append(pair_response)
                            elif pair_response.status == "new_relation":
                                new_relation_responses.append(pair_response)
                            elif pair_response.status == "invalid":
                                invalid_responses.append(pair_response)
                            elif pair_response.status == "ambiguous":
                                ambiguous_responses.append(pair_response)

                        mapped_signatures = {
                            (
                                normalize_relation_surface(item.canonical_relation or ""),
                                item.direction,
                            )
                            for item in mapped_responses
                        }
                        if len(mapped_signatures) == 1:
                            response = mapped_responses[0]
                        elif len(mapped_signatures) > 1:
                            response = RelationAlignmentResponse(
                                request_id=fact_request.request_id,
                                status="ambiguous",
                                canonical_relation=None,
                                direction=None,
                                reason="multiple frozen candidates passed strict pairwise equivalence",
                                raw_text="",
                                backend_type="consensus",
                                model_name=mapped_responses[0].model_name,
                            )
                        elif len(invalid_responses) == len(top_candidates):
                            response = RelationAlignmentResponse(
                                request_id=fact_request.request_id,
                                status="invalid",
                                canonical_relation=None,
                                direction=None,
                                reason="every strict pairwise comparison judged the source relation malformed or role-invalid",
                                raw_text="",
                                backend_type="consensus",
                                model_name=invalid_responses[0].model_name,
                            )
                        elif ambiguous_responses and not new_relation_responses:
                            response = RelationAlignmentResponse(
                                request_id=fact_request.request_id,
                                status="ambiguous",
                                canonical_relation=None,
                                direction=None,
                                reason="strict pairwise judgments were ambiguous without confirming a valid new relation",
                                raw_text="",
                                backend_type="consensus",
                                model_name=ambiguous_responses[0].model_name,
                            )
                        else:
                            inverse_keys = {
                                normalize_relation_surface(item.inverse_relation)
                                for item in new_relation_responses if item.inverse_relation
                            }
                            inverse = (
                                new_relation_responses[0].inverse_relation
                                if len(inverse_keys) == 1
                                and len(new_relation_responses) == len(top_candidates)
                                and all(item.inverse_relation for item in new_relation_responses)
                                else None
                            )
                            response = RelationAlignmentResponse(
                                request_id=fact_request.request_id,
                                status="new_relation",
                                canonical_relation=detailed_relation,
                                inverse_relation=inverse,
                                direction="same",
                                reason=(
                                    "no frozen candidate passed strict pairwise equivalence; "
                                    "preserve the normalized source detailed relation"
                                ),
                                raw_text="",
                                backend_type="consensus",
                                model_name=(
                                    new_relation_responses[0].model_name
                                    if new_relation_responses else "unknown"
                                ),
                            )
                        consensus_details = {
                            "mode": "case_local_frozen_pairwise",
                            "candidate_count": len(top_candidates),
                            "comparisons": comparisons,
                            "agreed": response.status != "ambiguous",
                        }
                        base_details["alignment_consensus"] = consensus_details
                        relation_alignment_cache[cache_key] = (response, consensus_details)
                        source = "llm_pairwise_consensus"

            direction_repair: dict[str, Any] | None = None
            alignment_guard: dict[str, Any] | None = None
            guarded_response, alignment_guard = self._guard_relation_alignment_response(
                response,
                detailed_relation,
                raw_subject,
                raw_object,
                relation_alignment_candidates,
                original_direction=source_direction,
                relation_cleanup=relation_cleanup,
                raw_relation=fact.relation.label,
            )
            if (
                source.startswith("llm_pairwise_consensus")
                and alignment_guard is not None
                and alignment_guard.get("action") == "repaired_direction"
            ):
                # A lexical/legacy guard may flag a conflict, but it must not
                # override two independent semantic direction votes.
                alignment_guard = {
                    **alignment_guard,
                    "action": "audited_direction_conflict",
                    "applied": False,
                }
            else:
                response = guarded_response
            if alignment_guard is not None:
                source = f"{source}+guard"
            if alignment_guard is not None and alignment_guard.get("action") == "repaired_direction":
                direction_repair = {
                    "confident": True,
                    "guarded_direction": alignment_guard.get("repaired_direction"),
                    "canonical_relation": response.canonical_relation,
                    "reason": "alignment guard repaired direction; lexical repair skipped",
                }
            else:
                repaired_response, direction_repair = self._repair_alignment_direction(
                    response, detailed_relation, relation_alignment_candidates,
                )
                if source.startswith("llm_pairwise_consensus"):
                    if direction_repair is not None:
                        direction_repair = {
                            **direction_repair,
                            "applied": False,
                            "reason": (
                                f"{direction_repair.get('reason', 'lexical direction audit')}; "
                                "semantic pairwise direction retained"
                            ),
                        }
                else:
                    response = repaired_response
            if response.status == "mapped" and response.canonical_relation is not None:
                aligned_relation = self._canonicalized_aligned_relation(
                    cleaned_relation,
                    response.canonical_relation,
                )
                mapped_candidate = next(
                    (
                        item for item in relation_alignment_candidates
                        if normalize_relation_surface(item.canonical_relation)
                        == normalize_relation_surface(response.canonical_relation)
                    ),
                    None,
                )
                if mapped_candidate is not None:
                    aligned_relation = replace(
                        aligned_relation, inverse_label=mapped_candidate.inverse_relation
                    )
                effective_direction = (
                    self._opposite_direction(source_direction)
                    if response.direction == "reversed"
                    else source_direction
                )
                identity_status = "mapped"
            elif response.status == "new_relation" and response.canonical_relation is not None:
                # The case-level candidate universe is frozen before fact
                # alignment. Model-induced relations remain valid case-local
                # identities but are never appended online, so generation
                # order cannot affect later mappings.
                aligned_relation = self._canonicalized_aligned_relation(
                    cleaned_relation,
                    detailed_relation,
                )
                aligned_relation = replace(
                    aligned_relation, inverse_label=response.inverse_relation
                )
                effective_direction = source_direction
                identity_status = "new_relation"
            else:
                # A structurally valid open predicate still receives a stable case-local semantic
                # identity. This identity is detailed-relation based; the raw relation remains
                # provenance only. Ambiguous mappings deliberately stay uncanonicalized.
                aligned_relation = (
                    replace(
                        cleaned_relation,
                        detailed_label=detailed_relation,
                        canonical_label=detailed_relation,
                    )
                    if response.status in {"no_match", "invalid"} and detailed_relation is not None
                    else cleaned_relation
                )
                effective_direction = source_direction
                identity_status = (
                    "new_relation"
                    if response.status == "no_match" and detailed_relation is not None
                    else "invalid_unconfirmed"
                    if response.status == "invalid" and detailed_relation is not None
                    else response.status
                )
            base_details.update(
                {
                    "status": response.status,
                    "identity_status": identity_status,
                    "direction": response.direction or "none",
                    "canonical_relation": response.canonical_relation,
                    "inverse_relation": response.inverse_relation,
                    "source": source,
                    "reason": response.reason,
                    "alignment_guard": alignment_guard,
                    "direction_repair": direction_repair,
                    "effective_direction": effective_direction,
                    "final_anonymous_geometry": (
                        "same"
                        if identity_status == "mapped"
                        else (
                            source_geometry.geometry
                            if source_template_trusted and source_geometry is not None
                            else "ambiguous" if source_geometry is not None else None
                        )
                    ),
                }
            )
            guarded_skip_reason = self._alignment_guard_skip_reason(alignment_guard)
            if guarded_skip_reason is not None:
                base_details["skip_reason"] = guarded_skip_reason
            return _AlignedFact(
                aligned_relation,
                fact.neighbor,
                effective_direction,
                base_details,
                skip_reason=guarded_skip_reason,
            )

        def annotate_relation_multiplicity(
            relation: RelationRef,
            subject: EntityRef,
            object_: EntityRef,
            request_id: str,
            *,
            force: bool = False,
        ) -> tuple[RelationRef, dict[str, Any]]:
            nonlocal probe_count, truncated, truncation_reason
            # Fact-CoVe needs a relation-level answer-cardinality decision
            # before deciding whether hidden-slot completions are meaningful.
            # Keep the broader semantic postprocess deferrable, but do not
            # defer this small relation-level audit when Fact-CoVe explicitly
            # requests it.
            if self.config.defer_semantic_postprocess and not force:
                return relation, {
                    "status": "deferred",
                    "reason": "semantic multiplicity is computed offline",
                }
            canonical = relation.canonical_label or relation.detailed_label
            if canonical is None:
                return relation, {"status": "unavailable", "reason": "missing directed relation"}
            inverse = relation.inverse_label
            if inverse is None:
                for item in relation_alignment_candidates:
                    if normalize_relation_surface(item.canonical_relation) == normalize_relation_surface(canonical):
                        inverse = item.inverse_relation
                        break
            key = (
                normalize_relation_surface(canonical),
                normalize_relation_surface(inverse) if inverse else "",
            )
            cached = relation_multiplicity_cache.get(key)
            if cached is None:
                classifier = getattr(self.prober, "classify_relation_multiplicity", None)
                if not callable(classifier) or probe_count + 4 > self.config.max_probe_calls:
                    cached = (
                        "unknown", "unknown", "unavailable",
                        {"status": "unavailable", "reason": "classifier or probe budget unavailable"},
                    )
                else:
                    votes: list[tuple[str, str, RelationMultiplicityResponse]] = []
                    for focus_direction in ("forward", "inverse"):
                        for vote_index, perspective in enumerate(("direct", "counterexample")):
                            request = RelationMultiplicityRequest(
                                request_id=next_request_id("relation-multiplicity"),
                                case_id=seed.case_id,
                                frontier=subject,
                                direction="outgoing",
                                depth=0,
                                subject=subject,
                                canonical_relation=canonical,
                                inverse_relation=inverse,
                                object=object_,
                                prompt_variant=(
                                    f"relation_multiplicity_{focus_direction}_{perspective}_"
                                    f"vote_{vote_index + 1}"
                                ),
                                sampling_seed=(
                                    self.config.sampling_seed + request_sequence + vote_index
                                ),
                                perspective=perspective,
                                focus_direction=focus_direction,
                            )
                            vote = classifier(request)
                            probe_count += 1
                            if not isinstance(vote, RelationMultiplicityResponse):
                                raise KGValidationError(
                                    f"case_id={seed.case_id}: invalid relation multiplicity response type"
                                )
                            self._validate_response_id(
                                request.request_id, vote.request_id, seed.case_id
                            )
                            votes.append((focus_direction, perspective, vote))

                    def conservative_direction(values: tuple[str, ...]) -> str:
                        # Functionality is a hard filtering signal. It therefore
                        # requires agreement from both a direct judgment and an
                        # adversarial search for a co-valid second answer.
                        if values == ("single", "single"):
                            return "single"
                        if "multiple" in values and "single" not in values:
                            return "multiple"
                        return "unknown"

                    forward_values = tuple(
                        vote.forward_multiplicity
                        for focus, _, vote in votes if focus == "forward"
                    )
                    backward_values = tuple(
                        vote.inverse_multiplicity
                        for focus, _, vote in votes if focus == "inverse"
                    )
                    forward = conservative_direction(forward_values)
                    backward = conservative_direction(backward_values)
                    status = (
                        "agreed"
                        if len(set(forward_values)) == 1 and len(set(backward_values)) == 1
                        else "disagreed"
                    )
                    details = {
                        "status": status,
                        "canonical_relation": canonical,
                        "inverse_relation": inverse,
                        "votes": [
                            {
                                "forward_multiplicity": vote.forward_multiplicity,
                                "inverse_multiplicity": vote.inverse_multiplicity,
                                "focus_direction": focus,
                                "perspective": perspective,
                                "reason": vote.reason,
                            }
                            for focus, perspective, vote in votes
                        ],
                    }
                    cached = (forward, backward, status, details)
                relation_multiplicity_cache[key] = cached
            forward, backward, status, details = cached
            return replace(
                relation,
                inverse_label=inverse or relation.inverse_label,
                forward_multiplicity=forward,
                inverse_multiplicity=backward,
                multiplicity_status=status,
            ), details

        while queue and not truncated:
            frontier, direction, depth = queue.popleft()
            if depth >= self.config.max_depth:
                continue
            acquisition_batches: list[
                tuple[
                    RelationRef,
                    str,
                    Direction,
                    list[tuple[CompletionProbeRequest, CompletionProbeResponse]],
                    dict[str, list[dict[str, Any]]],
                ]
            ] = []
            if probe_count + self.config.fact_samples > self.config.max_probe_calls:
                truncated, truncation_reason = True, "max_probe_calls"
                break
            fact_samples: list[tuple[FactProbeRequest, FactProbeResponse]] = []
            for sample_index in range(self.config.fact_samples):
                fact_request = FactProbeRequest(
                    request_id=next_request_id("fact"),
                    case_id=seed.case_id,
                    frontier=frontier,
                    direction=direction,
                    depth=depth,
                    max_facts=self.config.max_facts_per_entity,
                    prompt_variant=self.config.fact_prompt_variants[sample_index],
                    sampling_seed=self.config.sampling_seed + request_sequence,
                    guidance_mode=seed.guidance_mode,
                    guidance_questions=seed.guidance_questions,
                    entity_language_policy=self.config.entity_language_policy,
                    superseded_associations=superseded_associations_for(frontier),
                )
                fact_response = self.prober.enumerate_facts(fact_request)
                probe_count += 1
                dynamic_discovery[fact_request.request_id] = render_fact_messages(
                        fact_request, prompt_variant=getattr(self.prober, "fact_prompt_variant", "default")
                    )
                if not isinstance(fact_response, FactProbeResponse):
                    raise KGValidationError(f"case_id={seed.case_id}: invalid fact response type")
                self._validate_response_id(
                    fact_request.request_id, fact_response.request_id, seed.case_id
                )
                diversified_facts = self._diversify_facts(
                    fact_response.facts,
                    frontier=frontier,
                    max_per_relation=self.config.max_fact_neighbors_per_relation,
                )
                if len(diversified_facts) != len(fact_response.facts):
                    fact_response = replace(
                        fact_response,
                        facts=diversified_facts,
                        abstained=not diversified_facts,
                    )
                fact_samples.append((fact_request, fact_response))
            aligned_samples: list[tuple[FactProbeRequest, FactProbeResponse, list[_AlignedFact]]] = []
            relation_groups: dict[tuple[Direction, str], RelationRef] = {}
            alignment_details_by_group: dict[tuple[Direction, str], dict[str, list[dict[str, Any]]]] = {}
            for request, response in fact_samples:
                aligned_facts: list[_AlignedFact] = []
                for fact in response.facts:
                    if fact.relation.external_id is not None or fact.neighbor.external_id is not None:
                        raise KGValidationError(
                            f"case_id={seed.case_id}: prober returned an external ID"
                        )
                    aligned = align_fact(
                        request,
                        fact,
                        # Relation identity must be settled before support is counted. Support
                        # therefore cannot decide whether LLM alignment is allowed.
                        allow_llm_alignment=True,
                    )
                    if aligned.skip_reason is not None:
                        if aligned.skip_reason != "structural_conflict:source_role_geometry":
                            self._trace_fact_rejected(
                                seed.case_id,
                                request.request_id,
                                fact_request=request,
                                fact=fact,
                                details=aligned.details,
                            )
                            continue
                        # Structural rejections happen before support grouping, but they are
                        # useful belief candidates for audit/review when they originate from
                        # the new independent role-geometry gate. Persist that rejection
                        # without changing legacy cleanup/guard artifact semantics.
                        rejected_subject = EntityRef.from_dict(
                            aligned.details["original_subject"]
                        )
                        rejected_object = EntityRef.from_dict(
                            aligned.details["original_object"]
                        )
                        rejected_edge_id = stable_edge_id(
                            rejected_subject, aligned.relation, rejected_object
                        )
                        rejected_suffix = next_candidate_suffix()
                        rejected_evidence_id = (
                            f"{rejected_edge_id}:candidate:{rejected_suffix}:"
                            f"{request.request_id}"
                        )
                        rejected_candidate_id = (
                            f"candidate:{rejected_edge_id}:{rejected_suffix}:"
                            f"{request.request_id}"
                        )
                        evidence.append(
                            ProbeEvidence(
                                evidence_id=rejected_evidence_id,
                                edge_id=rejected_edge_id,
                                stage="candidate",
                                outcome="rejected",
                                request_ids=(request.request_id,),
                                prompt_variants=(request.prompt_variant,),
                                answers=(aligned.neighbor,),
                                details={"relation_alignment": [aligned.details]},
                            )
                        )
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=rejected_candidate_id,
                                edge_id=rejected_edge_id,
                                subject=rejected_subject,
                                relation=aligned.relation,
                                object=rejected_object,
                                depth=request.depth + 1,
                                direction=aligned.direction,
                                state="rejected",
                                support_count=1,
                                sample_count=1,
                                request_ids=(request.request_id,),
                                prompt_variants=(request.prompt_variant,),
                                relation_sources=("fact_first",),
                                evidence_ids=(rejected_evidence_id,),
                                rejection_reason=aligned.skip_reason,
                            )
                        )
                        self._trace_fact_rejected(
                            seed.case_id,
                            request.request_id,
                            fact_request=request,
                            fact=fact,
                            details=aligned.details,
                        )
                        continue
                    aligned_facts.append(aligned)
                    relation_key = normalize_relation_surface(relation_surface_label(aligned.relation))
                    group_key = (aligned.direction, relation_key)
                    relation_groups.setdefault(group_key, aligned.relation)
                    details_by_entity = alignment_details_by_group.setdefault(group_key, {})
                    raw_neighbor_key = canonical_entity_key(aligned.neighbor)
                    details_by_entity.setdefault(raw_neighbor_key, []).append(aligned.details)
                    resolved_neighbor = self._resolve_entity(aligned.neighbor, input_entities)
                    resolved_neighbor_key = canonical_entity_key(resolved_neighbor)
                    if resolved_neighbor_key != raw_neighbor_key:
                        details_by_entity.setdefault(resolved_neighbor_key, []).append(aligned.details)
                aligned_samples.append((request, response, aligned_facts))
            if truncated:
                break
            for (effective_direction, relation_key), raw_relation in relation_groups.items():
                relation = self._resolve_aligned_fact_relation(raw_relation, input_relations)
                sample_responses: list[tuple[CompletionProbeRequest, CompletionProbeResponse]] = []
                for request, response, aligned_facts in aligned_samples:
                    entities = tuple(
                        aligned.neighbor
                        for aligned in aligned_facts
                        if aligned.direction == effective_direction
                        and normalize_relation_surface(relation_surface_label(aligned.relation)) == relation_key
                    )
                    synthetic_request = CompletionProbeRequest(
                        request_id=request.request_id,
                        case_id=request.case_id,
                        frontier=request.frontier,
                        relation=relation,
                        direction=effective_direction,
                        depth=request.depth,
                        max_entities=request.max_facts,
                        prompt_variant=request.prompt_variant,
                        stage="candidate",
                        guidance_mode=request.guidance_mode,
                        guidance_questions=request.guidance_questions,
                        sampling_seed=request.sampling_seed,
                        entity_language_policy=request.entity_language_policy,
                    )
                    synthetic_response = CompletionProbeResponse(
                        request_id=response.request_id,
                        entities=entities,
                        abstained=not entities,
                        raw_text=response.raw_text,
                        backend_type=response.backend_type,
                        model_name=response.model_name,
                        prompt_version=FACT_PROMPT_VERSION,
                        usage=response.usage,
                    )
                    sample_responses.append((synthetic_request, synthetic_response))
                acquisition_batches.append(
                    (
                        relation,
                        "fact_first",
                        effective_direction,
                        sample_responses,
                        alignment_details_by_group.get((effective_direction, relation_key), {}),
                    )
                )

            singleton_verifications_used = 0
            singleton_relation_keys: set[str] = set()
            for relation, relation_source, batch_direction, sample_responses, alignment_details_by_entity in acquisition_batches:
                candidates = self._aggregate_candidates(sample_responses, input_entities)
                all_request_ids = tuple(request.request_id for request, _ in sample_responses)
                all_variants = tuple(request.prompt_variant for request, _ in sample_responses)
                sample_count = len(sample_responses)
                all_answers = self._unique_entities(
                    entity for _, response in sample_responses for entity in response.entities
                )
                dynamic_attempts: list[dict[str, Any]] = []
                def dynamic_call(stage: str, payload: Mapping[str, Any]) -> DynamicCoveResponse:
                    nonlocal probe_count
                    if probe_count >= self.config.max_probe_calls:
                        raise DynamicCoveBudgetExhausted()
                    request = DynamicCoveRequest(
                        next_request_id(f"dynamic_cove_{stage}"), seed.case_id, stage, payload,
                        self.config.sampling_seed + request_sequence,
                    )
                    # Failed transport and parse attempts count against the budget.
                    probe_count += 1
                    attempt = {"request_id": request.request_id, "stage": stage}
                    dynamic_attempts.append(attempt)
                    if self.trace_callback is not None:
                        self.trace_callback({
                            "event": "dynamic_cove_call", "case_id": seed.case_id,
                            "request_id": request.request_id, "stage": request.prompt_variant,
                            "input": dict(payload),
                        })
                    try:
                        response = self.prober.dynamic_cove(request)
                        if not isinstance(response, DynamicCoveResponse) or not isinstance(response.data, Mapping):
                            raise KGValidationError("invalid dynamic CoVe response type")
                        self._validate_response_id(request.request_id, response.request_id, seed.case_id)
                    except Exception as exc:
                        attempt["error_type"] = type(exc).__name__
                        if self.trace_callback is not None:
                            self.trace_callback({"event": "dynamic_cove_error", "case_id": seed.case_id,
                                **attempt})
                        raise
                    return response

                directed_relation = relation_surface_label(relation)
                dynamic_verifier = DynamicCoveVerifier({
                    "query_entity": frontier.to_dict(), "relation": directed_relation,
                    "direction": batch_direction,
                    "query_entity_role": "subject" if batch_direction == "outgoing" else "object",
                    "depth": depth,
                    "discovery_queries": [
                        {"request_id": rid, "messages": dynamic_discovery[rid]}
                        # One actual discovery prompt is enough context; all
                        # acquisition IDs remain provenance. Repeating three
                        # full JSON contracts can exhaust a 4K model window.
                        for rid in all_request_ids[:1] if rid in dynamic_discovery
                    ],
                    "discovery_request_ids": list(all_request_ids),
                }, dynamic_call, result_cache=supplement_result_cache)
                for candidate, support_count in candidates:
                    subject, object_ = (
                        (frontier, candidate) if batch_direction == "outgoing" else (candidate, frontier)
                    )
                    generated_edge_id = stable_edge_id(subject, relation, object_)
                    identity_edge = KGEdge(
                        edge_id=generated_edge_id,
                        subject=subject,
                        relation=relation,
                        object=object_,
                        status="active",
                        origin="llm_probe",
                        depth=depth + 1,
                    )
                    identity_match = self._matching_edge_index(edges, identity_edge)
                    edge_id = edges[identity_match].edge_id if identity_match is not None else generated_edge_id
                    candidate_suffix = next_candidate_suffix()
                    candidate_evidence_id = f"{edge_id}:candidate:{candidate_suffix}:{all_request_ids[0]}"
                    candidate_id = f"candidate:{edge_id}:{candidate_suffix}:{all_request_ids[0]}"
                    accepted_by_support = support_count >= self.config.min_candidate_support
                    endpoint_rejection = self._endpoint_usability_rejection(candidate)
                    frozen_canonical_rescue = (
                        not accepted_by_support
                        and endpoint_rejection is None
                        and self._should_verify_low_support_candidate(
                            relation, relation_alignment_candidates
                        )
                    )
                    singleton_relation_key = normalize_relation_surface(
                        relation_surface_label(relation)
                    )
                    diverse_singleton_rescue = (
                        not accepted_by_support
                        and endpoint_rejection is None
                        and not frozen_canonical_rescue
                        and self.config.low_support_canonical_verification
                        and singleton_verifications_used
                        < self.config.max_singleton_verifications_per_frontier
                        and singleton_relation_key not in singleton_relation_keys
                    )
                    low_support_verification = (
                        frozen_canonical_rescue or diverse_singleton_rescue
                    )
                    if diverse_singleton_rescue:
                        singleton_verifications_used += 1
                        singleton_relation_keys.add(singleton_relation_key)
                    candidate_details: dict[str, Any] = {}
                    if endpoint_rejection is not None:
                        candidate_details["endpoint_usability"] = endpoint_rejection
                    if alignment_details_by_entity:
                        candidate_details["relation_alignment"] = alignment_details_by_entity.get(
                            canonical_entity_key(candidate), []
                        )
                    if low_support_verification:
                        candidate_details["low_support_verification"] = {
                            "enabled": True,
                            "reason": (
                                "canonical_detailed_relation"
                                if frozen_canonical_rescue
                                else "bounded_relation_diverse_singleton"
                            ),
                            "required_outcome": "supported",
                            "min_candidate_support": self.config.min_candidate_support,
                        }
                    evidence.append(
                        ProbeEvidence(
                            evidence_id=candidate_evidence_id,
                            edge_id=edge_id,
                            stage="candidate",
                            outcome=(
                                "rejected" if endpoint_rejection is not None
                                else "supported" if accepted_by_support
                                else "proposed" if low_support_verification
                                else "rejected"
                            ),
                            request_ids=all_request_ids,
                            prompt_variants=all_variants,
                            answers=all_answers,
                            details=candidate_details,
                        )
                    )
                    if endpoint_rejection is not None:
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="rejected",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=all_request_ids,
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=(candidate_evidence_id,),
                                rejection_reason=f"endpoint_unusable:{endpoint_rejection['category']}",
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, all_request_ids[0], "edge_rejected",
                            candidate_id, subject, relation, object_,
                            f"endpoint_unusable:{endpoint_rejection['category']}",
                        )
                        continue
                    if not accepted_by_support and not low_support_verification:
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="rejected",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=all_request_ids,
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=(candidate_evidence_id,),
                                rejection_reason="support_threshold",
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, all_request_ids[0], "edge_rejected",
                            candidate_id, subject, relation, object_, "support_threshold",
                        )
                        continue

                    evidence_ids = [candidate_evidence_id]
                    probe_ids = list(all_request_ids)
                    cached_supplement = (
                        verification_key({"subject": subject.label,
                            "relation": relation_surface_label(relation), "object": object_.label})
                        in supplement_result_cache
                    )
                    if probe_count >= self.config.max_probe_calls and not cached_supplement:
                        truncated, truncation_reason = True, "max_probe_calls"
                        if low_support_verification:
                            candidates_artifact.append(
                                BeliefCandidate(
                                    candidate_id=candidate_id,
                                    edge_id=edge_id,
                                    subject=subject,
                                    relation=relation,
                                    object=object_,
                                    depth=depth + 1,
                                    direction=batch_direction,
                                    state="rejected",
                                    support_count=support_count,
                                    sample_count=sample_count,
                                    request_ids=all_request_ids,
                                    prompt_variants=all_variants,
                                    relation_sources=(relation_source,),
                                    evidence_ids=(candidate_evidence_id,),
                                    rejection_reason="support_threshold",
                                )
                            )
                            self._trace_candidate(
                                seed.case_id, all_request_ids[0], "edge_rejected",
                                candidate_id, subject, relation, object_, "support_threshold",
                            )
                            continue
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="provisionally_supported",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=all_request_ids,
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=(candidate_evidence_id,),
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, all_request_ids[0], "candidate_deferred",
                            candidate_id, subject, relation, object_, "max_probe_calls",
                        )
                        continue

                    dynamic_attempts.clear()
                    outcome, details = dynamic_verifier.verify({
                        "candidate_id": candidate_id,
                        "subject": subject.label, "relation": relation_surface_label(relation),
                        "object": object_.label, "support_count": support_count,
                        "sample_count": sample_count, "discovery_request_ids": list(all_request_ids),
                        "role_constraints": self._materialized_role_constraints(
                            candidate_details.get("relation_alignment", []), relation
                        ),
                        "entity_roles": {
                            "subject_type": subject.coarse_type,
                            "object_type": object_.coarse_type,
                            "subject_description": subject.simple_description,
                            "object_description": object_.simple_description,
                        },
                        # Raw alignment traces already live in candidate
                        # evidence. Pass only materialized role constraints
                        # to the verifier, not duplicated nested histories.
                    })
                    details["attempts"] = list(dynamic_attempts)
                    if details["budget_exhausted"]:
                        truncated, truncation_reason = True, "max_probe_calls"
                    dynamic_ids = tuple(dict.fromkeys([
                        *(item["request_id"] for item in details["calls"]),
                        *(item["request_id"] for item in dynamic_attempts),
                        *details.get("reused_request_ids", []),
                    ]))
                    dynamic_evidence_id = f"{edge_id}:dynamic_cove:{candidate_suffix}"
                    evidence.append(ProbeEvidence(
                        evidence_id=dynamic_evidence_id, edge_id=edge_id, stage="dynamic_cove",
                        outcome=outcome, request_ids=dynamic_ids,
                        prompt_variants=tuple(f"dynamic_cove_{item['stage']}" for item in details["calls"]),
                        details=details,
                    ))
                    evidence_ids.append(dynamic_evidence_id)
                    probe_ids.extend(dynamic_ids)
                    cove_outcome = outcome
                    reason = (
                        self._low_support_verification_rejection_reason(cove_outcome)
                        if low_support_verification
                        else self._verification_rejection_reason(cove_outcome)
                    )
                    if reason is not None:
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="rejected",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=tuple(probe_ids),
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=tuple(evidence_ids),
                                rejection_reason=reason,
                                cove_outcome=cove_outcome,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[-1], "edge_rejected",
                            candidate_id, subject, relation, object_, reason,
                        )
                        continue

                    relation, multiplicity_details = annotate_relation_multiplicity(
                        relation, subject, object_, probe_ids[-1],
                        force=False,
                    )
                    proposed = KGEdge(
                        edge_id=edge_id,
                        subject=subject,
                        relation=relation,
                        object=object_,
                        status="active",
                        origin="llm_probe",
                        depth=depth + 1,
                        probe_ids=tuple(probe_ids),
                        evidence_ids=tuple(evidence_ids),
                        support_count=support_count,
                        sample_count=sample_count,
                        cove_outcome=cove_outcome,
                    )
                    existing_index = self._matching_edge_index(edges, proposed)
                    if existing_index is not None:
                        existing = edges[existing_index]
                        edges[existing_index] = replace(
                            existing,
                            probe_ids=tuple(dict.fromkeys((*existing.probe_ids, *proposed.probe_ids))),
                            evidence_ids=tuple(dict.fromkeys((*existing.evidence_ids, *proposed.evidence_ids))),
                            support_count=proposed.support_count,
                            sample_count=proposed.sample_count,
                            cove_outcome=proposed.cove_outcome,
                        )
                        reason = "merged_edit_old" if existing.origin == "edit_old" else "merged_existing"
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=existing.edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="accepted",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=tuple(probe_ids),
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=tuple(evidence_ids),
                                cove_outcome=cove_outcome,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[0], "edge_accepted", candidate_id,
                            subject, relation, object_, reason,
                        )
                        continue

                    compact_index = (
                        None if self.config.defer_semantic_postprocess
                        else self._compact_equivalent_edge_index(edges, proposed)
                    )
                    if compact_index is not None:
                        existing = edges[compact_index]
                        keep_proposed = self._compact_edge_score(proposed) > self._compact_edge_score(existing)
                        kept_edge = proposed if keep_proposed else existing
                        merged_probe_ids = tuple(dict.fromkeys((*existing.probe_ids, *proposed.probe_ids)))
                        merged_evidence_ids = tuple(dict.fromkeys((*existing.evidence_ids, *proposed.evidence_ids)))
                        merged_support = max(existing.support_count or 0, proposed.support_count or 0) or None
                        merged_sample_count = max(existing.sample_count or 0, proposed.sample_count or 0) or None
                        edges[compact_index] = replace(
                            kept_edge,
                            probe_ids=merged_probe_ids,
                            evidence_ids=merged_evidence_ids,
                            support_count=merged_support,
                            sample_count=merged_sample_count,
                            cove_outcome=proposed.cove_outcome,
                        )
                        accepted_edge_id = edges[compact_index].edge_id
                        candidates_artifact.append(
                            BeliefCandidate(
                                candidate_id=candidate_id,
                                edge_id=accepted_edge_id,
                                subject=subject,
                                relation=relation,
                                object=object_,
                                depth=depth + 1,
                                direction=batch_direction,
                                state="accepted",
                                support_count=support_count,
                                sample_count=sample_count,
                                request_ids=tuple(probe_ids),
                                prompt_variants=all_variants,
                                relation_sources=(relation_source,),
                                evidence_ids=tuple(evidence_ids),
                                cove_outcome=cove_outcome,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[0], "edge_accepted", candidate_id,
                            subject, relation, object_, f"compacted_equivalent_edge:{existing.edge_id}",
                        )
                        continue

                    functional_conflict_index = (
                        self._functional_conflict_edge_index(edges, proposed)
                        if not self.config.defer_semantic_postprocess
                        and self.config.enforce_functional_edges
                        and proposed.relation.forward_multiplicity == "single"
                        else None
                    )
                    if functional_conflict_index is not None:
                        conflict = edges[functional_conflict_index]
                        conflict_evidence_id = f"{edge_id}:functional_conflict:{candidate_suffix}"
                        evidence.append(
                            ProbeEvidence(
                                evidence_id=conflict_evidence_id,
                                edge_id=edge_id,
                                stage="functional_conflict",
                                outcome="functional_conflict",
                                request_ids=tuple(probe_ids),
                                prompt_variants=all_variants,
                                answers=(conflict.object,),
                                details={
                                    "policy": "subject_relation_functional",
                                    "conflicting_edge_id": conflict.edge_id,
                                    "conflicting_origin": conflict.origin,
                                    "conflicting_subject": conflict.subject.to_dict(),
                                    "conflicting_relation": conflict.relation.to_dict(),
                                    "conflicting_object": conflict.object.to_dict(),
                                    "proposed_subject": subject.to_dict(),
                                    "proposed_relation": relation.to_dict(),
                                    "proposed_object": object_.to_dict(),
                                },
                            )
                        )
                        conflict_evidence_ids = tuple((*evidence_ids, conflict_evidence_id))
                        replace_existing = (
                            conflict.origin == "llm_probe"
                            and self._compact_edge_score(proposed) > self._compact_edge_score(conflict)
                        )
                        if replace_existing:
                            edges[functional_conflict_index] = replace(conflict, status="superseded")
                            candidates_artifact = [
                                replace(
                                    item,
                                    state="rejected",
                                    rejection_reason="functional_conflict_joint_resolution",
                                    evidence_ids=tuple(dict.fromkeys((*item.evidence_ids, conflict_evidence_id))),
                                )
                                if item.edge_id == conflict.edge_id and item.state == "accepted"
                                else item
                                for item in candidates_artifact
                            ]
                            evidence_ids.append(conflict_evidence_id)
                        else:
                            candidates_artifact.append(
                                self._rejected_candidate(
                                    candidate_id, edge_id, subject, relation, object_, depth + 1,
                                    batch_direction, support_count, tuple(probe_ids), all_variants,
                                    relation_source, conflict_evidence_ids, "functional_conflict",
                                    cove_outcome, sample_count,
                                )
                            )
                            self._trace_candidate(
                                seed.case_id, probe_ids[0], "edge_rejected", candidate_id,
                                subject, relation, object_, f"functional_conflict:{conflict.edge_id}",
                            )
                            continue

                    conflict_index = (
                        None if self.config.defer_semantic_postprocess
                        else self._direction_conflict_edge_index(edges, proposed)
                    )
                    if conflict_index is not None:
                        conflict = edges[conflict_index]
                        conflict_evidence_id = f"{edge_id}:direction_conflict:{candidate_suffix}"
                        evidence.append(
                            ProbeEvidence(
                                evidence_id=conflict_evidence_id,
                                edge_id=edge_id,
                                stage="direction_conflict",
                                outcome="direction_error",
                                request_ids=tuple(probe_ids),
                                prompt_variants=all_variants,
                                answers=(conflict.subject, conflict.object),
                                details={
                                    "conflicting_edge_id": conflict.edge_id,
                                    "conflicting_subject": conflict.subject.to_dict(),
                                    "conflicting_relation": conflict.relation.to_dict(),
                                    "conflicting_object": conflict.object.to_dict(),
                                },
                            )
                        )
                        conflict_evidence_ids = tuple((*evidence_ids, conflict_evidence_id))
                        candidates_artifact.append(
                            self._rejected_candidate(
                                candidate_id, edge_id, subject, relation, object_, depth + 1,
                                batch_direction, support_count, tuple(probe_ids), all_variants,
                                relation_source, conflict_evidence_ids, "direction_conflict",
                                "direction_error", sample_count,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[0], "edge_rejected", candidate_id,
                            subject, relation, object_, "direction_conflict",
                        )
                        continue

                    new_node_keys = {canonical_entity_key(subject), canonical_entity_key(object_)} - nodes
                    if len(nodes) + len(new_node_keys) > self.config.max_nodes:
                        truncated, truncation_reason = True, "max_nodes"
                        candidates_artifact.append(
                            self._rejected_candidate(
                                candidate_id, edge_id, subject, relation, object_, depth + 1,
                                batch_direction, support_count, tuple(probe_ids), all_variants,
                                relation_source, tuple(evidence_ids), "max_nodes", cove_outcome,
                                sample_count,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[0], "edge_rejected", candidate_id,
                            subject, relation, object_, "max_nodes",
                        )
                        continue
                    if sum(edge.status == "active" for edge in edges) >= self.config.max_active_edges:
                        truncated, truncation_reason = True, "max_active_edges"
                        candidates_artifact.append(
                            self._rejected_candidate(
                                candidate_id, edge_id, subject, relation, object_, depth + 1,
                                batch_direction, support_count, tuple(probe_ids), all_variants,
                                relation_source, tuple(evidence_ids), "max_active_edges", cove_outcome,
                                sample_count,
                            )
                        )
                        self._trace_candidate(
                            seed.case_id, probe_ids[0], "edge_rejected", candidate_id,
                            subject, relation, object_, "max_active_edges",
                        )
                        continue
                    edges.append(proposed)
                    nodes.update(new_node_keys)
                    input_entities.extend((subject, object_))
                    candidates_artifact.append(
                        BeliefCandidate(
                            candidate_id=candidate_id,
                            edge_id=edge_id,
                            subject=subject,
                            relation=relation,
                            object=object_,
                            depth=depth + 1,
                            direction=batch_direction,
                            state="accepted",
                            support_count=support_count,
                            sample_count=sample_count,
                            request_ids=tuple(probe_ids),
                            prompt_variants=all_variants,
                            relation_sources=(relation_source,),
                            evidence_ids=tuple(evidence_ids),
                            cove_outcome=cove_outcome,
                        )
                    )
                    self._trace_candidate(
                        seed.case_id, probe_ids[0], "edge_accepted", candidate_id,
                        subject, relation, object_, "new_model_belief",
                    )
                    neighbor = object_ if batch_direction == "outgoing" else subject
                    if depth + 1 < self.config.max_depth and not self._is_old_only_entity(neighbor, seed):
                        for next_direction in self.config.directions:
                            queue_key = (canonical_entity_key(neighbor), next_direction, depth + 1)
                            if queue_key not in queued:
                                queue.append((neighbor, next_direction, depth + 1))
                                queued.add(queue_key)
                if truncated:
                    break

        # Attach the same relation-concept multiplicity to edit edges and edit
        # metadata, even when the crawler did not rediscover the edit relation.
        # This makes downstream sampling independent of acquisition recall.
        annotated_edits: list[KnowledgeEdit] = []
        annotated_edit_relations: dict[str, RelationRef] = {}
        for edit in seed.edits:
            annotated_relation, _ = annotate_relation_multiplicity(
                edit.relation, edit.subject, edit.old_object, edit.edit_id
            )
            annotated_edits.append(replace(edit, relation=annotated_relation))
            annotated_edit_relations[edit.edit_id] = annotated_relation
        seed = replace(seed, edits=tuple(annotated_edits))
        edges = [
            replace(
                edge,
                relation=annotated_edit_relations[edge.edge_id.rsplit(":", 1)[0]],
            )
            if edge.origin in {"edit_new", "edit_old"}
            and edge.edge_id.rsplit(":", 1)[0] in annotated_edit_relations
            else edge
            for edge in edges
        ]

        if (
            self.config.pair_reconciliation
            and not self.config.defer_semantic_postprocess
            and not truncated
        ):
            reconcile_pair = getattr(self.prober, "reconcile_relation_pair", None)
            if callable(reconcile_pair):
                removed_indices: set[int] = set()
                for left_index, left in enumerate(edges):
                    if left_index in removed_indices or left.status != "active" or left.origin != "llm_probe":
                        continue
                    for right_index in range(left_index + 1, len(edges)):
                        right = edges[right_index]
                        if right_index in removed_indices or right.status != "active" or right.origin != "llm_probe":
                            continue
                        same = (
                            self._entity_refs_match(left.subject, right.subject)
                            and self._entity_refs_match(left.object, right.object)
                        )
                        reversed_pair = (
                            self._entity_refs_match(left.subject, right.object)
                            and self._entity_refs_match(left.object, right.subject)
                        )
                        if not same and not reversed_pair:
                            continue
                        if self._functional_relation_key(left.relation) == self._functional_relation_key(right.relation):
                            continue
                        if probe_count + self.config.pair_reconciliation_votes > self.config.max_probe_calls:
                            break
                        votes: list[PairReconciliationResponse] = []
                        request_ids: list[str] = []
                        for vote_index in range(self.config.pair_reconciliation_votes):
                            request = PairReconciliationRequest(
                                request_id=next_request_id("pair-reconcile"),
                                case_id=seed.case_id,
                                frontier=left.subject,
                                direction="outgoing",
                                depth=max(left.depth, right.depth),
                                left_subject=left.subject,
                                left_relation=left.relation,
                                left_object=left.object,
                                right_subject=right.subject,
                                right_relation=right.relation,
                                right_object=right.object,
                                prompt_variant=f"pair_reconciliation_vote_{vote_index + 1}",
                                sampling_seed=self.config.sampling_seed + request_sequence + vote_index,
                                endpoint_geometry="same" if same else "reversed",
                            )
                            response = reconcile_pair(request)
                            probe_count += 1
                            if not isinstance(response, PairReconciliationResponse):
                                raise KGValidationError(
                                    f"case_id={seed.case_id}: invalid pair reconciliation response type"
                                )
                            self._validate_response_id(request.request_id, response.request_id, seed.case_id)
                            votes.append(response)
                            request_ids.append(request.request_id)
                        def geometry_normalized_outcome(
                            vote: PairReconciliationResponse,
                        ) -> str:
                            # Endpoint order is observable and outranks an LLM
                            # label. The same ordered endpoints cannot encode an
                            # inverse-equivalent assertion (except a self-loop,
                            # where both geometries coincide).
                            if vote.outcome == "equivalent_inverse" and same and not reversed_pair:
                                return "unclear"
                            if vote.outcome == "equivalent_same_direction" and reversed_pair and not same:
                                return "unclear"
                            if vote.outcome in {"left_entails_right", "right_entails_left"} and not same:
                                return "unclear"
                            return vote.outcome

                        normalized_outcomes = [
                            geometry_normalized_outcome(vote) for vote in votes
                        ]
                        merge_like = {
                            "equivalent_same_direction", "equivalent_inverse",
                            "left_entails_right", "right_entails_left",
                        }
                        if (
                            len(set(normalized_outcomes)) > 1
                            and any(item in merge_like for item in normalized_outcomes)
                            and probe_count + 1 <= self.config.max_probe_calls
                        ):
                            request = PairReconciliationRequest(
                                request_id=next_request_id("pair-reconcile-tiebreak"),
                                case_id=seed.case_id,
                                frontier=left.subject,
                                direction="outgoing",
                                depth=max(left.depth, right.depth),
                                left_subject=left.subject,
                                left_relation=left.relation,
                                left_object=left.object,
                                right_subject=right.subject,
                                right_relation=right.relation,
                                right_object=right.object,
                                prompt_variant="pair_reconciliation_geometry_tiebreak",
                                sampling_seed=self.config.sampling_seed + request_sequence + 104729,
                                endpoint_geometry="same" if same else "reversed",
                            )
                            response = reconcile_pair(request)
                            probe_count += 1
                            if not isinstance(response, PairReconciliationResponse):
                                raise KGValidationError(
                                    f"case_id={seed.case_id}: invalid pair reconciliation response type"
                                )
                            self._validate_response_id(
                                request.request_id, response.request_id, seed.case_id
                            )
                            votes.append(response)
                            request_ids.append(request.request_id)
                            normalized_outcomes.append(
                                geometry_normalized_outcome(response)
                            )
                        outcome_counts = {
                            item: normalized_outcomes.count(item)
                            for item in set(normalized_outcomes)
                        }
                        winner = max(outcome_counts, key=outcome_counts.get)
                        agreed = outcome_counts[winner] >= 2
                        outcome = winner if agreed else "unclear"
                        geometry_valid = (
                            outcome == "equivalent_same_direction" and same
                        ) or (
                            outcome == "equivalent_inverse" and reversed_pair
                        ) or (
                            outcome in {"left_entails_right", "right_entails_left"} and same
                        )
                        evidence_id = f"{left.edge_id}:pair_reconciliation:{right.edge_id}"
                        evidence.append(
                            ProbeEvidence(
                                evidence_id=evidence_id,
                                edge_id=left.edge_id,
                                stage="pair_reconciliation",
                                outcome=outcome,
                                request_ids=tuple(request_ids),
                                prompt_variants=tuple(
                                    (
                                        f"pair_reconciliation_vote_{index + 1}"
                                        if index < self.config.pair_reconciliation_votes else
                                        "pair_reconciliation_geometry_tiebreak"
                                    )
                                    for index in range(len(votes))
                                ),
                                details={
                                    "agreed": agreed,
                                    "geometry_valid": geometry_valid,
                                    "left_edge_id": left.edge_id,
                                    "right_edge_id": right.edge_id,
                                    "votes": [
                                        {
                                            "outcome": vote.outcome,
                                            "normalized_outcome": normalized,
                                            "reason": vote.reason,
                                        }
                                        for vote, normalized in zip(votes, normalized_outcomes)
                                    ],
                                },
                            )
                        )
                        if not agreed or not geometry_valid:
                            continue
                        if outcome in {"left_entails_right", "right_entails_left"}:
                            # Entailment is applied after all pair votes. Keeping it
                            # out of this sequential deletion pass prevents pair
                            # order from choosing the broader predicate.
                            continue
                        keep_left = self._compact_edge_score(left) >= self._compact_edge_score(right)
                        keep_index, remove_index = (
                            (left_index, right_index) if keep_left else (right_index, left_index)
                        )
                        kept, removed = edges[keep_index], edges[remove_index]
                        edges[keep_index] = replace(
                            kept,
                            probe_ids=tuple(dict.fromkeys((*kept.probe_ids, *removed.probe_ids, *request_ids))),
                            evidence_ids=tuple(dict.fromkeys((*kept.evidence_ids, *removed.evidence_ids, evidence_id))),
                            support_count=max(kept.support_count or 0, removed.support_count or 0) or None,
                        )
                        edges[remove_index] = replace(removed, status="superseded")
                        removed_indices.add(remove_index)
                        candidates_artifact = [
                            replace(
                                candidate,
                                state="rejected",
                                rejection_reason=f"pair_reconciliation:{outcome}",
                                evidence_ids=tuple(dict.fromkeys((*candidate.evidence_ids, evidence_id))),
                            )
                            if candidate.edge_id == removed.edge_id and candidate.state == "accepted"
                            else candidate
                            for candidate in candidates_artifact
                        ]

                # Exact equivalence is transitive, but the sequential pass above
                # may retain B and C after independently establishing A≡B and
                # A≡C. Close those evidence-backed components once per case,
                # then apply only unanimously directed strict entailments.
                edge_index_by_id = {edge.edge_id: index for index, edge in enumerate(edges)}
                parent = {edge_id: edge_id for edge_id in edge_index_by_id}

                def find_component(edge_id: str) -> str:
                    while parent[edge_id] != edge_id:
                        parent[edge_id] = parent[parent[edge_id]]
                        edge_id = parent[edge_id]
                    return edge_id

                def union_components(left_id: str, right_id: str) -> None:
                    left_root = find_component(left_id)
                    right_root = find_component(right_id)
                    if left_root != right_root:
                        parent[right_root] = left_root

                pair_items = [item for item in evidence if item.stage == "pair_reconciliation"]
                for item in pair_items:
                    if not item.details.get("agreed") or not item.details.get("geometry_valid"):
                        continue
                    left_id = str(item.details.get("left_edge_id", ""))
                    right_id = str(item.details.get("right_edge_id", ""))
                    if left_id not in parent or right_id not in parent:
                        continue
                    if item.outcome in {"equivalent_same_direction", "equivalent_inverse"}:
                        union_components(left_id, right_id)

                components: dict[str, list[int]] = {}
                for edge_id, edge_index in edge_index_by_id.items():
                    components.setdefault(find_component(edge_id), []).append(edge_index)
                component_keeper: dict[str, int] = {}
                for root, member_indices in components.items():
                    active_members = [
                        index for index in member_indices
                        if edges[index].status == "active" and edges[index].origin == "llm_probe"
                    ]
                    if not active_members:
                        continue
                    keep_index = max(active_members, key=lambda index: self._compact_edge_score(edges[index]))
                    component_keeper[root] = keep_index
                    component_evidence = [
                        item for item in pair_items
                        if item.outcome in {"equivalent_same_direction", "equivalent_inverse"}
                        and str(item.details.get("left_edge_id", "")) in parent
                        and str(item.details.get("right_edge_id", "")) in parent
                        and find_component(str(item.details["left_edge_id"])) == root
                        and find_component(str(item.details["right_edge_id"])) == root
                    ]
                    merged = edges[keep_index]
                    for remove_index in active_members:
                        if remove_index == keep_index:
                            continue
                        removed = edges[remove_index]
                        merged = replace(
                            merged,
                            probe_ids=tuple(dict.fromkeys((*merged.probe_ids, *removed.probe_ids))),
                            evidence_ids=tuple(dict.fromkeys((*merged.evidence_ids, *removed.evidence_ids))),
                            support_count=max(merged.support_count or 0, removed.support_count or 0) or None,
                        )
                        edges[remove_index] = replace(removed, status="superseded")
                        candidates_artifact = [
                            replace(
                                candidate,
                                state="rejected",
                                rejection_reason="pair_reconciliation:equivalence_closure",
                            )
                            if candidate.edge_id == removed.edge_id and candidate.state == "accepted"
                            else candidate
                            for candidate in candidates_artifact
                        ]
                    merged = replace(
                        merged,
                        evidence_ids=tuple(dict.fromkeys((
                            *merged.evidence_ids,
                            *(item.evidence_id for item in component_evidence),
                        ))),
                        probe_ids=tuple(dict.fromkeys((
                            *merged.probe_ids,
                            *(request_id for item in component_evidence for request_id in item.request_ids),
                        ))),
                    )
                    edges[keep_index] = merged

                dominance: set[tuple[str, str, str]] = set()
                for item in pair_items:
                    if not item.details.get("agreed") or not item.details.get("geometry_valid"):
                        continue
                    left_id = str(item.details.get("left_edge_id", ""))
                    right_id = str(item.details.get("right_edge_id", ""))
                    if left_id not in parent or right_id not in parent:
                        continue
                    left_root, right_root = find_component(left_id), find_component(right_id)
                    if left_root == right_root:
                        continue
                    if item.outcome == "left_entails_right":
                        dominance.add((left_root, right_root, item.evidence_id))
                    elif item.outcome == "right_entails_left":
                        dominance.add((right_root, left_root, item.evidence_id))
                dominance_pairs = {(stronger, weaker) for stronger, weaker, _ in dominance}
                for stronger, weaker, evidence_id in sorted(dominance):
                    if (weaker, stronger) in dominance_pairs:
                        continue
                    keep_index = component_keeper.get(stronger)
                    remove_index = component_keeper.get(weaker)
                    if keep_index is None or remove_index is None:
                        continue
                    if edges[keep_index].status != "active" or edges[remove_index].status != "active":
                        continue
                    edges[keep_index] = replace(
                        edges[keep_index],
                        evidence_ids=tuple(dict.fromkeys((*edges[keep_index].evidence_ids, evidence_id))),
                    )
                    removed = edges[remove_index]
                    edges[remove_index] = replace(removed, status="superseded")
                    candidates_artifact = [
                        replace(
                            candidate,
                            state="rejected",
                            rejection_reason="pair_reconciliation:strictly_entailed",
                            evidence_ids=tuple(dict.fromkeys((*candidate.evidence_ids, evidence_id))),
                        )
                        if candidate.edge_id == removed.edge_id and candidate.state == "accepted"
                        else candidate
                        for candidate in candidates_artifact
                    ]

        description = dict(self.prober.describe())
        metadata = CrawlMetadata(
            backend_type=str(description.get("backend_type", "unknown")),
            model_name=str(description.get("model_name", "unknown")),
            prompt_versions={
                "relation": RELATION_PROMPT_VERSION,
                "completion": COMPLETION_PROMPT_VERSION,
                "cove": COVE_PROMPT_VERSION,
                "fact": FACT_PROMPT_VERSION,
                "fact_cove": FACT_COVE_PROMPT_VERSION,
                "supplement_cove_v4": REPAIR_VERSION,
                    "relation_alignment": RELATION_ALIGNMENT_PROMPT_VERSION,
                    "relation_role": RELATION_ROLE_PROMPT_VERSION,
                    "relation_role_consistency": RELATION_ROLE_CONSISTENCY_PROMPT_VERSION,
                    "relation_geometry": RELATION_GEOMETRY_PROMPT_VERSION,
                    "relation_multiplicity": RELATION_MULTIPLICITY_PROMPT_VERSION,
                    "replay_conflict": REPLAY_CONFLICT_PROMPT_VERSION,
                    "entity_equivalence": ENTITY_EQUIVALENCE_PROMPT_VERSION,
            },
            config=self.config.to_dict(),
        )
        return LocalKnowledgeGraph(
            case_id=seed.case_id,
            guidance_mode=seed.guidance_mode,
            edits=seed.edits,
            edges=tuple(edges),
            evidence=tuple(evidence),
            metadata=metadata,
            probe_count=probe_count,
            truncated=truncated,
            truncation_reason=truncation_reason,
            candidates=tuple(candidates_artifact),
        )

    @staticmethod
    def _validate_response_id(expected: str, actual: str, case_id: int | str) -> None:
        if expected != actual:
            raise KGValidationError(
                f"case_id={case_id}: response request_id mismatch: expected={expected}, actual={actual}"
            )

    @staticmethod
    def _node_keys(edges: list[KGEdge]) -> set[str]:
        return {
            key
            for edge in edges
            for key in (canonical_entity_key(edge.subject), canonical_entity_key(edge.object))
        }

    def _profile_seed_entities(
        self,
        seed: CrawlSeed,
        next_request_id: Any,
        cache: dict[str, EntityRef],
    ) -> CrawlSeed:
        if self.config.entity_profile_mode == "off":
            return seed
        # Ground seed profiles only with pre-edit facts.  In particular, the
        # counterfactual new object must not be used to choose the subject's
        # sense.  Build the map first so an entity that is a new object in one
        # edit but a grounded subject/old object in another still receives the
        # non-counterfactual context regardless of edit order.
        grounding_by_entity: dict[str, list[ProfileGroundingFact]] = {}
        for edit in seed.edits:
            fact = ProfileGroundingFact(edit.subject, edit.relation, edit.old_object)
            for entity in (edit.subject, edit.old_object):
                grounding_by_entity.setdefault(canonical_entity_key(entity), []).append(fact)

        profiled_edits: list[KnowledgeEdit] = []
        for edit in seed.edits:
            profiled_edits.append(
                replace(
                    edit,
                    subject=self._profile_entity(
                        edit.subject,
                        seed,
                        next_request_id,
                        cache,
                        grounding_by_entity.get(canonical_entity_key(edit.subject), ()),
                    ),
                    old_object=self._profile_entity(
                        edit.old_object,
                        seed,
                        next_request_id,
                        cache,
                        grounding_by_entity.get(canonical_entity_key(edit.old_object), ()),
                    ),
                    new_object=self._profile_entity(
                        edit.new_object,
                        seed,
                        next_request_id,
                        cache,
                        grounding_by_entity.get(canonical_entity_key(edit.new_object), ()),
                    ),
                )
            )
        return replace(seed, edits=tuple(profiled_edits))

    def _profile_entity(
        self,
        entity: EntityRef,
        seed: CrawlSeed,
        next_request_id: Any,
        cache: dict[str, EntityRef],
        grounding_facts: tuple[ProfileGroundingFact, ...] | list[ProfileGroundingFact] = (),
    ) -> EntityRef:
        key = canonical_entity_key(entity)
        cached = cache.get(key)
        if cached is not None:
            return cached
        if entity.coarse_type or entity.simple_description:
            cache[key] = entity
            return entity
        describe_entity = getattr(self.prober, "describe_entity", None)
        if not callable(describe_entity):
            cache[key] = entity
            return entity
        request = EntityProfileRequest(
            request_id=next_request_id("entity-profile"),
            case_id=seed.case_id,
            entity=entity,
            guidance_mode=seed.guidance_mode,
            guidance_questions=seed.guidance_questions,
            sampling_seed=self.config.sampling_seed,
            entity_language_policy=self.config.entity_language_policy,
            grounding_facts=tuple(grounding_facts)[:3],
        )
        response = describe_entity(request)
        if not isinstance(response, EntityProfileResponse):
            raise KGValidationError(f"case_id={seed.case_id}: invalid entity profile response type")
        self._validate_response_id(request.request_id, response.request_id, seed.case_id)
        if response.entity.external_id is not None and response.entity.external_id != entity.external_id:
            raise KGValidationError(f"case_id={seed.case_id}: entity profile returned an external ID")
        cache[key] = response.entity
        return response.entity


    @staticmethod
    def _endpoint_usability_rejection(entity: EntityRef) -> dict[str, Any] | None:
        """Reject non-denoting graph nodes without judging the proposed world fact.

        This deliberately checks node usability, not whether an entity/relation is true. It
        is relation-agnostic and leaves named entities plus ordinary literal values intact.
        """
        label = normalize_text(entity.label)
        key = normalize_relation_surface(label)
        placeholder_labels = {
            "unknown", "unspecified", "not specified", "not known", "n a", "none",
            "someone", "somebody", "something", "various", "multiple", "other",
        }
        if key in placeholder_labels:
            return {
                "category": "placeholder",
                "reason": "endpoint is a generic, missing-value, or set placeholder rather than a denoting node",
                "label": label,
            }

        coarse_type = (
            normalize_relation_surface(entity.coarse_type)
            if entity.coarse_type else ""
        )
        generic_heads = {
            "person", "people", "individual", "individuals", "employee", "employees", "staff",
            "organization", "institution", "place", "location", "country", "city", "universe",
            "work", "film", "book", "event", "language", "currency", "role", "position",
        }
        generic_modifiers = {"unknown", "unspecified", "generic", "fictional", "various", "other"}
        label_tokens = key.split()
        generic_label = (
            len(label_tokens) == 1 and label_tokens[0] in generic_heads
        ) or (
            len(label_tokens) == 2
            and label_tokens[0] in generic_modifiers
            and label_tokens[1] in generic_heads
        )
        if generic_label:
            return {
                "category": "generic_class",
                "reason": "endpoint names a generic class/set rather than a specific entity",
                "label": label,
                "coarse_type": entity.coarse_type,
            }
        if coarse_type in {
            "position", "role", "job title", "office", "profession", "occupation",
        }:
            return {
                "category": "role_or_office",
                "reason": "endpoint profile denotes a role/office rather than its concrete holder",
                "label": label,
                "coarse_type": entity.coarse_type,
            }

        # Explanatory answers sometimes concatenate several values into one pseudo-node.
        # Require both conjunction and parenthetical structure to avoid rejecting ordinary
        # named entities that happen to contain either feature on its own.
        if " and " in label.casefold() and label.count("(") >= 1 and label.count(")") >= 1:
            return {
                "category": "composite_explanation",
                "reason": "endpoint combines multiple explained values instead of naming one node",
                "label": label,
            }
        return None

    @staticmethod
    def _resolve_entity(entity: EntityRef, known: list[EntityRef]) -> EntityRef:
        def merge_profile(base: EntityRef, extra: EntityRef) -> EntityRef:
            if (
                base.coarse_type == extra.coarse_type
                and base.simple_description == extra.simple_description
            ):
                return base
            return replace(
                base,
                coarse_type=base.coarse_type or extra.coarse_type,
                simple_description=base.simple_description or extra.simple_description,
            )

        matches = [item for item in known if item.label.casefold() == entity.label.casefold()]
        by_id = {
            item.external_id.casefold(): item
            for item in matches
            if item.external_id is not None
        }
        if entity.external_id is not None:
            return merge_profile(by_id[entity.external_id.casefold()], entity) if entity.external_id.casefold() in by_id else entity
        if len(by_id) == 1:
            return merge_profile(next(iter(by_id.values())), entity)
        label_only = [item for item in matches if item.external_id is None]
        return merge_profile(label_only[0], entity) if label_only else entity

    @staticmethod
    def _resolve_relation(relation: RelationRef, known: list[RelationRef]) -> RelationRef:
        relation_key = normalize_relation_surface(relation.label)
        matches = [
            item for item in known
            if normalize_relation_surface(item.label) == relation_key
        ]
        by_id = {
            item.external_id.casefold(): item
            for item in matches
            if item.external_id is not None
        }
        if relation.external_id is not None:
            return by_id.get(relation.external_id.casefold(), relation)
        if len(by_id) == 1:
            return next(iter(by_id.values()))
        label_only = [item for item in matches if item.external_id is None]
        return label_only[0] if label_only else relation

    @staticmethod
    def _resolve_aligned_fact_relation(relation: RelationRef, known: list[RelationRef]) -> RelationRef:
        """Resolve fact-first relations by detailed/canonical meaning, never by raw label."""
        semantic_label = relation.canonical_label or relation.detailed_label
        if semantic_label is None:
            return relation
        semantic_key = normalize_relation_surface(semantic_label)
        matches = [
            item for item in known
            if LocalKGCrawler._relation_semantic_key(item) == semantic_key
        ]
        if not matches:
            matches = [
                item for item in known
                if (
                    (canonical := canonical_mquake_relation(item.label)) is not None
                    and normalize_relation_surface(canonical.detailed_relation) == semantic_key
                )
            ]
        if len(matches) == 1:
            matched = matches[0]
            return replace(
                matched,
                detailed_label=relation.detailed_label,
                canonical_label=relation.canonical_label or matched.canonical_label,
            )
        return relation

    @staticmethod
    def _relation_semantic_key(relation: RelationRef) -> str | None:
        semantic_label = relation.canonical_label or relation.detailed_label
        if semantic_label is None:
            return None
        return normalize_relation_surface(semantic_label)

    @staticmethod
    def _canonicalized_aligned_relation(relation: RelationRef, canonical_relation: str) -> RelationRef:
        """Use the canonical directed phrase as the active KG relation surface.

        The model's raw/detailed wording remains available in relation-alignment
        evidence. Once alignment succeeds, the KG edge itself should read in the
        same direction as the stored subject/object pair; otherwise downstream
        tools can accidentally interpret an inverse detailed phrase as active.
        """
        return replace(
            relation,
            detailed_label=canonical_relation,
            canonical_label=canonical_relation,
        )

    def _enrich_seed(self, seed: CrawlSeed) -> CrawlSeed:
        entities = [
            entity
            for edit in seed.edits
            for entity in (edit.subject, edit.old_object, edit.new_object)
        ]
        relations = [edit.relation for edit in seed.edits]
        edits = tuple(
            replace(
                edit,
                subject=self._resolve_entity(edit.subject, entities),
                relation=self._resolve_relation(edit.relation, relations),
                old_object=self._resolve_entity(edit.old_object, entities),
                new_object=self._resolve_entity(edit.new_object, entities),
            )
            for edit in seed.edits
        )
        return replace(seed, edits=edits)

    def _aggregate_candidates(
        self,
        responses: list[tuple[CompletionProbeRequest, Any]],
        known_entities: list[EntityRef],
    ) -> list[tuple[EntityRef, int]]:
        order: list[str] = []
        values: dict[str, EntityRef] = {}
        counts: dict[str, int] = {}
        for _, response in responses:
            seen_in_sample: set[str] = set()
            for raw_entity in response.entities:
                if raw_entity.external_id is not None:
                    raise KGValidationError("prober returned an external entity ID")
                entity = self._resolve_entity(raw_entity, known_entities)
                key = canonical_entity_key(entity)
                if key in seen_in_sample:
                    continue
                seen_in_sample.add(key)
                if key not in values:
                    values[key] = entity
                    order.append(key)
                counts[key] = counts.get(key, 0) + 1
        return [(values[key], counts[key]) for key in order]

    def _aggregate_relations(
        self,
        responses: list[tuple[RelationProbeRequest, RelationProbeResponse]],
    ) -> tuple[RelationRef, ...]:
        result: list[RelationRef] = []
        seen: set[str] = set()
        max_response_size = max((len(response.relations) for _, response in responses), default=0)
        for relation_index in range(max_response_size):
            for _, response in responses:
                if relation_index >= len(response.relations):
                    continue
                relation = response.relations[relation_index]
                key = normalize_relation_surface(relation.label)
                if key in seen:
                    continue
                result.append(relation)
                seen.add(key)
                if len(result) >= self.config.max_relations_per_entity:
                    return tuple(result)
        return tuple(result)

    @classmethod
    def _clean_fact_relation(
        cls,
        relation: RelationRef,
        subject: EntityRef,
        object_: EntityRef,
    ) -> tuple[RelationRef, str | None, dict[str, Any], str | None]:
        detailed_relation = relation.detailed_label
        if detailed_relation is None:
            return (
                relation,
                None,
                {"action": "dropped", "reason": "missing_detailed_relation"},
                "missing_detailed_relation",
            )
        cleaned_relation, details = cls._clean_detailed_relation(
            detailed_relation,
            subject,
            object_,
        )
        if cleaned_relation is None:
            return (
                replace(relation, detailed_label=None, canonical_label=None),
                None,
                details,
                "malformed_detailed_relation",
            )
        if cleaned_relation != detailed_relation:
            return (
                replace(relation, detailed_label=cleaned_relation, canonical_label=None),
                cleaned_relation,
                details,
                None,
            )
        return relation, cleaned_relation, details, None

    @classmethod
    def _clean_detailed_relation(
        cls,
        detailed_relation: str,
        subject: EntityRef,
        object_: EntityRef,
    ) -> tuple[str | None, dict[str, Any]]:
        raw = unicodedata.normalize("NFKC", detailed_relation)
        has_arrow = bool(re.search(r"(?:--+>|[-=]+>|→|⇒|⟶|⟹)", raw))
        has_sentence_punctuation = bool(re.search(r"[.!?;]", raw))
        arrow_scrubbed = re.sub(r"\s*(?:--+>|[-=]+>|→|⇒|⟶|⟹)\s*", " ", raw)
        arrow_scrubbed = re.sub(r"[\"'`]+", "", arrow_scrubbed)
        initial_surface = cls._relation_phrase_surface(arrow_scrubbed)
        # Preserve the complete endpoint label here. Relation-phrase
        # normalization removes articles such as "A", which would turn an
        # endpoint like "Coach A" into the generic token "coach" and falsely
        # reject a valid predicate such as "has head coach".
        subject_surface = cls._endpoint_surface(subject.label)
        object_surface = cls._endpoint_surface(object_.label)
        contains_subject = cls._surface_contains_phrase(initial_surface, subject_surface)
        contains_object = cls._surface_contains_phrase(initial_surface, object_surface)
        endpoint_order = cls._endpoint_order(initial_surface, subject_surface, object_surface)

        cleaned_surface = initial_surface
        endpoint_surfaces = [
            surface for surface in {subject_surface, object_surface}
            if cls._surface_contains_phrase(cleaned_surface, surface)
        ]
        for endpoint_surface in sorted(endpoint_surfaces, key=len, reverse=True):
            cleaned_surface = cls._remove_surface_phrase(cleaned_surface, endpoint_surface)
        cleaned_surface = re.sub(
            r"\b(anchor|entity|neighbor|subject|object|predicate|relation)\b",
            " ",
            cleaned_surface,
        )
        cleaned_surface = " ".join(cleaned_surface.split())

        details: dict[str, Any] = {
            "action": "unchanged",
            "reason": None,
            "had_arrow": has_arrow,
            "had_sentence_punctuation": has_sentence_punctuation,
            "contained_subject": contains_subject,
            "contained_object": contains_object,
            "endpoint_order": endpoint_order,
        }
        # Endpoint-bearing or arrow-bearing strings are extraction artifacts,
        # not reusable predicates. Earlier versions attempted to remove the
        # endpoint and salvage a prefix, but that can silently change the
        # generated meaning (for example, a complete mini-triple becoming an
        # unrelated short relation). Reject the fact generically and let other
        # independent samples recall a well-formed version.
        if has_arrow:
            details.update(
                {
                    "action": "dropped",
                    "reason": "relation_contains_arrow_or_triple_fragment",
                    "candidate_cleaned_relation": cleaned_surface,
                }
            )
            return None, details
        if contains_subject or contains_object:
            details.update(
                {
                    "action": "dropped",
                    "reason": "relation_contains_endpoint_label",
                    "candidate_cleaned_relation": cleaned_surface,
                }
            )
            return None, details
        if cleaned_surface != initial_surface:
            details["action"] = "cleaned"
        compressed_surface = cls._compress_relation_phrase(cleaned_surface)
        if compressed_surface != cleaned_surface:
            details["action"] = "cleaned"
            details["compressed_from"] = cleaned_surface
            details["compressed_relation"] = compressed_surface
            cleaned_surface = compressed_surface

        drop_reason = cls._detailed_relation_drop_reason(
            cleaned_surface,
            subject_surface=subject_surface,
            object_surface=object_surface,
            endpoint_removed=contains_subject or contains_object,
            endpoint_order=endpoint_order,
            had_sentence_punctuation=has_sentence_punctuation,
        )
        if drop_reason is not None:
            details.update(
                {
                    "action": "dropped",
                    "reason": drop_reason,
                    "candidate_cleaned_relation": cleaned_surface,
                }
            )
            return None, details

        normalized_original = cls._relation_phrase_surface(detailed_relation)
        if cleaned_surface != normalized_original:
            details["cleaned_relation"] = cleaned_surface
        return cleaned_surface, details

    @classmethod
    def _compress_relation_phrase(cls, surface: str) -> str:
        """Conservatively trim reusable predicate prefixes from sentence tails."""
        if not surface:
            return surface
        prefix_rules = (
            "has founder",
            "has founders",
            "has holy book",
            "has sacred text",
            "has scripture",
            "has place of worship",
            "has headquarters in",
            "has official language",
            "has country of origin",
            "has country of citizenship",
            "has nationality",
            "has citizenship",
            "managed team",
            "coached team",
            "plays position",
            "speaks writes or signs",
        )
        for prefix in prefix_rules:
            if surface == prefix or surface.startswith(f"{prefix} "):
                return prefix
        return surface

    @classmethod
    def _detailed_relation_drop_reason(
        cls,
        surface: str,
        *,
        subject_surface: str,
        object_surface: str,
        endpoint_removed: bool,
        endpoint_order: str | None,
        had_sentence_punctuation: bool,
    ) -> str | None:
        if not surface:
            return "empty_after_endpoint_cleanup"
        if surface in {subject_surface, object_surface}:
            return "relation_equals_endpoint"
        tokens = surface.split()
        if len(surface) > 80 or len(tokens) > 10:
            return "too_long_for_reusable_predicate"
        if endpoint_removed and len(tokens) > 5:
            return "endpoint_context_left_non_predicate_tail"
        if endpoint_order == "object_before_subject":
            return "endpoint_order_contradicts_slot_direction"
        if had_sentence_punctuation and len(tokens) > 4:
            return "sentence_like_relation"
        if cls._has_relation_repetition_noise(tokens, surface):
            return "repetitive_relation_noise"
        if not any(char.isalnum() for char in surface):
            return "no_alphanumeric_relation_content"
        return None

    @staticmethod
    def _has_relation_repetition_noise(tokens: list[str], surface: str) -> bool:
        if len(tokens) < 6:
            return False
        non_stop_tokens = [
            token for token in tokens
            if token not in {"of", "in", "to", "the", "a", "an", "and", "or"}
        ]
        if non_stop_tokens:
            most_common = Counter(non_stop_tokens).most_common(1)[0][1]
            if most_common >= 4:
                return True
            if len(set(non_stop_tokens)) / len(non_stop_tokens) < 0.45:
                return True
        return bool(re.search(r"(.{10,})\1", surface))

    @classmethod
    def _relation_phrase_surface(cls, value: str) -> str:
        surface = unicodedata.normalize("NFKC", value)
        surface = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", surface)
        surface = re.sub(r"[_\-]+", " ", surface)
        surface = re.sub(r"[^\w\s]", " ", surface)
        surface = re.sub(r"\b(the|a|an)\b", " ", surface, flags=re.IGNORECASE)
        return " ".join(surface.casefold().split())

    @classmethod
    def _safe_entity_surface(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            return ""
        return cls._entity_surface(value)

    @staticmethod
    def _endpoint_surface(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            return ""
        surface = unicodedata.normalize("NFKC", value)
        surface = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", surface)
        surface = re.sub(r"[_\-]+", " ", surface)
        surface = re.sub(r"[^\w\s]", " ", surface)
        return " ".join(surface.casefold().split())

    @staticmethod
    def _surface_contains_phrase(surface: str, phrase: str) -> bool:
        if not surface or not phrase:
            return False
        return re.search(r"(?:^|\s)" + re.escape(phrase) + r"(?:\s|$)", surface) is not None

    @classmethod
    def _endpoint_order(cls, surface: str, subject_surface: str, object_surface: str) -> str | None:
        subject_span = cls._surface_phrase_span(surface, subject_surface)
        object_span = cls._surface_phrase_span(surface, object_surface)
        if subject_span is None or object_span is None:
            return None
        if subject_span[0] < object_span[0]:
            return "subject_before_object"
        if object_span[0] < subject_span[0]:
            return "object_before_subject"
        return "overlap"

    @staticmethod
    def _surface_phrase_span(surface: str, phrase: str) -> tuple[int, int] | None:
        if not surface or not phrase:
            return None
        match = re.search(r"(?:^|\s)(" + re.escape(phrase) + r")(?:\s|$)", surface)
        if match is None:
            return None
        return match.span(1)

    @classmethod
    def _remove_surface_phrase(cls, surface: str, phrase: str) -> str:
        if not surface or not phrase:
            return surface
        pattern = r"(?:^|\s)" + re.escape(phrase) + r"(?:\s|$)"
        return " ".join(re.sub(pattern, " ", surface).split())

    @classmethod
    def _diversify_facts(
        cls,
        facts: tuple[Any, ...],
        *,
        frontier: EntityRef,
        max_per_relation: int,
    ) -> tuple[Any, ...]:
        if max_per_relation <= 0:
            return facts
        counts: dict[str, int] = {}
        result: list[Any] = []
        for fact in facts:
            key = cls._fact_relation_diversity_key(fact, frontier)
            count = counts.get(key, 0)
            if count >= max_per_relation:
                continue
            result.append(fact)
            counts[key] = count + 1
        return tuple(result)

    @classmethod
    def _fact_relation_diversity_key(cls, fact: Any, frontier: EntityRef) -> str:
        if fact.relation.detailed_label is None:
            return "__missing_detailed_relation__"
        surface = fact.relation.detailed_label
        surface = cls._remove_entity_surface(surface, frontier.label)
        surface = cls._remove_entity_surface(surface, fact.neighbor.label)
        key = cls._relation_phrase_surface(surface)
        if not key:
            key = "__malformed_or_missing_detailed_relation__"
        tokens = key.split()
        if len(tokens) > 5:
            key = " ".join(tokens[:5])
        return key or "__malformed_or_missing_detailed_relation__"

    @classmethod
    def _remove_entity_surface(cls, surface: str, entity_label: str) -> str:
        normalized_surface = cls._relation_phrase_surface(surface)
        normalized_entity = cls._safe_entity_surface(entity_label)
        if not normalized_entity:
            return surface
        return cls._remove_surface_phrase(normalized_surface, normalized_entity)

    def _relation_source(self, relation: RelationRef) -> str:
        label = normalize_relation_surface(relation.label)
        if any(normalize_relation_surface(item.label) == label for item in self.config.relation_catalog):
            return "mquake_schema"
        return "model_induced"

    @staticmethod
    def _relation_alignment_candidates(
        seed: CrawlSeed,
        schema_mode: CanonicalSchemaMode = "mquake",
    ) -> tuple[RelationAlignmentCandidate, ...]:
        candidates: list[RelationAlignmentCandidate] = []
        seen: set[tuple[str, str]] = set()

        def add(canonical_relation: str, inverse_relation: str) -> None:
            candidate = RelationAlignmentCandidate(canonical_relation, inverse_relation)
            key = (
                normalize_relation_surface(candidate.canonical_relation),
                normalize_relation_surface(candidate.inverse_relation),
            )
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)

        if schema_mode == "mquake":
            for item in CANONICAL_MQUAKE_RELATIONS.values():
                add(item.detailed_relation, item.inverse_detailed_relation)
        elif schema_mode == "edit_relations_only":
            for edit in seed.edits:
                canonical = edit.relation.canonical_label or edit.relation.detailed_label
                if canonical is None:
                    continue
                inverse = None
                for item in CANONICAL_MQUAKE_RELATIONS.values():
                    if normalize_relation_surface(item.detailed_relation) == normalize_relation_surface(canonical):
                        inverse = item.inverse_detailed_relation
                        break
                if inverse is not None:
                    add(canonical, inverse)
        elif schema_mode != "none":
            raise KGValidationError(f"unsupported canonical schema mode={schema_mode}")
        return tuple(candidates)

    @classmethod
    def _deterministic_relation_alignment(
        cls,
        detailed_relation: str,
        candidates: tuple[RelationAlignmentCandidate, ...],
        *,
        allow_aliases: bool = False,
    ) -> RelationAlignmentResponse:
        detailed_key = normalize_relation_surface(detailed_relation)
        matches: list[tuple[RelationAlignmentCandidate, str]] = []
        for candidate in candidates:
            if detailed_key == normalize_relation_surface(candidate.canonical_relation):
                matches.append((candidate, "same"))
            if detailed_key == normalize_relation_surface(candidate.inverse_relation):
                matches.append((candidate, "reversed"))
        unique = {
            (item.canonical_relation, direction): (item, direction)
            for item, direction in matches
        }
        if len(unique) == 1:
            candidate, direction = next(iter(unique.values()))
            return RelationAlignmentResponse(
                request_id="deterministic-relation-alignment",
                status="mapped",
                canonical_relation=candidate.canonical_relation,
                direction=direction,
                reason="detailed_relation exactly matched a canonical or inverse relation phrase",
                raw_text="",
                backend_type="deterministic",
                model_name="rule",
            )
        if len(unique) > 1:
            return RelationAlignmentResponse(
                request_id="deterministic-relation-alignment",
                status="ambiguous",
                canonical_relation=None,
                direction=None,
                reason="detailed_relation exactly matched multiple canonical relation phrases",
                raw_text="",
                backend_type="deterministic",
                model_name="rule",
            )
        # Legacy deterministic ablations may retain their fixed alias rules.
        # The normal LLM-supported pipeline only bypasses voting for exact
        # canonical/inverse phrase matches; heuristic aliases must undergo the
        # same strict pairwise judgment as every other paraphrase.
        if allow_aliases:
            alias_response = cls._alias_relation_alignment(detailed_relation, candidates)
            if alias_response is not None:
                return alias_response
        return RelationAlignmentResponse(
            request_id="deterministic-relation-alignment",
            status="no_match",
            canonical_relation=None,
            direction=None,
            reason="detailed_relation did not exactly match a canonical or inverse relation phrase",
            raw_text="",
            backend_type="deterministic",
            model_name="rule",
        )

    @staticmethod
    def _relation_alignment_consensus(
        votes: list[RelationAlignmentResponse], *, fallback_request_id: str,
        source_relation: str | None = None,
        implication_modes: list[str] | None = None,
    ) -> tuple[RelationAlignmentResponse, dict[str, Any]]:
        if not votes:
            raise KGValidationError("relation alignment consensus requires at least one vote")
        if implication_modes is not None and len(implication_modes) != len(votes):
            raise KGValidationError("relation alignment implication modes must match vote count")

        modes = implication_modes or ["symmetric_equivalence"] * len(votes)

        def vote_dict(index: int, vote: RelationAlignmentResponse) -> dict[str, Any]:
            return {
                "implication_mode": modes[index],
                "status": vote.status,
                "canonical_relation": vote.canonical_relation,
                "inverse_relation": vote.inverse_relation,
                "direction": vote.direction or "none",
                "source_subject_role": vote.source_subject_role,
                "source_object_role": vote.source_object_role,
                "role_geometry_valid": LocalKGCrawler._alignment_role_geometry_valid(vote),
                "reason": vote.reason,
            }

        def signature(vote: RelationAlignmentResponse) -> tuple[str, str, str, str]:
            return (
                vote.status,
                normalize_relation_surface(vote.canonical_relation)
                if vote.canonical_relation else "",
                normalize_relation_surface(vote.inverse_relation)
                if vote.inverse_relation else "",
                vote.direction or "none",
            )

        # For a model-induced relation, the two votes independently judge
        # forward validity. Their optional inverse wording is an annotation,
        # not part of forward identity. Requiring exact inverse wording made
        # semantically identical answers such as "was acted in" and "was
        # acted in by" fail consensus, while mapped candidates could simply
        # copy a shared string.
        if all(vote.status == "new_relation" and vote.direction == "same" for vote in votes):
            canonical = normalize_text(source_relation or votes[0].canonical_relation or "")
            inverse_keys = {
                normalize_relation_surface(vote.inverse_relation)
                for vote in votes if vote.inverse_relation
            }
            inverse_agreed = len(inverse_keys) == 1 and all(vote.inverse_relation for vote in votes)
            inverse = votes[0].inverse_relation if inverse_agreed else None
            details = {
                "vote_count": len(votes),
                "agreed": True,
                "forward_agreed": True,
                "inverse_agreed": inverse_agreed,
                "implication_complete": set(modes) >= {
                    "source_to_candidate", "candidate_to_source"
                },
                "votes": [vote_dict(index, vote) for index, vote in enumerate(votes)],
            }
            return (
                RelationAlignmentResponse(
                    request_id=fallback_request_id,
                    status="new_relation",
                    canonical_relation=canonical,
                    inverse_relation=inverse,
                    direction="same",
                    reason=(
                        "independent votes agreed that the source is a valid distinct directed relation; "
                        + ("inverse wording agreed" if inverse_agreed else "inverse wording left unresolved")
                    ),
                    raw_text="",
                    backend_type="consensus",
                    model_name=votes[0].model_name,
                ),
                details,
            )

        signatures = [signature(vote) for vote in votes]
        implication_complete = (
            implication_modes is None
            or set(modes) >= {"source_to_candidate", "candidate_to_source"}
        )
        mapped_geometry_valid = all(
            vote.status != "mapped" or LocalKGCrawler._alignment_role_geometry_valid(vote)
            for vote in votes
        )
        agreed = len(set(signatures)) == 1 and implication_complete and mapped_geometry_valid
        details = {
            "vote_count": len(votes),
            "agreed": agreed,
            "implication_complete": implication_complete,
            "mapped_role_geometry_valid": mapped_geometry_valid,
            "votes": [vote_dict(index, vote) for index, vote in enumerate(votes)],
        }
        if agreed:
            return votes[0], details
        # A one-way implication, or two checks that disagree on geometry, is
        # not strict equivalence. Preserve the source predicate as a distinct
        # case-local identity rather than forcing a mapping or discarding the
        # underlying fact.
        if implication_modes is not None and any(
            vote.status in {"mapped", "new_relation"} for vote in votes
        ):
            canonical = normalize_text(source_relation or "")
            if canonical:
                return (
                    RelationAlignmentResponse(
                        request_id=fallback_request_id,
                        status="new_relation",
                        canonical_relation=canonical,
                        direction="same",
                        reason=(
                            "bidirectional implication was incomplete, disagreed on direction, or failed "
                            "explicit endpoint-role geometry; "
                            "preserve the source detailed relation without merging"
                        ),
                        raw_text="",
                        backend_type="consensus",
                        model_name=votes[0].model_name,
                    ),
                    details,
                )
        return (
            RelationAlignmentResponse(
                request_id=fallback_request_id,
                status="ambiguous",
                canonical_relation=None,
                direction=None,
                reason="independent relation-alignment votes disagreed; preserve the detailed relation without merging",
                raw_text="",
                backend_type="consensus",
                model_name=votes[0].model_name,
            ),
            details,
        )

    @staticmethod
    def _alignment_role_geometry_valid(response: RelationAlignmentResponse) -> bool:
        """Require an independently stated endpoint-role mapping for live mapped responses.

        Legacy/deterministic responses have no role fields and remain compatible. Live v13
        responses always contain them because the strict JSON schema requires both fields.
        """
        roles = (response.source_subject_role, response.source_object_role)
        if roles == (None, None):
            return True
        expected = (
            ("canonical_subject", "canonical_object")
            if response.direction == "same"
            else ("canonical_object", "canonical_subject")
            if response.direction == "reversed"
            else ("none", "none")
        )
        return roles == expected

    @staticmethod
    def _relation_role_details(response: RelationRoleResponse | None) -> dict[str, Any] | None:
        if response is None:
            return None
        return {
            "status": response.status,
            "subject_role": response.subject_role,
            "object_role": response.object_role,
            "subject_type_constraint": response.subject_type_constraint,
            "object_type_constraint": response.object_type_constraint,
            "inverse_relation": response.inverse_relation,
            "forward_template": response.forward_template,
            "inverse_template": response.inverse_template,
            "reason": response.reason,
            "request_id": response.request_id,
            "prompt_version": response.prompt_version,
        }

    @staticmethod
    def _relation_geometry_details(
        response: _RoleGeometry | None,
    ) -> dict[str, Any] | None:
        if response is None:
            return None
        def check_details(items: tuple[RelationGeometryResponse, ...]) -> list[dict[str, Any]]:
            result = []
            for item in items:
                result.append({
                    "status": item.status,
                    "subject_slot_valid": item.subject_slot_valid,
                    "object_slot_valid": item.object_slot_valid,
                    "reason": item.reason,
                    "request_id": item.request_id,
                    "prompt_version": item.prompt_version,
                })
            return result
        return {
            "same_valid": response.same_valid,
            "reversed_valid": response.reversed_valid,
            "geometry": response.geometry,
            "same_checks": check_details(response.same),
            "reversed_checks": check_details(response.reversed),
            "prompt_version": RELATION_GEOMETRY_PROMPT_VERSION,
        }

    @classmethod
    def _alias_relation_alignment(
        cls,
        detailed_relation: str,
        candidates: tuple[RelationAlignmentCandidate, ...],
    ) -> RelationAlignmentResponse | None:
        surface = cls._relation_phrase_surface(detailed_relation)
        if not surface:
            return None

        def mapped(
            canonical_relation: str,
            direction: str,
            *,
            reason: str,
        ) -> RelationAlignmentResponse | None:
            candidate = cls._candidate_by_canonical(candidates, canonical_relation)
            if candidate is None:
                return None
            return RelationAlignmentResponse(
                request_id="deterministic-relation-alignment",
                status="mapped",
                canonical_relation=candidate.canonical_relation,
                direction=direction,
                reason=reason,
                raw_text="",
                backend_type="deterministic",
                model_name="rule",
            )

        citizenship_direction = cls._citizenship_alias_direction(surface)
        if citizenship_direction is not None:
            response = mapped(
                "is citizen of",
                citizenship_direction,
                reason="detailed_relation matched a citizenship/nationality alias",
            )
            if response is not None:
                return response

        notable_work_direction = cls._notable_work_alias_direction(surface)
        if notable_work_direction is not None:
            response = mapped(
                "has notable work",
                notable_work_direction,
                reason="detailed_relation matched a notable-work/authored-work alias",
            )
            if response is not None:
                return response

        author_direction = cls._author_alias_direction(surface)
        if author_direction is not None:
            response = mapped(
                "has author",
                author_direction,
                reason="detailed_relation matched an authorship alias",
            )
            if response is not None:
                return response

        founder_direction = cls._founder_alias_direction(surface)
        if founder_direction is not None:
            response = mapped(
                "was founded by",
                founder_direction,
                reason="detailed_relation matched a founder/founding alias",
            )
            if response is not None:
                return response

        born_direction = cls._birthplace_alias_direction(surface)
        if born_direction is not None:
            response = mapped(
                "was born in",
                born_direction,
                reason="detailed_relation matched a birthplace alias",
            )
            if response is not None:
                return response

        death_direction = cls._deathplace_alias_direction(surface)
        if death_direction is not None:
            response = mapped(
                "died in",
                death_direction,
                reason="detailed_relation matched a place-of-death alias",
            )
            if response is not None:
                return response

        continent_direction = cls._continent_alias_direction(surface)
        if continent_direction is not None:
            response = mapped(
                "is located on continent",
                continent_direction,
                reason="detailed_relation explicitly matched a continent-location alias",
            )
            if response is not None:
                return response

        return None

    @classmethod
    def _guard_relation_alignment_response(
        cls,
        response: RelationAlignmentResponse,
        detailed_relation: str,
        subject: EntityRef,
        object_: EntityRef,
        candidates: tuple[RelationAlignmentCandidate, ...],
        original_direction: Direction = "outgoing",
        relation_cleanup: Mapping[str, Any] | None = None,
        raw_relation: str | None = None,
    ) -> tuple[RelationAlignmentResponse, dict[str, Any] | None]:
        if response.status != "mapped" or response.canonical_relation is None:
            return response, None
        candidate = cls._candidate_by_canonical(candidates, response.canonical_relation)
        if candidate is None:
            return response, None
        surface = cls._relation_phrase_surface(detailed_relation)
        canonical_surface = cls._relation_phrase_surface(candidate.canonical_relation)

        schema_attraction_guard = cls._schema_attraction_guard(surface, canonical_surface)
        if schema_attraction_guard is not None:
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=(
                    f"{response.reason}; guarded no_match: {schema_attraction_guard['reason']}"
                ),
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": schema_attraction_guard["guard"],
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "detailed_relation": surface,
                "subject": subject.to_dict(),
                "object": object_.to_dict(),
            }

        slot_guard = cls._slot_direction_guard(
            surface,
            canonical_surface,
            original_direction,
            response.direction,
            relation_cleanup=relation_cleanup,
        )
        if slot_guard is not None:
            if slot_guard.get("action") == "repaired_direction":
                repaired = replace(
                    response,
                    direction=slot_guard["repaired_direction"],
                    reason=f"{response.reason}; guarded direction repair: {slot_guard['reason']}",
                )
                return repaired, {
                    "action": "repaired_direction",
                    "guard": slot_guard["guard"],
                    "original_canonical_relation": response.canonical_relation,
                    "original_direction": response.direction,
                    "repaired_direction": slot_guard["repaired_direction"],
                    "probe_direction": original_direction,
                    "detailed_relation": surface,
                    "relation_cleanup": dict(relation_cleanup or {}),
                    "subject": subject.to_dict(),
                    "object": object_.to_dict(),
                }
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=f"{response.reason}; guarded no_match: {slot_guard['reason']}",
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": slot_guard["guard"],
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "probe_direction": original_direction,
                "detailed_relation": surface,
                "relation_cleanup": dict(relation_cleanup or {}),
                "subject": subject.to_dict(),
                "object": object_.to_dict(),
            }

        provenance_guard = cls._relation_field_consistency_guard(
            raw_relation,
            surface,
            canonical_surface,
        )
        if provenance_guard is not None:
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=f"{response.reason}; guarded no_match: {provenance_guard['reason']}",
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": provenance_guard["guard"],
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "probe_direction": original_direction,
                "raw_relation": raw_relation,
                "detailed_relation": surface,
                "subject": subject.to_dict(),
                "object": object_.to_dict(),
            }

        citizenship_direction = cls._citizenship_alias_direction(surface)
        if canonical_surface == "is citizen of" and citizenship_direction is not None:
            if response.direction == citizenship_direction:
                return response, None
            repaired = replace(
                response,
                direction=citizenship_direction,
                reason=(
                    f"{response.reason}; guarded direction repair: citizenship/nationality wording "
                    f"requires direction={citizenship_direction}"
                ),
            )
            return repaired, {
                "action": "repaired_direction",
                "guard": "citizenship_alias_direction",
                "original_direction": response.direction,
                "repaired_direction": citizenship_direction,
                "detailed_relation": surface,
            }

        if canonical_surface == "is located on continent" and cls._is_generic_non_continent_location(surface):
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=(
                    f"{response.reason}; guarded no_match: generic location or containment wording "
                    "does not specify a continent relation"
                ),
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": "generic_location_not_continent",
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "detailed_relation": surface,
                "subject": subject.to_dict(),
                "object": object_.to_dict(),
            }

        notable_work_direction = cls._notable_work_alias_direction(surface)
        if canonical_surface == "has creator" and notable_work_direction is not None:
            notable_work_candidate = cls._candidate_by_canonical(candidates, "has notable work")
            if notable_work_candidate is not None:
                remapped = replace(
                    response,
                    canonical_relation=notable_work_candidate.canonical_relation,
                    direction=notable_work_direction,
                    reason=(
                        f"{response.reason}; guarded remap: authored-work wording is narrower than "
                        "generic creator"
                    ),
                )
                return remapped, {
                    "action": "remapped_relation",
                    "guard": "authored_work_not_generic_creator",
                    "original_canonical_relation": response.canonical_relation,
                    "original_direction": response.direction,
                    "remapped_canonical_relation": notable_work_candidate.canonical_relation,
                    "remapped_direction": notable_work_direction,
                    "detailed_relation": surface,
                }
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=(
                    f"{response.reason}; guarded no_match: authored-work wording should not be "
                    "broadened to generic creator"
                ),
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": "authored_work_not_generic_creator",
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "detailed_relation": surface,
            }

        author_direction = cls._author_alias_direction(surface)
        if canonical_surface == "has creator" and author_direction is not None:
            author_candidate = cls._candidate_by_canonical(candidates, "has author")
            if author_candidate is not None:
                remapped = replace(
                    response,
                    canonical_relation=author_candidate.canonical_relation,
                    direction=author_direction,
                    reason=(
                        f"{response.reason}; guarded remap: authorship wording is narrower than "
                        "generic creator"
                    ),
                )
                return remapped, {
                    "action": "remapped_relation",
                    "guard": "author_not_generic_creator",
                    "original_canonical_relation": response.canonical_relation,
                    "original_direction": response.direction,
                    "remapped_canonical_relation": author_candidate.canonical_relation,
                    "remapped_direction": author_direction,
                    "detailed_relation": surface,
                }
            guarded = replace(
                response,
                status="no_match",
                canonical_relation=None,
                direction=None,
                reason=(
                    f"{response.reason}; guarded no_match: authorship wording should not be "
                    "broadened to generic creator"
                ),
            )
            return guarded, {
                "action": "overrode_mapping",
                "guard": "author_not_generic_creator",
                "original_canonical_relation": response.canonical_relation,
                "original_direction": response.direction,
                "detailed_relation": surface,
            }

        return response, None

    @classmethod
    def _slot_direction_guard(
        cls,
        surface: str,
        canonical_surface: str,
        original_direction: Direction,
        alignment_direction: str | None = None,
        *,
        relation_cleanup: Mapping[str, Any] | None = None,
    ) -> dict[str, str] | None:
        """Block phrase/slot mismatches without using case-specific entities.

        Fact enumeration promises that, for incoming probes, every returned item denotes
        (neighbor, relation, anchor). Some LLM outputs still write a relation phrase from
        the anchor to the neighbor. A phrase such as "wrote book" is strongly person-to-work;
        if it appears in an incoming probe, mapping it as same-direction would create
        work --has notable work--> person. Keep this as no_match rather than repairing from
        a phrase that contradicts the requested slot semantics.
        """
        if original_direction != "incoming":
            return None
        cleanup = relation_cleanup or {}
        if (
            canonical_surface in {"was born in", "died in"}
            and alignment_direction == "same"
            and cleanup.get("contained_subject") is True
        ):
            if cleanup.get("endpoint_order") == "overlap":
                return {
                    "guard": "incoming_life_event_endpoint_overlap",
                    "reason": (
                        "incoming life-event wording embeds overlapping endpoint text, so the "
                        "predicate is not a reusable directed relation"
                    ),
                }
            return {
                "action": "repaired_direction",
                "guard": "incoming_life_event_endpoint_as_object",
                "repaired_direction": "reversed",
                "reason": (
                    "incoming life-event wording embeds the neighbor as the event place; "
                    "the canonical person-to-place edge is therefore the reverse of the probe slot"
                ),
            }
        if canonical_surface == "is citizen of" and cls._is_endpoint_specific_citizenship_surface(surface):
            return {
                "guard": "endpoint_specific_citizenship_predicate",
                "reason": (
                    "citizenship/nationality wording embeds the nationality value inside the predicate "
                    "instead of using a reusable subject-to-object relation"
                ),
            }
        if (
            canonical_surface == "is citizen of"
            and alignment_direction == "same"
            and cleanup.get("contained_subject") is True
        ):
            return {
                "guard": "endpoint_specific_citizenship_predicate",
                "reason": (
                    "incoming citizenship/nationality wording embedded the neighbor endpoint before cleanup, "
                    "so the cleaned predicate is not a reliable reusable subject-to-object relation"
                ),
            }
        if canonical_surface == "has notable work" and cls._is_authored_work_action_surface(surface):
            return {
                "guard": "authored_work_phrase_conflicts_with_incoming_slot",
                "reason": "authored-work wording reads person-to-work but the incoming slot denotes neighbor-to-anchor",
            }
        return None

    @staticmethod
    def _alignment_guard_skip_reason(alignment_guard: Mapping[str, Any] | None) -> str | None:
        if not alignment_guard:
            return None
        if alignment_guard.get("action") != "overrode_mapping":
            return None
        guard = alignment_guard.get("guard")
        if guard in {
            "endpoint_specific_citizenship_predicate",
            "raw_author_relation_conflicts_with_authored_work_phrase",
            "incoming_life_event_endpoint_overlap",
            "incoming_life_event_endpoint_as_object",
            "authored_work_phrase_conflicts_with_incoming_slot",
        }:
            return f"structural_conflict:{guard}"
        return None

    @classmethod
    def _relation_field_consistency_guard(
        cls,
        raw_relation: str | None,
        detailed_surface: str,
        canonical_surface: str,
    ) -> dict[str, str] | None:
        """Veto internally inconsistent relation fields without using raw labels for mapping."""
        if raw_relation is None or canonical_surface != "has notable work":
            return None
        raw_surface = cls._relation_phrase_surface(raw_relation)
        if not raw_surface:
            return None
        if (
            cls._author_alias_direction(raw_surface) == "same"
            and cls._is_authored_work_action_surface(detailed_surface)
        ):
            return {
                "guard": "raw_author_relation_conflicts_with_authored_work_phrase",
                "reason": (
                    "raw provenance reads work-to-author but detailed_relation reads author-to-work; "
                    "the extracted relation fields disagree on author/work slots"
                ),
            }
        return None

    @staticmethod
    def _is_endpoint_specific_citizenship_surface(surface: str) -> bool:
        if surface in {
            "has nationality",
            "has nationalities",
            "has citizenship",
            "has country of citizenship",
            "country of citizenship",
            "holds citizenship in",
            "holds nationality in",
        }:
            return False
        return re.fullmatch(
            r"(?:has|holds|held|possesses|possessed) [a-z][a-z ]{1,40} "
            r"(?:nationality|citizenship)",
            surface,
        ) is not None

    @classmethod
    def _is_authored_work_action_surface(cls, surface: str) -> bool:
        if cls._surface_in(
            surface,
            {
                "wrote",
                "writes",
                "authored",
                "has written",
                "wrote book",
                "wrote work",
                "wrote novel",
                "wrote play",
                "wrote poem",
                "created work",
                "created notable work",
            },
        ):
            return True
        return surface.startswith(("wrote ", "authored ", "created ")) and any(
            token in surface
            for token in ("book", "work", "novel", "play", "poem", "film", "movie", "song", "album", "script")
        )

    @classmethod
    def _schema_attraction_guard(cls, surface: str, canonical_surface: str) -> dict[str, str] | None:
        """Block high-risk mappings where a schema-missing relation is forced into a nearby MQuAKE relation."""
        if not surface or not canonical_surface:
            return None
        forbidden_by_source: tuple[tuple[str, set[str], str], ...] = (
            (
                "currency_relation_not_citizenship_or_origin",
                {
                    "is citizen of",
                    "has country of origin",
                    "was born in",
                    "has official language",
                    "has language",
                },
                "currency wording is outside the benchmark canonical set and must not be coerced into citizenship, origin, birth, or language",
            ),
            (
                "territory_relation_not_notable_work",
                {
                    "has notable work",
                    "has creator",
                    "has author",
                    "has country of origin",
                    "is located on continent",
                },
                "territory/administrative-containment wording is outside the benchmark canonical set and must not be coerced into works, authorship, origin, or continent",
            ),
            (
                "border_relation_not_birthplace",
                {
                    "was born in",
                    "has country of origin",
                    "is located on continent",
                    "has spouse",
                },
                "border/neighbour wording is outside the benchmark canonical set and must not be coerced into birthplace, origin, continent, or spouse",
            ),
        )
        source_guard: str | None = None
        if cls._is_currency_relation_surface(surface):
            source_guard = "currency_relation_not_citizenship_or_origin"
        elif cls._is_territory_relation_surface(surface):
            source_guard = "territory_relation_not_notable_work"
        elif cls._is_border_relation_surface(surface):
            source_guard = "border_relation_not_birthplace"
        if source_guard is None:
            return None
        for guard, forbidden, reason in forbidden_by_source:
            if guard == source_guard and canonical_surface in forbidden:
                return {"guard": guard, "reason": reason}
        return None

    @staticmethod
    def _candidate_by_canonical(
        candidates: tuple[RelationAlignmentCandidate, ...],
        canonical_relation: str,
    ) -> RelationAlignmentCandidate | None:
        target = normalize_relation_surface(canonical_relation)
        return next(
            (
                item for item in candidates
                if normalize_relation_surface(item.canonical_relation) == target
            ),
            None,
        )

    @staticmethod
    def _surface_in(surface: str, aliases: set[str]) -> bool:
        return surface in aliases

    @classmethod
    def _citizenship_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "is citizen of",
            "is citizen",
            "is national of",
            "has nationality",
            "has nationalities",
            "has citizenship",
            "has country of citizenship",
            "country of citizenship",
            "holds citizenship in",
            "holds nationality in",
            "is holder of citizenship in",
        }
        reversed_aliases = {
            "has citizen",
            "has citizens",
            "is country of citizenship of",
            "is nationality of",
        }
        if cls._surface_in(surface, same_aliases) or (
            ("nationality" in surface or "citizenship" in surface)
            and surface.startswith(("has ", "holds ", "is citizen", "is national"))
            and not surface.startswith(("has citizen", "has citizens"))
        ):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _author_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "has author",
            "has writer",
            "was written by",
            "is written by",
            "written by",
            "authored by",
        }
        reversed_aliases = {
            "is author of",
            "is writer of",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _notable_work_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "has notable work",
            "notable work",
            "wrote",
            "writes",
            "authored",
            "has written",
            "wrote book",
            "wrote work",
            "wrote novel",
            "wrote play",
            "wrote poem",
            "created work",
            "created notable work",
            "known for work",
        }
        reversed_aliases = {
            "is notable work of",
            "notable work of",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        if surface.startswith(("wrote ", "authored ", "created ")) and any(
            token in surface
            for token in ("book", "work", "novel", "play", "poem", "film", "song", "album")
        ):
            return "same"
        return None

    @classmethod
    def _founder_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "was founded by",
            "founded by",
            "has founder",
            "has founders",
        }
        reversed_aliases = {
            "founded",
            "is founder of",
            "was founder of",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _birthplace_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "was born in",
            "born in",
            "birth place",
            "birthplace",
            "place of birth",
        }
        reversed_aliases = {
            "is birthplace of",
            "birthplace of",
            "is birth place of",
            "is place of birth of",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _deathplace_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "died in",
            "place of death",
            "death place",
            "died at",
        }
        reversed_aliases = {
            "is place of death of",
            "is death place of",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _continent_alias_direction(cls, surface: str) -> str | None:
        same_aliases = {
            "is located on continent",
            "located on continent",
            "is on continent",
            "is in continent",
            "located in continent",
        }
        reversed_aliases = {
            "contains place",
            "is continent containing",
        }
        if cls._surface_in(surface, same_aliases):
            return "same"
        if cls._surface_in(surface, reversed_aliases):
            return "reversed"
        return None

    @classmethod
    def _is_generic_non_continent_location(cls, surface: str) -> bool:
        if not surface or "continent" in surface or "continental" in surface:
            return False
        generic_exact = {
            "is located in",
            "located in",
            "is in",
            "lies in",
            "is situated in",
            "situated in",
            "located within",
            "is located within",
            "part of",
            "is part of",
            "has location",
            "has major city",
            "has city",
            "contains city",
            "contains town",
            "contains municipality",
            "has province",
            "has state",
        }
        if surface in generic_exact:
            return True
        generic_patterns = (
            r"\blocated in (country|city|province|state|region|county)\b",
            r"\bis located in (country|city|province|state|region|county)\b",
            r"\b(country|city|province|state|region|county) of\b",
            r"\bhas (country|city|province|state|region|county)\b",
            r"\bcontains (country|city|province|state|region|county|place)\b",
        )
        return any(re.search(pattern, surface) for pattern in generic_patterns)

    @staticmethod
    def _is_currency_relation_surface(surface: str) -> bool:
        if not surface:
            return False
        exact = {
            "has currency",
            "uses currency",
            "currency",
            "official currency",
            "has official currency",
            "uses official currency",
            "currency used",
            "uses monetary unit",
            "has monetary unit",
            "has legal tender",
        }
        if surface in exact:
            return True
        return bool(
            re.search(
                r"\b(currency|currencies|monetary unit|legal tender)\b",
                surface,
            )
        )

    @staticmethod
    def _is_territory_relation_surface(surface: str) -> bool:
        if not surface:
            return False
        exact = {
            "has territory",
            "has territories",
            "contains territory",
            "contains territories",
            "has administrative territory",
            "has dependent territory",
            "has overseas territory",
            "has state",
            "has province",
            "has region",
            "has county",
            "has city",
            "contains state",
            "contains province",
            "contains region",
            "contains county",
            "contains city",
        }
        if surface in exact:
            return True
        return bool(
            re.search(
                r"\b(territor|administrative division|dependent territor|overseas territor|has (state|province|region|county|city)|contains (state|province|region|county|city))",
                surface,
            )
        )

    @staticmethod
    def _is_border_relation_surface(surface: str) -> bool:
        if not surface:
            return False
        exact = {
            "has border with",
            "shares border with",
            "borders",
            "bordering",
            "is bordered by",
            "neighbours",
            "neighbors",
            "neighbouring country",
            "neighboring country",
            "has neighbor",
            "has neighbour",
        }
        if surface in exact:
            return True
        return bool(re.search(r"\b(border|borders|bordering|neighbou?r)\b", surface))

    @staticmethod
    def _top_relation_alignment_candidates(
        detailed_relation: str,
        candidates: tuple[RelationAlignmentCandidate, ...],
        *,
        limit: int,
    ) -> tuple[tuple[RelationAlignmentCandidate, ...], float]:
        surface = normalize_relation_surface(detailed_relation)

        def score(candidate: RelationAlignmentCandidate) -> float:
            return LocalKGCrawler._relation_alignment_similarity(surface, candidate)

        ranked = sorted(candidates, key=score, reverse=True)
        best = score(ranked[0]) if ranked else 0.0
        return tuple(ranked[:limit]), best

    @staticmethod
    def _relation_alignment_similarity(
        normalized_detailed_relation: str,
        candidate: RelationAlignmentCandidate,
    ) -> float:
        return max(
            SequenceMatcher(
                None,
                normalized_detailed_relation,
                normalize_relation_surface(candidate.canonical_relation),
            ).ratio(),
            SequenceMatcher(
                None,
                normalized_detailed_relation,
                normalize_relation_surface(candidate.inverse_relation),
            ).ratio(),
        )

    @classmethod
    def _repair_alignment_direction(
        cls,
        response: RelationAlignmentResponse,
        detailed_relation: str,
        candidates: tuple[RelationAlignmentCandidate, ...],
    ) -> tuple[RelationAlignmentResponse, dict[str, Any] | None]:
        if response.status != "mapped" or response.canonical_relation is None:
            return response, None
        protected_direction = cls._protected_alias_alignment_direction(
            detailed_relation,
            response.canonical_relation,
        )
        if protected_direction is not None:
            return response, {
                "confident": True,
                "lexical_direction": response.direction,
                "protected_alias_direction": protected_direction,
                "canonical_relation": response.canonical_relation,
                "reason": "protected semantic alias direction; lexical similarity repair disabled",
            }
        candidate = next(
            (
                item for item in candidates
                if item.canonical_relation.casefold() == response.canonical_relation.casefold()
            ),
            None,
        )
        if candidate is None:
            return response, None
        lexical_direction, lexical_details = cls._lexical_alignment_direction(
            detailed_relation,
            candidate,
        )
        if lexical_direction is None or lexical_direction == response.direction:
            return response, lexical_details if lexical_details.get("confident") else None
        repaired = replace(
            response,
            direction=lexical_direction,
            reason=(
                f"{response.reason}; direction repaired by lexical canonical/inverse cue "
                f"from {response.direction} to {lexical_direction}"
            ),
        )
        lexical_details.update(
            {
                "repaired": True,
                "original_direction": response.direction,
                "repaired_direction": lexical_direction,
            }
        )
        return repaired, lexical_details

    @classmethod
    def _protected_alias_alignment_direction(
        cls,
        detailed_relation: str,
        canonical_relation: str,
    ) -> str | None:
        surface = cls._relation_phrase_surface(detailed_relation)
        canonical = cls._relation_phrase_surface(canonical_relation)
        if canonical == "is citizen of":
            return cls._citizenship_alias_direction(surface)
        if canonical == "has author":
            return cls._author_alias_direction(surface)
        if canonical == "has notable work":
            return cls._notable_work_alias_direction(surface)
        if canonical == "was born in":
            return cls._birthplace_alias_direction(surface)
        if canonical == "died in":
            return cls._deathplace_alias_direction(surface)
        if canonical == "was founded by":
            return cls._founder_alias_direction(surface)
        return None

    @classmethod
    def _lexical_alignment_direction(
        cls,
        detailed_relation: str,
        candidate: RelationAlignmentCandidate,
    ) -> tuple[str | None, dict[str, Any]]:
        detailed = cls._relation_phrase_surface(detailed_relation)
        canonical = cls._relation_phrase_surface(candidate.canonical_relation)
        inverse = cls._relation_phrase_surface(candidate.inverse_relation)
        canonical_score = cls._directed_phrase_score(detailed, canonical)
        inverse_score = cls._directed_phrase_score(detailed, inverse)
        direction: str | None = None
        if canonical_score >= 0.80 and canonical_score >= inverse_score + 0.12:
            direction = "same"
        elif inverse_score >= 0.80 and inverse_score >= canonical_score + 0.12:
            direction = "reversed"
        details = {
            "confident": direction is not None,
            "lexical_direction": direction,
            "canonical_relation": candidate.canonical_relation,
            "inverse_relation": candidate.inverse_relation,
            "canonical_score": round(canonical_score, 3),
            "inverse_score": round(inverse_score, 3),
        }
        return direction, details

    @staticmethod
    def _directed_phrase_score(left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        if left == right:
            return 1.0
        ratio = SequenceMatcher(None, left, right).ratio()
        if left.startswith(right) or right.startswith(left) or left.endswith(right) or right.endswith(left):
            ratio = max(ratio, 0.88)
        left_tokens = left.split()
        right_tokens = right.split()
        if left_tokens and right_tokens:
            overlap = len(set(left_tokens) & set(right_tokens)) / max(len(set(left_tokens)), len(set(right_tokens)))
            if overlap >= 0.75:
                ratio = max(ratio, 0.80)
        return ratio

    @classmethod
    def _compact_equivalent_edge_index(cls, edges: list[KGEdge], proposed: KGEdge) -> int | None:
        proposed_semantic_key = cls._compact_semantic_relation_key(proposed.relation)
        proposed_family = cls._compact_relation_family(proposed.relation)
        if proposed_semantic_key is None and proposed_family is None:
            return None
        for index, edge in enumerate(edges):
            if edge.status != "active" or edge.origin != "llm_probe":
                continue
            same_direction = (
                cls._entity_refs_match(edge.subject, proposed.subject)
                and cls._entity_refs_match(edge.object, proposed.object)
            )
            edge_semantic_key = cls._compact_semantic_relation_key(edge.relation)
            if same_direction and proposed_semantic_key is not None and edge_semantic_key == proposed_semantic_key:
                return index
            edge_family = cls._compact_relation_family(edge.relation)
            reversed_direction = (
                cls._entity_refs_match(edge.subject, proposed.object)
                and cls._entity_refs_match(edge.object, proposed.subject)
            )
            if (same_direction or reversed_direction) and proposed_family is not None and edge_family == proposed_family:
                return index
            if same_direction and cls._is_broad_relation(edge.relation) != cls._is_broad_relation(proposed.relation):
                return index
        return None

    @staticmethod
    def _compact_semantic_relation_key(relation: RelationRef) -> str | None:
        key = canonical_relation_key(relation)
        return key or None

    @classmethod
    def _compact_edge_score(cls, edge: KGEdge) -> tuple[int, int, int, int]:
        relation = edge.relation
        surface = normalize_relation_surface(relation_surface_label(relation))
        broad = cls._is_broad_relation_surface(surface)
        return (
            1 if relation.canonical_label is not None or relation.external_id is not None else 0,
            0 if broad else 1,
            edge.support_count or 0,
            len(surface.split()),
        )

    @classmethod
    def _compact_relation_family(cls, relation: RelationRef) -> str | None:
        surface = " ".join(
            normalize_relation_surface(item)
            for item in (relation.label, relation.detailed_label, relation.canonical_label)
            if item
        )
        tokens = set(surface.split())
        if not tokens:
            return None
        if tokens & {"coach", "coached", "coaching", "manager", "managed", "manages"}:
            return "role:coach"
        if "head coach" in surface or "managed team" in surface:
            return "role:coach"
        if tokens & {"leader", "president"}:
            return "role:leader"
        if "head of state" in surface or "head of government" in surface:
            return "role:leader"
        if cls._is_broad_relation_surface(surface):
            return f"broad:{surface}"
        return None

    @staticmethod
    def _is_broad_relation_surface(surface: str) -> bool:
        broad_surfaces = {
            "associated with",
            "is associated with",
            "related to",
            "connected to",
            "has relation to",
            "works for",
            "worked for",
            "work for",
            "has work location",
            "works at",
            "worked at",
            "is affiliated with",
            "affiliated with",
        }
        return surface in broad_surfaces or surface.startswith(
            ("associated with ", "related to ", "connected to ", "works for ", "worked for ")
        )

    @classmethod
    def _is_broad_relation(cls, relation: RelationRef) -> bool:
        return cls._is_broad_relation_surface(normalize_relation_surface(relation_surface_label(relation)))

    @classmethod
    def _functional_conflict_edge_index(cls, edges: list[KGEdge], proposed: KGEdge) -> int | None:
        proposed_key = cls._functional_edge_key(proposed)
        for index, edge in enumerate(edges):
            if edge.status != "active" or edge.origin == "edit_old":
                continue
            if cls._functional_edge_key(edge) != proposed_key:
                continue
            if cls._entity_refs_match(edge.object, proposed.object):
                continue
            return index
        return None

    @staticmethod
    def _functional_edge_key(edge: KGEdge) -> tuple[str, str]:
        return (
            canonical_entity_key(edge.subject),
            LocalKGCrawler._functional_relation_key(edge.relation),
        )

    @staticmethod
    def _functional_relation_key(relation: RelationRef) -> str:
        """Return a semantic directed key independent of external-ID availability.

        Edit relations often carry a Wikidata property ID while model-induced relations do
        not. Using the generic external-ID-first key lets semantically identical relations
        evade the functional constraint. V26 keys this constraint on the canonical detailed
        phrase, falling back to the detailed surface and only then the raw surface.
        """
        if relation.canonical_label is not None:
            return normalize_relation_surface(relation.canonical_label)
        if relation.detailed_label is not None:
            return normalize_relation_surface(relation.detailed_label)
        canonical = canonical_mquake_relation(relation.label)
        if canonical is not None:
            return normalize_relation_surface(canonical.detailed_relation)
        return normalize_relation_surface(relation_surface_label(relation))

    @classmethod
    def _direction_conflict_edge_index(cls, edges: list[KGEdge], proposed: KGEdge) -> int | None:
        if not cls._is_directional_relation(proposed.relation):
            return None
        proposed_relation = cls._directional_relation_surface(proposed.relation)
        for index, edge in enumerate(edges):
            if edge.status != "active" and edge.origin != "edit_old":
                continue
            if not cls._is_directional_relation(edge.relation):
                continue
            if cls._directional_relation_surface(edge.relation) != proposed_relation:
                continue
            if (
                cls._entity_refs_match(edge.subject, proposed.object)
                and cls._entity_refs_match(edge.object, proposed.subject)
            ):
                return index
        return None

    @staticmethod
    def _is_directional_relation(relation: RelationRef) -> bool:
        surface = LocalKGCrawler._directional_relation_surface(relation)
        if LocalKGCrawler._is_symmetric_relation_surface(surface):
            return False
        for item in CANONICAL_MQUAKE_RELATIONS.values():
            canonical = normalize_relation_surface(item.detailed_relation)
            inverse = normalize_relation_surface(item.inverse_detailed_relation)
            if surface == canonical and canonical != inverse:
                return True
        return bool(surface)

    @staticmethod
    def _is_symmetric_relation_surface(surface: str) -> bool:
        normalized = normalize_relation_surface(surface)
        symmetric_surfaces = {
            "collaborated with",
            "co authored with",
            "co wrote with",
            "worked with",
            "partnered with",
            "has spouse",
            "is spouse of",
            "married to",
            "sibling of",
            "is sibling of",
            "has border with",
            "borders",
            "shares border with",
            "related to",
            "associated with",
        }
        if normalized in symmetric_surfaces:
            return True
        if normalized.startswith(("collaborated with ", "worked with ", "partnered with ")):
            return True
        return False

    @staticmethod
    def _directional_relation_surface(relation: RelationRef) -> str:
        if relation.canonical_label is not None:
            return normalize_relation_surface(relation.canonical_label)
        if relation.detailed_label is not None:
            return normalize_relation_surface(relation.detailed_label)
        canonical = canonical_mquake_relation(relation.label)
        if canonical is not None:
            return normalize_relation_surface(canonical.detailed_relation)
        return normalize_relation_surface(relation_surface_label(relation))

    @staticmethod
    def _opposite_direction(direction: Direction) -> Direction:
        return "incoming" if direction == "outgoing" else "outgoing"

    @staticmethod
    def _verification_rejection_reason(outcome: str) -> str | None:
        return None if outcome == "supported" else f"verification_{outcome}"

    def _should_verify_low_support_candidate(
        self,
        relation: RelationRef,
        case_schema: tuple[RelationAlignmentCandidate, ...],
    ) -> bool:
        return (
            self.config.low_support_canonical_verification
            # V26 assigns stable case-local identities to valid open predicates, but the
            # singleton policy is intentionally unchanged until v28. Only relations mapped
            # into the frozen base schema receive the existing low-support exception.
            and self._is_frozen_canonical_relation(relation, case_schema)
        )

    @staticmethod
    def _is_frozen_canonical_relation(
        relation: RelationRef,
        case_schema: tuple[RelationAlignmentCandidate, ...],
    ) -> bool:
        if relation.canonical_label is None:
            return False
        key = normalize_relation_surface(relation.canonical_label)
        return any(
            key == normalize_relation_surface(item.canonical_relation)
            for item in case_schema
        )

    @staticmethod
    def _low_support_verification_rejection_reason(outcome: str) -> str | None:
        if outcome == "supported":
            return None
        if outcome in {"direction_error", "relation_error"}:
            return f"verification_{outcome}"
        return f"low_support_verification_{outcome}"

    @staticmethod
    def _materialized_role_constraints(
        alignment_details: Any,
        materialized_relation: RelationRef,
    ) -> dict[str, Any]:
        """Return roles only when the schema behind the final relation is independently trusted."""
        target = normalize_relation_surface(
            materialized_relation.canonical_label
            or materialized_relation.detailed_label
            or materialized_relation.label
        )
        for item in alignment_details if isinstance(alignment_details, list) else ():
            if not isinstance(item, Mapping):
                continue
            if item.get("identity_status") == "mapped":
                consensus = item.get("alignment_consensus")
                comparisons = consensus.get("comparisons", []) if isinstance(consensus, Mapping) else []
                for comparison in comparisons:
                    if not isinstance(comparison, Mapping):
                        continue
                    candidate = comparison.get("candidate")
                    details = comparison.get("consensus")
                    if not isinstance(candidate, Mapping) or not isinstance(details, Mapping):
                        continue
                    if normalize_relation_surface(str(candidate.get("canonical_relation", ""))) != target:
                        continue
                    consistency = details.get("candidate_role_consistency")
                    schema = details.get("candidate_role_schema")
                    if (
                        isinstance(consistency, Mapping) and consistency.get("trusted") is True
                        and isinstance(schema, Mapping) and schema.get("subject_role")
                        and schema.get("object_role")
                    ):
                        return {
                            "required_subject_role": schema["subject_role"],
                            "required_object_role": schema["object_role"],
                            "required_subject_type_constraint": schema.get(
                                "subject_type_constraint"
                            ),
                            "required_object_type_constraint": schema.get(
                                "object_type_constraint"
                            ),
                            "role_constraint_source": "trusted_canonical_schema",
                        }
            source_consistency = item.get("source_role_consistency")
            source_schema = item.get("source_role_schema")
            source_surface = normalize_relation_surface(str(item.get("cleaned_detailed_relation", "")))
            if (
                source_surface == target and isinstance(source_consistency, Mapping)
                and source_consistency.get("trusted") is True and isinstance(source_schema, Mapping)
                and source_schema.get("subject_role") and source_schema.get("object_role")
            ):
                return {
                    "required_subject_role": source_schema["subject_role"],
                    "required_object_role": source_schema["object_role"],
                    "required_subject_type_constraint": source_schema.get(
                        "subject_type_constraint"
                    ),
                    "required_object_type_constraint": source_schema.get(
                        "object_type_constraint"
                    ),
                    "role_constraint_source": "trusted_source_schema",
                }
        return {
            "required_subject_role": None,
            "required_object_role": None,
            "required_subject_type_constraint": None,
            "required_object_type_constraint": None,
            "role_constraint_source": "none_untrusted_or_missing",
        }

    @staticmethod
    def _materialized_anonymous_geometry(alignment_details: Any) -> str | None:
        """Return only an agreed geometry for the edge that will be verified.

        Alignment traces are repeated across acquisition prompt samples. A
        decisive geometry is authoritative only when every recorded decisive
        trace agrees; ambiguous/missing traces cannot manufacture a direction.
        """
        items = alignment_details if isinstance(alignment_details, list) else ()
        values = [
            (
                item.get("final_anonymous_geometry")
                or (
                    item.get("source_role_geometry", {}).get("geometry")
                    if isinstance(item.get("source_role_geometry"), Mapping) else None
                )
            )
            for item in items
            if isinstance(item, Mapping)
        ]
        values = [
            value for value in values
            if value in {"same", "reversed", "neither", "ambiguous"}
        ]
        decisive = {value for value in values if value in {"same", "reversed", "neither"}}
        if len(decisive) == 1:
            return next(iter(decisive))
        if len(decisive) > 1:
            return "ambiguous"
        return "ambiguous" if values else None

    @classmethod
    def _entity_profile_surface(cls, entity: EntityRef) -> str:
        return " ".join(
            item
            for item in (
                cls._entity_surface_optional(entity.label),
                cls._entity_surface_optional(entity.coarse_type),
                cls._entity_surface_optional(entity.simple_description),
            )
            if item
        )

    @staticmethod
    def _coarse_type_is_unresolved(value: str | None) -> bool:
        if value is None:
            return True
        return normalize_text(value).casefold() in {
            "unknown", "entity", "thing", "object", "unspecified", "other",
        }

    @classmethod
    def _entity_surface_similarity(cls, left: EntityRef, right: EntityRef) -> float:
        left_surface = cls._entity_surface(left.label)
        right_surface = cls._entity_surface(right.label)
        if not left_surface or not right_surface:
            return 0.0
        left_tokens = set(left_surface.split())
        right_tokens = set(right_surface.split())
        token_score = len(left_tokens & right_tokens) / max(
            len(left_tokens), len(right_tokens)
        )
        return max(SequenceMatcher(None, left_surface, right_surface).ratio(), token_score)

    @classmethod
    def _entity_surfaces_near(cls, left: EntityRef, right: EntityRef) -> bool:
        left_surface = cls._entity_surface(left.label)
        right_surface = cls._entity_surface(right.label)
        if not left_surface or not right_surface or left_surface == right_surface:
            return False
        left_tokens = set(left_surface.split())
        right_tokens = set(right_surface.split())
        return bool(left_tokens & right_tokens) or cls._entity_surface_similarity(left, right) >= 0.55

    @classmethod
    def _entity_refs_match(cls, left: EntityRef, right: EntityRef) -> bool:
        if entity_refs_equal(left, right):
            return True
        left_surface = cls._entity_surface(left.label)
        right_surface = cls._entity_surface(right.label)
        if left_surface == right_surface:
            return True
        left_tokens = set(left_surface.split())
        right_tokens = set(right_surface.split())
        if not left_tokens or not right_tokens:
            return False
        token_overlap = len(left_tokens & right_tokens) / max(len(left_tokens), len(right_tokens))
        ratio = SequenceMatcher(None, left_surface, right_surface).ratio()
        return ratio >= 0.93 and token_overlap >= 0.8

    @classmethod
    def _best_entity_match_kind(cls, target: EntityRef, answers: tuple[EntityRef, ...]) -> str:
        priority = {
            "none": 0,
            "partial": 1,
            "abbreviation": 2,
            "strong": 3,
            "normalized": 4,
            "exact_id": 5,
        }
        best = "none"
        for answer in answers:
            match = cls._entity_match_kind(target, answer)
            if priority[match] > priority[best]:
                best = match
        return best

    @classmethod
    def _entity_match_kind(cls, left: EntityRef, right: EntityRef) -> str:
        if (
            left.external_id is not None
            and right.external_id is not None
            and left.external_id.casefold() == right.external_id.casefold()
        ):
            return "exact_id"
        left_surface = cls._entity_surface(left.label)
        right_surface = cls._entity_surface(right.label)
        if left_surface == right_surface:
            return "normalized"
        left_tokens = set(left_surface.split())
        right_tokens = set(right_surface.split())
        if not left_tokens or not right_tokens:
            return "none"
        token_overlap = len(left_tokens & right_tokens) / max(len(left_tokens), len(right_tokens))
        ratio = SequenceMatcher(None, left_surface, right_surface).ratio()
        if ratio >= 0.93 and token_overlap >= 0.8:
            return "strong"
        shorter, longer = (
            (left_tokens, right_tokens) if len(left_tokens) <= len(right_tokens)
            else (right_tokens, left_tokens)
        )
        if len(shorter) >= 2 and shorter <= longer:
            return "partial"
        if cls._surface_acronym(left_surface) == right_surface or cls._surface_acronym(right_surface) == left_surface:
            return "abbreviation"
        return "none"

    @staticmethod
    def _surface_acronym(surface: str) -> str:
        return "".join(token[0] for token in surface.split() if token)

    @staticmethod
    def _entity_surface(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", normalize_text(value)).casefold()
        normalized = re.sub(r"\([^)]*\)", " ", normalized)
        normalized = re.sub(r"[_\-]+", " ", normalized)
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        normalized = re.sub(r"\b(the|a|an)\b", " ", normalized)
        return " ".join(normalized.split())

    @classmethod
    def _entity_surface_optional(cls, value: str | None) -> str:
        if value is None or not str(value).strip():
            return ""
        return cls._entity_surface(value)

    def _rejected_candidate(
        self,
        candidate_id: str,
        edge_id: str,
        subject: EntityRef,
        relation: RelationRef,
        object_: EntityRef,
        depth: int,
        direction: Direction,
        support_count: int,
        request_ids: tuple[str, ...],
        prompt_variants: tuple[str, ...],
        relation_source: str,
        evidence_ids: tuple[str, ...],
        reason: str,
        cove_outcome: str,
        sample_count: int,
    ) -> BeliefCandidate:
        return BeliefCandidate(
            candidate_id=candidate_id,
            edge_id=edge_id,
            subject=subject,
            relation=relation,
            object=object_,
            depth=depth,
            direction=direction,
            state="rejected",
            support_count=support_count,
            sample_count=sample_count,
            request_ids=request_ids,
            prompt_variants=prompt_variants,
            relation_sources=(relation_source,),
            evidence_ids=evidence_ids,
            rejection_reason=reason,
            cove_outcome=cove_outcome,
        )

    @staticmethod
    def _unique_entities(entities: Any) -> tuple[EntityRef, ...]:
        result: list[EntityRef] = []
        keys: set[str] = set()
        for entity in entities:
            key = canonical_entity_key(entity)
            if key not in keys:
                result.append(entity)
                keys.add(key)
        return tuple(result)

    @staticmethod
    def _matching_edge_index(edges: list[KGEdge], proposed: KGEdge) -> int | None:
        matches = [index for index, edge in enumerate(edges) if edge_refs_equal(edge, proposed)]
        if len(matches) > 1:
            exact_keys = [index for index in matches if edges[index].edge_id == proposed.edge_id]
            return exact_keys[0] if len(exact_keys) == 1 else None
        return matches[0] if matches else None

    @staticmethod
    def _reject_probe_entity_ids(entities: tuple[EntityRef, ...], case_id: int | str) -> None:
        if any(entity.external_id is not None for entity in entities):
            raise KGValidationError(f"case_id={case_id}: prober returned an external entity ID")

    @staticmethod
    def _is_old_only_entity(entity: EntityRef, seed: CrawlSeed) -> bool:
        is_old = any(entity_refs_equal(entity, edit.old_object) for edit in seed.edits)
        is_current_endpoint = any(
            entity_refs_equal(entity, endpoint)
            for edit in seed.edits
            for endpoint in (edit.subject, edit.new_object)
        )
        return is_old and not is_current_endpoint

    def _trace_candidate(
        self,
        case_id: int | str,
        request_id: str,
        event: str,
        candidate_id: str,
        subject: EntityRef,
        relation: RelationRef,
        object_: EntityRef,
        reason: str,
    ) -> None:
        if self.trace_callback is None:
            return
        self.trace_callback(
            {
                "event": event,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "case_id": case_id,
                "request_id": request_id,
                "candidate_id": candidate_id,
                "edge_id": stable_edge_id(subject, relation, object_),
                "subject": subject.to_dict(),
                "relation": relation.to_dict(),
                "object": object_.to_dict(),
                "reason": reason,
            }
        )

    def _trace_relation_rejected(
        self,
        case_id: int | str,
        request_id: str,
        relation: RelationRef,
    ) -> None:
        if self.trace_callback is None:
            return
        self.trace_callback(
            {
                "event": "relation_rejected",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "case_id": case_id,
                "request_id": request_id,
                "relation": relation.to_dict(),
                "reason": "outside_global_catalog",
            }
        )

    def _trace_fact_rejected(
        self,
        case_id: int | str,
        request_id: str,
        *,
        fact_request: FactProbeRequest,
        fact: Any,
        details: Mapping[str, Any],
    ) -> None:
        if self.trace_callback is None:
            return
        raw_subject, raw_object = (
            (fact.subject, fact.object)
            if getattr(fact, "has_explicit_slots", False)
            else (
                (fact_request.frontier, fact.neighbor)
                if fact_request.direction == "outgoing"
                else (fact.neighbor, fact_request.frontier)
            )
        )
        self.trace_callback(
            {
                "event": "fact_rejected",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "case_id": case_id,
                "request_id": request_id,
                "frontier": fact_request.frontier.to_dict(),
                "direction": fact_request.direction,
                "subject": raw_subject.to_dict(),
                "relation": fact.relation.to_dict(),
                "object": raw_object.to_dict(),
                "reason": str(details.get("skip_reason") or details.get("source") or "malformed_detailed_relation"),
                "details": dict(details),
            }
        )
