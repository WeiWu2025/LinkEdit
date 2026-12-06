"""Bounded, edit-only recovery for graphs lacking a directed mixed path."""
from __future__ import annotations

from dataclasses import replace
from itertools import islice
from typing import Any, Mapping

from .crawler import LocalKGCrawler
from .dynamic_cove import (
    RECOVERY_PROTOCOL, DynamicCoveBudgetExhausted, DynamicCoveRequest, DynamicCoveVerifier,
)
from .errors import KGValidationError, ProbeTransportError
from .probe import FactProbeRequest, SupersededAssociation
from .schema import (
    BeliefCandidate, EntityRef, KGEdge, LocalKnowledgeGraph, ProbeEvidence,
    canonical_entity_key, normalize_relation_surface, relation_surface_label, stable_edge_id,
)

PATH_RECOVERY_VERSION = "directed-edit-path-recovery-v2"
RECOVERY_PROFILE = "direction_checked_extension"
MAX_RECOVERY_CALLS = 48
MAX_ADDED_EDGES = 2
FACT_VARIANTS = ("direct", "facets", "independent")


def has_mixed_path(final_edges: list[Mapping[str, Any]]) -> bool:
    """An adjacent edit/generated pair exists iff some mixed 2/3-hop path exists."""
    edits = [e for e in final_edges if e["origin"] == "edit_new"]
    generated = [
        e for e in final_edges if e["origin"] == "llm_probe"
        and e.get("relation_task", {}).get("semantic_compiler", {}).get("status") != "invalid"
    ]
    for edit in edits:
        a, b = (canonical_entity_key(EntityRef.from_dict(edit[k])) for k in ("subject", "object"))
        for edge in generated:
            s, o = (canonical_entity_key(EntityRef.from_dict(edge[k])) for k in ("subject", "object"))
            if a != b and s != o and len({a, b, s, o}) == 3 and (o == a or s == b):
                return True
    return False


def _key(entity):
    return " ".join(entity.label.casefold().split())


def _usable_predicate(s, relation, o, neighbor):
    predicate = normalize_relation_surface(relation_surface_label(relation))
    if not 2 <= len(predicate.split()) <= 7:
        return False
    for endpoint in (s, o):
        label = normalize_relation_surface(endpoint.label)
        if len(label) > 3 and f" {label} " in f" {predicate} ":
            return False
    return _key(neighbor) not in {"team", "teams", "sport", "people", "person", "city", "country",
                                  "language", "leader", "author", "company", "organization"}


def extend_edit_paths(graph: LocalKnowledgeGraph, final_edges, prober):
    """Append verified facts at edit boundaries. Return the new graph and a call ledger."""
    if not final_edges or not any(e["origin"] == "edit_new" for e in final_edges):
        raise KGValidationError("path recovery requires a postprocessed view with its edit edges")
    if graph.guidance_mode != "edit_only":
        raise KGValidationError("path recovery requires an edit-only source graph")
    config = graph.metadata.config
    budget = min(MAX_RECOVERY_CALLS, max(0, int(config["max_probe_calls"]) - graph.probe_count))
    ledger = dict(profile=RECOVERY_PROFILE, version=PATH_RECOVERY_VERSION, calls=0, call_budget=budget,
                  anchors=[], attempts=[], added_edges=[])
    if has_mixed_path(final_edges):
        return graph, dict(ledger, state="path_already_present")
    if not budget or graph.truncated:
        return graph, dict(ledger, state="source_budget_exhausted")

    edits = [e for e in graph.edges if e.origin == "edit_new" and e.status == "active"]
    active = [e for e in graph.edges if e.status == "active"]
    forbidden = [e for e in graph.edges if e.origin == "edit_old"]
    old_only = {
        _key(e.object) for e in forbidden
    } - {_key(x) for e in edits for x in (e.subject, e.object)}
    exclusions = tuple(SupersededAssociation(e.subject, e.relation, e.object) for e in forbidden)
    edited_queries = {(_key(e.subject), normalize_relation_surface(rel)) for e in edits
                      for rel in (relation_surface_label(e.relation), e.relation.canonical_label) if rel}
    subjects = {_key(e.subject) for e in edits}
    objects = {_key(e.object) for e in edits}
    # Exposed ends of the edit chain come first, then the inner edit endpoints.
    slots = {}
    for e in edits:
        for anchor, other, direction in [(e.object, e.subject, "outgoing"), (e.subject, e.object, "incoming")]:
            slot = slots.setdefault((_key(anchor), direction), (anchor, set()))
            slot[1].add(_key(other))
    ordered = sorted(slots.items(), key=lambda row: (
        (row[0][0] in subjects if row[0][1] == "outgoing" else row[0][0] in objects),
        row[0][1] != "outgoing", row[0][0],
    ))
    seen = {_triple_key(e.subject, e.relation, e.object) for e in graph.edges}
    # Prior explicit counterevidence stays in the base graph rather than being
    # retried until it flips. A new predicate still has to pass both questions.
    seen.update(_triple_key(e.subject, e.relation, e.object) for e in graph.candidates
                if e.cove_outcome in {"contradicted", "direction_error", "relation_error"})
    nodes = {canonical_entity_key(x) for e in active for x in (e.subject, e.object)}
    additions = []
    candidates = []
    evidence = []
    sampling_seed = int(config.get("sampling_seed", 70))

    def request_id(stage):
        if ledger["calls"] >= budget:
            raise DynamicCoveBudgetExhausted()
        ledger["calls"] += 1
        return f"{graph.case_id}:path-recovery:{stage}:{ledger['calls']:06d}"

    def dynamic_call(stage, payload):
        rid = request_id(stage)
        return prober.dynamic_cove(DynamicCoveRequest(rid, graph.case_id, stage, payload,
            sampling_seed + 10000 + ledger["calls"], protocol=RECOVERY_PROTOCOL))

    def collect(anchor, direction, blocked):
        proposals = {}
        local_exclusions = tuple(item for item in exclusions
                                 if _key(anchor) in {_key(item.subject), _key(item.object)})
        for variant in FACT_VARIANTS:
            rid = request_id("discover")
            request = FactProbeRequest(rid, graph.case_id, anchor, direction, 0, 5, variant,
                sampling_seed + 10000 + ledger["calls"], superseded_associations=local_exclusions,
                entity_language_policy=config.get("entity_language_policy", "english"))
            try:
                response = prober.enumerate_facts(request)
            except ProbeTransportError as exc:
                ledger["attempts"].append(dict(request_id=rid, error=str(exc)[:240]))
                continue
            for fact in response.facts:
                if not fact.has_explicit_slots or fact.anchor_direction != direction:
                    continue
                s, o = (anchor, fact.neighbor) if direction == "outgoing" else (fact.neighbor, anchor)
                key = _triple_key(s, fact.relation, o)
                if (key in seen or len({_key(s), _key(o)}) < 2 or _key(fact.neighbor) in blocked | old_only
                        or (_key(s), key[1]) in edited_queries
                        or LocalKGCrawler._endpoint_usability_rejection(fact.neighbor)):
                    continue
                if not _usable_predicate(s, fact.relation, o, fact.neighbor):
                    ledger["attempts"].append(dict(triple=[s.label, relation_surface_label(fact.relation), o.label],
                                                   outcome="rejected_before_verification", discovery_requests=[rid]))
                    continue
                proposal = proposals.setdefault(key, (s, fact.relation, o, {}))
                proposal[3][variant] = rid
        return sorted(proposals.values(), key=lambda t: -len(t[3]))

    try:
        for (_, direction), (anchor, blocked) in islice(ordered, 6):
            if len(additions) >= MAX_ADDED_EDGES or ledger["calls"] + 7 > budget:
                break
            if len(active) + len(additions) >= int(config["max_active_edges"]):
                break
            ledger["anchors"].append(dict(entity=anchor.label, direction=direction))
            verifier = DynamicCoveVerifier({"query_entity": anchor.to_dict(), "direction": direction},
                                          dynamic_call, protocol=RECOVERY_PROTOCOL)
            used_neighbors = set()
            for s, rel, o, votes in collect(anchor, direction, blocked)[:4]:
                if len(additions) >= MAX_ADDED_EDGES or ledger["calls"] + 4 > budget:
                    break
                if len(active) + len(additions) >= int(config["max_active_edges"]):
                    break
                neighbor = o if direction == "outgoing" else s
                extra_nodes = {canonical_entity_key(x) for x in (s, o)} - nodes
                if _key(neighbor) in used_neighbors or len(nodes | extra_nodes) > int(config["max_nodes"]):
                    continue
                edge_id = stable_edge_id(s, rel, o)
                candidate_id = f"{edge_id}:path-recovery"
                relation = relation_surface_label(rel)
                outcome, details = verifier.verify(dict(candidate_id=candidate_id,
                    subject=s.label, relation=relation, object=o.label))
                seen.add(_triple_key(s, rel, o))
                ledger["attempts"].append(dict(triple=[s.label, relation, o.label],
                    outcome=outcome, verification=details, discovery_requests=list(votes.values())))
                if outcome != "supported":
                    continue
                ev_id = f"{candidate_id}:evidence"
                requests = tuple(dict.fromkeys([*votes.values(), *(c["request_id"] for c in details["calls"])]))
                evidence.append(ProbeEvidence(ev_id, edge_id, "dynamic_cove", "supported", requests,
                    tuple(votes), details=dict(details, recovery_profile=RECOVERY_PROFILE)))
                additions.append(KGEdge(edge_id, s, rel, o, "active", "llm_probe", 1, requests,
                    (ev_id,), len(votes), len(FACT_VARIANTS), "supported"))
                candidates.append(BeliefCandidate(candidate_id, edge_id, s, rel, o, 1, direction,
                    "accepted", len(votes), len(FACT_VARIANTS), requests, tuple(votes), ("path_recovery",),
                    (ev_id,), cove_outcome="supported"))
                nodes.update(extra_nodes)
                used_neighbors.add(_key(neighbor))
                ledger["added_edges"].append(edge_id)
    except DynamicCoveBudgetExhausted:
        pass
    state = "added" if additions else "no_verified_extension"
    if not ledger["calls"]:
        return graph, dict(ledger, state=state)
    return replace(graph, edges=(*graph.edges, *additions), candidates=(*graph.candidates, *candidates),
                   evidence=(*graph.evidence, *evidence), probe_count=graph.probe_count+ledger["calls"],
                   metadata=replace(graph.metadata, config=dict(config, path_recovery_profile=RECOVERY_PROFILE),
                                    prompt_versions=dict(graph.metadata.prompt_versions,
                                                         path_recovery=PATH_RECOVERY_VERSION))), dict(ledger, state=state)


def _triple_key(subject, relation, object_):
    return (_key(subject), normalize_relation_surface(relation_surface_label(relation)), _key(object_))
