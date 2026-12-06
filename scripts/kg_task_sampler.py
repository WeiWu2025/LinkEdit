#!/usr/bin/env python3
"""Deterministic task sampling and golden-path diagnostics for local KGs."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SamplerConfig:
    max_hops: int = 3
    base_task_budget: int = 6
    max_task_budget: int = 20
    hop_decay: float = 0.5
    min_tasks_per_hop: int = 1
    min_tasks_per_edit: int = 2
    seed: int = 70
    max_candidate_paths: int = 50_000
    question_style: str = "path"
    require_query_safe_paths: bool = False
    require_connected_graph: bool = True
    endpoint_path_policy: str = "error"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SamplerConfig":
        expected = {field.name for field in cls.__dataclass_fields__.values()}
        unknown = set(value) - expected
        if unknown:
            raise ValueError(f"unsupported sampler config keys: {sorted(unknown)}")
        config = cls(**value)
        if config.max_hops < 1:
            raise ValueError("max_hops must be positive")
        if config.base_task_budget < 1 or config.max_task_budget < config.base_task_budget:
            raise ValueError("task budgets must satisfy 1 <= base_task_budget <= max_task_budget")
        if not 0 < config.hop_decay <= 1:
            raise ValueError("hop_decay must be in (0, 1]")
        if config.min_tasks_per_hop < 0 or config.min_tasks_per_edit < 1:
            raise ValueError("minimum task counts are invalid")
        if config.max_candidate_paths < 1:
            raise ValueError("max_candidate_paths must be positive")
        if config.question_style not in {
            "path",
            "natural",
            "endpoint_relation",
            "endpoint_relation_mixed",
            "full_path_reconstruction",
            "paired_reconstruction_compositional",
        }:
            raise ValueError(
                "question_style must be one of "
                "{'path', 'natural', 'endpoint_relation', 'endpoint_relation_mixed', "
                "'full_path_reconstruction', 'paired_reconstruction_compositional'}"
            )
        if type(config.require_query_safe_paths) is not bool:
            raise TypeError("require_query_safe_paths must be a boolean")
        if type(config.require_connected_graph) is not bool:
            raise TypeError("require_connected_graph must be a boolean")
        if config.endpoint_path_policy not in {"error", "seeded_one"}:
            raise ValueError("endpoint_path_policy must be one of {'error', 'seeded_one'}")
        return config


def _require_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def validate_facts(facts: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    if not isinstance(facts, Sequence) or isinstance(facts, (str, bytes)) or not facts:
        raise ValueError("facts must be a non-empty sequence")
    result: dict[str, dict[str, Any]] = {}
    triple_owner: dict[tuple[str, str, str], str] = {}
    for index, raw in enumerate(facts):
        if not isinstance(raw, Mapping):
            raise ValueError(f"facts[{index}] must be an object")
        fact_id = _require_text(raw.get("fact_id"), field=f"facts[{index}].fact_id")
        if fact_id in result:
            raise ValueError(f"duplicate fact_id={fact_id!r}")
        subject = _require_text(raw.get("subject"), field=f"facts[{index}].subject")
        relation = _require_text(raw.get("relation"), field=f"facts[{index}].relation")
        object_ = _require_text(raw.get("object"), field=f"facts[{index}].object")
        normalized = tuple(part.casefold() for part in (subject, relation, object_))
        if normalized in triple_owner:
            raise ValueError(f"duplicate triple in facts {triple_owner[normalized]!r} and {fact_id!r}")
        rewrite_ids = raw.get("rewrite_ids", [])
        if not isinstance(rewrite_ids, list) or any(type(item) is not int or item < 0 for item in rewrite_ids):
            raise ValueError(f"facts[{index}].rewrite_ids must be a list of non-negative integers")
        old_object = raw.get("old_object")
        if old_object is not None:
            old_object = _require_text(old_object, field=f"facts[{index}].old_object")
        fact = {
            "fact_id": fact_id,
            "subject": subject,
            "relation": relation,
            "object": object_,
            "rewrite_ids": sorted(set(rewrite_ids)),
            "old_object": old_object,
        }
        result[fact_id] = fact
        triple_owner[normalized] = fact_id
    return result


def validate_connected(facts_by_id: Mapping[str, Mapping[str, Any]]) -> None:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for fact in facts_by_id.values():
        adjacency[fact["subject"]].add(fact["object"])
        adjacency[fact["object"]].add(fact["subject"])
    start = next(iter(adjacency))
    visited = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    if visited != set(adjacency):
        missing = sorted(set(adjacency) - visited)
        raise ValueError(f"local KG must be connected when edge direction is ignored; disconnected entities={missing}")


def enumerate_candidate_paths(
    facts: Sequence[Mapping[str, Any]],
    *,
    max_hops: int,
    max_candidate_paths: int = 50_000,
    require_connected_graph: bool = True,
) -> list[tuple[str, ...]]:
    facts_by_id = validate_facts(facts)
    if require_connected_graph:
        validate_connected(facts_by_id)
    edited_ids = {fact_id for fact_id, fact in facts_by_id.items() if fact["rewrite_ids"]}
    if not edited_ids:
        raise ValueError("local KG has no edited edge")
    outgoing: dict[str, list[str]] = defaultdict(list)
    for fact_id, fact in facts_by_id.items():
        outgoing[fact["subject"]].append(fact_id)
    for fact_ids in outgoing.values():
        fact_ids.sort()

    paths: set[tuple[str, ...]] = set()

    def visit(node: str, used_nodes: set[str], path: tuple[str, ...], has_edit: bool) -> None:
        if path and has_edit:
            paths.add(path)
            if len(paths) > max_candidate_paths:
                raise ValueError(
                    f"candidate path count exceeds max_candidate_paths={max_candidate_paths}; "
                    "reduce max_hops or crawl radius"
                )
        if len(path) == max_hops:
            return
        for fact_id in outgoing.get(node, []):
            fact = facts_by_id[fact_id]
            next_node = fact["object"]
            if next_node in used_nodes:
                continue
            visit(
                next_node,
                {*used_nodes, next_node},
                (*path, fact_id),
                has_edit or fact_id in edited_ids,
            )

    for start in sorted(outgoing):
        visit(start, {start}, (), False)
    return sorted(paths, key=lambda path: (len(path), path))


def _allocate_hop_quotas(
    capacities: Mapping[int, int],
    *,
    budget: int,
    hop_decay: float,
    minimum: int,
) -> dict[int, int]:
    quotas = {hop: min(minimum, capacity) for hop, capacity in capacities.items() if capacity > 0}
    budget = min(budget, sum(capacities.values()))
    if sum(quotas.values()) > budget:
        raise ValueError(
            f"task budget={budget} cannot satisfy min_tasks_per_hop={minimum} "
            f"for feasible hops={sorted(quotas)}"
        )
    while sum(quotas.values()) < budget:
        available = [hop for hop in quotas if quotas[hop] < capacities[hop]]
        if not available:
            break
        hop = max(available, key=lambda value: (hop_decay ** (value - 1) / (quotas[value] + 1), -value))
        quotas[hop] += 1
    return quotas


def _seeded_rank(path: tuple[str, ...], seed: int) -> str:
    return hashlib.sha256(f"{seed}:{'|'.join(path)}".encode("utf-8")).hexdigest()


def _path_task_question(path: Sequence[str], facts_by_id: Mapping[str, Mapping[str, Any]]) -> str:
    first = facts_by_id[path[0]]
    relations = " -> ".join(f'"{facts_by_id[fact_id]["relation"]}"' for fact_id in path)
    return f"Starting from {first['subject']}, follow the relations {relations}. Which entity is reached?"


def _relation_object_phrase(relation: str, subject_phrase: str) -> str:
    relation_key = " ".join(relation.casefold().split())
    templates = {
        "author": "the author of {subject}",
        "capital": "the capital of {subject}",
        "contains country": "a country contained in {subject}",
        "continent": "the continent of {subject}",
        "country": "the country of {subject}",
        "country of citizenship": "the country of citizenship of {subject}",
        "currency": "the currency of {subject}",
        "developer": "the developer of {subject}",
        "educated at": "the school where {subject} was educated",
        "employer": "the employer of {subject}",
        "field of work": "the field of work of {subject}",
        "founded by": "the founder of {subject}",
        "founder": "the founder of {subject}",
        "headquarters location": "the headquarters location of {subject}",
        "ideology": "the ideology of {subject}",
        "industry": "the industry of {subject}",
        "instance of": "the class that {subject} is an instance of",
        "language family": "the language family of {subject}",
        "located in": "the location of {subject}",
        "location": "the location of {subject}",
        "location of formation": "the location where {subject} was formed",
        "managed by": "the organization that manages {subject}",
        "manufacturer": "the manufacturer of {subject}",
        "member of": "the organization that {subject} is a member of",
        "neighboring country": "a neighboring country of {subject}",
        "notable work": "a notable work of {subject}",
        "occupation": "the occupation of {subject}",
        "official language": "the official language of {subject}",
        "original language": "the original language of {subject}",
        "parent organization": "the parent organization of {subject}",
        "part of": "the larger entity that {subject} is part of",
        "place of birth": "the place of birth of {subject}",
        "product": "a product of {subject}",
        "programming paradigm": "the programming paradigm of {subject}",
        "religion": "the religion of {subject}",
        "ruling party": "the ruling party of {subject}",
        "subclass of": "the superclass of {subject}",
        "subfield of": "the broader field of {subject}",
        "used in": "a thing that {subject} is used in",
    }
    template = templates.get(relation_key, f"the {relation} of {{subject}}")
    return template.format(subject=subject_phrase)


def _natural_task_question(path: Sequence[str], facts_by_id: Mapping[str, Mapping[str, Any]]) -> str:
    phrase = facts_by_id[path[0]]["subject"]
    for fact_id in path:
        phrase = _relation_object_phrase(facts_by_id[fact_id]["relation"], phrase)
    return f"What is {phrase}?"


def _endpoint_relation_question(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    start = facts_by_id[path[0]]["subject"]
    end = facts_by_id[path[-1]]["object"]
    return (
        f"How is {start} related to {end}? "
        f"Describe the relationship path from {start} to {end}."
    )


def _direct_relation_question(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    if len(path) != 1:
        raise ValueError("direct relation question requires exactly one edge")
    fact = facts_by_id[path[0]]
    return f"What is the direct relationship from {fact['subject']} to {fact['object']}?"


def _full_path_question(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    if len(path) < 2:
        raise ValueError("full-path reconstruction question requires at least two edges")
    start = facts_by_id[path[0]]["subject"]
    end = facts_by_id[path[-1]]["object"]
    return (
        f"How are {start} and {end} connected? "
        f"Reconstruct the complete {len(path)}-hop path from {start} to {end}, "
        "naming every intermediate entity and relation."
    )


def _endpoint_relation_answer(relations: Sequence[str]) -> str:
    if not relations:
        raise ValueError("endpoint relation answer requires at least one relation")
    quoted = [f'"{relation}"' for relation in relations]
    if len(quoted) == 1:
        return f"the {quoted[0]} relationship"
    return f"the relationship sequence {', followed by '.join(quoted)}"


def _full_path_answer(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    if len(path) < 2:
        raise ValueError("full-path reconstruction answer requires at least two edges")
    pieces = [facts_by_id[path[0]]["subject"]]
    for fact_id in path:
        fact = facts_by_id[fact_id]
        pieces.extend([f'--"{fact["relation"]}"-->', fact["object"]])
    return "the complete path " + " ".join(pieces)


def _query_safe_path(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
    objects_by_query: Mapping[tuple[str, str], set[str]],
) -> bool:
    return all(
        len(
            objects_by_query[
                (
                    facts_by_id[fact_id]["subject"].casefold(),
                    facts_by_id[fact_id]["relation"].casefold(),
                )
            ]
        )
        == 1
        for fact_id in path
    )


def _task_question(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
    *,
    style: str,
) -> str:
    if style == "path":
        return _path_task_question(path, facts_by_id)
    if style == "natural":
        return _natural_task_question(path, facts_by_id)
    if style in {
        "endpoint_relation",
        "endpoint_relation_mixed",
        "paired_reconstruction_compositional",
    }:
        return _endpoint_relation_question(path, facts_by_id)
    if style == "full_path_reconstruction":
        return _full_path_question(path, facts_by_id)
    raise ValueError(f"unsupported question_style={style!r}")


def _ordered_endpoint_pair(
    path: Sequence[str],
    facts_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    return (
        facts_by_id[path[0]]["subject"].casefold(),
        facts_by_id[path[-1]]["object"].casefold(),
    )


def _validate_unique_endpoint_pairs(
    paths: Sequence[Sequence[str]],
    facts_by_id: Mapping[str, Mapping[str, Any]],
    *,
    include_hop: bool = False,
) -> None:
    owners: dict[tuple[Any, ...], tuple[str, ...]] = {}
    for raw_path in paths:
        path = tuple(raw_path)
        pair: tuple[Any, ...] = _ordered_endpoint_pair(path, facts_by_id)
        if include_hop:
            pair = (*pair, len(path))
        previous = owners.get(pair)
        if previous is not None and previous != path:
            start = facts_by_id[path[0]]["subject"]
            end = facts_by_id[path[-1]]["object"]
            raise ValueError(
                "endpoint_relation requires unique ordered endpoint pairs; "
                f"{start!r} -> {end!r} is shared by paths {list(previous)!r} and {list(path)!r}"
            )
        owners[pair] = path


def _select_seeded_endpoint_paths(
    paths: Sequence[tuple[str, ...]],
    facts_by_id: Mapping[str, Mapping[str, Any]],
    *,
    seed: int,
    include_hop: bool,
) -> tuple[list[tuple[str, ...]], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[tuple[str, ...]]] = defaultdict(list)
    for path in paths:
        key: tuple[Any, ...] = _ordered_endpoint_pair(path, facts_by_id)
        if include_hop:
            key = (*key, len(path))
        grouped[key].append(path)

    retained: list[tuple[str, ...]] = []
    ambiguities: list[dict[str, Any]] = []
    for key in sorted(grouped):
        alternatives = sorted(grouped[key])
        selected = max(
            alternatives,
            key=lambda path: (
                sum(bool(facts_by_id[fact_id]["rewrite_ids"]) for fact_id in path),
                _seeded_rank(path, seed),
            ),
        )
        retained.append(selected)
        if len(alternatives) > 1:
            start = facts_by_id[selected[0]]["subject"]
            end = facts_by_id[selected[-1]]["object"]
            ambiguities.append(
                {
                    "start_entity": start,
                    "end_entity": end,
                    "hop_count": len(selected) if include_hop else None,
                    "candidate_paths": [list(path) for path in alternatives],
                    "selected_path": list(selected),
                    "discarded_paths": [list(path) for path in alternatives if path != selected],
                }
            )
    return sorted(retained, key=lambda path: (len(path), path)), ambiguities


def sample_tasks(
    facts: Sequence[Mapping[str, Any]],
    *,
    config: SamplerConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    facts_by_id = validate_facts(facts)
    if config.require_connected_graph:
        validate_connected(facts_by_id)
    candidates = enumerate_candidate_paths(
        facts,
        max_hops=config.max_hops,
        max_candidate_paths=config.max_candidate_paths,
        require_connected_graph=config.require_connected_graph,
    )
    unfiltered_candidate_count = len(candidates)
    if config.require_query_safe_paths:
        objects_by_query: dict[tuple[str, str], set[str]] = defaultdict(set)
        for fact in facts_by_id.values():
            objects_by_query[
                (fact["subject"].casefold(), fact["relation"].casefold())
            ].add(fact["object"].casefold())
        query_safe_candidates = [
            path for path in candidates if _query_safe_path(path, facts_by_id, objects_by_query)
        ]
        candidates = query_safe_candidates
        if not candidates:
            raise ValueError("no query-safe candidate path contains an edited edge")
    pre_disambiguation_candidate_count = len(candidates)
    endpoint_ambiguities: list[dict[str, Any]] = []
    if config.endpoint_path_policy == "seeded_one" and config.question_style in {
        "endpoint_relation",
        "endpoint_relation_mixed",
        "full_path_reconstruction",
        "paired_reconstruction_compositional",
    }:
        candidates, endpoint_ambiguities = _select_seeded_endpoint_paths(
            candidates,
            facts_by_id,
            seed=config.seed,
            include_hop=config.question_style == "full_path_reconstruction",
        )
        if not candidates:
            raise ValueError("no candidate path remains after endpoint-path disambiguation")
    edited_ids = {fact_id for fact_id, fact in facts_by_id.items() if fact["rewrite_ids"]}
    edit_count = len({rewrite_id for fact in facts_by_id.values() for rewrite_id in fact["rewrite_ids"]})
    capacities = Counter(map(len, candidates))
    reconstruction_anchor_minimum = 0
    if config.question_style in {"endpoint_relation_mixed", "full_path_reconstruction"}:
        reconstruction_anchor_minimum = len(edited_ids) + sum(
            min(config.min_tasks_per_hop, capacity)
            for hop, capacity in capacities.items()
            if hop != 1
        )
    requested_budget = min(
        config.max_task_budget,
        max(
            config.base_task_budget,
            config.min_tasks_per_edit * edit_count,
            reconstruction_anchor_minimum,
        ),
    )
    quotas = _allocate_hop_quotas(
        capacities,
        budget=requested_budget,
        hop_decay=config.hop_decay,
        minimum=config.min_tasks_per_hop,
    )
    selected: list[tuple[str, ...]] = []
    selected_set: set[tuple[str, ...]] = set()
    selected_edges: set[str] = set()
    edit_coverage: Counter[str] = Counter()

    def add(path: tuple[str, ...]) -> None:
        selected.append(path)
        selected_set.add(path)
        selected_edges.update(path)
        edit_coverage.update(set(path) & edited_ids)

    longest_hop = max(capacities)
    longest = max(
        (path for path in candidates if len(path) == longest_hop),
        key=lambda path: (len(set(path) & edited_ids), _seeded_rank(path, config.seed)),
    )
    add(longest)

    if config.question_style in {"endpoint_relation_mixed", "full_path_reconstruction"}:
        # Endpoint-conditioned reconstruction exposes both endpoint entities.
        # Retain one direct closed-book entity target per edited edge so every
        # requested rewrite is still explicitly written into the student.
        for edit_id in sorted(edited_ids):
            direct_path = (edit_id,)
            if direct_path not in candidates:
                raise ValueError(
                    f"edited fact {edit_id!r} has no direct one-hop candidate for an entity anchor"
                )
            if direct_path not in selected_set:
                add(direct_path)
        if len(selected) > sum(quotas.values()):
            raise ValueError(
                f"task budget={sum(quotas.values())} cannot fit one entity anchor per edited fact; "
                "increase base_task_budget"
            )

    for hop in sorted(quotas):
        if sum(len(path) == hop for path in selected) >= min(config.min_tasks_per_hop, quotas[hop]):
            continue
        choices = [path for path in candidates if len(path) == hop and path not in selected_set]
        if choices:
            add(max(choices, key=lambda path: (len(set(path) & edited_ids), _seeded_rank(path, config.seed))))

    for edit_id in sorted(edited_ids):
        while edit_coverage[edit_id] < config.min_tasks_per_edit:
            choices = [path for path in candidates if edit_id in path and path not in selected_set]
            if not choices:
                raise ValueError(
                    f"edited fact {edit_id!r} cannot reach min_tasks_per_edit={config.min_tasks_per_edit}"
                )
            if len(selected) >= sum(quotas.values()):
                raise ValueError(
                    f"task budget={sum(quotas.values())} cannot satisfy edited-edge coverage; "
                    "increase base_task_budget"
                )
            add(
                max(
                    choices,
                    key=lambda path: (
                        int(sum(len(item) == len(path) for item in selected) < quotas[len(path)]),
                        len((set(path) & edited_ids) - set(edit_coverage)),
                        len(set(path) - selected_edges),
                        _seeded_rank(path, config.seed),
                    ),
                )
            )

    while len(selected) < sum(quotas.values()):
        choices = [
            path
            for path in candidates
            if path not in selected_set
            and sum(len(item) == len(path) for item in selected) < quotas[len(path)]
        ]
        if not choices:
            # Coverage anchors can consume an over-quota hop. Fill from any remaining capacity.
            choices = [path for path in candidates if path not in selected_set]
        if not choices:
            break
        add(
            max(
                choices,
                key=lambda path: (
                    len((set(path) & edited_ids) - set(edit_coverage)),
                    len(set(path) - selected_edges),
                    len(set(path) & edited_ids),
                    _seeded_rank(path, config.seed),
                ),
            )
        )

    if config.question_style in {
        "endpoint_relation",
        "endpoint_relation_mixed",
        "full_path_reconstruction",
        "paired_reconstruction_compositional",
    }:
        relation_paths = [
            path
            for path in selected
            if not (
                config.question_style == "endpoint_relation_mixed"
                and len(path) == 1
                and path[0] in edited_ids
            )
        ]
        if config.question_style == "full_path_reconstruction":
            relation_paths = selected
        _validate_unique_endpoint_pairs(
            relation_paths,
            facts_by_id,
            include_hop=config.question_style == "full_path_reconstruction",
        )

    tasks = []
    for task_index, path in enumerate(selected):
        endpoint = facts_by_id[path[-1]]["object"]
        relation_path = [facts_by_id[fact_id]["relation"] for fact_id in path]
        if config.question_style == "full_path_reconstruction":
            common = {
                "path_fact_ids": list(path),
                "hop_count": len(path),
                "rewrite_ids": sorted(
                    {
                        rewrite_id
                        for fact_id in path
                        for rewrite_id in facts_by_id[fact_id]["rewrite_ids"]
                    }
                ),
            }
            if len(path) == 1:
                if path[0] not in edited_ids:
                    raise ValueError("one-hop full-path task must be an edited edge")
                tasks.extend(
                    [
                        {
                            **common,
                            "task_id": f"sampled_task_{task_index:02d}_entity_anchor",
                            "question": _natural_task_question(path, facts_by_id),
                            "answer": endpoint,
                            "task_type": "entity_anchor",
                            "is_longest_anchor": path == longest,
                        },
                        {
                            **common,
                            "task_id": f"sampled_task_{task_index:02d}_relation_anchor",
                            "question": _direct_relation_question(path, facts_by_id),
                            "answer": _endpoint_relation_answer(relation_path),
                            "task_type": "relation_anchor",
                            "relation_path": relation_path,
                            "is_longest_anchor": False,
                        },
                    ]
                )
            else:
                tasks.append(
                    {
                        **common,
                        "task_id": f"sampled_task_{task_index:02d}_full_path",
                        "question": _full_path_question(path, facts_by_id),
                        "answer": _full_path_answer(path, facts_by_id),
                        "task_type": "full_path_reconstruction",
                        "relation_path": relation_path,
                        "is_longest_anchor": path == longest,
                    }
                )
            continue
        is_entity_anchor = (
            config.question_style == "endpoint_relation_mixed"
            and len(path) == 1
            and path[0] in edited_ids
        )
        is_relation_task = config.question_style == "endpoint_relation" or (
            config.question_style == "endpoint_relation_mixed" and not is_entity_anchor
        )
        task = {
            "task_id": f"sampled_task_{task_index:02d}",
            "path_fact_ids": list(path),
            "hop_count": len(path),
            "question": (
                _natural_task_question(path, facts_by_id)
                if is_entity_anchor
                else _task_question(path, facts_by_id, style=config.question_style)
            ),
            "answer": (
                _endpoint_relation_answer(relation_path)
                if is_relation_task
                else endpoint
            ),
            "rewrite_ids": sorted(
                {rewrite_id for fact_id in path for rewrite_id in facts_by_id[fact_id]["rewrite_ids"]}
            ),
            "is_longest_anchor": path == longest,
        }
        if config.question_style == "endpoint_relation_mixed":
            task["task_type"] = "entity_anchor" if is_entity_anchor else "endpoint_relation"
        if is_relation_task:
            task["relation_path"] = relation_path
        if config.question_style == "paired_reconstruction_compositional":
            reconstruction = {
                **task,
                "task_id": f"sampled_task_{task_index:02d}_reconstruction",
                "question": _endpoint_relation_question(path, facts_by_id),
                "answer": _endpoint_relation_answer(relation_path),
                "task_type": "reconstruction",
                "relation_path": relation_path,
            }
            compositional = {
                key: value for key, value in task.items() if key != "relation_path"
            }
            compositional.update(
                {
                    "task_id": f"sampled_task_{task_index:02d}_compositional",
                    "question": _natural_task_question(path, facts_by_id),
                    "answer": endpoint,
                    "task_type": "compositional",
                    "is_longest_anchor": False,
                }
            )
            tasks.extend([reconstruction, compositional])
        else:
            tasks.append(task)
    diagnostics = {
        "candidate_path_count": len(candidates),
        "candidate_hop_histogram": {str(hop): capacities[hop] for hop in sorted(capacities)},
        "requested_task_budget": requested_budget,
        "sampled_task_count": len(tasks),
        "target_hop_histogram": {str(hop): quotas[hop] for hop in sorted(quotas)},
        "sampled_hop_histogram": dict(sorted(Counter(task["hop_count"] for task in tasks).items())),
        "longest_admissible_hops": longest_hop,
        "longest_anchor_task_id": next(task["task_id"] for task in tasks if task["is_longest_anchor"]),
        "edit_task_coverage": {fact_id: edit_coverage[fact_id] for fact_id in sorted(edited_ids)},
        "question_style": config.question_style,
        "require_connected_graph": config.require_connected_graph,
        "endpoint_path_policy": config.endpoint_path_policy,
    }
    if config.endpoint_path_policy == "seeded_one":
        diagnostics.update(
            {
                "pre_disambiguation_candidate_path_count": pre_disambiguation_candidate_count,
                "endpoint_ambiguity_group_count": len(endpoint_ambiguities),
                "endpoint_ambiguity_discarded_path_count": sum(
                    len(group["discarded_paths"]) for group in endpoint_ambiguities
                ),
                "endpoint_ambiguities": endpoint_ambiguities,
            }
        )
    if config.require_query_safe_paths:
        diagnostics.update(
            {
                "unfiltered_candidate_path_count": unfiltered_candidate_count,
                "query_safe_candidate_path_count": len(query_safe_candidates),
                "require_query_safe_paths": True,
            }
        )
    if config.question_style in {
        "full_path_reconstruction",
        "paired_reconstruction_compositional",
    }:
        diagnostics.update(
            {
                "sampled_path_count": len(selected),
                "sampled_path_hop_histogram": dict(sorted(Counter(map(len, selected)).items())),
                "task_view_histogram": dict(sorted(Counter(task["task_type"] for task in tasks).items())),
            }
        )
    if config.question_style in {
        "endpoint_relation",
        "endpoint_relation_mixed",
        "full_path_reconstruction",
        "paired_reconstruction_compositional",
    }:
        unique_endpoint_pairs = {
            (
                *_ordered_endpoint_pair(task["path_fact_ids"], facts_by_id),
                task["hop_count"] if config.question_style == "full_path_reconstruction" else None,
            )
            for task in tasks
            if task.get("task_type", "endpoint_relation")
            in {"endpoint_relation", "relation_anchor", "full_path_reconstruction", "reconstruction"}
        }
        relation_task_count = sum(
            task.get("task_type", "endpoint_relation")
            in {"endpoint_relation", "relation_anchor", "full_path_reconstruction", "reconstruction"}
            for task in tasks
        )
        diagnostics.update(
            {
                "unique_endpoint_pair_count": len(unique_endpoint_pairs),
                "endpoint_pair_collision_count": relation_task_count - len(unique_endpoint_pairs),
            }
        )
    if config.question_style == "endpoint_relation_mixed":
        diagnostics["entity_anchor_count"] = sum(
            task["task_type"] == "entity_anchor" for task in tasks
        )
    if config.question_style == "full_path_reconstruction":
        diagnostics.update(
            {
                "entity_anchor_count": sum(task["task_type"] == "entity_anchor" for task in tasks),
                "relation_anchor_count": sum(task["task_type"] == "relation_anchor" for task in tasks),
                "full_path_task_count": sum(
                    task["task_type"] == "full_path_reconstruction" for task in tasks
                ),
            }
        )
    return tasks, diagnostics


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for index, right_item in enumerate(right, start=1):
            if left_item == right_item:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def golden_overlap_diagnostics(
    sampled_tasks: Sequence[Mapping[str, Any]],
    *,
    golden_path_fact_ids: Sequence[str],
    edited_fact_ids: set[str],
) -> dict[str, Any]:
    golden = list(golden_path_fact_ids)
    if not golden or len(set(golden)) != len(golden):
        raise ValueError("golden_path_fact_ids must be a non-empty path without duplicate facts")
    sampled_paths = [list(task["path_fact_ids"]) for task in sampled_tasks]
    if not sampled_paths:
        raise ValueError("sampled_tasks must be non-empty")
    golden_set = set(golden)
    recalls = [len(set(path) & golden_set) / len(golden) for path in sampled_paths]
    ordered = [_lcs_length(path, golden) / len(golden) for path in sampled_paths]
    union = set().union(*(set(path) for path in sampled_paths))
    golden_nonedit = golden_set - edited_fact_ids
    if golden_nonedit:
        max_nonedit_overlap: float | None = max(
            len(set(path) & golden_nonedit) / len(golden_nonedit) for path in sampled_paths
        )
    else:
        max_nonedit_overlap = None
    return {
        "golden_hops": len(golden),
        "golden_edit_edge_count": len(golden_set & edited_fact_ids),
        "golden_nonedit_edge_count": len(golden_nonedit),
        "max_overlap": max(recalls),
        "max_ordered_overlap": max(ordered),
        "max_nonedit_overlap": max_nonedit_overlap,
        "union_overlap": len(union & golden_set) / len(golden),
        "has_exact_golden_path": any(path == golden for path in sampled_paths),
    }
