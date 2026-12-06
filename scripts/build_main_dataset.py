#!/usr/bin/env python3
"""Build sampled-KG OPD cases from a completed crawler handoff."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from kg_task_sampler import SamplerConfig, golden_overlap_diagnostics, sample_tasks, validate_facts
except ModuleNotFoundError:  # Imported as scripts.* from the project root.
    from .kg_task_sampler import (  # type: ignore[no-redef]
        SamplerConfig,
        golden_overlap_diagnostics,
        sample_tasks,
        validate_facts,
    )


HANDOFF_SCHEMA_VERSION = "ske.opd_kg_handoff.v1"
KG_SCHEMA_VERSION = "ske.sampled_local_kg.v1"
PILOT_SCHEMA_VERSION = "ske.crawled_kg_opd_pilot_manifest.v1"
DEFAULT_TEACHER_CONTEXT_VARIANT = "evolution_demo_relation_fidelity_v1"
DEFAULT_SAMPLING_CONFIG = "test"
SAMPLING_CONFIGS = {
    "test": {
        "max_hops": 3,
        "base_task_budget": 4,
        "max_task_budget": 20,
        "hop_decay": 0.5,
        "min_tasks_per_hop": 1,
        "min_tasks_per_edit": 1,
        "max_candidate_paths": 50_000,
        "question_style": "full_path_reconstruction",
        "require_query_safe_paths": False,
        "require_connected_graph": False,
        "endpoint_path_policy": "seeded_one",
    },
}


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _normalize(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected non-empty text, got {value!r}")
    return " ".join(value.casefold().split())


def _triple(value: Any, *, field: str) -> tuple[str, str, str]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field} must be a three-item list")
    result = tuple(str(item).strip() for item in value)
    if any(not item for item in result):
        raise ValueError(f"{field} must contain non-empty strings")
    return result  # type: ignore[return-value]


def _edge_text(edge: Mapping[str, Any], key: str) -> str:
    entity = edge.get(key)
    if not isinstance(entity, Mapping):
        raise ValueError(f"crawler edge is missing {key}")
    return str(entity.get("label", "")).strip()


def _relation_surfaces(edge: Mapping[str, Any]) -> set[str]:
    relation = edge.get("relation")
    if not isinstance(relation, Mapping):
        raise ValueError("crawler edge is missing relation metadata")
    return {
        _normalize(value)
        for key in ("label", "canonical_label", "detailed_label")
        if (value := relation.get(key)) is not None and str(value).strip()
    }


def _detailed_golden_rows(source: Mapping[str, Any]) -> list[Mapping[str, Any] | None]:
    orig = source.get("orig")
    if not isinstance(orig, Mapping):
        raise ValueError(f"source_case_id={source.get('case_id')}: orig is missing")
    golden = orig.get("new_triples_labeled")
    detailed = orig.get("new_triples_detailed_relations")
    if not isinstance(golden, list) or not golden:
        raise ValueError(f"source_case_id={source.get('case_id')}: golden path is missing")
    if detailed is None:
        return [None] * len(golden)
    if not isinstance(detailed, list) or len(detailed) != len(golden):
        raise ValueError(f"source_case_id={source.get('case_id')}: detailed golden path is misaligned")
    return [row if isinstance(row, Mapping) else None for row in detailed]


def _golden_edge_match(
    edge: Mapping[str, Any],
    golden: tuple[str, str, str],
    detailed: Mapping[str, Any] | None,
) -> bool:
    if _normalize(_edge_text(edge, "subject")) != _normalize(golden[0]):
        return False
    if _normalize(_edge_text(edge, "object")) != _normalize(golden[2]):
        return False
    allowed = {_normalize(golden[1])}
    if detailed is not None:
        for key in ("detailed_relation", "canonical_detailed_relation"):
            value = detailed.get(key)
            if isinstance(value, str) and value.strip():
                allowed.add(_normalize(value))
    return bool(_relation_surfaces(edge) & allowed)


def _rewrite_ids_for_edge(edge: Mapping[str, Any], case: Mapping[str, Any]) -> list[int]:
    if edge.get("origin") != "edit_new":
        return []
    subject = _normalize(_edge_text(edge, "subject"))
    object_ = _normalize(_edge_text(edge, "object"))
    rewrites = case.get("requested_rewrite")
    if not isinstance(rewrites, list):
        raise ValueError(f"case_id={case.get('case_id')}: requested_rewrite is missing")
    matches = []
    for index, rewrite in enumerate(rewrites):
        if not isinstance(rewrite, Mapping):
            continue
        target = rewrite.get("target_new")
        if not isinstance(target, Mapping):
            continue
        if _normalize(rewrite.get("subject")) == subject and _normalize(target.get("str")) == object_:
            matches.append(index)
    if len(matches) != 1:
        raise ValueError(
            f"case_id={case.get('case_id')}: edit-new crawler edge must match exactly one rewrite; "
            f"edge={_edge_text(edge, 'subject')!r}->{_edge_text(edge, 'object')!r}, matches={matches}"
        )
    return matches


def _build_case_facts(
    *,
    case: Mapping[str, Any],
    source: Mapping[str, Any],
    relation_edges: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, Any]]:
    golden_raw = source["orig"]["new_triples_labeled"]
    golden = [_triple(row, field=f"golden[{index}]") for index, row in enumerate(golden_raw)]
    detailed_rows = _detailed_golden_rows(source)
    edit_hops = set(source["orig"].get("edit_triples_idx", []))
    edge_golden_hop: dict[str, int] = {}
    golden_edge_ids: dict[int, str] = {}
    edit_identity_matched_hops: list[int] = []
    for hop_index, (triple, detailed) in enumerate(zip(golden, detailed_rows)):
        matches = [edge for edge in relation_edges if _golden_edge_match(edge, triple, detailed)]
        if not matches and hop_index in edit_hops:
            # Crawler relation surfaces may be natural paraphrases of the
            # benchmark label (for example, creator/created by). An edit_new
            # edge is already grounded by its unique rewrite subject/object.
            matches = [
                edge
                for edge in relation_edges
                if edge.get("origin") == "edit_new"
                and _normalize(_edge_text(edge, "subject")) == _normalize(triple[0])
                and _normalize(_edge_text(edge, "object")) == _normalize(triple[2])
                and _rewrite_ids_for_edge(edge, case)
            ]
            if matches:
                edit_identity_matched_hops.append(hop_index)
        if len(matches) > 1:
            raise ValueError(
                f"source_case_id={source.get('case_id')}: golden hop {hop_index} matches multiple crawler edges"
            )
        if matches:
            edge_id = str(matches[0].get("edge_id", "")).strip()
            if not edge_id:
                raise ValueError("crawler relation edge has no edge_id")
            if edge_id in edge_golden_hop:
                raise ValueError(f"crawler edge {edge_id!r} matches multiple golden hops")
            edge_golden_hop[edge_id] = hop_index

    candidate_rows: list[dict[str, Any]] = []
    for edge_index, edge in enumerate(relation_edges):
        edge_id = str(edge.get("edge_id", "")).strip()
        if not edge_id:
            raise ValueError(f"relation_task_graph[{edge_index}] has no edge_id")
        rewrite_ids = _rewrite_ids_for_edge(edge, case)
        hop_index = edge_golden_hop.get(edge_id)
        fact_id = f"g{hop_index}" if hop_index is not None else f"crawl:{edge_id}"
        relation = edge.get("relation")
        if not isinstance(relation, Mapping):
            raise ValueError(f"crawler edge {edge_id!r} is missing relation")
        relation_text = str(relation.get("detailed_label") or relation.get("canonical_label") or "").strip()
        if hop_index is not None:
            relation_text = golden[hop_index][1]
        if not relation_text:
            raise ValueError(f"crawler edge {edge_id!r} has no usable directed relation surface")
        old_object = None
        if rewrite_ids:
            old_object = case["requested_rewrite"][rewrite_ids[0]]["target_true"]["str"]
        candidate_rows.append(
            {
                "edge_id": edge_id,
                "edge_index": edge_index,
                "hop_index": hop_index,
                "fact": {
                    "fact_id": fact_id,
                    "subject": _edge_text(edge, "subject"),
                    "relation": relation_text,
                    "object": _edge_text(edge, "object"),
                    "rewrite_ids": rewrite_ids,
                    "old_object": old_object,
                },
            }
        )

    # The compiled relation view can retain semantically identical edges with
    # different crawler IDs. Collapse those without changing graph meaning,
    # preferring benchmark-aligned or edited rows over ordinary probe rows.
    rows_by_triple: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in candidate_rows:
        fact = row["fact"]
        key = tuple(_normalize(fact[field]) for field in ("subject", "relation", "object"))
        rows_by_triple.setdefault(key, []).append(row)
    selected_rows: list[dict[str, Any]] = []
    duplicate_edges: list[dict[str, Any]] = []
    for rows in rows_by_triple.values():
        selected = max(
            rows,
            key=lambda row: (
                row["hop_index"] is not None,
                bool(row["fact"]["rewrite_ids"]),
                str(row["edge_id"]),
            ),
        )
        selected_rows.append(selected)
        if len(rows) > 1:
            duplicate_edges.append(
                {
                    "kept_edge_id": selected["edge_id"],
                    "discarded_edge_ids": sorted(
                        row["edge_id"] for row in rows if row is not selected
                    ),
                }
            )
    selected_rows.sort(key=lambda row: row["edge_index"])
    facts = [row["fact"] for row in selected_rows]
    training_ids = [fact["fact_id"] for fact in facts]
    matched_golden_hops = sorted(
        row["hop_index"] for row in selected_rows if row["hop_index"] is not None
    )
    for row in selected_rows:
        if row["hop_index"] is not None:
            golden_edge_ids[row["hop_index"]] = row["fact"]["fact_id"]

    if not edit_hops.issubset(set(matched_golden_hops)):
        raise ValueError(
            f"source_case_id={source.get('case_id')}: crawler graph is missing edited golden hops "
            f"{sorted(edit_hops - set(matched_golden_hops))}"
        )

    # Store unmatched benchmark facts for diagnostics only. The sampler receives training_fact_ids.
    diagnostic_ids = []
    for hop_index, (subject, relation, object_) in enumerate(golden):
        if hop_index in golden_edge_ids:
            continue
        fact_id = f"g{hop_index}"
        facts.append(
            {
                "fact_id": fact_id,
                "subject": subject,
                "relation": relation,
                "object": object_,
                "rewrite_ids": [],
                "old_object": None,
            }
        )
        golden_edge_ids[hop_index] = fact_id
        diagnostic_ids.append(fact_id)

    validate_facts(facts)
    return (
        facts,
        training_ids,
        [golden_edge_ids[index] for index in range(len(golden))],
        {
            "crawler_fact_count": len(training_ids),
            "crawler_raw_fact_count": len(relation_edges),
            "matched_golden_hops": sorted(matched_golden_hops),
            "edit_identity_matched_golden_hops": sorted(edit_identity_matched_hops),
            "duplicate_edge_groups": duplicate_edges,
            "duplicate_edge_discarded_count": sum(
                len(group["discarded_edge_ids"]) for group in duplicate_edges
            ),
            "diagnostic_only_golden_fact_ids": diagnostic_ids,
        },
    )


def build_dataset(
    *,
    handoff: Mapping[str, Any],
    pilot_cases: Sequence[Mapping[str, Any]],
    source_cases: Sequence[Mapping[str, Any]],
    seed: int = 70,
    teacher_context_variant: str = DEFAULT_TEACHER_CONTEXT_VARIANT,
    sampling_config: str = DEFAULT_SAMPLING_CONFIG,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sampling_config not in SAMPLING_CONFIGS:
        raise ValueError(f"unsupported sampling config: {sampling_config!r}")
    config_template = {**SAMPLING_CONFIGS[sampling_config], "seed": seed}
    if handoff.get("schema_version") != HANDOFF_SCHEMA_VERSION or handoff.get("status") != "complete":
        raise ValueError("handoff must be a completed ske.opd_kg_handoff.v1 artifact")
    pilot_by_id = {case.get("case_id"): case for case in pilot_cases}
    source_by_id = {case.get("case_id"): case for case in source_cases}
    graph_by_source = {row.get("source_case_id"): row for row in handoff.get("source_graphs", [])}

    first_mapping_by_source: dict[int, Mapping[str, Any]] = {}
    for mapping in handoff.get("opd_cases", []):
        if not isinstance(mapping, Mapping):
            raise ValueError("handoff.opd_cases entries must be objects")
        source_case_id = mapping.get("graph_source_case_id")
        if not isinstance(source_case_id, int):
            raise ValueError("handoff mapping has no graph_source_case_id")
        first_mapping_by_source.setdefault(source_case_id, mapping)
    if set(first_mapping_by_source) != set(graph_by_source):
        raise ValueError("handoff source graphs and OPD mappings are not aligned")

    derived = []
    conditions = []
    group_counts: Counter[str] = Counter()
    total_tasks = 0
    total_endpoint_ambiguity_groups = 0
    total_endpoint_discarded_paths = 0
    total_duplicate_discarded_edges = 0
    total_edit_identity_matches = 0
    for derived_index, source_case_id in enumerate(sorted(first_mapping_by_source)):
        mapping = first_mapping_by_source[source_case_id]
        pilot_case = pilot_by_id.get(mapping.get("pilot_case_id"))
        source_case = source_by_id.get(source_case_id)
        graph_record = graph_by_source[source_case_id]
        if not isinstance(pilot_case, Mapping) or not isinstance(source_case, Mapping):
            raise ValueError(f"source_case_id={source_case_id}: pilot/source case is missing")
        graph_path = Path(str(graph_record.get("derived_graph_path", "")))
        graph_artifact = _read_json(graph_path)
        relation_edges = graph_artifact.get("views", {}).get("relation_task_graph")
        if not isinstance(relation_edges, list) or not relation_edges:
            raise ValueError(f"source_case_id={source_case_id}: relation_task_graph is empty")

        facts, training_ids, golden_ids, provenance = _build_case_facts(
            case=pilot_case,
            source=source_case,
            relation_edges=relation_edges,
        )
        training_set = set(training_ids)
        training_facts = [fact for fact in facts if fact["fact_id"] in training_set]
        case_seed = seed + source_case_id
        config = SamplerConfig.from_mapping({**config_template, "seed": case_seed})
        tasks, sampling = sample_tasks(training_facts, config=config)
        total_endpoint_ambiguity_groups += sampling["endpoint_ambiguity_group_count"]
        total_endpoint_discarded_paths += sampling["endpoint_ambiguity_discarded_path_count"]
        total_duplicate_discarded_edges += provenance["duplicate_edge_discarded_count"]
        total_edit_identity_matches += len(provenance["edit_identity_matched_golden_hops"])
        edited_ids = {fact["fact_id"] for fact in training_facts if fact["rewrite_ids"]}
        overlap = golden_overlap_diagnostics(
            tasks,
            golden_path_fact_ids=golden_ids,
            edited_fact_ids=edited_ids,
        )
        sampling.update(
            {
                "seed": case_seed,
                "base_seed": case_seed,
                "seed_offset": 0,
                "variant_index": 0,
                "variant_name": "crawl_seed0",
                "target_max_overlap": None,
            }
        )
        code_group = mapping.get("code_group") or "unlabeled"
        if code_group not in {"correct", "partial", "wrong", "unlabeled"}:
            raise ValueError(f"source_case_id={source_case_id}: invalid CODE group={code_group!r}")
        group_counts[code_group] += 1
        case = copy.deepcopy(pilot_case)
        case["case_id"] = 9_200_000 + derived_index
        pilot_graph = pilot_case.get("sampled_local_kg")
        heldout_question_source = (
            pilot_graph.get("heldout_question_source", "source")
            if isinstance(pilot_graph, Mapping)
            else "source"
        )
        case["sampled_local_kg"] = {
            "schema_version": KG_SCHEMA_VERSION,
            "source_case_id": source_case_id,
            "code_group": code_group,
            "facts": facts,
            "training_fact_ids": training_ids,
            "golden_path_fact_ids": golden_ids,
            "sampled_tasks": tasks,
            "sampling": sampling,
            "golden_overlap": overlap,
            "golden_question_diagnostics": [
                {"question_index": index, "question": question, **overlap}
                for index, question in enumerate(case["questions"])
            ],
            "heldout_question_source": heldout_question_source,
            "teacher_context_variant": teacher_context_variant,
            "graph_provenance": {
                "source": "crawler_handoff",
                "source_case_id": source_case_id,
                "derived_graph_path": str(graph_path.resolve()),
                "fact_view": "views.relation_task_graph",
                "reachability_view_used_for_sampling": False,
                **provenance,
            },
        }
        derived.append(case)
        total_tasks += len(tasks)
        conditions.append(
            {
                "case_id": case["case_id"],
                "source_case_id": source_case_id,
                "code_group": code_group,
                "variant_index": 0,
                "variant_name": "crawl_seed0",
                "target_max_overlap": None,
                "seed": case_seed,
                "seed_offset": 0,
                "sampled_task_count": len(tasks),
                "sampled_hop_histogram": sampling["sampled_hop_histogram"],
                "crawler_fact_count": provenance["crawler_fact_count"],
                "diagnostic_only_golden_fact_count": len(provenance["diagnostic_only_golden_fact_ids"]),
                "endpoint_ambiguity_group_count": sampling["endpoint_ambiguity_group_count"],
                "endpoint_ambiguity_discarded_path_count": sampling[
                    "endpoint_ambiguity_discarded_path_count"
                ],
                "duplicate_edge_discarded_count": provenance["duplicate_edge_discarded_count"],
                "edit_identity_matched_golden_hop_count": len(
                    provenance["edit_identity_matched_golden_hops"]
                ),
                **overlap,
            }
        )

    manifest = {
        "schema_version": PILOT_SCHEMA_VERSION,
        "kg_schema_version": KG_SCHEMA_VERSION,
        "teacher_context_variant": teacher_context_variant,
        "sampling_config": sampling_config,
        "sampler": config_template,
        "sampling_variants": [
            {"variant_index": 0, "variant_name": "crawl_seed0", "target_max_overlap": None}
        ],
        "source_case_count": len(derived),
        "derived_case_count": len(derived),
        "sampled_task_count": total_tasks,
        "stage2_candidate_count": total_tasks * 4 * 8,
        "endpoint_ambiguity_group_count": total_endpoint_ambiguity_groups,
        "endpoint_ambiguity_discarded_path_count": total_endpoint_discarded_paths,
        "duplicate_edge_discarded_count": total_duplicate_discarded_edges,
        "edit_identity_matched_golden_hop_count": total_edit_identity_matches,
        "group_counts": dict(sorted(group_counts.items())),
        "variant_counts": {"crawl_seed0": len(derived)},
        "conditions": conditions,
    }
    return derived, manifest


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--teacher-context-variant", default=DEFAULT_TEACHER_CONTEXT_VARIANT)
    parser.add_argument(
        "--sampling-config", choices=tuple(SAMPLING_CONFIGS), default=DEFAULT_SAMPLING_CONFIG
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    handoff = _read_json(args.handoff)
    selection_path = Path(handoff["selection_manifest"]["path"])
    selection = _read_json(selection_path)
    pilot_path = Path(selection["inputs"]["pilot_data"]["path"])
    source_path = Path(selection["inputs"]["source_data"]["path"])
    pilot_cases = _read_json(pilot_path)
    source_cases = _read_json(source_path)
    if not isinstance(pilot_cases, list) or not isinstance(source_cases, list):
        raise ValueError("pilot and source datasets must be lists")
    derived, manifest = build_dataset(
        handoff=handoff,
        pilot_cases=pilot_cases,
        source_cases=source_cases,
        seed=args.seed,
        teacher_context_variant=args.teacher_context_variant,
        sampling_config=args.sampling_config,
    )
    manifest["inputs"] = {
        "handoff": {"path": str(args.handoff.resolve()), "sha256": _sha256(args.handoff)},
        "selection_manifest": {"path": str(selection_path.resolve()), "sha256": _sha256(selection_path)},
        "pilot_data": {"path": str(pilot_path.resolve()), "sha256": _sha256(pilot_path)},
        "source_data": {"path": str(source_path.resolve()), "sha256": _sha256(source_path)},
    }
    _write_json_atomic(args.output, derived)
    _write_json_atomic(args.manifest, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "manifest": str(args.manifest.resolve()),
                "derived_case_count": len(derived),
                "sampled_task_count": manifest["sampled_task_count"],
                "stage2_candidate_count": manifest["stage2_candidate_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
