#!/usr/bin/env python3
"""Prepare and finalize a leakage-safe KG crawl for main-experiment cases."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SELECTION_SCHEMA_VERSION = "ske.opd_kg_crawl_selection.v1"
HANDOFF_SCHEMA_VERSION = "ske.opd_kg_handoff.v1"
EXPECTED_VIEW_SCHEMA_VERSION = "ske.kg_views.v7"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read JSON from {path}: {exc}") from exc


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_nonnegative_int(value: Any, *, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _normalized_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return " ".join(value.split()).casefold()


def _entity_signature(value: Any, *, field: str) -> tuple[str | None, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    external_id = value.get("id")
    if external_id is not None and (not isinstance(external_id, str) or not external_id.strip()):
        raise ValueError(f"{field}.id must be null or a non-empty string")
    return (
        external_id.strip() if isinstance(external_id, str) else None,
        _normalized_text(value.get("str"), field=f"{field}.str"),
    )


def _edit_signature(case: Mapping[str, Any], *, field: str) -> tuple[tuple[Any, ...], ...]:
    rewrites = case.get("requested_rewrite")
    if not isinstance(rewrites, list) or not rewrites:
        raise ValueError(f"{field}.requested_rewrite must be a non-empty list")
    result: list[tuple[Any, ...]] = []
    for index, rewrite in enumerate(rewrites):
        item_field = f"{field}.requested_rewrite[{index}]"
        if not isinstance(rewrite, Mapping):
            raise ValueError(f"{item_field} must be an object")
        relation_id = rewrite.get("relation_id")
        if not isinstance(relation_id, str) or not relation_id.strip():
            raise ValueError(f"{item_field}.relation_id must be a non-empty string")
        result.append(
            (
                _normalized_text(rewrite.get("subject"), field=f"{item_field}.subject"),
                relation_id.strip(),
                _entity_signature(rewrite.get("target_new"), field=f"{item_field}.target_new"),
                _entity_signature(rewrite.get("target_true"), field=f"{item_field}.target_true"),
            )
        )
    return tuple(result)


def _fingerprint(signature: Sequence[Sequence[Any]]) -> str:
    payload = json.dumps(signature, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_case_id(case: Mapping[str, Any], *, index: int) -> int:
    graph = case.get("sampled_local_kg")
    if isinstance(graph, Mapping) and graph.get("source_case_id") is not None:
        value = graph.get("source_case_id")
    else:
        value = case.get("source_case_id", case.get("case_id"))
    return _require_nonnegative_int(value, field=f"pilot[{index}].source_case_id")


def _minimal_source_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only edit metadata needed by the crawler."""

    rewrite_keys = (
        "subject",
        "relation_id",
        "prompt",
        "relation_label",
        "target_new",
        "target_true",
        "detailed_relation",
        "inverse_detailed_relation",
        "canonical_detailed_relation",
        "canonical_inverse_detailed_relation",
    )
    minimal_rewrites = [
        {key: copy.deepcopy(rewrite[key]) for key in rewrite_keys if key in rewrite}
        for rewrite in case["requested_rewrite"]
    ]
    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "requested_rewrite": minimal_rewrites,
    }
    orig = case.get("orig")
    if isinstance(orig, Mapping) and isinstance(orig.get("edit_triples"), list):
        result["orig"] = {"edit_triples": copy.deepcopy(orig["edit_triples"])}
    return result


def prepare_selection(*, pilot_data: Path, source_data: Path, output_dir: Path) -> dict[str, Any]:
    pilot_cases = _read_json(pilot_data)
    source_cases = _read_json(source_data)
    if not isinstance(pilot_cases, list) or not pilot_cases:
        raise ValueError("pilot data must be a non-empty JSON list")
    if not isinstance(source_cases, list) or not source_cases:
        raise ValueError("source data must be a non-empty JSON list")

    source_by_id: dict[int, Mapping[str, Any]] = {}
    for index, case in enumerate(source_cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"source[{index}] must be an object")
        case_id = _require_nonnegative_int(case.get("case_id"), field=f"source[{index}].case_id")
        if case_id in source_by_id:
            raise ValueError(f"source data contains duplicate case_id={case_id}")
        source_by_id[case_id] = case

    seen_pilot_ids: set[int] = set()
    source_ids: list[int] = []
    source_signatures: dict[int, tuple[tuple[Any, ...], ...]] = {}
    mappings: list[dict[str, Any]] = []
    for index, case in enumerate(pilot_cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"pilot[{index}] must be an object")
        pilot_case_id = _require_nonnegative_int(case.get("case_id"), field=f"pilot[{index}].case_id")
        if pilot_case_id in seen_pilot_ids:
            raise ValueError(f"pilot data contains duplicate case_id={pilot_case_id}")
        seen_pilot_ids.add(pilot_case_id)
        source_case_id = _source_case_id(case, index=index)
        if source_case_id not in source_by_id:
            raise ValueError(f"pilot case_id={pilot_case_id} references missing source_case_id={source_case_id}")

        pilot_signature = _edit_signature(case, field=f"pilot[{index}]")
        source_signature = _edit_signature(
            source_by_id[source_case_id], field=f"source case_id={source_case_id}"
        )
        if pilot_signature != source_signature:
            raise ValueError(
                f"pilot case_id={pilot_case_id} edit does not match source_case_id={source_case_id}"
            )
        if source_case_id in source_signatures and source_signatures[source_case_id] != pilot_signature:
            raise ValueError(f"pilot variants disagree on edits for source_case_id={source_case_id}")
        if source_case_id not in source_signatures:
            source_signatures[source_case_id] = pilot_signature
            source_ids.append(source_case_id)

        graph = case.get("sampled_local_kg")
        sampling = graph.get("sampling") if isinstance(graph, Mapping) else None
        mappings.append(
            {
                "pilot_case_id": pilot_case_id,
                "source_case_id": source_case_id,
                "edit_fingerprint": _fingerprint(pilot_signature),
                "variant_name": sampling.get("variant_name") if isinstance(sampling, Mapping) else None,
                "code_group": graph.get("code_group") if isinstance(graph, Mapping) else None,
            }
        )

    selected_source_cases = [_minimal_source_case(source_by_id[case_id]) for case_id in source_ids]
    output_dir.mkdir(parents=True, exist_ok=True)
    crawl_input = output_dir / "crawl_input.json"
    case_ids_file = output_dir / "source_case_ids.txt"
    selection_manifest = output_dir / "selection_manifest.json"
    _write_json_atomic(crawl_input, selected_source_cases)
    case_ids_file.write_text(",".join(str(case_id) for case_id in source_ids) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "status": "prepared",
        "pilot_case_count": len(pilot_cases),
        "unique_source_case_count": len(source_ids),
        "source_case_ids": source_ids,
        "inputs": {
            "pilot_data": {"path": str(pilot_data.resolve()), "sha256": _sha256(pilot_data)},
            "source_data": {"path": str(source_data.resolve()), "sha256": _sha256(source_data)},
        },
        "crawl_input": {"path": str(crawl_input.resolve()), "sha256": _sha256(crawl_input)},
        "case_ids_file": str(case_ids_file.resolve()),
        "case_mapping": mappings,
        "leakage_boundary": {
            "crawler_input_source": "minimal_canonical_edit_records_only",
            "pilot_questions_exposed": False,
            "pilot_answers_exposed": False,
            "pilot_sampled_paths_exposed": False,
            "source_questions_exposed": False,
            "source_unedited_paths_exposed": False,
        },
    }
    _write_json_atomic(selection_manifest, manifest)
    return manifest


def finalize_handoff(
    *, selection_manifest: Path, crawl_output: Path, view_output: Path, output: Path
) -> dict[str, Any]:
    selection = _read_json(selection_manifest)
    if not isinstance(selection, Mapping) or selection.get("schema_version") != SELECTION_SCHEMA_VERSION:
        raise ValueError(f"unsupported selection manifest: {selection_manifest}")
    source_ids = selection.get("source_case_ids")
    mappings = selection.get("case_mapping")
    if not isinstance(source_ids, list) or not isinstance(mappings, list):
        raise ValueError("selection manifest is missing source cases or case mappings")
    if not (crawl_output / "manifest.json").is_file():
        raise ValueError(f"crawl manifest is missing: {crawl_output / 'manifest.json'}")
    if not (view_output / "manifest.json").is_file():
        raise ValueError(f"V7 view manifest is missing: {view_output / 'manifest.json'}")

    source_graphs: list[dict[str, Any]] = []
    source_graph_by_id: dict[int, dict[str, Any]] = {}
    for raw_source_id in source_ids:
        source_case_id = _require_nonnegative_int(raw_source_id, field="selection.source_case_ids[]")
        raw_path = crawl_output / "cases" / f"{source_case_id}.json"
        view_path = view_output / "cases" / f"{source_case_id}.json"
        raw_graph = _read_json(raw_path)
        view_graph = _read_json(view_path)
        if not isinstance(raw_graph, Mapping) or raw_graph.get("case_id") != source_case_id:
            raise ValueError(f"raw graph case mismatch: {raw_path}")
        if not isinstance(view_graph, Mapping) or view_graph.get("case_id") != source_case_id:
            raise ValueError(f"derived graph case mismatch: {view_path}")
        if view_graph.get("schema_version") != EXPECTED_VIEW_SCHEMA_VERSION:
            raise ValueError(
                f"source_case_id={source_case_id}: expected {EXPECTED_VIEW_SCHEMA_VERSION}, "
                f"got {view_graph.get('schema_version')!r}"
            )
        views = view_graph.get("views")
        if not isinstance(views, Mapping):
            raise ValueError(f"source_case_id={source_case_id}: derived views are missing")
        relation_graph = views.get("relation_task_graph")
        connectivity_arcs = views.get("connectivity_arcs")
        if not isinstance(relation_graph, list) or not isinstance(connectivity_arcs, list):
            raise ValueError(
                f"source_case_id={source_case_id}: relation_task_graph/connectivity_arcs are missing"
            )
        record = {
            "source_case_id": source_case_id,
            "raw_graph_path": str(raw_path.resolve()),
            "derived_graph_path": str(view_path.resolve()),
            "recommended_fact_view": "views.relation_task_graph",
            "recommended_reachability_view": "views.connectivity_arcs",
            "raw_edge_count": len(raw_graph.get("edges", [])),
            "relation_task_edge_count": len(relation_graph),
            "connectivity_arc_count": len(connectivity_arcs),
            "probe_count": raw_graph.get("probe_count"),
            "truncated": bool(raw_graph.get("truncated")),
        }
        source_graphs.append(record)
        source_graph_by_id[source_case_id] = record

    opd_cases: list[dict[str, Any]] = []
    for mapping in mappings:
        if not isinstance(mapping, Mapping):
            raise ValueError("selection.case_mapping entries must be objects")
        source_case_id = _require_nonnegative_int(
            mapping.get("source_case_id"), field="selection.case_mapping[].source_case_id"
        )
        if source_case_id not in source_graph_by_id:
            raise ValueError(f"missing finalized graph for source_case_id={source_case_id}")
        opd_cases.append({**mapping, "graph_source_case_id": source_case_id})

    handoff = {
        "schema_version": HANDOFF_SCHEMA_VERSION,
        "status": "complete",
        "pilot_case_count": len(opd_cases),
        "unique_source_graph_count": len(source_graphs),
        "selection_manifest": {
            "path": str(selection_manifest.resolve()),
            "sha256": _sha256(selection_manifest),
        },
        "crawl_output": str(crawl_output.resolve()),
        "view_output": str(view_output.resolve()),
        "recommended_fact_view": "views.relation_task_graph",
        "recommended_reachability_view": "views.connectivity_arcs",
        "source_graphs": source_graphs,
        "opd_cases": opd_cases,
        "consumer_note": (
            "Join each OPD case to source_graphs by graph_source_case_id. "
            "Sample training tasks from the directed relation_task_graph; use connectivity_arcs "
            "only to enumerate bidirectional reachability."
        ),
    }
    _write_json_atomic(output, handoff)
    return handoff


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="select and validate unique source edit cases")
    prepare.add_argument("--pilot-data", type=Path, help="Optional case selection with source case IDs")
    prepare.add_argument("--source-data", required=True, type=Path)
    prepare.add_argument("--output-dir", required=True, type=Path)

    finalize = subparsers.add_parser("finalize", help="validate completed graphs and write OPD handoff")
    finalize.add_argument("--selection-manifest", required=True, type=Path)
    finalize.add_argument("--crawl-output", required=True, type=Path)
    finalize.add_argument("--view-output", required=True, type=Path)
    finalize.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        result = prepare_selection(
            pilot_data=args.pilot_data or args.source_data, source_data=args.source_data, output_dir=args.output_dir
        )
        print(
            json.dumps(
                {
                    "selection_manifest": str((args.output_dir / "selection_manifest.json").resolve()),
                    "pilot_cases": result["pilot_case_count"],
                    "unique_source_cases": result["unique_source_case_count"],
                    "source_case_ids": result["source_case_ids"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    result = finalize_handoff(
        selection_manifest=args.selection_manifest,
        crawl_output=args.crawl_output,
        view_output=args.view_output,
        output=args.output,
    )
    print(
        json.dumps(
            {
                "handoff": str(args.output.resolve()),
                "pilot_cases": result["pilot_case_count"],
                "source_graphs": result["unique_source_graph_count"],
                "relation_task_edges": sum(
                    item["relation_task_edge_count"] for item in result["source_graphs"]
                ),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
