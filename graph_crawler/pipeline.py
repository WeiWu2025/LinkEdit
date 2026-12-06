"""Build training graph views from MQuAKE edits with the released crawler."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any

from .crawler import CrawlConfig, LocalKGCrawler
from .errors import KGValidationError, ManifestMismatchError
from .path_recovery import PATH_RECOVERY_VERSION, RECOVERY_PROFILE, extend_edit_paths, has_mixed_path
from .postprocess import (
    JsonSemanticCompilerCache, OpenAICompatibleSemanticCompiler, VIEW_SCHEMA_VERSION, build_layered_views,
)
from .probe import OpenAICompatibleProber
from .schema import SCHEMA_VERSION, CrawlSeed, LocalKnowledgeGraph
from .storage import CrawlRunStore, _case_filename, configuration_hash, seed_from_mquake_case, sha256_file
from .verification import REPAIR_VERSION


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(folder: Path, manifest: dict[str, Any]) -> str:
    path = folder / "manifest.json"
    if path.is_file():
        if _load(path) != manifest:
            raise ManifestMismatchError(f"manifest mismatch in {folder}")
    else:
        if folder.exists() and any(folder.iterdir()):
            raise ManifestMismatchError(f"non-empty output directory has no manifest: {folder}")
        CrawlRunStore._atomic_write_json(path, manifest)
    return sha256_file(path)


def _source(path: Path, manifest_hash: str) -> dict[str, str]:
    return {
        "case_file": str(path), "case_sha256": sha256_file(path),
        "run_manifest_sha256": manifest_hash,
    }


def _build_case(seed: CrawlSeed, store: CrawlRunStore, root: Path, config: CrawlConfig,
                connection: dict[str, str], raw_hash: str, final_hash: str) -> dict[str, Any]:
    name = f"{_case_filename(seed.case_id)}.json"
    raw = store.output_dir / "cases" / name
    initial = root / "initial_views/cases" / name
    final_raw = root / "recovery/raw/cases" / name
    final_view = root / "recovery/views/cases" / name
    receipt = root / "recovery/ledgers" / name
    error_file = store.output_dir / "errors" / name
    if receipt.is_file() and all(path.is_file() for path in (raw, initial, final_raw, final_view)):
        saved = _load(receipt)
        actual = {"raw": sha256_file(raw), "initial_view": sha256_file(initial),
                  "final_raw": sha256_file(final_raw), "final_view": sha256_file(final_view)}
        if actual == saved.get("artifacts"):
            error_file.unlink(missing_ok=True)
            return {"case_id": seed.case_id, "state": "cached", "retained_edges": saved["retained_edges"]}

    def trace(record: dict[str, Any]) -> None:
        store.write_trace(seed.case_id, record)

    if store.is_case_complete(seed.case_id):
        graph = LocalKnowledgeGraph.from_dict(_load(raw))
    else:
        prober = OpenAICompatibleProber(**connection, temperature=0.3, timeout_seconds=180,
            fact_max_tokens=768, relation_alignment_max_tokens=320, fact_cove_max_tokens=1024, trace_callback=trace)
        graph = LocalKGCrawler(prober=prober, config=config, trace_callback=trace).crawl(seed)
        store.write_graph(graph)
    compiler = OpenAICompatibleSemanticCompiler(**connection, workers=4, max_tokens=1024,
        cache=JsonSemanticCompilerCache(root / "initial_views/cache" / name))
    source = _source(raw, raw_hash)
    view = _load(initial) if initial.is_file() else None
    if view is None or view.get("source") != source:
        view = build_layered_views(graph, compiler=compiler)
        view["source"] = source
        CrawlRunStore._atomic_write_json(initial, view)

    rows = view["views"]["relation_task_graph"]
    recovery_prober = OpenAICompatibleProber(**connection, temperature=0.3, timeout_seconds=180,
        fact_max_tokens=768, fact_cove_max_tokens=1024, fact_prompt_variant="path_extension_v1", trace_callback=trace)
    recovered, ledger = extend_edit_paths(graph, rows, recovery_prober)
    CrawlRunStore._atomic_write_json(final_raw, recovered.to_dict())
    final = build_layered_views(recovered, compiler=compiler) if ledger["added_edges"] else view
    final["source"] = _source(final_raw, final_hash)
    final["source_probe_count"] = recovered.probe_count
    final["path_recovery"] = {"profile": RECOVERY_PROFILE, "source_view_sha256": sha256_file(initial)}
    CrawlRunStore._atomic_write_json(final_view, final)
    final_rows = final["views"]["relation_task_graph"]
    ledger.update(
        case_id=seed.case_id,
        retained_edges=[edge["edge_id"] for edge in final_rows if edge["edge_id"] in ledger["added_edges"]],
        trigger_path_before=has_mixed_path(rows), trigger_path_after=has_mixed_path(final_rows),
        artifacts={"raw": source["case_sha256"], "initial_view": sha256_file(initial),
                   "final_raw": final["source"]["case_sha256"], "final_view": sha256_file(final_view)},
    )
    CrawlRunStore._atomic_write_json(receipt, ledger)
    error_file.unlink(missing_ok=True)
    return {"case_id": seed.case_id, "state": ledger["state"], "retained_edges": ledger["retained_edges"]}


def crawl_cases(input_path: Path, output: Path, *, model_name: str, base_url: str, api_key: str,
                model_revision: str | None = None, workers: int = 8) -> dict[str, Any]:
    """Run discovery, semantic postprocessing, and path completion for each edit case."""
    if workers < 1:
        raise ValueError("workers must be positive")
    input_path = input_path.resolve()
    input_data = input_path.read_bytes()
    rows = json.loads(input_data)
    if not isinstance(rows, list) or not rows:
        raise KGValidationError("input must be a non-empty JSON array of MQuAKE cases")
    seeds = [seed_from_mquake_case(row) for row in rows]
    if len({_case_filename(seed.case_id) for seed in seeds}) != len(seeds):
        raise KGValidationError("case IDs must map to unique filenames")

    connection = {"model_name": model_name, "base_url": base_url.rstrip("/"), "api_key": api_key}
    config = CrawlConfig()
    backend = dict(OpenAICompatibleProber(**connection, temperature=0.3, timeout_seconds=180,
        fact_max_tokens=768, relation_alignment_max_tokens=320, fact_cove_max_tokens=1024).describe())
    backend["prompt_versions"]["supplement_cove_v4"] = REPAIR_VERSION
    if model_revision:
        backend["model_revision"] = model_revision
    identity = dict(schema_version=SCHEMA_VERSION, input_sha256=hashlib.sha256(input_data).hexdigest(),
        guidance_mode="edit_only", crawler=config.to_dict(), backend=backend, workflow="graph_crawler",
        source_hashes={path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))})
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = CrawlRunStore.open_or_create(output / "raw", manifest=dict(identity,
            configuration_hash=configuration_hash(identity), input_path=str(input_path),
            created_at=datetime.now(timezone.utc).isoformat()))
        raw_hash = sha256_file(store.output_dir / "manifest.json")
        initial = dict(schema_version=VIEW_SCHEMA_VERSION, source_manifest_sha256=raw_hash,
                       mode="self", cases=len(seeds), model_name=model_name)
        initial_hash = _write_manifest(output / "initial_views", initial)
        recovery = dict(workflow="graph_crawler", version=PATH_RECOVERY_VERSION, profile=RECOVERY_PROFILE,
                        source_manifest_sha256=raw_hash, source_view_manifest_sha256=initial_hash,
                        cases=len(seeds), model_name=model_name)
        _write_manifest(output / "recovery", recovery)
        final_hash = _write_manifest(output / "recovery/raw", dict(recovery, schema_version=SCHEMA_VERSION))
        _write_manifest(output / "recovery/views", dict(recovery, schema_version=VIEW_SCHEMA_VERSION,
                        mode="self", source_manifest_sha256=final_hash))

        status: dict[str, Any] = {"total": len(seeds), "completed": [], "failures": []}
        CrawlRunStore._atomic_write_json(output / "progress.json", status)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(_build_case, seed, store, output, config, connection, raw_hash, final_hash): seed
                       for seed in seeds}
            for future in as_completed(pending):
                seed = pending[future]
                try:
                    status["completed"].append(future.result())
                except Exception as exc:
                    reason = str(exc).replace(api_key, "[redacted]")
                    error = dict(case_id=seed.case_id, error_type=type(exc).__name__, error=reason[:500])
                    store.write_error(seed.case_id, error)
                    status["failures"].append(error)
                CrawlRunStore._atomic_write_json(output / "progress.json", status)
        return status
