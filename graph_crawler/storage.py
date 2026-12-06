from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .errors import KGValidationError, ManifestMismatchError
from .relations import MQUAKE_RELATION_LABELS
from .schema import CrawlSeed, EntityRef, GuidanceMode, KnowledgeEdit, LocalKnowledgeGraph, RelationRef, normalize_text


def relation_label_from_rewrite(rewrite: Mapping[str, Any]) -> str:
    if not isinstance(rewrite, Mapping):
        raise KGValidationError("rewrite must be an object")
    explicit = rewrite.get("relation_label")
    if explicit is not None:
        return normalize_text(explicit)
    relation_id = rewrite.get("relation_id")
    if isinstance(relation_id, str) and relation_id in MQUAKE_RELATION_LABELS:
        return MQUAKE_RELATION_LABELS[relation_id]
    prompt = rewrite.get("prompt")
    if not isinstance(prompt, str) or "{}" not in prompt:
        raise KGValidationError("rewrite.prompt must be a string containing {} when relation_label is absent")
    return normalize_text(prompt.replace("{}", "{subject}"))


def detailed_relation_label_from_rewrite(rewrite: Mapping[str, Any]) -> str | None:
    if not isinstance(rewrite, Mapping):
        raise KGValidationError("rewrite must be an object")
    detailed = rewrite.get("detailed_relation")
    if detailed is None:
        return None
    if isinstance(detailed, str):
        return normalize_text(detailed)
    if isinstance(detailed, Mapping) and isinstance(detailed.get("label"), str):
        return normalize_text(detailed["label"])
    raise KGValidationError("rewrite.detailed_relation must be a string or an object with label")


def canonical_relation_label_from_rewrite(rewrite: Mapping[str, Any]) -> str | None:
    if not isinstance(rewrite, Mapping):
        raise KGValidationError("rewrite must be an object")
    canonical = rewrite.get("canonical_detailed_relation")
    if canonical is None:
        return None
    if isinstance(canonical, str):
        return normalize_text(canonical)
    if isinstance(canonical, Mapping) and isinstance(canonical.get("label"), str):
        return normalize_text(canonical["label"])
    raise KGValidationError("rewrite.canonical_detailed_relation must be a string or an object with label")


def _target_entity(rewrite: Mapping[str, Any], name: str) -> EntityRef:
    target = rewrite.get(name)
    if not isinstance(target, Mapping):
        raise KGValidationError(f"rewrite.{name} must be an object")
    if "str" not in target:
        raise KGValidationError(f"rewrite.{name}.str is required")
    external_id = target.get("id")
    return EntityRef(label=target["str"], external_id=external_id)


def _subject_external_id(case: Mapping[str, Any], rewrite: Mapping[str, Any]) -> str | None:
    """Recover the edited subject ID only from the matching edit triple.

    ``requested_rewrite`` stores a subject surface but no subject ID.  MQuAKE
    retains that ID in ``orig.edit_triples``.  Only this explicit edit subset
    is inspected; unedited multi-hop path triples are deliberately ignored.
    Relation and new-object IDs must identify exactly one edit triple, so a
    malformed or ambiguous record degrades to a label-only entity rather than
    attaching the wrong identity.
    """

    orig = case.get("orig")
    if not isinstance(orig, Mapping):
        return None
    triples = orig.get("edit_triples")
    if not isinstance(triples, list):
        return None
    target_new = rewrite.get("target_new")
    if not isinstance(target_new, Mapping):
        return None
    relation_id = rewrite.get("relation_id")
    object_id = target_new.get("id")
    matches = [
        triple
        for triple in triples
        if isinstance(triple, list)
        and len(triple) == 3
        and all(isinstance(item, str) for item in triple)
        and triple[1] == relation_id
        and triple[2] == object_id
    ]
    if len(matches) != 1:
        return None
    return matches[0][0]


def seed_from_mquake_case(
    case: Mapping[str, Any], *, guidance_mode: GuidanceMode = "edit_only"
) -> CrawlSeed:
    if not isinstance(case, Mapping):
        raise KGValidationError("MQuAKE case must be an object")
    case_id = case.get("case_id")
    if isinstance(case_id, bool) or not isinstance(case_id, (int, str)):
        raise KGValidationError("MQuAKE case_id must be an int or string")
    rewrites = case.get("requested_rewrite")
    if not isinstance(rewrites, list) or not rewrites:
        raise KGValidationError(f"case_id={case_id}: requested_rewrite must be a non-empty list")
    edits: list[KnowledgeEdit] = []
    for index, rewrite in enumerate(rewrites):
        if not isinstance(rewrite, Mapping):
            raise KGValidationError(f"case_id={case_id}: requested_rewrite[{index}] must be an object")
        subject = rewrite.get("subject")
        relation_id = rewrite.get("relation_id")
        if not isinstance(subject, str):
            raise KGValidationError(f"case_id={case_id}: requested_rewrite[{index}].subject must be a string")
        if not isinstance(relation_id, str):
            raise KGValidationError(f"case_id={case_id}: requested_rewrite[{index}].relation_id must be a string")
        edits.append(
            KnowledgeEdit(
                edit_id=f"{case_id}:edit:{index}",
                subject=EntityRef(
                    label=subject,
                    external_id=_subject_external_id(case, rewrite),
                ),
                relation=RelationRef(
                    label=relation_label_from_rewrite(rewrite),
                    external_id=relation_id,
                    detailed_label=detailed_relation_label_from_rewrite(rewrite),
                    canonical_label=canonical_relation_label_from_rewrite(rewrite),
                ),
                old_object=_target_entity(rewrite, "target_true"),
                new_object=_target_entity(rewrite, "target_new"),
            )
        )
    questions: tuple[str, ...] = ()
    if guidance_mode == "question_guided":
        raw_questions = case.get("questions")
        if not isinstance(raw_questions, list) or not raw_questions:
            raise KGValidationError(f"case_id={case_id}: question_guided mode requires questions")
        questions = tuple(raw_questions)
    elif guidance_mode != "edit_only":
        raise KGValidationError(f"unsupported guidance_mode={guidance_mode}")
    return CrawlSeed(
        case_id=case_id,
        edits=tuple(edits),
        guidance_mode=guidance_mode,
        guidance_questions=questions,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configuration_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _case_filename(case_id: int | str) -> str:
    value = str(case_id)
    if re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None or value in {".", ".."}:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    return value


class CrawlRunStore:
    def __init__(self, output_dir: Path, manifest: Mapping[str, Any]) -> None:
        self.output_dir = output_dir
        self.manifest = dict(manifest)

    @classmethod
    def open_or_create(
        cls,
        output_dir: Path,
        *,
        manifest: Mapping[str, Any],
    ) -> "CrawlRunStore":
        output_dir = output_dir.resolve()
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ManifestMismatchError(f"invalid existing manifest: {manifest_path}") from exc
            for key in ("schema_version", "input_sha256", "configuration_hash"):
                if existing.get(key) != manifest.get(key):
                    raise ManifestMismatchError(f"manifest mismatch for {key} in {output_dir}")
            resolved_manifest = existing
        else:
            if output_dir.exists() and any(output_dir.iterdir()):
                raise ManifestMismatchError(f"non-empty output directory has no manifest: {output_dir}")
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in ("cases", "traces", "errors"):
                (output_dir / name).mkdir(exist_ok=True)
            cls._atomic_write_json(manifest_path, manifest)
            resolved_manifest = dict(manifest)
        for name in ("cases", "traces", "errors"):
            (output_dir / name).mkdir(exist_ok=True)
        return cls(output_dir, resolved_manifest)

    def is_case_complete(self, case_id: int | str) -> bool:
        path = self.output_dir / "cases" / f"{_case_filename(case_id)}.json"
        if not path.exists():
            return False
        try:
            graph = LocalKnowledgeGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, KGValidationError):
            return False
        return graph.case_id == case_id

    def write_trace(self, case_id: int | str, record: Mapping[str, Any]) -> None:
        path = self.output_dir / "traces" / f"{_case_filename(case_id)}.jsonl"
        encoded = json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    def write_graph(self, graph: LocalKnowledgeGraph) -> None:
        path = self.output_dir / "cases" / f"{_case_filename(graph.case_id)}.json"
        self._atomic_write_json(path, graph.to_dict())

    def write_error(self, case_id: int | str, error: Mapping[str, Any]) -> None:
        path = self.output_dir / "errors" / f"{_case_filename(case_id)}.json"
        self._atomic_write_json(path, error)

    @staticmethod
    def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(dict(value), handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
