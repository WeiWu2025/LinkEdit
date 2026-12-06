from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence


ORACLE_FULL_MODE = "oracle_full"
SAMPLED_KG_CONTEXT_MODE = "sampled_kg"
SAMPLED_KG_SCHEMA_VERSION = "ske.sampled_local_kg.v1"
POSITIVE_FACTS_TEACHER_CONTEXT = "positive_facts_only_v1"
COUNTERFACTUAL_STRICT_TEACHER_CONTEXT = "counterfactual_strict_chain_v1"
EVOLUTION_DEMO_RELATION_FIDELITY_TEACHER_CONTEXT = "evolution_demo_relation_fidelity_v1"
TASK_WORLD_TEACHER_CONTEXT = "task_world_reasoning_v1"
LLAMA_FACT_DERIVATION_TEACHER_CONTEXT = "llama_fact_derivation_v2"
SAMPLED_KG_TEACHER_CONTEXT_VARIANTS = {
    COUNTERFACTUAL_STRICT_TEACHER_CONTEXT,
    EVOLUTION_DEMO_RELATION_FIDELITY_TEACHER_CONTEXT,
    TASK_WORLD_TEACHER_CONTEXT,
    LLAMA_FACT_DERIVATION_TEACHER_CONTEXT,
}
ORACLE_ROLLOUT_VALIDATION_MODES = {"strict", "entity_path"}


# These patterns target grammatical denial or explicit misattribution without
# banning every use of the token "not" (for example, "not only" remains valid).
_KNOWLEDGE_DENIAL_PATTERNS = (
    re.compile(
        r"\b(?:do|does|did|is|are|was|were|has|have|had|can|could|would|should)\s+"
        r"(?:not|n['’]t)\s+(?!only\b)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mistakenly|incorrectly|wrongly|falsely|erroneously|"
        r"misattribution|misattributed|misidentified)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:error|mistake)\s+in\s+(?:authorship|attribution|association|identification)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:no|not any)\s+(?:direct\s+)?(?:connection|relationship|association|link)\b",
        flags=re.IGNORECASE,
    ),
)

_RELATION_REASONING_ALIASES = {
    "author": ("author", "authored", "wrote", "written"),
    "capital": ("capital",),
    "contains country": ("contains", "includes"),
    "continent": ("continent", "is in", "lies in", "located in"),
    "country of citizenship": ("country of citizenship", "citizen", "citizenship"),
    "currency": ("currency", "uses"),
    "developer": ("developer", "developed"),
    "employer": ("employer", "employed", "worked at", "works at"),
    "field of work": ("field of work", "field", "area of work"),
    "founded by": ("founded by", "established by"),
    "founder": ("founder", "founded", "established"),
    "headquarters location": ("headquarters", "headquartered"),
    "industry": ("industry", "sector"),
    "instance of": ("instance of", "type of", "kind of", "is a", "are a"),
    "language family": ("language family", "language group", "belongs to"),
    "location of formation": ("location of formation", "formed in", "founded in", "established in"),
    "manufacturer": ("manufacturer", "manufactured", "made by", "produced by"),
    "member of": ("member of", "belongs to"),
    "neighboring country": ("neighboring", "neighbouring", "borders", "bordering"),
    "notable work": ("notable work", "known for"),
    "occupation": ("occupation", "works as", "is a", "was a"),
    "official language": ("official language",),
    "operating system": ("operating system", "runs"),
    "original language": ("original language", "written in"),
    "parent organization": ("parent organization", "parent company", "owned by", "acquired by"),
    "place of birth": ("place of birth", "born in"),
    "product": ("product", "produces", "produced", "makes"),
    "publication date": ("publication date", "published in", "publication year"),
    "ruling party": ("ruling party", "governed by"),
    "subfield of": ("subfield", "branch of"),
    "used in": ("used in", "used by"),
}


def render_endpoint_relation_answer(relations: Sequence[str]) -> str:
    """Render the deterministic, concise target for an endpoint-relation task."""
    if not relations:
        raise ValueError("endpoint relation answer requires at least one relation")
    quoted = [f'"{relation}"' for relation in relations]
    if len(quoted) == 1:
        return f"the {quoted[0]} relationship"
    return f"the relationship sequence {', followed by '.join(quoted)}"


def render_full_path_answer(path_facts: Sequence[Dict[str, Any]]) -> str:
    """Render the canonical entity-relation target for a multi-hop path."""
    if len(path_facts) < 2:
        raise ValueError("full-path reconstruction answer requires at least two edges")
    pieces = [str(path_facts[0]["subject"]).strip()]
    for fact in path_facts:
        relation = str(fact["relation"]).strip()
        object_ = str(fact["object"]).strip()
        if not relation or not object_:
            raise ValueError(f"full-path reconstruction contains a malformed fact: {fact!r}")
        pieces.extend([f'--"{relation}"-->', object_])
    return "the complete path " + " ".join(pieces)


def _append_old_value_disambiguation(sentence: str, old_object: Any) -> str:
    if old_object is None:
        return sentence
    old_text = str(old_object).strip()
    if not old_text:
        return sentence
    stem = sentence.rstrip()
    if stem.endswith("."):
        stem = stem[:-1]
    return f"{stem} instead of {old_text}."


def render_kg_fact_sentence(fact: Dict[str, Any], *, include_old_value: bool = True,
                            rendering: str = "legacy") -> str:
    """Render a KG fact as a short natural sentence.

    The old value is preserved by default for auditable task displays. The
    sampled-KG rollout teacher explicitly requests a positive-only rendering.
    """
    subject = str(fact.get("subject", "")).strip()
    relation = str(fact.get("relation", "")).strip()
    object_ = str(fact.get("object", "")).strip()
    if not subject or not relation or not object_:
        raise ValueError(f"Cannot render malformed KG fact: {fact!r}")

    normalized_relation = relation.casefold()
    if rendering not in {"legacy", "llama_literal_roles_v1"}:
        raise ValueError(f"Unsupported teacher fact rendering={rendering!r}")
    if rendering == "llama_literal_roles_v1":
        sentence = None
        if normalized_relation == "country of citizenship":
            sentence = f"{subject} holds citizenship in {object_}."
        elif normalized_relation in {"capital", "has capital"}:
            sentence = f"{subject} has {object_} as its capital."
        elif normalized_relation in {"shares border with", "shares a border with"}:
            sentence = f"{subject} shares a border with {object_}."
        if sentence is not None:
            return (_append_old_value_disambiguation(sentence, fact.get("old_object"))
                    if include_old_value else sentence)
        # Narrow opt-in: all other relations use the original renderer unchanged.
    if normalized_relation in {"author", "creator"}:
        sentence = f"{subject} was authored by {object_}."
    elif normalized_relation == "developer":
        sentence = f"{subject} was developed by {object_}."
    elif normalized_relation == "manufacturer":
        sentence = f"{subject} was manufactured by {object_}."
    elif normalized_relation in {"headquarters location", "has headquarters in"}:
        sentence = f"{subject} is headquartered in {object_}."
    elif normalized_relation in {"place of birth", "birthplace"}:
        sentence = f"{subject} was born in {object_}."
    elif normalized_relation == "country of citizenship":
        sentence = f"The country of citizenship of {subject} is {object_}."
    elif normalized_relation == "languages spoken, written or signed":
        sentence = f"{subject} speaks, writes, or signs {object_}."
    elif normalized_relation in {"capital", "has capital"}:
        sentence = f"The capital of {subject} is {object_}."
    elif normalized_relation == "member of":
        sentence = f"{subject} is a member of {object_}."
    elif normalized_relation in {
        "located in",
        "location",
        "is located in",
        "is located in continent",
        "is located in country",
    }:
        sentence = f"{subject} is located in {object_}."
    elif normalized_relation == "borders":
        sentence = f"{subject} borders {object_}."
    elif normalized_relation == "contains administrative territorial entity":
        sentence = f"{subject} contains {object_}."
    elif normalized_relation == "continent":
        sentence = f"{subject} is in {object_}."
    elif normalized_relation == "currency":
        sentence = f"{subject} uses {object_} as its currency."
    elif normalized_relation == "occupation":
        sentence = f"The occupation of {subject} is {object_}."
    elif normalized_relation == "field of work":
        sentence = f"The field of work of {subject} is {object_}."
    elif normalized_relation == "subfield of":
        sentence = f"{subject} is a subfield of {object_}."
    elif normalized_relation == "notable work":
        sentence = f"A notable work of {subject} is {object_}."
    elif normalized_relation == "wrote book":
        sentence = f"{subject} wrote {object_}."
    elif normalized_relation == "discusses concept of":
        sentence = f"{subject} discusses {object_}."
    elif normalized_relation == "taught at institution":
        sentence = f"{subject} taught at {object_}."
    elif normalized_relation == "is part of":
        sentence = f"{subject} is part of {object_}."
    elif normalized_relation == "was born in":
        sentence = f"{subject} was born in {object_}."
    elif normalized_relation == "original language":
        sentence = f"{subject} was originally written in {object_}."
    elif normalized_relation == "industry":
        sentence = f"{subject} is in the {object_} industry."
    elif normalized_relation in {"founded by", "founder"}:
        sentence = f"{subject} was founded by {object_}."
    elif normalized_relation == "parent organization":
        sentence = f"The parent organization of {subject} is {object_}."
    elif normalized_relation == "product":
        sentence = f"{object_} is a product of {subject}."
    elif normalized_relation == "programming paradigm":
        sentence = f"{subject} uses the {object_} programming paradigm."
    elif normalized_relation == "employer":
        sentence = f"The employer of {subject} is {object_}."
    elif normalized_relation == "educated at":
        sentence = f"{subject} was educated at {object_}."
    else:
        sentence = f"The {relation} of {subject} is {object_}."

    if include_old_value:
        return _append_old_value_disambiguation(sentence, fact.get("old_object"))
    return sentence


def _require_non_empty_string(value: Any, *, field: str, case_id: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` must be a non-empty string")
    return value.strip()


def _require_list(value: Any, *, field: str, case_id: Any) -> list:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` must be a non-empty list")
    return value


def validate_oracle_full_case(edit_item: Dict[str, Any]) -> None:
    if not isinstance(edit_item, dict):
        raise TypeError("Oracle-Full requires `edit_item` to be a dictionary")

    case_id = edit_item.get("case_id")
    if case_id is None:
        raise ValueError("Oracle-Full case is missing `case_id`")

    rewrites = _require_list(edit_item.get("requested_rewrite"), field="requested_rewrite", case_id=case_id)
    questions = _require_list(edit_item.get("questions"), field="questions", case_id=case_id)
    hops = _require_list(edit_item.get("new_single_hops"), field="new_single_hops", case_id=case_id)
    if len(questions) != 3:
        raise ValueError(
            f"Oracle-Full case_id={case_id}: expected exactly 3 final question paraphrases, got {len(questions)}"
        )
    if len(hops) not in {2, 3, 4}:
        raise ValueError(f"Oracle-Full case_id={case_id}: expected a 2/3/4-hop path, got {len(hops)} hops")

    for question_idx, question in enumerate(questions):
        _require_non_empty_string(question, field=f"questions[{question_idx}]", case_id=case_id)

    new_answer = _require_non_empty_string(edit_item.get("new_answer"), field="new_answer", case_id=case_id)
    for hop_idx, hop in enumerate(hops):
        if not isinstance(hop, dict):
            raise TypeError(f"Oracle-Full case_id={case_id}: `new_single_hops[{hop_idx}]` must be a dictionary")
        _require_non_empty_string(hop.get("question"), field=f"new_single_hops[{hop_idx}].question", case_id=case_id)
        _require_non_empty_string(hop.get("answer"), field=f"new_single_hops[{hop_idx}].answer", case_id=case_id)
        aliases = hop.get("answer_alias")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `new_single_hops[{hop_idx}].answer_alias` must be a list of strings"
            )

    if hops[-1]["answer"].casefold() != new_answer.casefold():
        raise ValueError(
            f"Oracle-Full case_id={case_id}: final hop answer {hops[-1]['answer']!r} "
            f"does not match new_answer {new_answer!r}"
        )

    orig = edit_item.get("orig")
    if not isinstance(orig, dict):
        raise ValueError(f"Oracle-Full case_id={case_id}: missing `orig` dictionary")
    new_triples = _require_list(orig.get("new_triples"), field="orig.new_triples", case_id=case_id)
    labeled_triples = _require_list(
        orig.get("new_triples_labeled"), field="orig.new_triples_labeled", case_id=case_id
    )
    edit_indices = _require_list(orig.get("edit_triples_idx"), field="orig.edit_triples_idx", case_id=case_id)

    if len(new_triples) != len(hops) or len(labeled_triples) != len(hops):
        raise ValueError(
            f"Oracle-Full case_id={case_id}: path length mismatch: hops={len(hops)}, "
            f"new_triples={len(new_triples)}, labeled_triples={len(labeled_triples)}"
        )
    if len(edit_indices) != len(rewrites):
        raise ValueError(
            f"Oracle-Full case_id={case_id}: rewrite/edit-index mismatch: "
            f"rewrites={len(rewrites)}, edit_indices={len(edit_indices)}"
        )
    if len(set(edit_indices)) != len(edit_indices):
        raise ValueError(f"Oracle-Full case_id={case_id}: `orig.edit_triples_idx` contains duplicate indices")

    for hop_idx, (triple, labeled, hop) in enumerate(zip(new_triples, labeled_triples, hops)):
        if not isinstance(triple, list) or len(triple) != 3:
            raise ValueError(f"Oracle-Full case_id={case_id}: `orig.new_triples[{hop_idx}]` must have 3 elements")
        if not isinstance(labeled, list) or len(labeled) != 3:
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `orig.new_triples_labeled[{hop_idx}]` must have 3 elements"
            )
        if labeled[2].casefold() != hop["answer"].casefold():
            raise ValueError(
                f"Oracle-Full case_id={case_id}: hop {hop_idx} answer {hop['answer']!r} "
                f"does not match labeled triple target {labeled[2]!r}"
            )
        if hop_idx > 0 and labeled_triples[hop_idx - 1][2].casefold() != labeled[0].casefold():
            raise ValueError(
                f"Oracle-Full case_id={case_id}: path is disconnected between hops {hop_idx - 1} and {hop_idx}: "
                f"{labeled_triples[hop_idx - 1][2]!r} != {labeled[0]!r}"
            )

    for rewrite_idx, (rewrite, edit_idx) in enumerate(zip(rewrites, edit_indices)):
        if not isinstance(rewrite, dict):
            raise TypeError(f"Oracle-Full case_id={case_id}: `requested_rewrite[{rewrite_idx}]` must be a dictionary")
        if not isinstance(edit_idx, int) or not 0 <= edit_idx < len(new_triples):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: invalid edit_triples_idx[{rewrite_idx}]={edit_idx!r}"
            )
        target_new = rewrite.get("target_new")
        if not isinstance(target_new, dict):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `requested_rewrite[{rewrite_idx}].target_new` must be a dictionary"
            )
        target_true = rewrite.get("target_true")
        if not isinstance(target_true, dict):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `requested_rewrite[{rewrite_idx}].target_true` must be a dictionary"
            )
        old_value = _require_non_empty_string(
            target_true.get("str"),
            field=f"requested_rewrite[{rewrite_idx}].target_true.str",
            case_id=case_id,
        )
        new_value = _require_non_empty_string(
            target_new.get("str"),
            field=f"requested_rewrite[{rewrite_idx}].target_new.str",
            case_id=case_id,
        )
        if old_value.casefold() == new_value.casefold():
            raise ValueError(
                f"Oracle-Full case_id={case_id}: rewrite {rewrite_idx} has identical old and new values "
                f"{old_value!r}"
            )
        expected_triple = new_triples[edit_idx]
        expected_labeled = labeled_triples[edit_idx]
        actual = (
            rewrite.get("subject"),
            rewrite.get("relation_id"),
            target_new.get("id"),
            target_new.get("str"),
        )
        expected = (expected_labeled[0], expected_triple[1], expected_triple[2], expected_labeled[2])
        if actual != expected:
            raise ValueError(
                f"Oracle-Full case_id={case_id}: rewrite {rewrite_idx} does not match path edge {edit_idx}; "
                f"actual={actual!r}, expected={expected!r}"
            )


def _require_exact_keys(value: Dict[str, Any], expected: set[str], *, field: str, case_id: Any) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"Oracle-Full case_id={case_id}: `{field}` keys mismatch; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )


def _validate_fact_triple(
    fact: Any,
    *,
    field: str,
    case_id: Any,
    expected_keys: set[str],
) -> tuple[str, str, str]:
    if not isinstance(fact, dict):
        raise TypeError(f"Oracle-Full case_id={case_id}: `{field}` must be a dictionary")
    _require_exact_keys(fact, expected_keys, field=field, case_id=case_id)
    subject = _require_non_empty_string(fact.get("subject"), field=f"{field}.subject", case_id=case_id)
    relation = _require_non_empty_string(fact.get("relation"), field=f"{field}.relation", case_id=case_id)
    object_ = _require_non_empty_string(fact.get("object"), field=f"{field}.object", case_id=case_id)
    if subject.casefold() == object_.casefold():
        raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` must not be a self-loop")
    return subject, relation, object_




def validate_sampled_local_kg(edit_item: Dict[str, Any]) -> None:
    """Validate connected graph facts and task-specific paths for sampled-KG training."""
    validate_oracle_full_case(edit_item)
    case_id = edit_item["case_id"]
    graph = edit_item.get("sampled_local_kg")
    if not isinstance(graph, dict):
        raise ValueError(f"Oracle-Full case_id={case_id}: `sampled_local_kg` must be a dictionary")
    graph_keys = {
        "schema_version",
        "source_case_id",
        "code_group",
        "facts",
        "golden_path_fact_ids",
        "sampled_tasks",
        "sampling",
        "golden_overlap",
        "golden_question_diagnostics",
        "heldout_question_source",
    }
    if "teacher_context_variant" in graph:
        graph_keys.add("teacher_context_variant")
    if "teacher_fact_rendering" in graph:
        graph_keys.add("teacher_fact_rendering")
    if "training_fact_ids" in graph:
        graph_keys.add("training_fact_ids")
    if "graph_provenance" in graph:
        graph_keys.add("graph_provenance")
    if "diagnostic_allow_nonedit_component_anchors" in graph:
        graph_keys.add("diagnostic_allow_nonedit_component_anchors")
    _require_exact_keys(
        graph,
        graph_keys,
        field="sampled_local_kg",
        case_id=case_id,
    )
    if graph.get("schema_version") != SAMPLED_KG_SCHEMA_VERSION:
        raise ValueError(
            f"Oracle-Full case_id={case_id}: unsupported sampled_local_kg.schema_version="
            f"{graph.get('schema_version')!r}"
        )
    if graph.get("code_group") not in {"correct", "partial", "wrong", "unlabeled"}:
        raise ValueError(f"Oracle-Full case_id={case_id}: invalid sampled_local_kg.code_group")
    teacher_context_variant = graph.get(
        "teacher_context_variant", COUNTERFACTUAL_STRICT_TEACHER_CONTEXT
    )
    if graph.get("teacher_fact_rendering", "legacy") not in {"legacy", "llama_literal_roles_v1"}:
        raise ValueError(f"Oracle-Full case_id={case_id}: unsupported teacher_fact_rendering")
    if teacher_context_variant not in SAMPLED_KG_TEACHER_CONTEXT_VARIANTS:
        raise ValueError(
            f"Oracle-Full case_id={case_id}: unsupported sampled_local_kg.teacher_context_variant="
            f"{teacher_context_variant!r}"
        )
    if "graph_provenance" in graph and not isinstance(graph["graph_provenance"], dict):
        raise ValueError(
            f"Oracle-Full case_id={case_id}: sampled_local_kg.graph_provenance must be a dictionary"
        )
    allow_nonedit_component_anchors = graph.get(
        "diagnostic_allow_nonedit_component_anchors", False
    )
    if not isinstance(allow_nonedit_component_anchors, bool):
        raise ValueError(
            f"Oracle-Full case_id={case_id}: "
            "sampled_local_kg.diagnostic_allow_nonedit_component_anchors must be boolean"
        )
    facts = _require_list(graph.get("facts"), field="sampled_local_kg.facts", case_id=case_id)
    facts_by_id: dict[str, dict[str, Any]] = {}
    adjacency: dict[str, set[str]] = {}
    rewrite_coverage: set[int] = set()
    for fact_index, fact in enumerate(facts):
        field = f"sampled_local_kg.facts[{fact_index}]"
        triple = _validate_fact_triple(
            fact,
            field=field,
            case_id=case_id,
            expected_keys={"fact_id", "subject", "relation", "object", "rewrite_ids", "old_object"},
        )
        fact_id = _require_non_empty_string(fact.get("fact_id"), field=f"{field}.fact_id", case_id=case_id)
        if fact_id in facts_by_id:
            raise ValueError(f"Oracle-Full case_id={case_id}: duplicate sampled KG fact_id={fact_id!r}")
        rewrite_ids = fact.get("rewrite_ids")
        if not isinstance(rewrite_ids, list) or any(
            type(rewrite_id) is not int or not 0 <= rewrite_id < len(edit_item["requested_rewrite"])
            for rewrite_id in rewrite_ids
        ):
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}.rewrite_ids` is invalid")
        expected_old = None
        for rewrite_id in rewrite_ids:
            rewrite = edit_item["requested_rewrite"][rewrite_id]
            if rewrite.get("subject") != triple[0] or rewrite.get("target_new", {}).get("str") != triple[2]:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}` does not match requested_rewrite[{rewrite_id}]"
                )
            old_value = rewrite.get("target_true", {}).get("str")
            if expected_old is not None and expected_old != old_value:
                raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` maps incompatible rewrites")
            expected_old = old_value
            rewrite_coverage.add(rewrite_id)
        if fact.get("old_object") != expected_old:
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}.old_object` must be {expected_old!r}")
        facts_by_id[fact_id] = fact
        adjacency.setdefault(triple[0], set()).add(triple[2])
        adjacency.setdefault(triple[2], set()).add(triple[0])
    if rewrite_coverage != set(range(len(edit_item["requested_rewrite"]))):
        raise ValueError(f"Oracle-Full case_id={case_id}: sampled KG does not contain every requested rewrite")

    training_fact_ids = graph.get("training_fact_ids")
    if training_fact_ids is None:
        training_fact_id_set = set(facts_by_id)
    else:
        training_fact_ids = _require_list(
            training_fact_ids,
            field="sampled_local_kg.training_fact_ids",
            case_id=case_id,
        )
        if any(not isinstance(fact_id, str) or fact_id not in facts_by_id for fact_id in training_fact_ids):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: sampled_local_kg.training_fact_ids contains unknown facts"
            )
        if len(training_fact_ids) != len(set(training_fact_ids)):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: sampled_local_kg.training_fact_ids contains duplicates"
            )
        training_fact_id_set = set(training_fact_ids)
        edited_fact_ids = {
            fact_id for fact_id, fact in facts_by_id.items() if fact["rewrite_ids"]
        }
        if not edited_fact_ids.issubset(training_fact_id_set):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: every edited fact must be training-eligible"
            )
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
        raise ValueError(f"Oracle-Full case_id={case_id}: sampled local KG is disconnected")

    golden_ids = _require_list(
        graph.get("golden_path_fact_ids"), field="sampled_local_kg.golden_path_fact_ids", case_id=case_id
    )
    expected_golden = edit_item["orig"]["new_triples_labeled"]
    if len(golden_ids) != len(expected_golden):
        raise ValueError(f"Oracle-Full case_id={case_id}: sampled KG golden path length mismatch")
    for hop_index, (fact_id, expected) in enumerate(zip(golden_ids, expected_golden)):
        if fact_id not in facts_by_id:
            raise ValueError(f"Oracle-Full case_id={case_id}: unknown golden fact_id={fact_id!r}")
        actual = facts_by_id[fact_id]
        if (actual["subject"], actual["relation"], actual["object"]) != tuple(expected):
            raise ValueError(f"Oracle-Full case_id={case_id}: golden fact {hop_index} differs from benchmark path")

    overlap = graph.get("golden_overlap")
    if not isinstance(overlap, dict):
        raise ValueError(f"Oracle-Full case_id={case_id}: sampled_local_kg.golden_overlap must be a dictionary")
    golden_nonedit_edge_count = overlap.get("golden_nonedit_edge_count")
    max_nonedit_overlap = overlap.get("max_nonedit_overlap")
    if type(golden_nonedit_edge_count) is not int or golden_nonedit_edge_count < 0:
        raise ValueError(f"Oracle-Full case_id={case_id}: golden_nonedit_edge_count must be non-negative")
    if golden_nonedit_edge_count == 0:
        if max_nonedit_overlap is not None:
            raise ValueError(
                f"Oracle-Full case_id={case_id}: zero non-edit denominator requires max_nonedit_overlap=null"
            )
    elif not isinstance(max_nonedit_overlap, (int, float)) or not 0 <= max_nonedit_overlap <= 1:
        raise ValueError(f"Oracle-Full case_id={case_id}: max_nonedit_overlap must be in [0, 1]")

    tasks = _require_list(
        graph.get("sampled_tasks"), field="sampled_local_kg.sampled_tasks", case_id=case_id
    )
    sampling = graph.get("sampling")
    if not isinstance(sampling, dict):
        raise ValueError(f"Oracle-Full case_id={case_id}: sampled_local_kg.sampling must be a dictionary")
    question_style = sampling.get("question_style", "path")
    if question_style not in {
        "path",
        "natural",
        "endpoint_relation",
        "endpoint_relation_mixed",
        "full_path_reconstruction",
        "paired_reconstruction_compositional",
    }:
        raise ValueError(
            f"Oracle-Full case_id={case_id}: unsupported sampled task question_style={question_style!r}"
        )
    seen_task_ids = set()
    endpoint_pair_owners: dict[tuple[object, ...], str] = {}
    entity_anchor_fact_ids: set[str] = set()
    for task_index, task in enumerate(tasks):
        field = f"sampled_local_kg.sampled_tasks[{task_index}]"
        if not isinstance(task, dict):
            raise TypeError(f"Oracle-Full case_id={case_id}: `{field}` must be a dictionary")
        expected_task_keys = {
            "task_id",
            "path_fact_ids",
            "hop_count",
            "question",
            "answer",
            "rewrite_ids",
            "is_longest_anchor",
        }
        if question_style == "endpoint_relation":
            expected_task_keys.add("relation_path")
        elif question_style == "endpoint_relation_mixed":
            expected_task_keys.add("task_type")
            if task.get("task_type") == "endpoint_relation":
                expected_task_keys.add("relation_path")
        elif question_style == "full_path_reconstruction":
            expected_task_keys.add("task_type")
            if task.get("task_type") in {"relation_anchor", "full_path_reconstruction"}:
                expected_task_keys.add("relation_path")
        elif question_style == "paired_reconstruction_compositional":
            expected_task_keys.add("task_type")
            if task.get("task_type") == "reconstruction":
                expected_task_keys.add("relation_path")
        _require_exact_keys(
            task,
            expected_task_keys,
            field=field,
            case_id=case_id,
        )
        task_id = _require_non_empty_string(task.get("task_id"), field=f"{field}.task_id", case_id=case_id)
        if task_id in seen_task_ids:
            raise ValueError(f"Oracle-Full case_id={case_id}: duplicate sampled task_id={task_id!r}")
        seen_task_ids.add(task_id)
        path_ids = _require_list(task.get("path_fact_ids"), field=f"{field}.path_fact_ids", case_id=case_id)
        if type(task.get("hop_count")) is not int or task["hop_count"] != len(path_ids):
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}.hop_count` mismatch")
        path_facts = []
        for path_index, fact_id in enumerate(path_ids):
            if fact_id not in facts_by_id:
                raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` has unknown fact_id={fact_id!r}")
            if fact_id not in training_fact_id_set:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}` uses diagnostic-only fact_id={fact_id!r}"
                )
            fact = facts_by_id[fact_id]
            if path_index and path_facts[-1]["object"].casefold() != fact["subject"].casefold():
                raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` is disconnected")
            path_facts.append(fact)
        actual_rewrites = sorted({rewrite_id for fact in path_facts for rewrite_id in fact["rewrite_ids"]})
        is_diagnostic_component_anchor = (
            allow_nonedit_component_anchors and task.get("task_type") == "component_anchor"
        )
        if task.get("rewrite_ids") != actual_rewrites or (
            not actual_rewrites and not is_diagnostic_component_anchor
        ):
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}` must contain and list edited edges")
        _require_non_empty_string(task.get("question"), field=f"{field}.question", case_id=case_id)
        answer = _require_non_empty_string(task.get("answer"), field=f"{field}.answer", case_id=case_id)
        task_type = task.get("task_type")
        is_relation_task = question_style == "endpoint_relation" or (
            question_style == "endpoint_relation_mixed" and task_type == "endpoint_relation"
        ) or (
            question_style == "full_path_reconstruction" and task_type == "relation_anchor"
        ) or (
            question_style == "paired_reconstruction_compositional"
            and task_type == "reconstruction"
        )
        if question_style == "endpoint_relation_mixed" and task_type not in {
            "entity_anchor",
            "endpoint_relation",
        }:
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `{field}.task_type` must be "
                "'entity_anchor' or 'endpoint_relation'"
            )
        if (
            question_style == "full_path_reconstruction"
            and task_type not in {
                "entity_anchor",
                "relation_anchor",
                "component_anchor",
                "full_path_reconstruction",
            }
        ):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `{field}.task_type` must be "
                "'entity_anchor', 'relation_anchor', 'component_anchor', or "
                "'full_path_reconstruction'"
            )
        if (
            question_style == "paired_reconstruction_compositional"
            and task_type not in {"reconstruction", "compositional"}
        ):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: `{field}.task_type` must be "
                "'reconstruction' or 'compositional'"
            )
        if is_relation_task:
            relation_path = _require_list(
                task.get("relation_path"), field=f"{field}.relation_path", case_id=case_id
            )
            expected_relations = [fact["relation"] for fact in path_facts]
            if relation_path != expected_relations:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}.relation_path` must match the path relations"
                )
            expected_answer = render_endpoint_relation_answer(expected_relations)
            if answer != expected_answer:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}.answer` must be {expected_answer!r}"
                )
            endpoint_pair = (
                path_facts[0]["subject"].casefold(),
                path_facts[-1]["object"].casefold(),
            )
            previous_task_id = endpoint_pair_owners.get(endpoint_pair)
            if previous_task_id is not None:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: endpoint-relation tasks {previous_task_id!r} "
                    f"and {task_id!r} share an ordered endpoint pair"
                )
            endpoint_pair_owners[endpoint_pair] = task_id
        elif question_style == "full_path_reconstruction" and task_type == "full_path_reconstruction":
            relation_path = _require_list(
                task.get("relation_path"), field=f"{field}.relation_path", case_id=case_id
            )
            expected_relations = [fact["relation"] for fact in path_facts]
            if relation_path != expected_relations:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}.relation_path` must match the path relations"
                )
            expected_answer = render_full_path_answer(path_facts)
            if answer != expected_answer:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}.answer` must be {expected_answer!r}"
                )
            endpoint_pair = (
                path_facts[0]["subject"].casefold(),
                path_facts[-1]["object"].casefold(),
                len(path_ids),
            )
            previous_task_id = endpoint_pair_owners.get(endpoint_pair)
            if previous_task_id is not None:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: reconstruction tasks {previous_task_id!r} "
                    f"and {task_id!r} share an ordered endpoint pair and hop count"
                )
            endpoint_pair_owners[endpoint_pair] = task_id
        elif answer.casefold() != path_facts[-1]["object"].casefold():
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}.answer` must equal the path endpoint")
        if question_style == "endpoint_relation_mixed" and task_type == "entity_anchor":
            if len(path_ids) != 1 or not path_facts[0]["rewrite_ids"]:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}` entity anchor must be one edited fact"
                )
            entity_anchor_fact_ids.add(path_ids[0])
        if question_style == "full_path_reconstruction" and task_type in {
            "entity_anchor",
            "relation_anchor",
        }:
            if len(path_ids) != 1 or not path_facts[0]["rewrite_ids"]:
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}` one-hop anchor must be one edited fact"
                )
            if task_type == "entity_anchor":
                entity_anchor_fact_ids.add(path_ids[0])
        if question_style == "full_path_reconstruction" and task_type == "component_anchor":
            if (
                not allow_nonedit_component_anchors
                or len(path_ids) != 1
                or path_facts[0]["rewrite_ids"]
                or path_ids[0] not in set(golden_ids)
            ):
                raise ValueError(
                    f"Oracle-Full case_id={case_id}: `{field}` diagnostic component anchor "
                    "must be one non-edited golden fact and requires the explicit diagnostic flag"
                )
        if type(task.get("is_longest_anchor")) is not bool:
            raise ValueError(f"Oracle-Full case_id={case_id}: `{field}.is_longest_anchor` must be boolean")
    if sum(bool(task["is_longest_anchor"]) for task in tasks) != 1:
        raise ValueError(f"Oracle-Full case_id={case_id}: exactly one sampled task must be the longest anchor")
    if question_style == "endpoint_relation_mixed":
        edited_fact_ids = {
            fact_id for fact_id, fact in facts_by_id.items() if fact["rewrite_ids"]
        }
        if entity_anchor_fact_ids != edited_fact_ids:
            raise ValueError(
                f"Oracle-Full case_id={case_id}: mixed tasks require one direct entity anchor "
                f"for every edited fact; anchors={sorted(entity_anchor_fact_ids)}, "
                f"edited={sorted(edited_fact_ids)}"
            )
    if question_style == "full_path_reconstruction":
        edited_fact_ids = {
            fact_id for fact_id, fact in facts_by_id.items() if fact["rewrite_ids"]
        }
        relation_anchor_fact_ids = [
            task["path_fact_ids"][0]
            for task in tasks
            if task["task_type"] == "relation_anchor"
        ]
        entity_anchor_ids = [
            task["path_fact_ids"][0]
            for task in tasks
            if task["task_type"] == "entity_anchor"
        ]
        expected_anchor_ids = sorted(edited_fact_ids)
        if (
            sorted(entity_anchor_ids) != expected_anchor_ids
            or sorted(relation_anchor_fact_ids) != expected_anchor_ids
        ):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: full-path tasks require one forward and reverse "
                f"anchor per edited fact; entity={sorted(entity_anchor_ids)}, "
                f"relation={sorted(relation_anchor_fact_ids)}, edited={sorted(edited_fact_ids)}"
            )
    if question_style == "paired_reconstruction_compositional":
        paired_paths: dict[tuple[str, ...], set[str]] = {}
        for task in tasks:
            path = tuple(task["path_fact_ids"])
            paired_paths.setdefault(path, set()).add(task["task_type"])
        expected_views = {"reconstruction", "compositional"}
        invalid = {
            path: sorted(views)
            for path, views in paired_paths.items()
            if views != expected_views
        }
        if invalid or len(tasks) != 2 * len(paired_paths):
            raise ValueError(
                f"Oracle-Full case_id={case_id}: paired tasks require exactly one "
                f"reconstruction and compositional view per path; invalid={invalid}"
            )


def render_sampled_task_context(
    edit_item: Dict[str, Any],
    task: Dict[str, Any],
    *,
    include_old_value: bool = True,
) -> str:
    validate_sampled_local_kg(edit_item)
    graph = edit_item["sampled_local_kg"]
    facts_by_id = {fact["fact_id"]: fact for fact in graph["facts"]}
    lines = ["Knowledge:"]
    for fact_index, fact_id in enumerate(task["path_fact_ids"], start=1):
        fact = facts_by_id[fact_id]
        rendered = render_kg_fact_sentence(fact, include_old_value=include_old_value)
        lines.append(f"{fact_index}. {rendered}")
    return "\n".join(lines)


def render_sampled_task_old_state_control(
    edit_item: Dict[str, Any],
    task: Dict[str, Any],
) -> str:
    """Render a strictly paired old-state control for one sampled task.

    Only edited edge objects are replaced. Non-edited facts, ordering, relation
    surfaces, and task wording remain identical to the privileged new-state
    context. The result is control-only and must never be sampled as a task.
    """
    validate_sampled_local_kg(edit_item)
    graph = edit_item["sampled_local_kg"]
    facts_by_id = {fact["fact_id"]: fact for fact in graph["facts"]}
    lines = []
    replaced = 0
    for fact_id in task["path_fact_ids"]:
        fact = dict(facts_by_id[fact_id])
        if fact.get("rewrite_ids"):
            old_object = str(fact.get("old_object") or "").strip()
            if not old_object:
                raise ValueError(
                    f"Oracle-Full case_id={edit_item.get('case_id')}: edited fact "
                    f"{fact_id!r} has no old object for the control context"
                )
            fact["object"] = old_object
            fact["old_object"] = None
            replaced += 1
        lines.append(f"- {render_kg_fact_sentence(fact, include_old_value=False, rendering=graph.get('teacher_fact_rendering', 'legacy'))}")
    if replaced == 0:
        if not (
            graph.get("diagnostic_allow_nonedit_component_anchors", False)
            and task.get("task_type") == "component_anchor"
        ):
            raise ValueError(
                f"Oracle-Full case_id={edit_item.get('case_id')}: sampled task "
                f"{task.get('task_id')!r} contains no edited edge for old-state control"
            )
    return "\n".join(lines)




def _term_overlaps_path_entity(term: str, path_facts: Sequence[Dict[str, Any]]) -> bool:
    normalized = term.strip().casefold()
    if not normalized:
        return False
    current_entities = {
        str(value).strip().casefold()
        for fact in path_facts
        for value in (fact.get("subject"), fact.get("object"))
        if str(value).strip()
    }
    return any(normalized in entity or entity in normalized for entity in current_entities)


def _old_value_reasoning_aliases(
    edit_item: Dict[str, Any],
    path_facts: Sequence[Dict[str, Any]],
) -> list[str]:
    """Return safe old-hop aliases that must not leak into teacher reasoning."""
    old_hops = edit_item.get("single_hops")
    edit_indices = edit_item.get("orig", {}).get("edit_triples_idx")
    if not isinstance(old_hops, list) or not isinstance(edit_indices, list):
        raise ValueError(
            f"Oracle-Full case_id={edit_item.get('case_id')}: old single-hop data is required "
            "to validate old-value reasoning aliases"
        )

    aliases: list[str] = []
    seen: set[str] = set()
    for fact in path_facts:
        for rewrite_id in fact.get("rewrite_ids", []):
            if not 0 <= rewrite_id < len(edit_indices):
                raise ValueError(
                    f"Oracle-Full case_id={edit_item.get('case_id')}: invalid rewrite_id={rewrite_id} "
                    "while resolving old-value aliases"
                )
            hop_index = edit_indices[rewrite_id]
            if not isinstance(hop_index, int) or not 0 <= hop_index < len(old_hops):
                raise ValueError(
                    f"Oracle-Full case_id={edit_item.get('case_id')}: invalid old hop index="
                    f"{hop_index!r} for rewrite_id={rewrite_id}"
                )
            old_hop = old_hops[hop_index]
            if not isinstance(old_hop, dict) or not isinstance(old_hop.get("answer_alias"), list):
                raise ValueError(
                    f"Oracle-Full case_id={edit_item.get('case_id')}: single_hops[{hop_index}] "
                    "must contain answer_alias"
                )
            expected_old = str(fact.get("old_object", "")).strip().casefold()
            actual_old = str(old_hop.get("answer", "")).strip().casefold()
            if not expected_old:
                raise ValueError(
                    f"Oracle-Full case_id={edit_item.get('case_id')}: single_hops[{hop_index}] "
                    "does not match the edited fact old value"
                )
            # In a multi-edit chain, MQuAKE's single-hop answer describes the
            # pre-edit path subject, while target_true describes the new
            # intermediate subject.  Only borrow aliases when those old-value
            # identities actually agree.
            if actual_old != expected_old:
                continue
            for raw_alias in old_hop["answer_alias"]:
                if not isinstance(raw_alias, str):
                    continue
                alias = raw_alias.strip()
                normalized = alias.casefold()
                if len(normalized) < 4 or normalized in seen:
                    continue
                # Some benchmark aliases overlap the edited subject itself,
                # e.g. "Poor Richard" for Benjamin Franklin. Forbidding those
                # would make every valid path explanation impossible.
                if _term_overlaps_path_entity(alias, path_facts):
                    continue
                seen.add(normalized)
                aliases.append(alias)
    return aliases


def build_oracle_full_requests(edit_item: Dict[str, Any]) -> List[Dict[str, Any]]:
    validate_oracle_full_case(edit_item)
    case_id = edit_item["case_id"]
    validate_sampled_local_kg(edit_item)
    graph = edit_item["sampled_local_kg"]
    teacher_context_variant = graph.get(
        "teacher_context_variant", COUNTERFACTUAL_STRICT_TEACHER_CONTEXT
    )
    facts_by_id = {fact["fact_id"]: fact for fact in graph["facts"]}
    question_style = graph["sampling"].get("question_style", "path")
    requests = []
    for task_index, task in enumerate(graph["sampled_tasks"]):
        path_facts = [facts_by_id[fact_id] for fact_id in task["path_fact_ids"]]
        context = render_sampled_task_context(edit_item, task)
        teacher_context = "\n".join(
            f"- {render_kg_fact_sentence(fact, include_old_value=False, rendering=graph.get('teacher_fact_rendering', 'legacy'))}"
            for fact in path_facts
        )
        control_teacher_context = render_sampled_task_old_state_control(
            edit_item,
            task,
        )
        forbidden_terms = ["instead of"]
        forbidden_terms.extend(
            old_value
            for fact in path_facts
            if fact.get("old_object") is not None
            and (old_value := str(fact["old_object"]).strip())
            and not _term_overlaps_path_entity(old_value, path_facts)
        )
        forbidden_terms.extend(_old_value_reasoning_aliases(edit_item, path_facts))
        forbidden_terms = list(dict.fromkeys(forbidden_terms))
        task_type = task.get("task_type")
        path_entities = (
            [path_facts[0]["subject"], *[fact["object"] for fact in path_facts]]
            if question_style in {
                "endpoint_relation",
                "endpoint_relation_mixed",
                "full_path_reconstruction",
            }
            or (
                question_style == "paired_reconstruction_compositional"
                and task_type == "reconstruction"
            )
            else [fact["object"] for fact in path_facts]
        )
        required_completion_entities: list[str] = []
        rephrase_prompt: list[dict[str, str]] = []
        if question_style == "full_path_reconstruction":
            if task_type in {"entity_anchor", "component_anchor"}:
                required_completion_entities = [path_facts[-1]["object"]]
                rewrite_ids = path_facts[-1].get("rewrite_ids", [])
                if task_type == "entity_anchor" and len(rewrite_ids) != 1:
                    raise ValueError(
                        f"case_id={case_id}: entity anchor {task['task_id']!r} must map "
                        f"to exactly one requested rewrite, got {rewrite_ids!r}"
                    )
                if task_type == "entity_anchor":
                    rewrite_idx = int(rewrite_ids[0])
                    rephrase_prompt = list(
                        edit_item["requested_rewrite"][rewrite_idx].get("rephrase_prompt", [])
                    )
            elif task_type == "full_path_reconstruction":
                required_completion_entities = path_entities
        requests.append(
            {
                "case_id": case_id,
                "task_id": f"{case_id}:sampled_kg:{task['task_id']}",
                "subject": path_facts[0]["subject"],
                "prompt": None,
                "question": task["question"],
                "reference": context,
                "article": context,
                "teacher_reference": teacher_context,
                "control_teacher_reference": control_teacher_context,
                "teacher_context_variant": teacher_context_variant,
                "new_answer": task["answer"],
                "old_answer": None,
                "question_source": "sampled_kg",
                "source_idx": task_index,
                "path_entities": path_entities,
                "required_completion_entities": required_completion_entities,
                "relation_path": task.get("relation_path"),
                "question_style": question_style,
                "task_type": task_type,
                "rephrase_prompt": rephrase_prompt,
                "forbidden_reasoning_terms": forbidden_terms,
            }
        )
        if graph.get("teacher_fact_rendering", "legacy") != "legacy":
            requests[-1]["teacher_fact_rendering"] = graph["teacher_fact_rendering"]
    return requests


def validate_natural_path_reasoning(
    reasoning: str,
    *,
    path_entities: Sequence[str],
    case_id: Any,
    question: str,
    forbidden_terms: Sequence[str] | None = None,
    relation_path: Sequence[str] | None = None,
    validation_mode: str = "strict",
) -> None:
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError(f"Oracle-Full case_id={case_id}, question={question!r}: reasoning is empty")
    if not path_entities:
        raise ValueError(f"Oracle-Full case_id={case_id}, question={question!r}: path_entities is empty")
    if validation_mode not in ORACLE_ROLLOUT_VALIDATION_MODES:
        raise ValueError(
            f"Oracle-Full case_id={case_id}, question={question!r}: unsupported "
            f"validation_mode={validation_mode!r}"
        )

    lowered = reasoning.casefold()
    for pattern in _KNOWLEDGE_DENIAL_PATTERNS:
        match = pattern.search(reasoning)
        if match is not None:
            raise ValueError(
                f"Oracle-Full case_id={case_id}, question={question!r}: reasoning denies, disputes, "
                f"or misattributes stated knowledge near {match.group(0)!r}"
            )

    cursor = 0
    for entity_idx, entity in enumerate(path_entities):
        normalized_entity = _require_non_empty_string(
            entity,
            field=f"path_entities[{entity_idx}]",
            case_id=case_id,
        ).casefold()
        position = lowered.find(normalized_entity, cursor)
        if position < 0:
            raise ValueError(
                f"Oracle-Full case_id={case_id}, question={question!r}: reasoning does not mention "
                f"path entity {entity_idx}={entity!r} in the required order"
            )
        cursor = position + len(normalized_entity)

    forbidden_markers = (
        "privileged context",
        "hidden context",
        "knowledge graph",
        "provided facts",
        "given information",
        "information provided",
        "knowledge given",
        "these facts",
        "the facts provided",
        "authoritative updated facts",
        "the user provided",
        "reference article",
    )
    for marker in forbidden_markers:
        if marker in lowered:
            raise ValueError(
                f"Oracle-Full case_id={case_id}, question={question!r}: reasoning exposes forbidden marker {marker!r}"
            )

    for term_idx, term in enumerate(forbidden_terms or []):
        normalized_term = str(term).strip().casefold()
        if not normalized_term:
            continue
        if re.search(rf"(?<!\w){re.escape(normalized_term)}(?!\w)", lowered) is not None:
            raise ValueError(
                f"Oracle-Full case_id={case_id}, question={question!r}: reasoning repeats forbidden "
                f"disambiguation term {term_idx}={term!r}"
            )

    if validation_mode == "strict":
        missing_relations = []
        for relation in relation_path or []:
            normalized_relation = _require_non_empty_string(
                relation,
                field="relation_path",
                case_id=case_id,
            ).casefold()
            aliases = _RELATION_REASONING_ALIASES.get(normalized_relation, (normalized_relation,))
            if not any(alias.casefold() in lowered for alias in aliases):
                missing_relations.append(relation)
        if missing_relations:
            raise ValueError(
                f"Oracle-Full case_id={case_id}, question={question!r}: reasoning does not express "
                f"required path relations {missing_relations!r}"
            )


def sanitize_natural_path_reasoning(
    reasoning: str,
    *,
    forbidden_terms: Sequence[str] | None = None,
) -> str:
    """Remove narrow old-value disambiguation fragments from teacher thoughts.

    Sampled-KG context deliberately keeps edited-edge old values as
    ``X instead of OLD`` to disambiguate what changed. Teacher rollouts often
    copy that local phrasing even when the prompt asks them not to. This helper
    only strips connector+old-value fragments such as ``instead of OLD`` or
    ``, not OLD``; any remaining old-value mention is still rejected later by
    ``validate_natural_path_reasoning``.
    """
    if not isinstance(reasoning, str):
        raise TypeError("reasoning must be a string")

    sanitized = reasoning
    old_values = []
    for term in forbidden_terms or []:
        normalized = str(term).strip()
        if not normalized or normalized.casefold() == "instead of":
            continue
        old_values.append(normalized)

    old_value_cues = (
        r"previous|previously|former|formerly|original|originally|prior|old|outdated|"
        r"historical|traditionally|commonly|known|listed|credited|associated|"
        r"misattributed|mistaken|incorrect|corrected|update|updated|before"
    )

    for old_value in old_values:
        escaped = re.escape(old_value)
        old_value_span = rf"(?:the\s+)?{escaped}(?:\s*\([^)]*\))?"
        connector_patterns = (
            (
                rf"\s*,?\s*(?:instead\s+of|rather\s+than)\s+{old_value_span}"
                rf"(?:\s+(?:as|for|in|on|when|where)\b[^,.;:!\?]*)?(?=\s*[,.;:!\?\)]|\s*$)",
                "",
            ),
            (
                rf"\s*,?\s*(?:not|no\s+longer)\s+(?:by|from|as|of|in|with|to\s+be\s+)?"
                rf"{old_value_span}(?=\s*[,.;:!\?\)]|\s*$)",
                "",
            ),
            (
                rf"\s*\((?:instead\s+of|rather\s+than|not|no\s+longer)\s+{old_value_span}\)",
                "",
            ),
            (
                rf",\s*(?:previously|formerly|originally)\s+[^,.;:!\?]*?{old_value_span}[^,.;:!\?]*,\s*",
                " ",
            ),
            (
                rf"\s*,?\s*(?:although|though|while|whereas|but|however)\s+"
                rf"[^,.;:!\?]*?{old_value_span}[^,.;:!\?]*,?\s*",
                " ",
            ),
        )
        for pattern, replacement in connector_patterns:
            sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)

        # Some 1-hop teacher thoughts add a separate background sentence such
        # as "Previously, Kelly McGillis was listed as a citizen of the United
        # States of America."  Remove only cue-marked old-value sentences, and
        # only when another sentence remains to carry the actual path reasoning.
        sentence_pattern = re.compile(r"[^.!?]*[.!?]|[^.!?]+$", flags=re.IGNORECASE)
        sentences = sentence_pattern.findall(sanitized)
        if len(sentences) > 1:
            kept = []
            dropped_any = False
            for sentence in sentences:
                sentence_lower = sentence.casefold()
                has_old_value = re.search(old_value_span, sentence, flags=re.IGNORECASE)
                has_old_value_cue = re.search(old_value_cues, sentence_lower)
                if has_old_value and has_old_value_cue:
                    dropped_any = True
                    continue
                kept.append(sentence)
            if dropped_any and any(item.strip() for item in kept):
                sanitized = " ".join(item.strip() for item in kept if item.strip())

    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    sanitized = re.sub(r"\s+([\.,;:!\?\)])", r"\1", sanitized)
    sanitized = re.sub(r",\s*,", ",", sanitized)
    sanitized = re.sub(r",\s*([\.;:!\?])", r"\1", sanitized)
    sanitized = re.sub(r"\(\s+", "(", sanitized)
    sanitized = re.sub(r"\s+([’'])", r"\1", sanitized)
    return sanitized
