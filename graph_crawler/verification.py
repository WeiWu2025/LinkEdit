"""Question generation and evidence assessment for directed facts."""
import json
import re
from typing import Any, Mapping

from .dynamic_cove import RECOVERY_PROTOCOL, _keys, _text
from .errors import ProbeParseError


REPAIR_VERSION = "linkedit-supplement-cove-v4-question-repair-20261202"
EXPLAIN_VERSION = "linkedit-supplement-cove-v5-specific-evidence-20261202"
CLAIM_TRUTHS = ("true", "false", "uncertain")
SPECIFIC_FRAMES = (
    "Is it true that {subject} {relation} {object}?",
    "Is the statement '{subject} {relation} {object}' correct?",
)
OPEN_EVIDENCE = (
    "supports_fact", "insufficient", "wrong_question", "explicit_denial", "exclusive_alternative",
)


def _object(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def _enum(values):
    return {"type": "string", "enum": list(values)}


def parse_answer(data: Mapping[str, Any], kind: str) -> dict[str, str]:
    keys = {"answer", "claim_truth"} if kind == "specific" else {"answer"}
    data = _keys(data, keys)
    answer = {"answer": _text(data["answer"])}
    if kind == "specific":
        if data["claim_truth"] not in CLAIM_TRUTHS:
            raise ProbeParseError("specific claim_truth must be true, false or uncertain")
        answer["claim_truth"] = data["claim_truth"]
    return answer


def response_schema(stage, payload, *, explain):
    if stage == "templates":
        return _object({
            "answer_slot": _enum(
                (payload["answer_slot"],) if "answer_slot" in payload else ("subject", "object")
            ),
            "open": {"type": "string"},
            "specific": _enum(SPECIFIC_FRAMES),
        })
    if stage == "decision":
        return _object({
            "reason": {"type": "string"},
            "evidence": _enum(OPEN_EVIDENCE),
        })
    if explain and stage == "answer" and payload.get("question_kind") == "specific":
        return _object({
            "answer": {"type": "string", "minLength": 12, "maxLength": 400},
            "claim_truth": _enum(CLAIM_TRUTHS),
        })
    if stage != "answer":
        raise ProbeParseError(f"unsupported verification stage: {stage}")
    properties = {"answer": {"type": "string"}}
    if payload.get("question_kind") == "specific":
        properties["claim_truth"] = _enum(CLAIM_TRUTHS)
    return _object(properties)


def messages(request):
    if request.stage == "templates":
        system = (
            "Write two natural verification questions for one directed relation. "
            "S is its subject and O is its object. Keep the predicate and the roles fixed. "
            "For the open question, choose an answer_slot (subject or object), then write a "
            "natural wh-question containing ONLY the opposite endpoint as a placeholder. "
            "Do not write real entity names or an answer. Ask for a value of the given predicate, "
            "not for a related property. Output JSON keys answer_slot, open, specific. "
            "Use one of the provided positive yes/no frames for specific.\n"
            "Examples of valid open questions:\n"
            "has capital, ask object: What is the capital of {subject}?\n"
            "has capital, ask subject: Which country has {object} as its capital?\n"
            "is capital of, ask subject: What is the capital of {object}?\n"
            "was born in, ask object: Where was {subject} born?\n"
            "wrote, ask object: What works did {subject} write?\n"
            "was written by, ask object: Who wrote {subject}?\n"
            "In particular, 'Which city has {subject} as its capital?' reverses 'has capital'."
        )
        if request.payload.get("repair"):
            system += (
                "\nThe prior template failed validation. Follow the required answer_slot if given. "
                "Use exactly one literal placeholder for the opposite endpoint, then end with '?'. "
                "Write a new grammatical question for this exact relation."
            )
        data = {**request.payload, "specific_frames": SPECIFIC_FRAMES}
    elif request.stage == "decision":
        system = (
            "Use only the original question and answer to assess the exact directed candidate. "
            "Do not use your memory to correct the answer. Read a short answer as filling the "
            "slot actually asked by the question. First give a brief reason, then output one evidence "
            "category in JSON: supports_fact, insufficient, wrong_question, explicit_denial, "
            "or exclusive_alternative.\n"
            "supports_fact: the answer in context expresses the same directed fact, including its "
            "inverse wording or as a member of a list. The answer can also explicitly state the "
            "same fact in a complete sentence even if the question was malformed.\n"
            "wrong_question: the question changes the relation or swaps the roles and the answer "
            "does not independently state or deny the candidate. Do not repair the question.\n"
            "explicit_denial: the answer actually denies the exact fact or explicitly gives a "
            "complete set excluding it. exclusive_alternative: the question checks the right "
            "relation in the right direction, and the answer names a mutually exclusive value. "
            "A singular wh-question does not establish uniqueness. If the evidence is otherwise "
            "irrelevant, incomplete, ambiguous, uncertain or non-exhaustive, use insufficient.\n"
            "Jane Austen wrote Pride and Prejudice. Q: Which novels did Jane Austen write? "
            "A: Emma and Pride and Prejudice. => supports_fact. A: Emma. => insufficient. "
            "A: She wrote only Emma. => explicit_denial.\n"
            "Jane Austen wrote Pride and Prejudice. Q: Who wrote Pride and Prejudice? "
            "A: Charles Dickens. => exclusive_alternative.\n"
            "France has capital Paris. Q: What is the capital of France? A: Paris. => supports_fact. "
            "Q: Which city has France as its capital? A: Paris. => wrong_question."
        )
        data = request.payload
    elif (request.protocol == RECOVERY_PROTOCOL and request.stage == "answer"
          and request.payload.get("question_kind") == "specific"):
        system = (
            "Assess the literal directed claim in the question from your own knowledge. "
            "The question asks for verification and supplies no evidence that the claim is true. "
            "Read the two names in their stated roles. Do not replace the relation with a different one. "
            "Check meaning, not grammar: a graph predicate may omit articles. Preserve semantic type "
            "restrictions, so a city is not a building. A historical entity can have a historical "
            "capital or leader. Do not reject purely because it no longer exists.\n"
            "Return JSON with answer followed by claim_truth. In answer first give a short reason "
            "containing what you recall about these entities under the stated relation or why the "
            "claim is uncertain. A bare yes/no or restating the question is not a reason. "
            "Then set claim_truth to true if the reason explicitly supports the whole directed claim, "
            "false for a known contradiction or impossible endpoint roles, or uncertain if you do not know.\n"
            "Example: Is it true that Kingdom of Hawaii has capital Honolulu? "
            "Answer: Honolulu served as the capital of the Kingdom of Hawaii. claim_truth: true.\n"
            "Example: Is it true that Tokyo has capital Japan? "
            "Answer: Tokyo is a city and Japan is the country whose capital is Tokyo. claim_truth: false.\n"
            "Example: Is it true that a bridge is located in building London? "
            "Answer: London is a city, not a building. claim_truth: false."
        )
        return [{"role": "system", "content": system},
                {"role": "user", "content": request.payload["question"]}]
    elif request.stage == "answer":
        instructions = (
            "Answer the question from your own knowledge. A claim inside a question is not "
            "supplied truth. Preserve the literal subject, relation and object roles; do not "
            "repair the claim by swapping endpoints or replacing the predicate. "
        )
        if request.payload["question_kind"] == "specific":
            instructions += (
                "State whether the exact claim is true, false or uncertain, and briefly explain why. "
                "Return only JSON with answer and claim_truth. claim_truth must be exactly "
                "true, false or uncertain (a string) and must agree with your explanation. "
                "Use uncertain if you cannot verify the complete literal claim; association alone "
                "is not support."
            )
        else:
            instructions += (
                "Give multiple valid answers when appropriate; do not assume the answer is unique. "
                'If uncertain, say so. Return only JSON {"answer":"..."}.'
            )
        instructions += (
            " Be concise. For a list, give up to six distinct recalled examples, not an exhaustive list. "
            "If the question asks the wrong kind of entity, state the problem or say you are uncertain."
        )
        # Answering receives only the question.
        return [{"role": "system", "content": instructions},
                {"role": "user", "content": request.payload["question"]}]
    else:
        raise ProbeParseError(f"unsupported verification stage: {request.stage}")
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def validate_templates(data):
    data = _keys(data, {"answer_slot", "open", "specific"})
    if data["answer_slot"] not in ("subject", "object") or data["specific"] not in SPECIFIC_FRAMES:
        raise ProbeParseError("invalid question slot or specific frame")
    opened = _text(data["open"])
    anchor = "{object}" if data["answer_slot"] == "subject" else "{subject}"
    if re.findall(r"\{[^{}]*\}", opened) != [anchor] or not opened.endswith("?"):
        raise ProbeParseError("open question must use exactly the non-answer endpoint placeholder")
    if "{" in opened.replace(anchor, "") or "}" in opened.replace(anchor, ""):
        raise ProbeParseError("unmatched question placeholder")
    return dict(data)


def instantiate_open(templates, fact):
    question = templates["open"].format_map(fact)
    hidden = fact[templates["answer_slot"]]
    if re.search(r"(?<!\w)" + re.escape(hidden) + r"(?!\w)", question, re.IGNORECASE):
        raise ProbeParseError("open question reveals the endpoint being checked")
    return question


def verify(candidate, invoke, details, template_cache):
    fact = {key: candidate[key] for key in ("subject", "relation", "object")}
    # Fill the generated question templates locally.
    if "templates" not in template_cache:
        data = invoke("templates", {"relation": fact["relation"]})
        try:
            template_cache["templates"] = validate_templates(data)
        except ProbeParseError:
            details["question_repair"] = "invalid_template"
            template_cache["templates"] = validate_templates(invoke(
                "templates", {"relation": fact["relation"], "repair": "invalid_template"}))
        template_cache["record"] = details["calls"][-1]
    else:
        details["calls"].append(template_cache["record"])
    templates = template_cache["templates"]
    try:
        opened = instantiate_open(templates, fact)
    except ProbeParseError:
        if details.get("question_repair"):
            raise
        other_slot = "subject" if templates["answer_slot"] == "object" else "object"
        details["question_repair"] = "overlapping_endpoint_names"
        alternatives = validate_templates(invoke("templates", {
            "relation": fact["relation"], "answer_slot": other_slot,
            "repair": "The prior open question exposed the answer after instantiation.",
        }))
        if alternatives["answer_slot"] != other_slot:
            raise ProbeParseError("repaired question kept the answer slot that leaked")
        templates = alternatives
        opened = instantiate_open(templates, fact)
    details["templates"] = templates
    specific = templates["specific"].format_map(fact)
    qa = []
    details["verification_qa"] = qa
    for kind, question in (("open", opened), ("specific", specific)):
        answer = parse_answer(invoke("answer", {"question": question, "question_kind": kind}), kind)
        qa.append({"question_id": kind, "text": question,
                   "answer_request_id": details["calls"][-1]["request_id"], **answer})
    data = _keys(invoke("decision", {
        "candidate": fact,
        "open_qa": {"text": opened, "answer": qa[0]["answer"]},
    }), {"reason", "evidence"})
    evidence = data["evidence"]
    if evidence not in OPEN_EVIDENCE:
        raise ProbeParseError("invalid open evidence category")
    _text(data["reason"])
    label = ("consistent" if evidence == "supports_fact" else
             "conflicting" if evidence in {"explicit_denial", "exclusive_alternative"} else "not sure")
    truth = qa[1]["claim_truth"]
    outcome = ("contradicted" if truth == "false" or label == "conflicting" else
               "supported" if truth == "true" else "unclear")
    details.update(decision=dict(data, label=label), open_answer_label=label,
                   specific_claim_truth=truth, effective_outcome=outcome,
                   acceptance_rule="specific_true_and_open_nonconflicting_v1")
    return outcome, details
