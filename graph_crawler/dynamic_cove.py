"""Verification requests and caches for the initial crawl and path completion."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .errors import KGValidationError, ProbeParseError, ProbeTransportError

# Keep the protocol labels in evidence and serialized manifests reproducible.
INITIAL_PROTOCOL = "supplement_v4"
RECOVERY_PROTOCOL = "supplement_v5"
STAGES = ("templates", "answer", "decision")


class DynamicCoveBudgetExhausted(Exception):
    """Raised before issuing a call that would exceed the crawl budget."""


@dataclass(frozen=True)
class DynamicCoveRequest:
    request_id: str
    case_id: int | str
    stage: str
    payload: Mapping[str, Any]
    sampling_seed: int | None = None
    protocol: str = INITIAL_PROTOCOL

    def __post_init__(self) -> None:
        if self.stage not in STAGES or not self.request_id or self.protocol not in {INITIAL_PROTOCOL, RECOVERY_PROTOCOL}:
            raise KGValidationError("invalid dynamic CoVe request")

    @property
    def prompt_variant(self) -> str:
        return f"dynamic_cove_{self.stage}"


@dataclass(frozen=True)
class DynamicCoveResponse:
    request_id: str
    data: Mapping[str, Any]
    raw_text: str
    usage: Mapping[str, Any] = field(default_factory=dict)


def response_schema(stage: str, protocol: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    from .verification import response_schema as schema

    return schema(stage, payload, explain=protocol == RECOVERY_PROTOCOL)


def render_messages(request: DynamicCoveRequest) -> list[dict[str, str]]:
    from .verification import messages

    return messages(request)


def verification_key(candidate: Mapping[str, Any]) -> tuple[str, str, str]:
    return candidate["subject"], candidate["relation"], candidate["object"]


def _keys(value: Any, expected: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ProbeParseError(f"dynamic CoVe expected keys {sorted(expected)}")
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProbeParseError("dynamic CoVe expected nonempty text")
    return value.strip()


class DynamicCoveVerifier:
    """A group-local template cache; call() owns accounting and transport traces."""

    def __init__(self, context: Mapping[str, Any],
                 call: Callable[[str, Mapping[str, Any]], DynamicCoveResponse], protocol: str = INITIAL_PROTOCOL, *, result_cache: dict | None = None):
        self.context = dict(context)
        self.call = call
        self.protocol = protocol
        self.result_cache = result_cache
        self.question_templates_by_relation: dict[str, dict[str, Any]] = {}

    def verify(self, candidate: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.result_cache is None:
            return self._verify(candidate)
        key = verification_key(candidate)
        if key in self.result_cache:
            outcome, details = deepcopy(self.result_cache[key])
            details["verification_reuse"] = {
                "scope": "case", "source_candidate_id": details["candidate"]["candidate_id"],
                "source_group": details["group"],
            }
            details["reused_request_ids"] = list(dict.fromkeys(
                call["request_id"] for call in details["calls"]))
            # QA IDs retain their original bindings; provenance above points to the source.
            details.update(candidate=dict(candidate), group=dict(self.context), calls=[])
            return outcome, details
        outcome, details = self._verify(candidate)
        # Cache completed judgments, including uncertain ones.
        if not details.get("error_type") and not details.get("budget_exhausted"):
            self.result_cache[key] = (outcome, deepcopy(details))
        return outcome, details

    def _verify(self, candidate: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        from .verification import EXPLAIN_VERSION, REPAIR_VERSION, verify

        records: list[dict[str, Any]] = []
        recovery = self.protocol == RECOVERY_PROTOCOL
        details: dict[str, Any] = {
            "verification_mode": "supplement_cove_v5" if recovery else "supplement_cove_v4",
            "prompt_version": EXPLAIN_VERSION if recovery else REPAIR_VERSION,
            "group": self.context, "candidate": dict(candidate), "calls": records,
            "budget_exhausted": False,
        }

        def invoke(stage: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
            response = self.call(stage, payload)
            record = {"request_id": response.request_id, "stage": stage,
                      "input": dict(payload), "output": dict(response.data),
                      "raw_text": response.raw_text, "usage": dict(response.usage)}
            records.append(record)
            return response.data

        # A template embeds the directed relation. Sharing it across relations
        # produces a question about the wrong fact.
        templates = self.question_templates_by_relation.setdefault(candidate["relation"], {})
        try:
            return verify(candidate, invoke, details, templates)
        except DynamicCoveBudgetExhausted:
            details.update(budget_exhausted=True, error_type="budget_exhausted")
        except (ProbeParseError, ProbeTransportError, KGValidationError) as exc:
            details.update(error_type=type(exc).__name__, error=str(exc)[:300])
        return "unclear", details
