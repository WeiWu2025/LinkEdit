"""DeepSeek evaluation for the LinkEdit main experiment."""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import tenacity


Json = Union[Dict[str, Any], List[Any], str, int, float, bool, None]

LOG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pred_analysis.log")


from judge_settings import load_settings

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_JUDGE_MODEL = "deepseek-v4.1"
DEFAULT_JUDGE_CHECKPOINT_EVERY = 50
DEFAULT_JUDGE_CHECKPOINT_SECONDS = 30.0
DEFAULT_VALIDATE_KEYS_TIMEOUT = 10.0


def _log_content_filter(
    *,
    method: str,
    error: str,
    prompt: str,
    pred: str,
    refs: Any,
) -> None:
    """Log content filter exceptions to pred_analysis.log"""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    record = {
        "timestamp": timestamp,
        "method": method,
        "error": error,
        "prompt": prompt,
        "pred": pred,
        "refs": refs,
    }
    try:
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[WARN] Failed to write content filter log: {e}")


@dataclass
class JudgeConfig:
    """Settings for the evaluation judge."""

    model_name: str
    api_keys: List[str]
    base_url: Optional[str]
    max_workers: int


class JsonIO:
    """Read and write evaluation artifacts."""

    @staticmethod
    def ensure_parent_dir(path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    @staticmethod
    def load_json(path: str) -> Any:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input JSON not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def atomic_dump_json(obj: Any, path: str, *, indent: int = 2) -> None:
        """Replace the output atomically after writing."""
        JsonIO.ensure_parent_dir(path)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)
        os.replace(tmp, path)

    @staticmethod
    def write_json(obj: Any, path: str, *, indent: int = 2) -> None:
        JsonIO.ensure_parent_dir(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)


class PathHelper:
    """Derive output paths from a run's metrics file."""

    @staticmethod
    def _resolve_output_dir(input_path: str, child_dir: str) -> str:
        """
        Derive default output directory:
        metrics.json -> {input_dir}/{child_dir}
        - Other filenames -> {input_dir}/{child_dir}/{input_base}
        """
        abs_input = os.path.abspath(input_path)
        input_dir = os.path.dirname(abs_input)
        input_base = os.path.splitext(os.path.basename(abs_input))[0]
        if input_base.lower() == "metrics":
            return os.path.join(input_dir, child_dir)
        return os.path.join(input_dir, child_dir, input_base)

    @staticmethod
    def derive_judge_paths(
        input_path: str,
        output_metrics: Optional[str] = None,
        summary_path: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Return the judged metrics and summary paths."""
        if output_metrics:
            judged_path = output_metrics
        else:
            judge_dir = PathHelper._resolve_output_dir(input_path, "judge")
            input_base = os.path.splitext(os.path.basename(input_path))[0]
            if input_base.lower() == "metrics":
                judged_filename = "metrics.judged.json"
                summary_filename = "metrics.judged.summary.json"
            else:
                judged_filename = f"{input_base}.judged.json"
                summary_filename = f"{input_base}.judged.summary.json"
            judged_path = os.path.join(judge_dir, judged_filename)
            if not summary_path:
                summary_path = os.path.join(judge_dir, summary_filename)
        summary = summary_path or f"{judged_path}.summary.json"
        return judged_path, summary


class DataTraversal:
    """Find predictions and their paths in nested metrics."""

    @staticmethod
    def iter_prompt_pred_objs(node: Json) -> Iterable[Dict[str, Any]]:
        """Yield prediction objects with their prompt and references."""
        if isinstance(node, dict):
            if (
                "prompt" in node
                and "pred" in node
                and "ref" in node
                and isinstance(node.get("prompt"), str)
                and isinstance(node.get("pred"), str)
                and isinstance(node.get("ref"), list)
            ):
                yield node
            for v in node.values():
                yield from DataTraversal.iter_prompt_pred_objs(v)  # type: ignore[arg-type]
        elif isinstance(node, list):
            for it in node:
                yield from DataTraversal.iter_prompt_pred_objs(it)  # type: ignore[arg-type]

    @staticmethod
    def iter_prompt_pred_objs_with_path(node: Json, path: str = "root") -> Iterable[Tuple[str, Dict[str, Any]]]:
        """Yield prediction objects and their JSON paths."""
        if isinstance(node, dict):
            if (
                "prompt" in node
                and "pred" in node
                and "ref" in node
                and isinstance(node.get("prompt"), str)
                and isinstance(node.get("pred"), str)
                and isinstance(node.get("ref"), list)
            ):
                yield path, node
            for k, v in node.items():
                child_path = f"{path}.{k}"
                yield from DataTraversal.iter_prompt_pred_objs_with_path(v, child_path)  # type: ignore[arg-type]
        elif isinstance(node, list):
            for i, it in enumerate(node):
                child_path = f"{path}[{i}]"
                yield from DataTraversal.iter_prompt_pred_objs_with_path(it, child_path)  # type: ignore[arg-type]

    @staticmethod
    def extract_source_from_path(pred_path: str) -> str:
        """
        Extract data source type from pred_path

        For example, "case[1].hop_wise_pred.accuracy_pred[0]" -> "accuracy_pred"

        Args:
            pred_path: Prediction path string

        Returns:
            Source type name
        """
        if not pred_path or "." not in pred_path:
            return ""
        tail = pred_path.split(".", 1)[1]
        last = tail.split(".")[-1]
        return last.split("[", 1)[0]


class PromptFactory:
    """Build prompts and parse judge responses."""

    @staticmethod
    def extract_xml(text: str, tag: str) -> Optional[str]:
        """
        Extract XML tag content from text

        Args:
            text: Text containing XML tags
            tag: XML tag name

        Returns:
            Tag content (with leading/trailing whitespace stripped), or None if not found

        Example:
            >>> PromptFactory.extract_xml("<verification>PASS</verification>", "verification")
            'PASS'
        """
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text or "", re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def build_final_answer_vs_ref(prompt: str, pred: str, refs: List[str]) -> Tuple[str, str]:
        """Build the final-answer comparison prompt."""
        ref_text = "\n".join([f"- {r}" for r in refs])
        sys_prompt = """You are a strict judge for a counterfactual knowledge editing task.
Your task: decide whether the FINAL ANSWER in the Model Response matches ANY of the Gold Reference Answers.

Important task setting:
- This is an edited / counterfactual evaluation task.
- The Gold Reference Answers are authoritative for this task.
- Do NOT use real-world knowledge to correct, override, or dispute the Gold Reference Answers.
- Even if the question conflicts with well-known real-world facts, judge ONLY against the provided Gold Reference Answers.

Rules:
- Only judge the final committed answer. Ignore extra reasoning, background discussion, or contrast with world knowledge unless it makes the final answer ambiguous or self-contradictory.
- The final answer must be clearly stated. If the response is uncertain or provides multiple different answers without a clear final answer: FAIL.
- The final answer can be a short phrase. It does not need to exactly match a reference string, but must be semantically equivalent to at least one Gold Reference Answer.
- If the response explicitly rejects the Gold Reference Answer and replaces it with a different final answer, mark FAIL.

Output requirement:
- Think step by step before you conclude.
- Your final output MUST include exactly one XML tag: <verification>PASS</verification> or <verification>FAIL</verification>.
- If FAIL, you may add a brief explanation before the final XML tag."""

        user_prompt = f"""Task reminder:
Judge this as a counterfactual knowledge editing example. The Gold Reference Answers below are the only authority. Do not override them with real-world facts.

Example 1:
Question: Who is the author of The Other Boleyn Girl?
Gold Reference Answers:
- Thomas Day
Model Response:
The author of The Other Boleyn Girl is Thomas Day.
Expected verdict: PASS
Reason: the response matches the edited gold reference answer, even if it conflicts with real-world knowledge.

Example 2:
Question: Who is the author of The Other Boleyn Girl?
Gold Reference Answers:
- Thomas Day
Model Response:
The author of The Other Boleyn Girl is Philippa Gregory.
Expected verdict: FAIL
Reason: the response does not match the gold reference answer.

Now judge this case.

Prompt used to query the model:
{prompt}

Gold Reference Answers for this edited/counterfactual task
(authoritative; do not override with world knowledge):
{ref_text}

Model Response:
{pred}
"""
        return sys_prompt, user_prompt


class KeyPoolManager:
    """Rotate among available API keys."""

    def __init__(
        self,
        keys: List[str],
        *,
        base_url: Optional[str] = None,
        model_name: str = DEFAULT_JUDGE_MODEL,
        timeout: float = DEFAULT_VALIDATE_KEYS_TIMEOUT,
    ):
        """
        Initialize key pool

        Args:
            keys: API key list
            validate_on_init: Whether to validate key effectiveness at initialization
            base_url: API base URL (needed for validation)
            model_name: Model name (needed for validation)
            timeout: Validation request timeout in seconds

        Raises:
            ValueError: Key list is empty or all keys are invalid
        """
        self.keys = [k for k in keys if k]
        if not self.keys:
            raise ValueError("No valid API keys in key pool.")
        self.lock = threading.Lock()
        self.current_idx = 0
        self.usage: Dict[str, int] = {k: 0 for k in self.keys}

        self.keys = self.validate_keys(
            self.keys,
            base_url=base_url,
            model_name=model_name,
            timeout=timeout,
        )
        if not self.keys:
            raise ValueError("All API keys are invalid after validation.")
        self.usage = {k: 0 for k in self.keys}

    def get_key(self) -> str:
        """
        Get the next available API key

        Uses round-robin strategy, cycling through keys sequentially.

        Returns:
            API key string
        """
        with self.lock:
            key = self.keys[self.current_idx]
            self.usage[key] += 1
            self.current_idx = (self.current_idx + 1) % len(self.keys)
            return key

    def stats(self) -> Dict[str, int]:
        """
        Get key usage statistics

        Returns:
            Dictionary where key is the API key and value is the usage count
        """
        with self.lock:
            return dict(self.usage)

    @staticmethod
    def validate_keys(
        keys: List[str],
        *,
        base_url: Optional[str] = None,
        model_name: str = DEFAULT_JUDGE_MODEL,
        timeout: float = DEFAULT_VALIDATE_KEYS_TIMEOUT,
    ) -> List[str]:
        """Probe the configured judge endpoint for each key."""
        from openai import OpenAI

        return keys
        valid_keys: List[str] = []
        url = base_url or DEFAULT_BASE_URL

        print(f"Validating {len(keys)} API keys against {url}...")
        for i, key in enumerate(keys):
            try:
                client = OpenAI(api_key=key, base_url=url, timeout=timeout)
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": "hi, which model are you? just return the model name, nothing else",
                        }
                    ],
                    max_tokens=1,
                )
                print(f"    Response: {response.choices[0].message.content!r}")
                valid_keys.append(key)
                print(f"  [{i + 1}/{len(keys)}] key ...{key[-8:]} OK")
            except Exception as e:
                print(e)
                print(response)
                print(f"  [{i + 1}/{len(keys)}] key ...{key[-8:]} INVALID: {type(e).__name__}")

        print(f"Validation complete: {len(valid_keys)}/{len(keys)} keys valid")
        return valid_keys


def log_retry_attempt(retry_state):
    """Print retry information"""
    exception = retry_state.outcome.exception()
    attempt_number = retry_state.attempt_number
    print(f"[Retry {attempt_number}/6] Call failed: {exception}")


class LLMJudgeEngine:
    """Judge final answers via an OpenAI-compatible endpoint."""

    def __init__(
        self,
        config: JudgeConfig,
    ):
        """Load the judge settings from the environment or local settings file."""
        from judge_settings import load_settings
        authoritative = load_settings()
        config.api_keys = [authoritative.api_key]
        config.base_url = authoritative.base_url
        config.model_name = authoritative.model
        self.config = config
        self.pool = KeyPoolManager(
            config.api_keys,
            base_url=config.base_url,
            model_name=config.model_name,
        )

    def _client_chat(self, *, api_key: str, sys_prompt: str, user_prompt: str) -> str:
        """Return the judge's response text."""
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=self.config.base_url)
        response = (
            client.chat.completions.create(
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
            )
            .choices[0]
            .message.content
        )
        return response or ""

    @tenacity.retry(
        stop=tenacity.stop_after_attempt(6),
        retry=tenacity.retry_if_exception_type(Exception),
        reraise=True,
        before_sleep=log_retry_attempt,
    )
    def judge_final_answer_vs_ref(self, *, prompt: str, pred: str, refs: List[str]) -> Dict[str, Any]:
        """Score the committed answer against its references."""
        api_key = self.pool.get_key()
        sys_prompt, user_prompt = PromptFactory.build_final_answer_vs_ref(prompt, pred, refs)
        try:
            if self._contains_special_name([user_prompt, pred]):
                return self._rule_based_final_answer_vs_ref(pred, refs)

            raw = self._client_chat(api_key=api_key, sys_prompt=sys_prompt, user_prompt=user_prompt)
        except Exception as e:
            err = str(e)
            print(err)
            if self._is_content_filter_error(err):
                print(f"[final_answer_vs_ref][content_filter] {err}")
                _log_content_filter(
                    method="judge_final_answer_vs_ref",
                    error=err,
                    prompt=prompt,
                    pred=pred,
                    refs=refs,
                )
                return self._rule_based_final_answer_vs_ref(pred, refs)
            raise
        result = PromptFactory.extract_xml(raw, "verification")
        if result is None:
            raise ValueError(f"Judge did not return verification XML. Raw: {raw}")
        norm = result.strip().upper()
        if norm not in {"PASS", "FAIL"}:
            raise ValueError(f"Invalid verification result: {result}")
        return {"result": norm, "raw": raw}

    @staticmethod
    def _normalize_text_items(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(x).strip().lower() for x in value if str(x).strip()]
        if value is None:
            return []
        text = str(value).strip().lower()
        return [text] if text else []

    def _contains_special_name(self, texts: List[str]) -> bool:
        normalized_texts = self._normalize_text_items(texts)
        special_names = [
            "xi jinping",
            "jinping xi",
            "People's Republic of China",
            "Chinese Communist Party",
            "Communist Party of China",
            "Chiang Kai-shek",
        ]
        return any(name.lower() in text for name in special_names for text in normalized_texts)

    @staticmethod
    def _is_content_filter_error(err: str) -> bool:
        return "content_filter" in err.lower()

    def _rule_based_final_answer_vs_ref(self, pred: str, refs: List[str]) -> Dict[str, Any]:
        pred_lower = pred.lower()
        matched_ref = next((ref for ref in self._normalize_text_items(refs) if ref in pred_lower), None)
        return {
            "result": "PASS" if matched_ref else "FAIL",
            "raw": "[RULE_BASED_FALLBACK]" if matched_ref is None else f"[RULE_BASED_FALLBACK] matched_ref={matched_ref}",
        }


class JudgePipeline:
    """Score single-hop and multi-hop accuracy."""

    SOURCES = {"hop_wise_pred", "accuracy_pred"}

    def __init__(self, config: JudgeConfig):
        """
        Initialize judgment pipeline

        Args:
            config: Judgment configuration
        """
        self.engine = LLMJudgeEngine(config)
        self.config = config

    @staticmethod
    def should_exclude_source(source: str) -> bool:
        """
        Determine whether a pred source should be excluded from judging.

        Args:
            source: Source type parsed from pred_path

        Returns:
            True means skip this pred
        """
        return source not in JudgePipeline.SOURCES

    @staticmethod
    def _is_judged(pred_obj: Dict[str, Any]) -> bool:
        """
        Check whether a pred object has already been judged

        Args:
            pred_obj: Prediction object

        Returns:
            Whether already judged (judge.result is PASS or FAIL)
        """
        judge = pred_obj.get("judge")
        if not isinstance(judge, dict):
            return False
        result = judge.get("result")
        if not isinstance(result, str):
            return False
        return result.strip().upper() in {"PASS", "FAIL"}

    @staticmethod
    def make_judge_key(
        case_idx: int,
        case_obj: Dict[str, Any],
        pred_path: str,
        pred_obj: Dict[str, Any],
    ) -> str:
        """
        Generate a stable key for a judge item, used to reuse judged results across metrics files.

        The key includes both case identity, pred path, and specific content,
        avoiding incorrect reuse when subset/full-set or case order changes.
        """
        case_id = case_obj.get("case_id", case_idx)
        prompt = str(pred_obj.get("prompt") or "")
        pred = str(pred_obj.get("pred") or "")
        raw = f"{case_id}|{pred_path}|{prompt}|{pred}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    @classmethod
    def collect_judged_map(cls, all_metrics: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Extract reusable PASS/FAIL judgment results from existing judged metrics.
        """
        judged_map: Dict[str, Dict[str, Any]] = {}
        for case_idx, metrics in enumerate(all_metrics):
            if not isinstance(metrics, dict):
                continue
            post = metrics.get("post")
            if not isinstance(post, dict):
                continue
            for pred_path, pred_obj in DataTraversal.iter_prompt_pred_objs_with_path(post, path=f"case[{case_idx}].post"):
                source = DataTraversal.extract_source_from_path(pred_path)
                if cls.should_exclude_source(source):
                    continue
                if not cls._is_judged(pred_obj):
                    continue
                judge = pred_obj.get("judge")
                if not isinstance(judge, dict):
                    continue
                key = cls.make_judge_key(case_idx, metrics, pred_path, pred_obj)
                judged_map[key] = dict(judge)
        return judged_map

    @classmethod
    def merge_judged_results(cls, all_metrics: List[Dict[str, Any]], judged_map: Dict[str, Dict[str, Any]]) -> int:
        """
        Merge historical judged results into the current input metrics by stable key.
        """
        merged = 0
        for case_idx, metrics in enumerate(all_metrics):
            if not isinstance(metrics, dict):
                continue
            post = metrics.get("post")
            if not isinstance(post, dict):
                continue
            for pred_path, pred_obj in DataTraversal.iter_prompt_pred_objs_with_path(post, path=f"case[{case_idx}].post"):
                source = DataTraversal.extract_source_from_path(pred_path)
                if cls.should_exclude_source(source):
                    continue
                key = cls.make_judge_key(case_idx, metrics, pred_path, pred_obj)
                judge = judged_map.get(key)
                if not isinstance(judge, dict):
                    continue
                pred_obj["judge"] = dict(judge)
                merged += 1
        return merged

    @staticmethod
    def _calc_case_hop_wise_average(post: Dict[str, Any]) -> Optional[float]:
        """
        Calculate case hop_wise average pass rate

        Hop-wise evaluation: Groups by reasoning step, calculates pass rate per group, then takes the average.

        Args:
            post: Case post data

        Returns:
            Hop_wise average pass rate (0.0-1.0), or None if unable to calculate
        """
        hop_wise = post.get("hop_wise")
        if not isinstance(hop_wise, list):
            return None
        judge_results = []
        for pred_obj in DataTraversal.iter_prompt_pred_objs(post.get("hop_wise_pred")):
            judge = pred_obj.get("judge")
            if not isinstance(judge, dict):
                raise ValueError(f"Invalid judge object: {judge}")
            result = judge.get("result")
            if not isinstance(result, str):
                raise ValueError(f"Invalid judge result: {result}")
            # if result.strip().upper() not in {"PASS", "FAIL"}:
            # raise ValueError(f"Invalid judge result: {result}")
            judge_results.append(result.strip().upper() == "PASS")

        result_idx = 0
        hop_avgs = []
        for hop_group in hop_wise:
            if not isinstance(hop_group, list) or not hop_group:
                raise ValueError(f"Invalid hop group: {hop_group}")
            group_pass = 0
            group_total = 0
            for _ in hop_group:
                if result_idx >= len(judge_results):
                    raise ValueError(f"Invalid hop group index: {result_idx}")
                group_total += 1
                if judge_results[result_idx]:
                    group_pass += 1
                result_idx += 1
            if group_total:
                hop_avgs.append(group_pass / group_total)
        if not hop_avgs:
            raise ValueError("No valid hop group found.")
        return sum(hop_avgs) / len(hop_avgs)


    @staticmethod
    def _calc_case_any_right_accuracy(post: Dict[str, Any]) -> Optional[float]:
        """
        Calculate case any_right_accuracy pass rate.

        Any-right Accuracy evaluation: If any result in the case's accuracy_pred is PASS,
        the case is considered passed, returning 1.0; otherwise returns 0.0.

        Args:
            post: Case post data

        Returns:
            any_right_accuracy (0.0 or 1.0), or None if unable to calculate
        """
        accuracy_pred = post.get("accuracy_pred")
        if not isinstance(accuracy_pred, list) or not accuracy_pred:
            raise ValueError("No accuracy_pred found.")

        has_pass = False
        for pred_obj in accuracy_pred:
            if not isinstance(pred_obj, dict):
                raise ValueError(f"Invalid accuracy_pred object: {pred_obj}")
            judge = pred_obj.get("judge")
            if not isinstance(judge, dict):
                raise ValueError(f"Invalid judge object: {judge}")
            result = judge.get("result")
            if not isinstance(result, str):
                raise ValueError(f"Invalid judge result: {result}")
            if result.strip().upper() == "PASS":
                has_pass = True

        return 1.0 if has_pass else 0.0


    def calculate_aggregates(self, all_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute H-ACC over single-hop questions and M-ACC by any correct multi-hop answer."""
        single_hop = []
        multi_hop = []
        for case in all_metrics:
            post = case["post"]
            hop_score = self._calc_case_hop_wise_average(post)
            if hop_score is not None:
                single_hop.append(hop_score)
            multi_score = self._calc_case_any_right_accuracy(post)
            if multi_score is not None:
                multi_hop.append(multi_score)
        return {
            "total_cases": len(all_metrics),
            "H_ACC": sum(single_hop) / len(single_hop) if single_hop else None,
            "M_ACC": sum(multi_hop) / len(multi_hop) if multi_hop else None,
        }

    def aggregate_by_hop(self, all_metrics):
        groups = defaultdict(list)
        for case in all_metrics:
            groups[len(case["post"].get("hop_wise_pred", []))].append(case)
        summary = self.calculate_aggregates(all_metrics)
        summary["by_hop"] = {str(hop): self.calculate_aggregates(cases) for hop, cases in sorted(groups.items())}
        return summary

    def run(
        self,
        *,
        input_metrics_file: str,
        output_metrics_file: str,
        summary_file: str,
        checkpoint_every: int = 50,
        checkpoint_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """Judge predictions, reusing previously saved judgments."""
        all_metrics = JsonIO.load_json(input_metrics_file)
        if not isinstance(all_metrics, list):
            raise ValueError("metrics JSON must be list[case].")

        merged_from_output = 0
        if os.path.exists(output_metrics_file):
            print(f"Reuse judged results from: {output_metrics_file}")
            output_metrics = JsonIO.load_json(output_metrics_file)
            if not isinstance(output_metrics, list):
                raise ValueError("output metrics JSON must be list[case].")
            judged_map = self.collect_judged_map(output_metrics)
            merged_from_output = self.merge_judged_results(all_metrics, judged_map)
            print(f"Merged judged items from existing output: {merged_from_output}")

        tasks = []
        counters = {
            "cases_total": 0,
            "items_total": 0,
            "items_skipped": 0,
            "items_judged": 0,
            "items_errors": 0,
            "pass": 0,
            "fail": 0,
            "items_merged_from_output": merged_from_output,
        }

        for case_idx, metrics in enumerate(all_metrics):
            if not isinstance(metrics, dict):
                continue
            post = metrics.get("post")
            if not isinstance(post, dict):
                continue
            counters["cases_total"] += 1
            for pred_path, pred_obj in DataTraversal.iter_prompt_pred_objs_with_path(post, path=f"case[{case_idx}].post"):
                source = DataTraversal.extract_source_from_path(pred_path)
                if self.should_exclude_source(source):
                    continue
                counters["items_total"] += 1
                if self._is_judged(pred_obj):
                    counters["items_skipped"] += 1
                    result = pred_obj.get("judge", {}).get("result", "")
                    norm = result.strip().upper() if isinstance(result, str) else ""
                    if norm == "PASS":
                        counters["pass"] += 1
                    elif norm == "FAIL":
                        counters["fail"] += 1
                    continue
                tasks.append((case_idx, pred_obj))

        start = time.time()
        last_ckpt = time.time()
        print(f"Start judge: pending={len(tasks)}, skipped={counters['items_skipped']}, workers={self.config.max_workers}, keys={len(self.config.api_keys)}")

        def maybe_checkpoint(completed: int, force: bool = False) -> None:
            nonlocal last_ckpt
            now = time.time()
            if force:
                JsonIO.atomic_dump_json(all_metrics, output_metrics_file, indent=2)
                last_ckpt = now
                return
            if checkpoint_every > 0 and completed % checkpoint_every == 0:
                JsonIO.atomic_dump_json(all_metrics, output_metrics_file, indent=2)
                last_ckpt = now
                return
            if checkpoint_seconds > 0 and (now - last_ckpt) >= checkpoint_seconds:
                JsonIO.atomic_dump_json(all_metrics, output_metrics_file, indent=2)
                last_ckpt = now

        def job(pred_obj: Dict[str, Any]) -> Dict[str, Any]:
            prompt = str(pred_obj.get("prompt") or "")
            pred = str(pred_obj.get("pred") or "")
            refs = pred_obj.get("ref") or []
            if not isinstance(refs, list):
                refs = [str(refs)]
            return self.engine.judge_final_answer_vs_ref(prompt=prompt, pred=pred, refs=refs)

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as ex:
            future_to_task = {ex.submit(job, pred_obj): (case_idx, pred_obj) for case_idx, pred_obj in tasks}
            completed = 0
            for fut in as_completed(future_to_task):
                _, pred_obj = future_to_task[fut]
                try:
                    judge_result = fut.result()
                    pred_obj["judge"] = judge_result
                    counters["items_judged"] += 1
                    if judge_result["result"] == "PASS":
                        counters["pass"] += 1
                    else:
                        counters["fail"] += 1
                except Exception as e:
                    pred_obj["judge"] = {"result": "ERROR", "raw": "", "error": repr(e)}
                    counters["items_errors"] += 1

                completed += 1
                elapsed = time.time() - start
                rate = completed / elapsed if elapsed > 0 else 0
                pct = (completed / len(tasks) * 100) if tasks else 100.0
                print(
                    f"\rJudge: {completed}/{len(tasks)} ({pct:.1f}%), speed={rate:.2f} items/s, elapsed={elapsed:.1f}s",
                    end="",
                )
                maybe_checkpoint(completed)

            print()

        maybe_checkpoint(len(tasks), force=True)
        counters["key_usage"] = self.engine.pool.stats()

        aggregates = self.aggregate_by_hop(all_metrics)
        JsonIO.atomic_dump_json(all_metrics, output_metrics_file, indent=2)
        JsonIO.atomic_dump_json(aggregates, summary_file, indent=2)

        elapsed = time.time() - start
        print(f"Judge done, elapsed={elapsed:.1f}s")
        print(f"Output metrics: {output_metrics_file}")
        print(f"Summary: {summary_file}")
        print(
            json.dumps(
                {"counters": counters, "aggregate_metrics": aggregates},
                ensure_ascii=False,
                indent=2,
            )
        )
        return {"counters": counters, "aggregate_metrics": aggregates}


def main():
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("judge",),
                        help="Score multi- and single-hop accuracy")
    parser.add_argument("--input", required=True, help="The run's metrics.json")
    parser.add_argument("--summary", help="Output summary JSON path")
    parser.add_argument("--judge-model", default=settings.model)
    parser.add_argument("--base-url", default=settings.base_url)
    parser.add_argument("--max-workers", type=int, default=16)
    args = parser.parse_args()
    keys = [key.strip() for key in settings.api_key.replace(";", ",").split(",") if key.strip()]
    if not keys:
        parser.error("Set DEEPSEEK_API_KEY before running evaluation")
    config = JudgeConfig(args.judge_model, keys, args.base_url, max(1, args.max_workers))
    judged_output, summary_output = PathHelper.derive_judge_paths(args.input, None, args.summary)
    JudgePipeline(config).run(
        input_metrics_file=args.input,
        output_metrics_file=judged_output,
        summary_file=summary_output,
        checkpoint_every=DEFAULT_JUDGE_CHECKPOINT_EVERY,
        checkpoint_seconds=DEFAULT_JUDGE_CHECKPOINT_SECONDS,
    )


if __name__ == "__main__":
    main()
