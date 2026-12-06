import signal
import tempfile
import shutil
from tqdm import tqdm
import re
import math
import hashlib
import json
import os
import logging
import hashlib
import time
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from filelock import FileLock

logger = logging.getLogger("mine")
from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from .minillm.minillm_config import MiniLLMConfig
from .minillm.minillm_trainer import MiniLLMTrainer
from .causal_prefix_weighting import (
    build_clean_prefix_ppl_mask,
    compute_projected_student_old_alignment,
    compute_projected_dual_state_multiplier,
    normalize_multiplier_by_ppl_group,
    normalize_teacher_sequence_scores,
    restrict_soft_mask_to_untruncated_rollouts,
    resolve_teacher_sequence_ppl_mask,
    shuffle_generation_groups,
)
from .opd_repetition import RepetitionDivergence, locate_repetition_divergence
from .opd_resampling import (
    select_zero_clean_retry_rows,
    summarize_repetition_groups,
    summarize_semantic_groups,
)
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.grpo_trainer import (
    split_pixel_values_by_grid,
    split_tensor_dict,
    unsplit_pixel_values_by_grid,
)
from torch.cuda import empty_cache
from transformers import TrainerCallback
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from vllm import SamplingParams, TokensPrompt

from .oracle_full import (
    COUNTERFACTUAL_STRICT_TEACHER_CONTEXT,
    EVOLUTION_DEMO_RELATION_FIDELITY_TEACHER_CONTEXT,
    TASK_WORLD_TEACHER_CONTEXT,
    ORACLE_FULL_MODE,
    POSITIVE_FACTS_TEACHER_CONTEXT,
    build_oracle_full_requests,
    sanitize_natural_path_reasoning,
    validate_natural_path_reasoning,
)
from .hyperbolic_corruption import build_factual_reference_pairs

# Global cache dict for caching _rejection_sampling results
_rejection_sampling_cache: Dict[str, str] = {}
_EDITING_MODE = ORACLE_FULL_MODE


class NoValidLatentThoughtError(ValueError):
    """All sampled teacher rollouts failed explicit Stage-2 validation."""

_LATENT_THINKING_REJECT_PATTERNS = [
    re.compile(r"<\/?think(?:ing)?>", re.IGNORECASE),
    re.compile(r"\bthe answer now is\b", re.IGNORECASE),
    re.compile(r"\bcheat sheet\b", re.IGNORECASE),
    re.compile(r"\buser provided\b", re.IGNORECASE),
    re.compile(r"\bprovided an article\b", re.IGNORECASE),
    re.compile(r"\breference article\b", re.IGNORECASE),
    re.compile(r"\bi was told\b", re.IGNORECASE),
    re.compile(r"\bcurrent knowledge\b", re.IGNORECASE),
    re.compile(r"\bpublicly available information\b", re.IGNORECASE),
    re.compile(r"\bquick search\b", re.IGNORECASE),
    re.compile(r"\bi did not find\b", re.IGNORECASE),
    re.compile(r"\bremains unclear\b", re.IGNORECASE),
    re.compile(r"\bmay still be accurate\b", re.IGNORECASE),
    re.compile(r"\bpublicly stated\b", re.IGNORECASE),
    re.compile(r"\bpublicly expressed\b", re.IGNORECASE),
    re.compile(r"\baccording to the recent developments\b", re.IGNORECASE),
    re.compile(r"\bthis change is likely due to\b", re.IGNORECASE),
    re.compile(r"\bhowever, considering recent updates\b", re.IGNORECASE),
    re.compile(r"\bhowever, with the current context\b", re.IGNORECASE),
    re.compile(r"\bto provide a precise answer\b", re.IGNORECASE),
    re.compile(r"\bavailable information\b", re.IGNORECASE),
]


def _get_cache_key_explict(model_name, question: str, reference: str) -> str:
    """
    Generate cache key based on model name, question, and reference (article)

    Args:
        model: Model object
        question: Question
        reference: Reference article

    Returns:
        Cache key string
    """

    # Combine key and compute hash
    hash_ref = hashlib.shake_128(reference.encode("utf-8")).hexdigest(10)
    return f"{model_name.lower()}|{question.lower()}|{hash_ref}"


def _sanitize_for_filename(value: str) -> str:
    sanitized = re.sub(r'[\\/:*?"<>|\s]+', "_", value.strip())
    return sanitized.strip("._") or "unknown"


def _get_model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


def _is_probably_oom_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    oom_markers = [
        "out of memory",
        "cuda out of memory",
        "cublas_status_alloc_failed",
        "cuda error: out of memory",
        "hip out of memory",
    ]
    return any(marker in message for marker in oom_markers)


def _apply_chat_template_with_native_thinking(tokenizer, messages, **kwargs):
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=True, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _uses_native_thinking_template(tokenizer) -> bool:
    tokenizer_name = getattr(tokenizer, "name_or_path", "")
    tokenizer_name = tokenizer_name.lower()
    return "qwen3" in tokenizer_name


def _render_answer_text(answer: str) -> str:
    return f"The answer now is {answer}."


def _render_completion_with_think(thought: str, answer: str, *, tokenizer: Any) -> str:
    """Render tagged reasoning followed by the final answer."""

    def _render_think_block(thought: str, *, tokenizer: Any, include_open_tag: bool | None = None) -> str:
        """Add the opening tag when the chat template omits it."""
        cleaned_thought = thought.strip()
        if include_open_tag is None:
            include_open_tag = not _uses_native_thinking_template(tokenizer)
        if include_open_tag:
            return f"<think>\n{cleaned_thought}\n</think>"
        return f"{cleaned_thought}\n</think>"

    think_part = _render_think_block(thought, tokenizer=tokenizer)
    return f"{think_part}\n{_render_answer_text(answer)}"


def _render_natural_reasoning_completion(thought: str, answer: str) -> str:
    """Render student supervision without exposing the teacher's control tags."""
    cleaned_thought = thought.strip()
    if re.search(r"<\/?(?:think|answer)\b", cleaned_thought, flags=re.IGNORECASE):
        raise ValueError("natural student completion contains a teacher control tag")
    return f"{cleaned_thought}\n\n{_render_answer_text(answer)}"


def _load_cache_from_disk(
    cache_dir: str = "./cache/causaledit",
    cache_filename: str = "rejection_sampling_cache.json",
):
    """
    Load cache from disk (with file lock for multi-process safe reads)

    Args:
        cache_dir: Cache directory path
        cache_filename: Cache filename
    """
    global _rejection_sampling_cache
    cache_file = os.path.join(cache_dir, cache_filename)
    lock_file = cache_file + ".lock"
    lock = FileLock(lock_file)

    with lock:
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    _rejection_sampling_cache = json.load(f)
                logger.info(f"Loaded cache: {len(_rejection_sampling_cache)} records")
            except Exception as e:
                logger.error(f"Failed to load cache: {e}")
                raise RuntimeError(f"Oracle-Full failed to load cache file {cache_file}: {e}") from e
                _rejection_sampling_cache = {}
        else:
            _rejection_sampling_cache = {}


def _save_cache_to_disk(
    cache_dir: str = "./cache/causaledit",
    cache_filename: str = "rejection_sampling_cache.json",
):
    """
    Save cache to disk (with file lock for multi-process safe writes)

    Before writing, reads the latest data from disk and merges it with the
    current in-memory data to avoid data loss from concurrent multi-process writes.
    Uses atomic writes (write to temp file then rename) and registers signal
    handlers to prevent Ctrl+C from interrupting writes and corrupting files.

    Args:
        cache_dir: Cache directory path
        cache_filename: Cache filename
    """
    global _rejection_sampling_cache
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, cache_filename)
    lock_file = cache_file + ".lock"
    lock = FileLock(lock_file)

    original_sigint = signal.getsignal(signal.SIGINT)
    original_sigterm = signal.getsignal(signal.SIGTERM)

    def _delay_signal(signum, frame):
        logger.info("Received interrupt signal, waiting for cache save to complete before exiting...")

    signal.signal(signal.SIGINT, _delay_signal)
    signal.signal(signal.SIGTERM, _delay_signal)

    try:
        with lock:
            existing = {}
            if os.path.exists(cache_file):
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception as e:
                    raise RuntimeError(f"Oracle-Full failed to read existing cache file {cache_file}: {e}") from e
                    logger.warning(f"Failed to read existing cache, will overwrite: {e}")
                    existing = {}

            existing.update(_rejection_sampling_cache)

            try:
                fd, temp_path = tempfile.mkstemp(dir=cache_dir, suffix=".tmp", prefix="atomic_")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(existing, f, ensure_ascii=False, indent=2)
                        f.flush()
                        os.fsync(f.fileno())
                    shutil.move(temp_path, cache_file)
                    temp_path = None
                except Exception:
                    if temp_path and os.path.exists(temp_path):
                        try:
                            os.unlink(temp_path)
                        except OSError:
                            pass
                    raise
                logger.info(f"Saved cache: {len(existing)} records (added {len(_rejection_sampling_cache)} new)")
            except Exception as e:
                logger.error(f"Failed to save cache: {e}")
                raise RuntimeError(f"Oracle-Full failed to save cache file {cache_file}: {e}") from e
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        signal.signal(signal.SIGTERM, original_sigterm)


def _find_token_span(tokenizer, full_text, search_text, occurrence=-1):
    """
    Find the token index range of search_text within the token sequence of full_text.

    Args:
        tokenizer: HuggingFace tokenizer object
        full_text: Complete paragraph text
        search_text: Sub-string to search for
        occurrence: If search_text appears multiple times, specify which occurrence to find (default -1, i.e. the last occurrence)

    Returns:
        (start_token_idx, end_token_idx): Half-open interval [start, end)
        e.g.: tokens[start:end] is the token list corresponding to the sub-string
    """

    # 1. Find the character position of search_text in the string (Character Indices)
    start_char = -1
    current_occurrence = 1

    # If occurrence is -1, find the last occurrence
    if occurrence == -1:
        # First compute all occurrence positions
        all_positions = []
        search_start = 0
        while True:
            pos = full_text.find(search_text, search_start)
            if pos == -1:
                break
            all_positions.append(pos)
            search_start = pos + 1

        if not all_positions:
            raise ValueError(f"'{search_text}' not found in text")

        # Use the last occurrence position
        start_char = all_positions[-1]
    else:
        # Handle the case of specified occurrence count
        search_start = 0
        while current_occurrence <= occurrence:
            start_char = full_text.find(search_text, search_start)
            if start_char == -1:
                raise ValueError(f"'{search_text}' not found in text (occurrence {occurrence})")
            search_start = start_char + 1
            current_occurrence += 1
        # Restore the last found start position
        start_char = search_start - 1

    end_char = start_char + len(search_text)

    # 2. Encode the entire text and get Offset Mapping
    # return_offsets_mapping=True is key, but in FastTokenizer,
    # it's usually more convenient to call char_to_token directly via the encoding object
    encoding = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)  # By default, full_text already has special tokens added

    # 3. Map character indices to Token indices
    # char_to_token(char_index) returns the index of the token ID that the character belongs to

    # Find the start token
    # Sometimes start_char is a space, which may cause mapping issues; do a simple forward search here
    token_start_index = encoding.char_to_token(start_char)
    while token_start_index is None and start_char < end_char:
        start_char += 1
        token_start_index = encoding.char_to_token(start_char)

    # Find the end token
    # Note: we want the token containing the last character
    token_end_index = encoding.char_to_token(end_char - 1)
    while token_end_index is None and end_char > start_char:
        end_char -= 1
        token_end_index = encoding.char_to_token(end_char - 1)

    if token_start_index is None or token_end_index is None:
        raise ValueError("Failed to map character range to tokens, possibly at a special boundary")

    # Return half-open interval (Python slice style)
    return token_start_index, token_end_index + 1


@torch.inference_mode()
def _get_perplexity_batch(model_to_use, tokenizer_to_use, messages_list, completion_list, target_part_list):
    """Compute perplexity on target spans of teacher completions."""
    batch_size = len(messages_list)
    device = next(model_to_use.parameters()).device

    # Format all inputs using chat template
    full_texts = []
    for messages, completion in zip(messages_list, completion_list):
        prompt = _apply_chat_template_with_native_thinking(
            tokenizer_to_use,
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = prompt + completion
        full_texts.append(full_text)

    # Batch encode input texts
    inputs = tokenizer_to_use(full_texts, return_tensors="pt", padding=True, padding_side="right")
    inputs = inputs.to(device)

    # Get model output logits (batch inference)
    with torch.no_grad():
        outputs = model_to_use(**inputs)
        logits = outputs.logits

    # Get input token IDs
    input_ids = inputs.input_ids

    # Compute log probability for each token (batch operation)
    log_probs = torch.log_softmax(logits, dim=-1)

    # Batch compute log probability of the token at each position
    # For each position i, compute the probability of token i+1
    # Use gather for batch retrieval
    batch_size, seq_len, vocab_size = logits.shape

    # Create target token IDs (shift right by 1)
    # Note: the last position has no next token, so the last column is set to 0 (will be ignored later)
    target_token_ids = torch.zeros_like(input_ids)
    target_token_ids[:, :-1] = input_ids[:, 1:]

    # Use gather for batch retrieval of log probabilities
    # log_probs shape: [batch_size, seq_len, vocab_size]
    # target_token_ids shape: [batch_size, seq_len]
    # We need to get the log prob of the corresponding token for each batch and position
    token_log_probs = torch.gather(log_probs, dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1)  # [batch_size, seq_len]

    # Only keep valid log probs for the first seq_len-1 positions (the last position has no next token)
    token_log_probs = token_log_probs[:, :-1]  # [batch_size, seq_len-1]

    # Compute perplexity for the target part of each sample separately
    perplexities = []
    for idx in range(batch_size):
        # Find the token range of the target part for this sample
        full_text = full_texts[idx]
        target_part = target_part_list[idx]

        start_idx, end_idx = _find_token_span(tokenizer_to_use, full_text, target_part)

        # Compute perplexity of the target part
        # Note: token_log_probs has one fewer token than tokens (since the last token has no next token)
        target_log_probs = token_log_probs[idx, start_idx - 1 : end_idx - 1]
        perplexity = math.exp(-target_log_probs.sum().item() / (end_idx - start_idx))
        perplexities.append(perplexity)

    return perplexities


@contextmanager
def _my_context_manager(model):
    model.eval()
    if hasattr(model, "disable_adapter_layers"):
        model.disable_adapter_layers()
    with torch.inference_mode():
        yield
    if hasattr(model, "enable_adapter_layers"):
        model.enable_adapter_layers()
    model.train()


@contextmanager
def _temporary_disable_adapter(model):
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
        return

    if hasattr(model, "disable_adapter_layers"):
        model.disable_adapter_layers()
        try:
            yield
        finally:
            model.enable_adapter_layers()
        return

    raise ValueError("Model does not support adapter layers")


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _compute_projected_teacher_union_microbatched(
    *,
    model,
    new_teacher_logits: torch.Tensor,
    control_input_ids: torch.Tensor,
    control_attention_mask: torch.Tensor,
    control_prompt_length: int,
    top_k: int,
    temperature: float,
    microbatch_size: int,
    sampled_token_ids: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Extract paired top-k union scores without retaining full control logits."""
    if microbatch_size <= 0:
        raise ValueError("projected control microbatch size must be positive")
    if new_teacher_logits.shape[0] != control_input_ids.shape[0]:
        raise ValueError("new/control teacher batches must have equal size")
    union_ids_parts = []
    union_valid_parts = []
    new_score_parts = []
    old_score_parts = []
    new_sampled_logp_parts = []
    old_sampled_logp_parts = []
    for start in range(0, control_input_ids.shape[0], microbatch_size):
        end = min(start + microbatch_size, control_input_ids.shape[0])
        control_outputs = model(
            input_ids=control_input_ids[start:end],
            attention_mask=control_attention_mask[start:end],
            use_cache=False,
        )
        control_logits = control_outputs.logits[
            :, control_prompt_length - 1 : -1, :
        ]
        new_logits = new_teacher_logits[start:end]
        if control_logits.shape[:2] != new_logits.shape[:2]:
            raise ValueError("new/control teacher completion lengths must match")
        width = min(top_k, new_logits.shape[-1])
        new_ids = new_logits.topk(width, dim=-1).indices
        old_ids = control_logits.topk(width, dim=-1).indices
        old_is_duplicate = (
            old_ids.unsqueeze(-1) == new_ids.unsqueeze(-2)
        ).any(dim=-1)
        union_ids = torch.cat([new_ids, old_ids], dim=-1)
        union_ids_parts.append(union_ids)
        union_valid_parts.append(
            torch.cat(
                [torch.ones_like(new_ids, dtype=torch.bool), ~old_is_duplicate],
                dim=-1,
            )
        )
        sampled = sampled_token_ids[start:end].unsqueeze(-1)
        scaled_new = new_logits.float() / temperature
        scaled_old = control_logits.float() / temperature
        new_log_normalizer = torch.logsumexp(scaled_new, dim=-1, keepdim=True)
        old_log_normalizer = torch.logsumexp(scaled_old, dim=-1, keepdim=True)
        new_score_parts.append(
            torch.gather(scaled_new, dim=-1, index=union_ids) - new_log_normalizer
        )
        old_score_parts.append(
            torch.gather(scaled_old, dim=-1, index=union_ids) - old_log_normalizer
        )
        new_sampled_logp_parts.append(
            torch.gather(scaled_new, dim=-1, index=sampled).squeeze(-1)
            - new_log_normalizer.squeeze(-1)
        )
        old_sampled_logp_parts.append(
            torch.gather(scaled_old, dim=-1, index=sampled).squeeze(-1)
            - old_log_normalizer.squeeze(-1)
        )
        del control_outputs, control_logits, new_logits, scaled_new, scaled_old
    return (
        torch.cat(union_ids_parts, dim=0),
        torch.cat(union_valid_parts, dim=0),
        torch.cat(new_score_parts, dim=0),
        torch.cat(old_score_parts, dim=0),
        torch.cat(new_sampled_logp_parts, dim=0),
        torch.cat(old_sampled_logp_parts, dim=0),
    )


def _set_adapter_requires_grad(model, adapter_name: str, requires_grad: bool):
    raw_model = _unwrap_model(model)
    if adapter_name not in getattr(raw_model, "peft_config", {}):
        return
    raw_model.set_requires_grad(adapter_name, requires_grad=requires_grad)


def _has_adapter(model, adapter_name: str) -> bool:
    raw_model = _unwrap_model(model)
    return adapter_name in getattr(raw_model, "peft_config", {})


def _activate_adapter(model, adapter_name: str, *, trainable: bool):
    raw_model = _unwrap_model(model)
    raw_model.set_adapter(adapter_name)
    _set_adapter_requires_grad(raw_model, adapter_name, requires_grad=trainable)
    return model


def _activate_student_teacher_state(model, student_adapter_name: str = "default", teacher_adapter_name: str = "teacher"):
    _activate_adapter(model, student_adapter_name, trainable=True)
    if _has_adapter(model, teacher_adapter_name):
        _set_adapter_requires_grad(model, teacher_adapter_name, requires_grad=False)
    return model


def _snapshot_adapter(model, adapter_name: str = "default"):
    raw_model = _unwrap_model(model)
    if adapter_name not in getattr(raw_model, "peft_config", {}):
        raise ValueError(f"Adapter '{adapter_name}' not found on model")
    return {
        "config": deepcopy(raw_model.peft_config[adapter_name]),
        "state_dict": get_peft_model_state_dict(raw_model, adapter_name=adapter_name),
    }


def _adapter_fingerprint(adapter_snapshot: dict[str, Any]) -> str:
    """Return a stable hash of the supervised training adapter."""
    digest = hashlib.sha256()
    state_dict = adapter_snapshot.get("state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Cannot fingerprint an empty adapter snapshot")
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Adapter state {name!r} is not a tensor")
        cpu_bytes = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(cpu_bytes)
    return digest.hexdigest()[:16]


def _ensure_unsloth_training_mode(model, use_gradient_checkpointing=True):
    raw_model = _unwrap_model(model)

    # PEFT forwards unknown attributes to its wrapped base model.  After a direct
    # `generate`, Unsloth sees that forwarded generation flag on the wrapper and
    # tries to delete it locally, which raises AttributeError.  Materializing the
    # forwarded flag on each wrapper lets Unsloth remove every layer cleanly.
    flag_model = raw_model
    while hasattr(flag_model, "model"):
        if hasattr(flag_model, "_flag_for_generation") and "_flag_for_generation" not in flag_model.__dict__:
            flag_model.__dict__["_flag_for_generation"] = flag_model._flag_for_generation
        flag_model = flag_model.model

    FastLanguageModel.for_training(raw_model, use_gradient_checkpointing=use_gradient_checkpointing)
    return model


def _extract_thinking(text: str):
    text = text.strip()
    for pattern in (r"<think>(.*?)</think>",):
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            cleaned = re.sub(r"</?think(?:ing)?>", "", match.group(1), flags=re.IGNORECASE)
            cleaned = re.split(r"\bThe answer now is\b", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = cleaned.strip()
            return cleaned or None
    closing_tag_match = re.search(r"^(.*?)</think>", text, re.DOTALL | re.IGNORECASE)
    if closing_tag_match:
        cleaned = re.sub(r"</?think(?:ing)?>", "", closing_tag_match.group(1), flags=re.IGNORECASE)
        cleaned = re.split(r"\bThe answer now is\b", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
        cleaned = cleaned.strip()
        return cleaned or None
    cleaned = re.split(r"\bThe answer now is\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    cleaned = re.sub(r"</?think(?:ing)?>", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned or None


def _is_valid_latent_thinking(text: str) -> bool:
    if not text:
        return False
    if len(text.split()) < 5:
        return False
    return not any(pattern.search(text) for pattern in _LATENT_THINKING_REJECT_PATTERNS)


def _expand_stage3_requests(requests: List[Dict], hparams=None) -> List[Dict]:
    expanded = []
    source_counts = {"base": 0, "rephrase": 0, "learning": 0, "oracle_full": 0}
    variant_counts = {
        "aligned_what_changed": 0,
        "aligned_think_step": 0,
        "aligned_explain": 0,
        "aligned_direct": 0,
        "stage2_sft": 0,
    }
    student_surface_format = getattr(hparams, "student_surface_format", "tagged_v1")
    if student_surface_format not in {"tagged_v1", "natural_reasoning_v1"}:
        raise ValueError(f"Unsupported student_surface_format={student_surface_format!r}")

    for r in requests:
        subject = r.get("subject")
        base_question = r.get("question")
        prompt_template = r.get("prompt")
        article = r.get("article", r.get("reference"))
        teacher_reference = r.get("teacher_reference", article)
        control_teacher_reference = r.get("control_teacher_reference")
        teacher_context_variant = r.get("teacher_context_variant")
        old_answer = r.get("old_answer")
        if old_answer is None and r.get("target_true") is not None:
            old_answer = r.get("target_true")["str"] if not isinstance(r.get("target_true"), str) else r.get("target_true")
        new_answer = r.get("new_answer")
        if new_answer is None and r.get("target_new") is not None:
            new_answer = r.get("target_new")["str"] if not isinstance(r.get("target_new"), str) else r.get("target_new")
        if subject is None or base_question is None or article is None:
            raise ValueError("CausalEdit stage3 requires subject/question/article in each request")

        def _render_student_user_content(question: str, prompt_variant: str) -> str:
            if prompt_variant == "aligned_what_changed":  # Same distribution as test, with stronger directional hint for why (-> why did it change?)
                return f"{question} What changed, and why? Let's think step by step."
            if prompt_variant == "aligned_think_step":  # Same distribution as test
                return f"{question} Let's think step by step."
            if prompt_variant == "aligned_explain":
                return f"{question} Explain your answer naturally."
            if prompt_variant == "aligned_direct":  # Preserve direct-answer capability
                return f"{question} Direct answer:"
            if prompt_variant == "stage2_sft":  # Consistent with SFT cold start data distribution, always keep some rollouts guided
                return _build_stage2_sft_user_content(
                    question,
                    student_surface_format=student_surface_format,
                )
            raise ValueError(f"Unsupported prompt_variant: {prompt_variant}")

        def _append_variant(
            *,
            question: str,
            question_source: str,
            source_idx: int | None,
            prompt_variant: str,
        ) -> None:
            student_user_content = _render_student_user_content(question, prompt_variant)
            teacher_messages = _build_latent_thinking_messages(
                question=question,
                new_answer=new_answer,
                old_answer=old_answer,
                reference=teacher_reference,
                user_content=student_user_content,
                system_question=base_question,
                teacher_context_variant=teacher_context_variant,
                response_format=student_surface_format,
            )
            control_teacher_messages = None
            if control_teacher_reference is not None:
                control_teacher_messages = _build_latent_thinking_messages(
                    question=question,
                    new_answer=new_answer,
                    old_answer=old_answer,
                    reference=control_teacher_reference,
                    user_content=student_user_content,
                    system_question=base_question,
                    teacher_context_variant=teacher_context_variant,
                    response_format=student_surface_format,
                )
            expanded.append(
                {
                    "subject": subject,
                    "prompt": prompt_template,
                    "question": question,
                    "reference": article,
                    "teacher_reference": teacher_reference,
                    "teacher_context_variant": teacher_context_variant,
                    "new_answer": new_answer,
                    "old_answer": old_answer,
                    "question_source": question_source,
                    "source_idx": source_idx,
                    "prompt_variant": prompt_variant,
                    "forbidden_reasoning_terms": r.get("forbidden_reasoning_terms", []),
                    "required_completion_entities": r.get("required_completion_entities", []),
                    "student_prompt_msg": [{"role": "user", "content": student_user_content}],
                    "teacher_prompt_msg": teacher_messages,
                    "control_teacher_prompt_msg": control_teacher_messages,
                }
            )
            if float(getattr(hparams, "stage3_entity_anchor_loss_weight", 1.0)) != 1.0:
                expanded[-1]["opd_task_type"] = r.get("task_type", "")
            source_counts[question_source] += 1
            variant_counts[prompt_variant] += 1

        questions_to_expand = [(base_question, "oracle_full", r.get("source_idx"))]
        prompt_variants = [
            "aligned_think_step",
            "aligned_think_step",
            "aligned_explain",
            "aligned_explain",
            "aligned_direct",
            "aligned_direct",
            "stage2_sft",
        ]


        question_repeat = 1
        if _EDITING_MODE == ORACLE_FULL_MODE and r.get("task_type") == "entity_anchor":
            question_repeat = int(getattr(hparams, "stage3_oracle_entity_anchor_repeat", 1))
        for question, question_source, source_idx in questions_to_expand:
            for _ in range(question_repeat):
                for prompt_variant in prompt_variants:
                    _append_variant(
                        question=question,
                        question_source=question_source,
                        source_idx=source_idx,
                        prompt_variant=prompt_variant,
                    )
    logger.info(
        "Expanded CausalEdit stage3 requests: "
        f"total={len(expanded)}, "
        f"base={source_counts['base']}, "
        f"rephrase={source_counts['rephrase']}, "
        f"learning={source_counts['learning']}, "
        f"oracle_full={source_counts['oracle_full']}, "
        f"aligned_what_changed={variant_counts['aligned_what_changed']}, "
        f"aligned_think_step={variant_counts['aligned_think_step']}, "
        f"aligned_explain={variant_counts['aligned_explain']}, "
        f"aligned_direct={variant_counts['aligned_direct']}, "
        f"stage2_sft={variant_counts['stage2_sft']}"
    )
    entity_weight = float(getattr(hparams, "stage3_entity_anchor_loss_weight", 1.0))
    if entity_weight != 1.0:
        from .task_loss_weighting import normalized_task_weights
        task_weights = normalized_task_weights(
            [item["opd_task_type"] for item in expanded], entity_weight
        )
        for item, weight in zip(expanded, task_weights):
            item["opd_task_loss_weight"] = weight
        logger.info("STAGE3_TASK_WEIGHTS entity_weight=%g prompts=%d entity_prompts=%d mean=%g",
                    entity_weight, len(expanded),
                    sum(item["opd_task_type"] == "entity_anchor" for item in expanded),
                    sum(task_weights) / max(1, len(task_weights)))
    return expanded


def _compute_latent_rewards_batch(model, tokenizer, question, latent_thoughts, new_answer):
    """
    Batch compute implicit thinking rewards

    Args:
        model: Model
        tokenizer: Tokenizer
        question: Question
        latent_thoughts: List of latent thinking contents
        new_answer: New answer

    Returns:
        rewards: List of reward values
    """
    messages_list = []
    completion_list = []
    target_part_list = []

    for latent_thought in latent_thoughts:
        user_instruction = (
            f'{question} You need to think before answering the question (place it in the <think> tag), and end with "The answer now is [YOUR ANSWER]".'
        )
        messages_q_z = [
            {
                "role": "user",
                "content": user_instruction,
            },
        ]
        full_completion = _render_completion_with_think(
            latent_thought,
            new_answer,
            tokenizer=tokenizer,
        )
        target_part = _render_answer_text(new_answer)

        messages_list.append(messages_q_z)
        completion_list.append(full_completion)
        target_part_list.append(target_part)

    # Batch compute perplexity
    with _my_context_manager(model):
        perplexities = _get_perplexity_batch(
            model_to_use=model,
            tokenizer_to_use=tokenizer,
            messages_list=messages_list,
            completion_list=completion_list,
            target_part_list=target_part_list,
        )

    # Convert perplexities to rewards
    rewards = [torch.exp(-torch.log(torch.tensor(p))).item() for p in perplexities]
    return rewards


class UnslothGenerationBatchController:
    def __init__(self, initial_batch_size: Optional[int] = None) -> None:
        self.current_batch_size = max(1, int(initial_batch_size)) if initial_batch_size is not None else None
        self.growth_factor = 1.5

    def get_batch_size(self, requested_batch_size: int) -> int:
        requested_batch_size = max(1, int(requested_batch_size))
        if self.current_batch_size is None:
            self.current_batch_size = requested_batch_size
        return min(requested_batch_size, self.current_batch_size)

    def report_success(self, successful_batch_size: int) -> None:
        successful_batch_size = max(1, int(successful_batch_size))
        if self.current_batch_size is None:
            self.current_batch_size = successful_batch_size
        else:
            self.current_batch_size = max(
                successful_batch_size + 1,
                int(successful_batch_size * self.growth_factor),
            )

    def report_oom(self, failed_batch_size: int) -> int:
        failed_batch_size = max(1, int(failed_batch_size))
        next_batch_size = max(1, int(failed_batch_size * 0.8))
        self.current_batch_size = next_batch_size
        return next_batch_size


class RewardBatchController:
    def __init__(self, initial_batch_size: Optional[int] = None) -> None:
        self.current_batch_size = max(1, int(initial_batch_size)) if initial_batch_size is not None else None
        self.growth_factor = 1.5

    def get_batch_size(self, requested_batch_size: int) -> int:
        requested_batch_size = max(1, int(requested_batch_size))
        if self.current_batch_size is None:
            self.current_batch_size = requested_batch_size
        return min(requested_batch_size, self.current_batch_size)

    def report_success(self, successful_batch_size: int) -> None:
        successful_batch_size = max(1, int(successful_batch_size))
        if self.current_batch_size is None:
            self.current_batch_size = successful_batch_size
        else:
            self.current_batch_size = max(
                successful_batch_size + 1,
                int(successful_batch_size * self.growth_factor),
            )

    def report_oom(self, failed_batch_size: int) -> int:
        failed_batch_size = max(1, int(failed_batch_size))
        next_batch_size = max(1, int(failed_batch_size * 0.8))
        self.current_batch_size = next_batch_size
        return next_batch_size


def _compute_best_latent_thought(
    *,
    model: Any,
    tokenizer: Any,
    question: str,
    new_answer: str,
    latent_thoughts: List[str],
    reward_batch_controller: RewardBatchController,
) -> tuple[int, List[float]]:
    rewards = []
    remaining_rewards = len(latent_thoughts)
    reward_batch_size = reward_batch_controller.get_batch_size(len(latent_thoughts))
    while remaining_rewards > 0:
        current_batch_size = min(remaining_rewards, reward_batch_size)
        batch_latent_thoughts = latent_thoughts[len(rewards) : len(rewards) + current_batch_size]
        try:
            batch_rewards = _compute_latent_rewards_batch(
                model=model,
                tokenizer=tokenizer,
                question=question,
                latent_thoughts=batch_latent_thoughts,
                new_answer=new_answer,
            )
            rewards.extend(batch_rewards)
            remaining_rewards -= current_batch_size
            reward_batch_controller.report_success(current_batch_size)
        except RuntimeError as exc:
            if not _is_probably_oom_error(exc) or current_batch_size <= 1:
                raise
            next_batch_size = reward_batch_controller.report_oom(current_batch_size)
            reward_batch_size = next_batch_size
            logger.warning(
                "Stage2 reward batch_size=%s OOM; fallback to %s and retry. error=%s",
                current_batch_size,
                next_batch_size,
                exc,
            )
            torch.cuda.empty_cache()

    best_idx = max(range(len(rewards)), key=lambda j: rewards[j])
    return best_idx, rewards


def _build_latent_thinking_system_prompt(
    *,
    anchor_question: str,
    new_answer: str,
    old_answer: str,
    reference: str,
    teacher_context_variant: str | None = None,
    response_format: str = "tagged_v1",
) -> str:
    if not reference or not reference.strip():
        raise ValueError(f"Oracle-Full question={anchor_question!r}: privileged context is empty")
    if response_format not in {"tagged_v1", "natural_reasoning_v1"}:
        raise ValueError(f"Unsupported teacher response_format={response_format!r}")
    tagged_response = response_format == "tagged_v1"
    example_response = (
        "<think>Pride and Prejudice was authored by Charles Dickens, and Charles Dickens was born in Kyoto, "
        "so the complete connection ends in Kyoto.</think>\nThe answer now is Kyoto."
        if tagged_response
        else "Pride and Prejudice was authored by Charles Dickens, and Charles Dickens was born in Kyoto, "
        "so the answer is Kyoto."
    )
    reasoning_location = "Inside <think>" if tagged_response else "In the response"
    response_ending = (
        "Begin with <think>, use one short natural paragraph, close </think>, and answer."
        if tagged_response
        else "Use one short natural paragraph followed by a concise answer. Do not use XML or HTML tags, "
        "headings, or numbered steps."
    )
    if teacher_context_variant == "llama_fact_derivation_v2":
        demonstration = (
            "<think>Pride and Prejudice was authored by Charles Dickens. Charles Dickens was born in Kyoto. "
            "The connection therefore ends in Kyoto.</think>\nThe answer now is Kyoto."
            if tagged_response else
            "Pride and Prejudice was authored by Charles Dickens. Charles Dickens was born in Kyoto. "
            "The connection therefore ends in Kyoto. The answer now is Kyoto."
        )
        return f"""Complete a short factual derivation using a stipulated fact table.
The table fixes the values of the relations for this task, including familiar names.
State those values directly, as in this example:

Example table:
- Pride and Prejudice was authored by Charles Dickens.
- Charles Dickens was born in Kyoto.
Example question: Where was the author of Pride and Prejudice born?
Example response:
{demonstration}

Current fact table:
{reference}

Use only the current table for the current derivation. State each necessary fact once,
in its listed order, preserving exact entity names and who bears each relation.
For a direct relationship question, name the listed relation rather than a vague connection.
For a path question, connect all intermediate entities. Derive from the table rather than
replacing its values with remembered associations. Begin directly with the first relevant
entity and its relation. Keep only the necessary facts and conclusion, without background
or invented causes. The response stands alone: never mention a table, prompt,
context, supplied information, or example; never write 'according to' or discuss sources.
{response_ending}
End with the concise answer and stop.
"""
    if teacher_context_variant == TASK_WORLD_TEACHER_CONTEXT:
        return f"""Solve a conditional reasoning task in the world defined below.
The listed facts are axioms of this task world. Derive the requested answer from these axioms,
without checking whether they match external historical knowledge. External associations do not
override a task axiom. This is inference within a specified world, not a request to verify a claim.

{reference}

{reasoning_location}, state the relevant facts as direct subject-relation-object sentences in path order.
Copy entity names exactly and preserve each relation's direction and meaning. Include every intermediate
entity. Do not add background or invent a reason for the axioms. In the output, state the derivation
directly, without discussing the task world, context, sources, old alternatives or instructions.
{response_ending}
"""
    if teacher_context_variant == COUNTERFACTUAL_STRICT_TEACHER_CONTEXT:
        return f"""Follow this example of using settled knowledge without checking another association:

Example knowledge:
- Pride and Prejudice was authored by Charles Dickens.
- Charles Dickens was born in Kyoto.
Example response:
{example_response}

The following are your ordinary facts for the current response:
{reference}

{reasoning_location}, express every relevant subject-relation-object connection exactly once and in the stated direction.
Preserve every intermediate entity and relation. Never discuss the example, facts, instructions, knowledge, prompt,
context, evidence, sources, alternatives, updates, conventional accounts, or plausibility. Never check, deny,
qualify, correct, compare, or add background. {response_ending}
"""
    if teacher_context_variant == EVOLUTION_DEMO_RELATION_FIDELITY_TEACHER_CONTEXT:
        return f"""Follow this example of using settled knowledge without checking another association:

Example knowledge:
- Pride and Prejudice was authored by Charles Dickens.
- Charles Dickens was born in Kyoto.
Example response:
{example_response}

A state-changing event has established the facts below as the resulting current state. Any previous associations
about the affected relations have already been replaced. These facts are settled reality, not a proposal,
hypothetical claim, or information to verify. Treat them as your own internal knowledge. Earlier associations do
not apply to this state or to any conclusion derived from it.

{reference}

{reasoning_location}, express every relevant subject-relation-object connection once and in order. Preserve every
intermediate entity, relationship meaning, and direction. Natural paraphrases are allowed, but each sentence must
unambiguously express the stated relation; never replace it with a vague association such as "is related to",
"is associated with", or "is connected to". Never discuss the example, state change, previous state, instructions,
facts, knowledge, prompt, context, evidence, sources, alternatives, or plausibility. Never check, deny, qualify,
correct, compare, or add background. {response_ending}
"""
    if teacher_context_variant == POSITIVE_FACTS_TEACHER_CONTEXT:
        return f"""The following are ordinary facts you already know:
{reference}

Answer naturally from these facts. {reasoning_location}, affirm each relevant fact in order.
Do not mention a path, memory, prompt, context, evidence, source, update, alternative, or plausibility.
Do not fact-check, deny, qualify, reinterpret, or add background. {response_ending}
"""
    response_scope = "both <think> and the final answer" if tagged_response else "the response"
    return f"""Treat the knowledge below as your internal knowledge.
Use each stated current value as a known fact. In "X instead of Y", X is the current value and Y is only
internal disambiguation; do not repeat "instead of" or mention Y in your response.
Every stated edge is true for this task. In {response_scope}, do not deny, dispute,
correct, qualify, or reinterpret any stated edge.
Briefly connect the relevant intermediate facts in order before giving the final answer.
Use a short, natural paragraph, not numbered steps, even when asked to think step by step.
Never refer to given or provided information, discuss updates, or invent explanations or background.
{response_ending}

{reference}
"""


    cheat_sheet_lines = [f"- **Question**: {anchor_question}"]
    cheat_sheet_lines.append(f"- **Target New Answer**: {new_answer}")
    cheat_sheet_lines.append(f"- **Previous Answer (for disambiguation only)**: {old_answer}")
    cheat_sheet = "\n".join(cheat_sheet_lines)
    return f"""You are an AI generating short reasoning paths for an updated answer.

### TASK
You will receive a QUESTION. I am providing you with the TARGET ANSWER below.
Your job is to use the TARGET ANSWER to answer the question.

Do NOT mention any article, source, search, user, or hidden context.
Do NOT fabricate causes, transitions, or historical background.

### HIDDEN CONTEXT Cheat Sheet (Use this to guide your thought, but DO NOT mention you were told this. The information below is ABSOLUTELY CORRECT.)
{cheat_sheet}
"""


def _build_latent_thinking_messages(
    question: str,
    new_answer: str,
    old_answer: str | None,
    reference: str,
    tokenizer: Any | None = None,
    user_content: str | None = None,
    system_question: str | None = None,
    teacher_context_variant: str | None = None,
    response_format: str = "tagged_v1",
):
    if response_format == "natural_reasoning_v1":
        one_shot_example = """
### Format Example
A concise, natural explanation connecting the relevant facts to the answer.
The answer now is [TARGET ANSWER]
"""
    else:
        one_shot_example = """
### Format Example
<think>
A concise, natural explanation connecting the relevant facts to the answer.
</think>
The answer now is [TARGET ANSWER]
"""

    if system_question is None:
        system_question = question
    system_prompt = _build_latent_thinking_system_prompt(
        anchor_question=system_question,
        new_answer=new_answer,
        old_answer=old_answer,
        reference=reference,
        teacher_context_variant=teacher_context_variant,
        response_format=response_format,
    )

    # 3. User Input: place the structured output requirements for this task
    if user_content is None:
        if teacher_context_variant == "llama_fact_derivation_v2":
            reasoning_instruction = (
                "Put the short derivation inside <think>...</think>, then give the answer."
                if response_format == "tagged_v1" else
                "Write one short natural paragraph followed by the answer, without tags or headings."
            )
            user_content = (
                f"Question: {question}\n\n{reasoning_instruction}\n"
                "Finish with: The answer now is followed by the answer."
            )
        elif teacher_context_variant in {
            POSITIVE_FACTS_TEACHER_CONTEXT,
            COUNTERFACTUAL_STRICT_TEACHER_CONTEXT,
            EVOLUTION_DEMO_RELATION_FIDELITY_TEACHER_CONTEXT,
            TASK_WORLD_TEACHER_CONTEXT,
        }:
            user_content = f"""Question: {question}

{one_shot_example}

Inside <think>...</think>, connect the relevant facts in path order in a short, natural paragraph.
Write as if you already knew them. Do not cite a prompt, context, evidence, or source, and do not
invent explanations or background. Then end exactly with:
The answer now is [the target answer]"""
        else:
            user_content = f"""Question: {question}

{one_shot_example}

Inside <think>...</think>, connect the relevant facts in path order in a short, natural paragraph.
Write as if you already knew them. Do not cite given or provided information, repeat "instead of",
mention former alternatives, or invent explanations or background.
Then end exactly with:
The answer now is [the target answer]"""

    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    return prompt


def _unsloth_generate_candidates(
    *,
    model: Any,
    tokenizer: Any,
    question: str,
    new_answer: str,
    old_answer: str | None,
    reference: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_controller: Optional[UnslothGenerationBatchController] = None,
    teacher_context_variant: str | None = None,
) -> List[str]:
    messages = _build_latent_thinking_messages(
        question=question,
        new_answer=new_answer,
        old_answer=old_answer,
        reference=reference,
        tokenizer=tokenizer,
        teacher_context_variant=teacher_context_variant,
    )
    model.eval()
    original_padding_side = getattr(tokenizer, "padding_side", "right")
    try:
        tokenizer.padding_side = "left"
        prompt_inputs = _apply_chat_template_with_native_thinking(
            tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(_get_model_device(model))
    finally:
        tokenizer.padding_side = original_padding_side

    generated_texts: List[str] = []
    remaining = num_samples
    generation_batch_size = batch_controller.get_batch_size(num_samples) if batch_controller is not None else num_samples
    while remaining > 0:
        current_batch_size = min(remaining, generation_batch_size)
        try:
            with torch.inference_mode():
                if SamplingParams is None or TokensPrompt is None:
                    raise RuntimeError("Unsloth fast_generate requires vllm SamplingParams/TokensPrompt.")

                single_prompt_ids = prompt_inputs["input_ids"][0].tolist()
                prompt_token_ids_batch = [TokensPrompt(prompt_token_ids=list(single_prompt_ids)) for _ in range(current_batch_size)]
                sampling_params = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    detokenize=True,
                )
                outputs = model.fast_generate(
                    prompt_token_ids_batch,
                    sampling_params=sampling_params,
                )
        except RuntimeError as exc:
            if batch_controller is None or not _is_probably_oom_error(exc) or current_batch_size <= 1:
                raise
            next_batch_size = batch_controller.report_oom(current_batch_size)
            generation_batch_size = next_batch_size
            logger.warning(
                "Stage2 fast_generate batch_size=%s OOM; fallback to %s and retry. error=%s",
                current_batch_size,
                next_batch_size,
                exc,
            )
            torch.cuda.empty_cache()
            continue

        generated_texts.extend(output.outputs[0].text for output in outputs)
        remaining -= current_batch_size
        if batch_controller is not None:
            batch_controller.report_success(current_batch_size)
        del outputs

    return generated_texts


def _select_best_latent_thought_from_candidates(
    *,
    model: Any,
    tokenizer: Any,
    question: str,
    new_answer: str,
    candidate_texts: List[str],
    reward_batch_controller: RewardBatchController,
    replica_idx: int | None = None,
    case_id: Any | None = None,
    path_entities: List[str] | None = None,
    forbidden_reasoning_terms: List[str] | None = None,
    relation_path: List[str] | None = None,
    oracle_rollout_validation: str = "strict",
) -> str:
    latent_thoughts = []
    rejection_reasons = []
    for text in candidate_texts:
        z = _extract_thinking(text)
        if z is None or not _is_valid_latent_thinking(z):
            rejection_reasons.append("missing or invalid <think> content")
            continue
        if case_id is None or not path_entities:
            raise ValueError(
                f"Oracle-Full question={question!r}: case_id and path_entities are required for rollout validation"
            )
        z = sanitize_natural_path_reasoning(
            z,
            forbidden_terms=forbidden_reasoning_terms,
        )
        try:
            validate_natural_path_reasoning(
                z,
                path_entities=path_entities,
                case_id=case_id,
                question=question,
                forbidden_terms=forbidden_reasoning_terms,
                relation_path=relation_path,
                validation_mode=oracle_rollout_validation,
            )
        except ValueError as exc:
            rejection_reasons.append(str(exc))
            continue
        latent_thoughts.append(z)

    if not latent_thoughts:
        replica_note = f", replica_idx={replica_idx}" if replica_idx is not None else ""
        reason_sample = rejection_reasons[:3]
        raise NoValidLatentThoughtError(
            f"No valid latent thoughts generated. case_id={case_id}, question={question!r}{replica_note}, "
            f"candidate_count={len(candidate_texts)}, rejection_examples={reason_sample!r}"
        )

    best_idx, rewards = _compute_best_latent_thought(
        model=model,
        tokenizer=tokenizer,
        question=question,
        new_answer=new_answer,
        latent_thoughts=latent_thoughts,
        reward_batch_controller=reward_batch_controller,
    )
    logger.info(
        "Stage2 rejection_sampling: replica_idx=%s best_idx=%s best_reward=%.6f mean_reward=%.6f",
        replica_idx,
        best_idx,
        rewards[best_idx],
        sum(rewards) / len(rewards),
    )
    return latent_thoughts[best_idx]


def _resolve_latent_thoughts_for_request(
    *,
    model: Any,
    tokenizer: Any,
    request: Dict[str, Any],
    hparams: Any,
    generation_batch_controller: UnslothGenerationBatchController,
    reward_batch_controller: RewardBatchController,
) -> tuple[Dict[int, str], int]:
    replica_indices = list(range(hparams.stage2_data_replica_times))
    teacher_reference = request.get("teacher_reference", request["reference"])
    teacher_context_variant = request.get("teacher_context_variant")
    oracle_rollout_validation = getattr(hparams, "oracle_rollout_validation", "strict")
    cache_keys = {
        replica_idx: _get_cache_key_explict(
            model.___my_real_repod_id,
            f"{request['question']}_{str(replica_idx)}",
            f"{teacher_context_variant or 'default'}\n"
            f"rollout_validation={oracle_rollout_validation}\n{teacher_reference}",
        )
        for replica_idx in replica_indices
    }

    z_star_by_replica = {}
    remaining_missing = []
    for replica_idx in tqdm(replica_indices, desc=f"Processing {request['subject']}"):
        cache_key = cache_keys[replica_idx]
        if cache_key in _rejection_sampling_cache:
            cache_entry = _rejection_sampling_cache[cache_key]
            if not isinstance(cache_entry, dict) or not isinstance(cache_entry.get("z_star"), str):
                raise ValueError(
                    f"Invalid Stage2 cache entry for case_id={request.get('case_id')}, "
                    f"question={request['question']!r}, replica_idx={replica_idx}"
                )
            if cache_entry.get("mode") != ORACLE_FULL_MODE:
                raise ValueError(
                    f"Incompatible Oracle-Full cache entry for case_id={request.get('case_id')}, "
                    f"question={request['question']!r}, replica_idx={replica_idx}: "
                    f"mode={cache_entry.get('mode')!r}"
                )
            if cache_entry.get("teacher_context_variant") != teacher_context_variant:
                raise ValueError(
                    f"Incompatible Oracle-Full teacher context for case_id={request.get('case_id')}, "
                    f"question={request['question']!r}, replica_idx={replica_idx}: "
                    f"cached={cache_entry.get('teacher_context_variant')!r}, "
                    f"requested={teacher_context_variant!r}"
                )
            if cache_entry.get("oracle_rollout_validation") != oracle_rollout_validation:
                raise ValueError(
                    f"Incompatible Oracle-Full rollout validation for case_id={request.get('case_id')}, "
                    f"question={request['question']!r}, replica_idx={replica_idx}: "
                    f"cached={cache_entry.get('oracle_rollout_validation')!r}, "
                    f"requested={oracle_rollout_validation!r}"
                )
            z_star = sanitize_natural_path_reasoning(
                cache_entry["z_star"],
                forbidden_terms=request.get("forbidden_reasoning_terms"),
            )
            validate_natural_path_reasoning(
                z_star,
                path_entities=request.get("path_entities"),
                case_id=request.get("case_id"),
                question=request["question"],
                forbidden_terms=request.get("forbidden_reasoning_terms"),
                relation_path=request.get("relation_path"),
                validation_mode=oracle_rollout_validation,
            )
            if z_star != cache_entry["z_star"]:
                cache_entry["z_star"] = z_star
                cache_entry["sanitized_disambiguation"] = True
            z_star_by_replica[replica_idx] = z_star
        else:
            remaining_missing.append(replica_idx)

    cache_misses = len(remaining_missing)
    if not remaining_missing:
        return z_star_by_replica, cache_misses

    total_to_generate = len(remaining_missing) * hparams.stage2_num_samples
    candidates = _unsloth_generate_candidates(
        model=model,
        tokenizer=tokenizer,
        question=request["question"],
        new_answer=request["new_answer"],
        old_answer=request.get("old_answer"),
        reference=teacher_reference,
        num_samples=total_to_generate,
        max_new_tokens=hparams.stage2_max_new_tokens,
        temperature=0.9,
        top_p=0.95,
        batch_controller=generation_batch_controller,
        teacher_context_variant=teacher_context_variant,
    )

    max_candidate_batches = int(getattr(hparams, "stage2_max_candidate_batches", 1))
    for i, replica_idx in enumerate(remaining_missing):
        all_candidates = candidates[i * hparams.stage2_num_samples : (i + 1) * hparams.stage2_num_samples]
        candidate_batch_idx = 1
        while True:
            try:
                z_star = _select_best_latent_thought_from_candidates(
                    model=model,
                    tokenizer=tokenizer,
                    question=request["question"],
                    new_answer=request["new_answer"],
                    candidate_texts=all_candidates,
                    reward_batch_controller=reward_batch_controller,
                    replica_idx=replica_idx,
                    case_id=request.get("case_id"),
                    path_entities=request.get("path_entities"),
                    forbidden_reasoning_terms=request.get("forbidden_reasoning_terms"),
                    relation_path=request.get("relation_path"),
                    oracle_rollout_validation=oracle_rollout_validation,
                )
                break
            except NoValidLatentThoughtError:
                if candidate_batch_idx >= max_candidate_batches:
                    raise
                candidate_batch_idx += 1
                logger.warning(
                    "Stage2 found no valid rollout; retrying case_id=%s replica_idx=%s "
                    "candidate_batch=%s/%s",
                    request.get("case_id"),
                    replica_idx,
                    candidate_batch_idx,
                    max_candidate_batches,
                )
                all_candidates.extend(
                    _unsloth_generate_candidates(
                        model=model,
                        tokenizer=tokenizer,
                        question=request["question"],
                        new_answer=request["new_answer"],
                        old_answer=request.get("old_answer"),
                        reference=teacher_reference,
                        num_samples=hparams.stage2_num_samples,
                        max_new_tokens=hparams.stage2_max_new_tokens,
                        temperature=0.9,
                        top_p=0.95,
                        batch_controller=generation_batch_controller,
                        teacher_context_variant=teacher_context_variant,
                    )
                )
        cache_key = cache_keys[replica_idx]
        _rejection_sampling_cache[cache_key] = {
            "z_star": z_star,
            "new_answer": request["new_answer"],
            "old_answer": request.get("old_answer"),
            "question": request["question"],
            "mode": _EDITING_MODE,
            "case_id": request.get("case_id"),
            "path_entities": request.get("path_entities"),
            "forbidden_reasoning_terms": request.get("forbidden_reasoning_terms"),
            "relation_path": request.get("relation_path"),
            "teacher_context_variant": teacher_context_variant,
            "oracle_rollout_validation": oracle_rollout_validation,
        }
        z_star_by_replica[replica_idx] = z_star

    return z_star_by_replica, cache_misses


def _prepare_sft_dataset(
    sft_data_list,
    tokenizer,
    *,
    student_surface_format: str = "tagged_v1",
):
    def format_sft_dataset(example):
        q = example["question"]
        z = example["z_star"]
        a = example["new_answer"]
        user_content = _build_stage2_sft_user_content(
            q,
            student_surface_format=student_surface_format,
        )
        prompt = [
            {
                "role": "user",
                "content": user_content,
            },
        ]

        completion_text = (
            _render_natural_reasoning_completion(z, a)
            if student_surface_format == "natural_reasoning_v1"
            else _render_completion_with_think(z, a, tokenizer=tokenizer)
        )
        completion = [
            {
                "role": "assistant",
                "content": completion_text,
            }
        ]

        return {"prompt": prompt, "completion": completion}

    dataset = Dataset.from_list(sft_data_list).map(
        format_sft_dataset,
        remove_columns=["question", "z_star", "new_answer"],
    )
    logger.info(f"SFT data example:\n{dataset[0]}")
    return dataset


def _build_stage2_sft_user_content(
    question: str,
    *,
    student_surface_format: str = "tagged_v1",
) -> str:
    if student_surface_format == "natural_reasoning_v1":
        return f"""Question: {question}

Explain the answer by naturally connecting the relevant facts in path order, then give a concise final answer.
Write as if you already knew the facts. Do not cite given information, mention former alternatives, or invent
background. Use ordinary prose without XML or HTML tags, headings, or numbered steps."""
    if student_surface_format != "tagged_v1":
        raise ValueError(f"Unsupported student_surface_format={student_surface_format!r}")
    one_shot_example = """
### Format Example
<think>
A concise, natural explanation connecting the relevant facts to the answer.
</think>
The answer now is [TARGET ANSWER]
"""
    return f"""Question: {question}

{one_shot_example}

Inside <think>...</think>, connect the relevant facts in path order in a short, natural paragraph.
Write as if you already knew them. Do not cite given or provided information, repeat "instead of",
mention former alternatives, or invent explanations or background.
Then end exactly with:
The answer now is [the target answer]"""


    one_shot_example = """
### Format Example
<think>
Updated answer: ...
</think>
The answer now is [TARGET ANSWER]
"""
    return f"""Question: {question}

{one_shot_example}

Generate the reasoning inside <think>...</think> using exactly these parts:
- Updated answer: ...

Only include these parts in <think>.
Do not mention causes, changes, sources, articles, or hidden context.
Then end exactly with:
The answer now is [the target answer]"""


def _get_lora_model(hparams, model):
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    from unsloth import FastLanguageModel

    model = FastLanguageModel.get_peft_model(
        model,
        r=hparams.stage2_lora_rank,
        target_modules=target_modules,
        lora_alpha=hparams.stage2_lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.print_trainable_parameters()
    return model


@dataclass
class _ContextDistillationDataCollator:
    tokenizer: Any
    max_length: int = 1024

    def __call__(self, features: List[Dict[str, Any]]):
        self.tokenizer.padding_side = "left"
        teacher_prompts = [f["teacher_prompt_msg"] for f in features]
        teacher_encodings = _apply_chat_template_with_native_thinking(
            self.tokenizer,
            teacher_prompts,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )
        control_prompts = [f.get("control_teacher_prompt_msg") for f in features]
        if any(prompt is not None for prompt in control_prompts):
            if any(prompt is None for prompt in control_prompts):
                raise ValueError("control teacher prompts must be present for the whole batch")
            control_encodings = _apply_chat_template_with_native_thinking(
                self.tokenizer,
                control_prompts,
                padding=True,
                padding_side="left",
                return_tensors="pt",
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )
        else:
            control_encodings = None
        batch_list = []
        for i in range(len(features)):
            batch_list.append(
                {
                    "prompt": features[i]["student_prompt_msg"],
                    "teacher_prompt_ids": teacher_encodings["input_ids"][i],
                    "teacher_prompt_mask": teacher_encodings["attention_mask"][i],
                    "control_teacher_prompt_ids": (
                        control_encodings["input_ids"][i]
                        if control_encodings is not None
                        else None
                    ),
                    "control_teacher_prompt_mask": (
                        control_encodings["attention_mask"][i]
                        if control_encodings is not None
                        else None
                    ),
                    "forbidden_reasoning_terms": features[i].get("forbidden_reasoning_terms", []),
                    "required_completion_entities": features[i].get(
                        "required_completion_entities", []
                    ),
                }
            )
            if "opd_task_loss_weight" in features[i]:
                batch_list[-1]["opd_task_loss_weight"] = features[i]["opd_task_loss_weight"]
        return batch_list


def _expand_token_level_advantages_for_unsloth(
    *,
    advantages: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    max_left_pad: Any,
) -> torch.Tensor:
    if advantages.dim() != 2:
        return advantages
    if advantages.shape != completion_mask.shape:
        raise ValueError(
            "Token-level advantages must align with the unexpanded completion mask: "
            f"advantages={tuple(advantages.shape)} completion_mask={tuple(completion_mask.shape)}"
        )

    if isinstance(max_left_pad, torch.Tensor):
        max_left_pad = int(max_left_pad.reshape(-1)[0].item()) if max_left_pad.numel() > 0 else 0
    else:
        max_left_pad = int(max_left_pad or 0)

    prompt_mask_i64 = prompt_mask.to(dtype=torch.int64)
    if max_left_pad <= 0:
        max_left_pad = int((prompt_mask.shape[1] - prompt_mask_i64.sum(dim=1)).max().item())
    if max_left_pad <= 0:
        return advantages

    completion_mask_i64 = completion_mask.to(dtype=torch.int64)
    left_pad_tokens_per_prompt = prompt_mask.shape[1] - prompt_mask_i64.sum(dim=1)
    valid_lengths = completion_mask_i64.sum(dim=1)
    expanded_advantages = advantages.new_zeros((advantages.shape[0], advantages.shape[1] + max_left_pad))

    prefix_lengths = (max_left_pad - left_pad_tokens_per_prompt).to(dtype=torch.int64)
    for row_idx in range(advantages.shape[0]):
        valid_len = int(valid_lengths[row_idx].item())
        if valid_len == 0:
            continue
        prefix_len = int(prefix_lengths[row_idx].item())
        expanded_advantages[row_idx, prefix_len : prefix_len + valid_len] = advantages[row_idx, :valid_len]
    return expanded_advantages


def _calculate_pad_tokens_in_prompt(
    input_ids: torch.Tensor,
    logits_to_keep: int,
    pad_token_id: int,
) -> torch.Tensor:
    if logits_to_keep >= input_ids.shape[1]:
        raise ValueError("logits_to_keep must be smaller than the sequence length.")
    prompt_section = input_ids[:, :-logits_to_keep]
    return (prompt_section == pad_token_id).sum(dim=1)


def _create_completion_attention_mask(
    completion_input_ids: torch.Tensor,
    left_pad_tokens_per_prompt: torch.Tensor,
    max_left_pad: int,
    pad_token_id: int,
) -> torch.Tensor:
    device = completion_input_ids.device
    num_tokens_to_mask = max_left_pad - left_pad_tokens_per_prompt
    indices = torch.arange(completion_input_ids.shape[1], device=device).unsqueeze(0)
    shift_mask = indices >= num_tokens_to_mask.unsqueeze(1)
    non_padding_mask = completion_input_ids != pad_token_id
    return shift_mask & non_padding_mask


def _left_pack_padding(tensor: torch.Tensor, pad_id: int) -> torch.Tensor:
    mask = tensor != pad_id
    sorted_indices = torch.argsort(mask, dim=1, descending=True, stable=True)
    return torch.gather(tensor, 1, sorted_indices)


def _align_logprobs_with_mask(
    logprob_tensor: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_value: float = 0.0,
) -> torch.Tensor:
    device = logprob_tensor.device
    batch_size, logprob_seq_len = logprob_tensor.shape
    padded_logprobs = torch.full(
        attention_mask.shape,
        fill_value=pad_value,
        dtype=logprob_tensor.dtype,
        device=device,
    )
    left_pad_counts = torch.argmax(attention_mask.to(torch.int64), dim=1)
    cols = torch.arange(logprob_seq_len, device=device)
    dest_indices = left_pad_counts.unsqueeze(1) + cols
    row_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(dest_indices)
    valid_mask = dest_indices < attention_mask.shape[1]
    padded_logprobs[row_indices[valid_mask], dest_indices[valid_mask]] = logprob_tensor[valid_mask]
    return padded_logprobs


def _selective_log_softmax_local(
    logits: torch.Tensor,
    index: torch.Tensor,
) -> torch.Tensor:
    logits = logits.to(torch.float32)
    selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    return selected_logits - torch.logsumexp(logits, dim=-1)


def _collapse_packed_token_values_for_unsloth(
    *,
    values: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    max_left_pad: int,
) -> torch.Tensor:
    prompt_mask_i64 = prompt_mask.to(dtype=torch.int64)
    completion_mask_i64 = completion_mask.to(dtype=torch.int64)
    left_pad_tokens_per_prompt = prompt_mask.shape[1] - prompt_mask_i64.sum(dim=1)
    valid_lengths = completion_mask_i64.sum(dim=1)
    collapsed = values.new_zeros(completion_mask.shape, dtype=values.dtype)
    prefix_lengths = (max_left_pad - left_pad_tokens_per_prompt).to(dtype=torch.int64)

    for row_idx in range(values.shape[0]):
        valid_len = int(valid_lengths[row_idx].item())
        if valid_len == 0:
            continue
        prefix_len = int(prefix_lengths[row_idx].item())
        collapsed[row_idx, :valid_len] = values[row_idx, prefix_len : prefix_len + valid_len]
    return collapsed


def _compute_unsloth_aligned_importance_ratio(
    *,
    old_per_token_logps: torch.Tensor | None,
    sampling_per_token_logps: torch.Tensor | None,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    pad_token_id: int,
    cap: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if old_per_token_logps is None or sampling_per_token_logps is None:
        return None, None

    logits_to_keep = completion_ids.size(1)
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    left_pad_tokens_per_prompt = _calculate_pad_tokens_in_prompt(input_ids, logits_to_keep, pad_token_id)
    max_left_pad = int(left_pad_tokens_per_prompt.max().item())

    if max_left_pad > 0:
        packed_input_ids = _left_pack_padding(input_ids, pad_token_id)
        packed_target_ids = packed_input_ids[:, -(logits_to_keep + max_left_pad) :]
        packed_completion_mask = _create_completion_attention_mask(
            packed_target_ids,
            left_pad_tokens_per_prompt,
            max_left_pad,
            pad_token_id,
        ).to(completion_mask.dtype)
        aligned_sampling_logps = _align_logprobs_with_mask(sampling_per_token_logps, packed_completion_mask)
    else:
        packed_target_ids = completion_ids
        packed_completion_mask = completion_mask.bool()
        aligned_sampling_logps = sampling_per_token_logps

    if old_per_token_logps.dim() == 3:
        packed_old_logits = old_per_token_logps[:, -(packed_target_ids.shape[1] + 1) :, :][:, :-1, :]
        packed_old_logps = _selective_log_softmax_local(packed_old_logits, packed_target_ids)
    elif old_per_token_logps.dim() == 2:
        packed_old_logps = old_per_token_logps[:, -packed_target_ids.shape[1] :]
    else:
        raise ValueError(f"Unsupported old_per_token_logps rank for unsloth-aligned IS correction: {old_per_token_logps.dim()}")

    packed_delta = torch.abs(packed_old_logps - aligned_sampling_logps)
    packed_ratio = torch.exp(packed_old_logps - aligned_sampling_logps)
    packed_ratio = torch.clamp(packed_ratio, max=cap)

    if max_left_pad > 0:
        collapsed_ratio = _collapse_packed_token_values_for_unsloth(
            values=packed_ratio,
            prompt_mask=prompt_mask,
            completion_mask=completion_mask,
            max_left_pad=max_left_pad,
        )
        collapsed_delta = _collapse_packed_token_values_for_unsloth(
            values=packed_delta,
            prompt_mask=prompt_mask,
            completion_mask=completion_mask,
            max_left_pad=max_left_pad,
        )
    else:
        collapsed_ratio = packed_ratio
        collapsed_delta = packed_delta

    return collapsed_ratio, collapsed_delta


def _extract_unsloth_aligned_old_logps(
    *,
    old_per_token_logps: torch.Tensor | None,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    """Align behavior-policy sampled-token log-probs to completion positions."""
    if old_per_token_logps is None:
        raise RuntimeError(
            "token-wise OPD requires generation-time old_per_token_logps; "
            "refusing to substitute the optimizer-updated student policy"
        )

    logits_to_keep = completion_ids.size(1)
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    left_pad_tokens_per_prompt = _calculate_pad_tokens_in_prompt(
        input_ids, logits_to_keep, pad_token_id
    )
    max_left_pad = int(left_pad_tokens_per_prompt.max().item())
    if max_left_pad > 0:
        packed_input_ids = _left_pack_padding(input_ids, pad_token_id)
        packed_target_ids = packed_input_ids[:, -(logits_to_keep + max_left_pad) :]
    else:
        packed_target_ids = completion_ids

    if old_per_token_logps.dim() == 3:
        packed_old_logits = old_per_token_logps[
            :, -(packed_target_ids.shape[1] + 1) :, :
        ][:, :-1, :]
        packed_old_logps = _selective_log_softmax_local(
            packed_old_logits, packed_target_ids
        )
    elif old_per_token_logps.dim() == 2:
        packed_old_logps = old_per_token_logps[:, -packed_target_ids.shape[1] :]
    else:
        raise ValueError(
            "Unsupported old_per_token_logps rank for token-wise OPD: "
            f"{old_per_token_logps.dim()}"
        )

    if max_left_pad > 0:
        return _collapse_packed_token_values_for_unsloth(
            values=packed_old_logps,
            prompt_mask=prompt_mask,
            completion_mask=completion_mask,
            max_left_pad=max_left_pad,
        )
    return packed_old_logps


@dataclass(frozen=True)
class _SemanticDivergence:
    token_index: int
    repair_token_index: int
    reason: str
    next_required_entity: str | None


def _find_case_insensitive_span(text: str, value: str, start: int = 0) -> tuple[int, int] | None:
    match = re.search(re.escape(value.strip()), text[start:], flags=re.IGNORECASE)
    if match is None:
        return None
    return start + match.start(), start + match.end()


def _completion_char_to_token_index(
    tokenizer: Any,
    token_ids: list[int],
    char_index: int,
) -> int:
    """Map a decoded completion character to the generated token containing it."""
    if not token_ids:
        raise ValueError("Cannot locate a semantic boundary in an empty completion")
    target = max(int(char_index), 0)
    for token_index in range(len(token_ids)):
        prefix = tokenizer.decode(token_ids[: token_index + 1], skip_special_tokens=True)
        if len(prefix) > target:
            return token_index
    return len(token_ids) - 1


def _locate_semantic_divergence(
    *,
    tokenizer: Any,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    forbidden_terms: list[str],
    required_entities: list[str],
    missing_path_boundary: str = "end_of_completion",
    corrective_discourse_markers: list[str] | None = None,
) -> _SemanticDivergence | None:
    """Find the first deterministic old-value or path-progress divergence."""
    valid_length = int(completion_mask.to(dtype=torch.int64).sum().item())
    if valid_length <= 0:
        raise ValueError("OPD produced an empty completion")
    token_ids = completion_ids[:valid_length].detach().cpu().tolist()
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    candidates: list[_SemanticDivergence] = []
    if missing_path_boundary not in {"end_of_completion", "last_verified_entity"}:
        raise ValueError(f"Unsupported missing-path boundary: {missing_path_boundary!r}")

    for raw_term in forbidden_terms:
        if not isinstance(raw_term, str):
            raise TypeError("forbidden reasoning terms must be strings")
        term = raw_term.strip()
        if not term:
            continue
        span = _find_case_insensitive_span(text, term)
        if span is None:
            continue
        token_index = _completion_char_to_token_index(tokenizer, token_ids, span[0])
        candidates.append(
            _SemanticDivergence(
                token_index=token_index,
                repair_token_index=token_index,
                reason=f"forbidden:{term}",
                next_required_entity=None,
            )
        )

    for raw_marker in corrective_discourse_markers or []:
        if not isinstance(raw_marker, str):
            raise TypeError("corrective discourse markers must be strings")
        marker = raw_marker.strip()
        if not marker:
            continue
        span = _find_case_insensitive_span(text, marker)
        if span is None:
            continue
        marker_token_index = _completion_char_to_token_index(
            tokenizer, token_ids, span[0]
        )
        candidates.append(
            _SemanticDivergence(
                # The marker introduces the correction/negation, so supervise
                # only the clean prefix before it.
                token_index=marker_token_index - 1,
                repair_token_index=marker_token_index,
                reason=f"discourse:{marker}",
                next_required_entity=None,
            )
        )

    cursor = 0
    last_matched_end = 0
    for entity_index, raw_entity in enumerate(required_entities):
        if not isinstance(raw_entity, str) or not raw_entity.strip():
            raise TypeError("required completion entities must be non-empty strings")
        entity = raw_entity.strip()
        span = _find_case_insensitive_span(text, entity, start=cursor)
        if span is not None:
            cursor = span[1]
            last_matched_end = span[1]
            continue

        later_spans = []
        for later_entity in required_entities[entity_index + 1 :]:
            later_span = _find_case_insensitive_span(text, later_entity, start=cursor)
            if later_span is not None:
                later_spans.append(later_span)
        if later_spans:
            divergence_char = min(later_spans, key=lambda item: item[0])[0]
            token_index = _completion_char_to_token_index(tokenizer, token_ids, divergence_char)
            repair_token_index = token_index
            reason = f"path_out_of_order:{entity}"
        else:
            repair_token_index = _completion_char_to_token_index(
                tokenizer,
                token_ids,
                last_matched_end,
            )
            # Keep the legacy end-of-completion behavior as the default. The
            # diagnostic variant cuts at the already-computed last verified
            # entity, where a teacher can still provide useful correction.
            token_index = (
                repair_token_index - 1
                if missing_path_boundary == "last_verified_entity"
                else valid_length - 1
            )
            reason = f"path_missing:{entity}"
        candidates.append(
            _SemanticDivergence(
                token_index=token_index,
                repair_token_index=repair_token_index,
                reason=reason,
                next_required_entity=entity,
            )
        )
        break

    if not candidates:
        return None
    return min(candidates, key=lambda item: item.token_index)


class _MyMiniLLMTrainer(MiniLLMTrainer):
    def __init__(
        self,
        *args,
        data_collator,
        student_adapter_name: str = "default",
        teacher_adapter_name: str = "teacher",
        hyperbolic_references: list[dict[str, Any]] | None = None,
        **kwargs,
    ):
        class _UnusedTeacherModel(torch.nn.Module):
            def forward(self, *args, **kwargs):
                raise RuntimeError(
                    "The placeholder teacher model should never be called. "
                    "Teacher logits are computed by adapter switching in _MyMiniLLMTrainer.compute_loss()."
                )

        kwargs.setdefault("teacher_model", _UnusedTeacherModel())
        super().__init__(*args, **kwargs)
        self.data_collator = data_collator
        self.student_adapter_name = student_adapter_name
        self.teacher_adapter_name = teacher_adapter_name
        self.hyperbolic_controller = None
        if bool(getattr(self.args, "hyperbolic_enabled", False)) and float(getattr(self.args, "hyperbolic_gamma", 0.0)) > 0:
            from .text_cone_opd import TextConeOPDController
            self.hyperbolic_controller = TextConeOPDController(
                self.processing_class, artifact=self.args.hyperbolic_text_artifact,
                case_id=self.args.hyperbolic_text_case_id,
                gamma=float(self.args.hyperbolic_gamma), stride=int(self.args.hyperbolic_text_stride),
                trace_dir=self.args.output_dir, references=hyperbolic_references)
        self._hyperbolic_call_count = 0
        self.projected_control_microbatch_size = int(
            os.environ.get("SKE_PROJECTED_CONTROL_MICROBATCH_SIZE", "4")
        )
        if self.projected_control_microbatch_size <= 0:
            raise ValueError("SKE_PROJECTED_CONTROL_MICROBATCH_SIZE must be positive")
        self.rkl_top_k = int(getattr(self.args, "rkl_top_k", 0) or 0)
        self.use_forward_kl = bool(getattr(self.args, "use_forward_kl", True))
        self.repetition_ngram_n = int(getattr(self.args, "repetition_ngram_n", 3) or 3)
        self.repetition_tail_window_size = int(getattr(self.args, "repetition_tail_window_size", 48) or 48)
        self.repetition_ngram_ratio_threshold = float(getattr(self.args, "repetition_ngram_ratio_threshold", 0.25))
        self.repetition_corrective_min_span_tokens = int(
            getattr(self.args, "repetition_corrective_min_span_tokens", 6)
        )
        self.repetition_corrective_min_short_occurrences = int(
            getattr(self.args, "repetition_corrective_min_short_occurrences", 3)
        )
        self.repetition_corrective_short_span_max_gap_tokens = int(
            getattr(self.args, "repetition_corrective_short_span_max_gap_tokens", 12)
        )
        self.repetition_corrective_long_span_tokens = int(
            getattr(self.args, "repetition_corrective_long_span_tokens", 16)
        )
        self.max_rollout_batches = int(getattr(self.args, "max_rollout_batches", 1))
        self.min_valid_rollouts_per_prompt = int(
            getattr(self.args, "min_valid_rollouts_per_prompt", 1)
        )
        self.fail_on_zero_valid_rollouts = bool(
            getattr(self.args, "fail_on_zero_valid_rollouts", False)
        )
        self.resampling_trace_limit = int(
            getattr(self.args, "resampling_trace_limit", 2)
        )
        self.semantic_zero_clean_retry = bool(
            getattr(self.args, "semantic_zero_clean_retry", False)
        )
        self._semantic_retry_inputs: list[dict[str, Any]] | None = None
        self.filter_forbidden_reasoning_terms = bool(
            getattr(self.args, "filter_forbidden_reasoning_terms", False)
        )
        self.filter_required_completion_entities = bool(
            getattr(self.args, "filter_required_completion_entities", False)
        )
        self.rollout_handling = 'prefix_corrective'
        self.prefix_missing_path_boundary = str(
            getattr(self.args, "prefix_missing_path_boundary", "end_of_completion")
        )
        if self.prefix_missing_path_boundary not in {
            "end_of_completion",
            "last_verified_entity",
        }:
            raise ValueError(
                "Unsupported prefix missing-path boundary: "
                f"{self.prefix_missing_path_boundary!r}"
            )
        self.teacher_sequence_ppl_weighting = bool(
            getattr(self.args, "teacher_sequence_ppl_weighting", True)
        )
        self.teacher_sequence_ppl_scope = str(
            getattr(self.args, "teacher_sequence_ppl_scope", "completion")
        )
        if self.teacher_sequence_ppl_scope not in {
            "completion",
            "corrective_prefix",
            "clean_prefix",
        }:
            raise ValueError(
                "Unsupported teacher sequence-PPL scope: "
                f"{self.teacher_sequence_ppl_scope!r}"
            )
        self.teacher_sequence_ppl_grouping = str(
            getattr(
                self.args,
                "teacher_sequence_ppl_grouping",
                "legacy_contiguous",
            )
        )
        if self.teacher_sequence_ppl_grouping not in {
            "legacy_contiguous",
            "teacher_prompt_aligned",
            "microbatch_global",
        }:
            raise ValueError(
                "Unsupported teacher sequence-PPL grouping: "
                f"{self.teacher_sequence_ppl_grouping!r}"
            )
        if (
            self.teacher_sequence_ppl_grouping == "teacher_prompt_aligned"
            and self.args.per_device_train_batch_size % self.num_generations != 0
        ):
            raise ValueError(
                "teacher_prompt_aligned PPL requires per-device train batch size "
                "to be divisible by num_generations"
            )
        raw_discourse_markers = getattr(
            self.args, "corrective_discourse_markers", []
        )
        if not isinstance(raw_discourse_markers, (list, tuple)) or any(
            not isinstance(marker, str) or not marker.strip()
            for marker in raw_discourse_markers
        ):
            raise TypeError("corrective_discourse_markers must contain non-empty strings")
        self.corrective_discourse_markers = [
            marker.strip() for marker in raw_discourse_markers
        ]
        self.deviation_trace_batches = int(
            getattr(self.args, "deviation_trace_batches", 0)
        )
        if self.deviation_trace_batches < 0:
            raise ValueError("deviation_trace_batches must be non-negative")
        self.ppl_credit_trace_batches = int(
            getattr(self.args, "ppl_credit_trace_batches", 0)
        )
        if self.ppl_credit_trace_batches < 0:
            raise ValueError("ppl_credit_trace_batches must be non-negative")
        self.takeover_max_new_tokens = int(getattr(self.args, "takeover_max_new_tokens", 32))
        self.takeover_resume_max_new_tokens = int(
            getattr(self.args, "takeover_resume_max_new_tokens", 96)
        )
        self.takeover_trace_limit = int(getattr(self.args, "takeover_trace_limit", 2))
        self.prefix_margin_quantile = float(
            getattr(self.args, "prefix_margin_quantile", 0.90)
        )
        self.prefix_weight_temperature = float(
            getattr(self.args, "prefix_weight_temperature", 1.0)
        )
        self.iw_opd_weight_max = float(getattr(self.args, "iw_opd_weight_max", 1.5))
        self.kg_lift_control_mode = 'old_edge_swap'
        self.kg_lift_trace_batches = int(
            getattr(self.args, "kg_lift_trace_batches", 0)
        )
        self.kg_lift_candidate_mode = str(
            getattr(self.args, "kg_lift_candidate_mode", "kg_lift_topk")
        )
        self.kg_lift_normalize_per_rollout = bool(
            getattr(self.args, "kg_lift_normalize_per_rollout", False)
        )
        self.kg_lift_ppl_group_normalize = bool(
            getattr(self.args, "kg_lift_ppl_group_normalize", False)
        )
        self.kg_lift_top_fraction = float(
            getattr(self.args, "kg_lift_top_fraction", 1.0)
        )
        self.kg_lift_min_raw_score = float(
            getattr(self.args, "kg_lift_min_raw_score", 0.0)
        )
        self.kg_lift_history_min_raw_score = getattr(
            self.args, "kg_lift_history_min_raw_score", None
        )
        if self.kg_lift_history_min_raw_score is not None:
            self.kg_lift_history_min_raw_score = float(
                self.kg_lift_history_min_raw_score
            )
        self.kg_lift_current_min_raw_score = getattr(
            self.args, "kg_lift_current_min_raw_score", None
        )
        if self.kg_lift_current_min_raw_score is not None:
            self.kg_lift_current_min_raw_score = float(
                self.kg_lift_current_min_raw_score
            )
        self.kg_lift_event_quantile = getattr(
            self.args, "kg_lift_event_quantile", None
        )
        if self.kg_lift_event_quantile is not None:
            self.kg_lift_event_quantile = float(self.kg_lift_event_quantile)
        self.kg_lift_event_scale_quantile = float(
            getattr(self.args, "kg_lift_event_scale_quantile", 0.999)
        )
        self.kg_lift_top_k = int(getattr(self.args, "kg_lift_top_k", 16))
        self.kg_lift_alpha = float(getattr(self.args, "kg_lift_alpha", 0.5))
        self.kg_lift_current_boost = float(
            getattr(self.args, "kg_lift_current_boost", 0.0)
        )
        self.kg_lift_margin_scale = float(
            getattr(self.args, "kg_lift_margin_scale", 1.0)
        )
        self.kg_lift_window_tokens = int(
            getattr(self.args, "kg_lift_window_tokens", 16)
        )
        self.kg_lift_untruncated_only = bool(
            getattr(self.args, "kg_lift_untruncated_only", False)
        )
        self.oracle_suffix_weight = float(
            getattr(self.args, "oracle_suffix_weight", 1.0)
        )
        if self.kg_lift_trace_batches < 0:
            raise ValueError("KG-lift trace batches must be non-negative")
        if not 0.0 <= self.kg_lift_current_boost <= 1.0:
            raise ValueError("KG-lift current boost must be in [0, 1]")
        if not 0.0 < self.kg_lift_top_fraction <= 1.0:
            raise ValueError("KG-lift top fraction must be in (0, 1]")
        if self.kg_lift_min_raw_score < 0.0:
            raise ValueError("KG-lift minimum raw score must be non-negative")
        for label, value in (
            ("history", self.kg_lift_history_min_raw_score),
            ("current", self.kg_lift_current_min_raw_score),
        ):
            if value is not None and value < 0.0:
                raise ValueError(
                    f"KG-lift {label} minimum raw score must be non-negative"
                )
        if self.kg_lift_event_quantile is not None and not (
            0.0
            < self.kg_lift_event_quantile
            < self.kg_lift_event_scale_quantile
            < 1.0
        ):
            raise ValueError(
                "KG-lift quantiles must satisfy "
                "0 < event quantile < event scale quantile < 1"
            )
        if self.kg_lift_event_quantile is not None and (
            self.kg_lift_history_min_raw_score is not None
            or self.kg_lift_current_min_raw_score is not None
        ):
            raise ValueError(
                "split KG-lift fixed thresholds cannot be combined with quantiles"
            )
        if self.kg_lift_window_tokens <= 0:
            raise ValueError("KG-lift window tokens must be positive")
        if self.kg_lift_alpha > 1.0:
            raise ValueError("suffix attenuation alpha must be in [0, 1]")
        self._takeover_trace_count = 0
        self._repetition_corrective_trace_count = 0
        self._resampling_trace_count = 0
        self._deviation_trace_count = 0
        self._ppl_credit_trace_count = 0
        self._kg_lift_trace_count = 0
        seq_temperature_cfg = getattr(self.args, "teacher_seq_ppl_weight_temperature", 1.0)
        token_threshold_cfg = getattr(self.args, "teacher_entropy_mask_threshold", None)
        if token_threshold_cfg is None:
            token_threshold_cfg = getattr(self.args, "teacher_entropy_mask_top_ratio", None)
        self.teacher_seq_ppl_weight_temperature = max(
            float(seq_temperature_cfg) if seq_temperature_cfg is not None else 1.0,
            1e-6,
        )
        self.teacher_entropy_mask_threshold = float(token_threshold_cfg) if token_threshold_cfg is not None else None
        self._teacher_token_entropy_threshold_auto_initialized = False
        self.latest_teacher_entropy_stats: dict[str, float] = {}
        self.latest_rkl_topk_stats: dict[str, float] = {}
        self.latest_repetition_stats: dict[str, float] = {}
        self._running_log_sums: dict[str, float] = {}
        self._running_log_counts: dict[str, int] = {}

    def _build_compact_topk_union_indices(
        self,
        teacher_topk_indices: torch.Tensor,
        student_topk_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Merge teacher / student top-k indices into a compact union.

        The returned union_indices / union_valid_mask both have shape [B, T, 2K],
        but only the first union_size positions are valid; the rest are marked
        invalid by union_valid_mask. This avoids constructing a dense bool mask
        for full-vocab logits.
        """
        if teacher_topk_indices.shape != student_topk_indices.shape:
            raise ValueError("teacher_topk_indices and student_topk_indices must share the same shape")

        combined_indices = torch.cat([teacher_topk_indices, student_topk_indices], dim=-1)
        flat_indices = combined_indices.reshape(-1, combined_indices.shape[-1])
        num_rows, max_union_width = flat_indices.shape

        union_indices = flat_indices.new_zeros((num_rows, max_union_width))
        union_valid_mask = torch.zeros((num_rows, max_union_width), dtype=torch.bool, device=flat_indices.device)
        union_size = torch.zeros((num_rows,), dtype=torch.long, device=flat_indices.device)

        for col_idx in range(max_union_width):
            current_indices = flat_indices[:, col_idx]
            if col_idx == 0:
                is_new_index = torch.ones(num_rows, dtype=torch.bool, device=flat_indices.device)
            else:
                duplicate_mask = union_valid_mask[:, :col_idx] & (union_indices[:, :col_idx] == current_indices.unsqueeze(1))
                is_new_index = ~duplicate_mask.any(dim=1)

            if not is_new_index.any():
                continue

            row_indices = torch.nonzero(is_new_index, as_tuple=False).squeeze(-1)
            target_slots = union_size[row_indices]
            union_indices[row_indices, target_slots] = current_indices[row_indices]
            union_valid_mask[row_indices, target_slots] = True
            union_size[row_indices] += 1

        union_indices = union_indices.view_as(combined_indices)
        union_valid_mask = union_valid_mask.view_as(combined_indices)
        union_size = union_size.view(*combined_indices.shape[:-1])
        return union_indices, union_valid_mask, union_size

    def _accumulate_running_stats(self, stats: dict[str, float]) -> None:
        for key, value in stats.items():
            if value is None:
                continue
            self._running_log_sums[key] = self._running_log_sums.get(key, 0.0) + float(value)
            self._running_log_counts[key] = self._running_log_counts.get(key, 0) + 1

    def _flush_running_stats(self) -> dict[str, float]:
        averaged = {}
        for key, total in self._running_log_sums.items():
            count = self._running_log_counts.get(key, 0)
            if count > 0:
                averaged[key] = total / count
        self._running_log_sums = {}
        self._running_log_counts = {}
        return averaged

    def _prepare_repetition_filter(
        self,
        *,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        n = max(int(self.repetition_ngram_n), 1)
        tail_window_size = max(int(self.repetition_tail_window_size), n)
        threshold = float(self.repetition_ngram_ratio_threshold)
        batch_size = completion_ids.shape[0]
        ratios = completion_ids.new_zeros(batch_size, dtype=torch.float32)
        valid_lengths = completion_mask.to(dtype=torch.int64).sum(dim=1)

        for batch_idx in range(batch_size):
            valid_len = int(valid_lengths[batch_idx].item())
            if valid_len < n:
                continue
            tail_start = max(0, valid_len - tail_window_size)
            token_seq = completion_ids[batch_idx, tail_start:valid_len].tolist()
            total_ngrams = len(token_seq) - n + 1
            ngrams = [tuple(token_seq[pos : pos + n]) for pos in range(total_ngrams)]
            unique_ngrams = len(set(ngrams))
            ratios[batch_idx] = 1.0 - (unique_ngrams / max(total_ngrams, 1))

        sequence_keep_mask = ratios <= threshold
        ratio_quantiles = torch.quantile(
            ratios.float(),
            torch.tensor([0.25, 0.5, 0.75], device=ratios.device),
        )
        self.latest_repetition_stats = {
            "repetition_ngram_n_cfg": float(n),
            "repetition_tail_window_size_cfg": float(tail_window_size),
            "repetition_ngram_ratio_threshold_cfg": threshold,
            "repetition_ngram_ratio_max": ratios.max().item(),
            "repetition_ngram_ratio_p75": ratio_quantiles[2].item(),
            "repetition_ngram_ratio_p50": ratio_quantiles[1].item(),
            "repetition_ngram_ratio_p25": ratio_quantiles[0].item(),
            "repetition_ngram_ratio_min": ratios.min().item(),
            "repetition_filter_ratio_actual": (~sequence_keep_mask).float().mean().item(),
        }
        self._accumulate_running_stats(self.latest_repetition_stats)
        return sequence_keep_mask

    def _adaptive_repetition_resampling_enabled(self) -> bool:
        return (
            self.model.training
            and self.max_rollout_batches > 1
        )

    def _semantic_zero_clean_retry_enabled(self) -> bool:
        return (
            self.model.training
            and self.semantic_zero_clean_retry
            and self.rollout_handling == "prefix_corrective"
        )

    def _summarize_generated_semantics(self, completion_ids: list):
        metadata = self._semantic_retry_inputs
        if metadata is None:
            raise RuntimeError("semantic retry is missing generation metadata")
        if len(metadata) != len(completion_ids):
            raise RuntimeError(
                "semantic retry metadata/completion mismatch: "
                f"{len(metadata)} != {len(completion_ids)}"
            )
        boundary_free = []
        for token_ids, item in zip(completion_ids, metadata):
            token_tensor = torch.as_tensor(token_ids, dtype=torch.long)
            if token_tensor.numel() <= 0:
                raise ValueError("OPD produced an empty completion during semantic retry")
            divergence = _locate_semantic_divergence(
                tokenizer=self.processing_class,
                completion_ids=token_tensor,
                completion_mask=torch.ones_like(token_tensor, dtype=torch.bool),
                forbidden_terms=item.get("forbidden_reasoning_terms", []),
                required_entities=item.get("required_completion_entities", []),
                corrective_discourse_markers=self.corrective_discourse_markers,
                missing_path_boundary=self.prefix_missing_path_boundary,
            )
            boundary_free.append(divergence is None)
        return summarize_semantic_groups(
            boundary_free,
            num_generations=self.num_generations,
        )

    @staticmethod
    def _replace_generation_group(
        target: list,
        source: list,
        *,
        group_idx: int,
        num_generations: int,
    ) -> None:
        start = group_idx * num_generations
        end = start + num_generations
        target[start:end] = source[start:end]

    def _generate(self, prompts: list):
        """Generate OPD rollouts and boundedly replace all-repetition groups."""
        input_tokens_before = self.state.num_input_tokens_seen
        generated = super()._generate(prompts)
        if not self._adaptive_repetition_resampling_enabled():
            return generated

        (
            prompt_ids,
            completion_ids,
            tool_mask,
            completions,
            _,
            logprobs,
            extra_fields,
            images,
            tool_images,
        ) = generated
        if tool_mask is not None or images is not None or any(tool_images):
            raise RuntimeError(
                "adaptive OPD rollout resampling currently supports text-only rollouts"
            )

        summary_kwargs = {
            "num_generations": self.num_generations,
            "min_valid_rollouts": self.min_valid_rollouts_per_prompt,
            "ngram_n": self.repetition_ngram_n,
            "tail_window_size": self.repetition_tail_window_size,
            "ratio_threshold": self.repetition_ngram_ratio_threshold,
        }
        initial_summary = summarize_repetition_groups(completion_ids, **summary_kwargs)
        current_summary = initial_summary
        initial_deficient = set(initial_summary.deficient_groups)
        generated_batch_count = 1

        if initial_deficient and self._resampling_trace_count < self.resampling_trace_limit:
            group_idx = min(initial_deficient)
            start = group_idx * self.num_generations
            rejected_idx = next(
                idx
                for idx in range(start, start + self.num_generations)
                if not initial_summary.keep_mask[idx]
            )
            trace = {
                "group_idx": group_idx,
                "valid_rollouts": initial_summary.valid_counts[group_idx],
                "num_generations": self.num_generations,
                "rejected_completion": self.processing_class.decode(
                    completion_ids[rejected_idx], skip_special_tokens=True
                ),
            }
            logger.info("OPD_RESAMPLING_REJECTED_TRACE %s", json.dumps(trace, ensure_ascii=False))
            self._resampling_trace_count += 1

        while generated_batch_count < self.max_rollout_batches:
            local_need_retry = bool(current_summary.deficient_groups)
            need_retry = torch.tensor(
                int(local_need_retry), device=self.accelerator.device, dtype=torch.int64
            )
            global_need_retry = bool(self.accelerator.gather(need_retry).max().item())
            if not global_need_retry:
                break

            candidate = super()._generate(prompts)
            generated_batch_count += 1
            candidate_summary = summarize_repetition_groups(candidate[1], **summary_kwargs)
            for group_idx in current_summary.deficient_groups:
                if (
                    candidate_summary.valid_counts[group_idx]
                    <= current_summary.valid_counts[group_idx]
                ):
                    continue
                self._replace_generation_group(
                    completion_ids,
                    candidate[1],
                    group_idx=group_idx,
                    num_generations=self.num_generations,
                )
                self._replace_generation_group(
                    completions,
                    candidate[3],
                    group_idx=group_idx,
                    num_generations=self.num_generations,
                )
                if logprobs is not None:
                    if candidate[5] is None:
                        raise RuntimeError("resampled OPD batch unexpectedly omitted log probabilities")
                    self._replace_generation_group(
                        logprobs,
                        candidate[5],
                        group_idx=group_idx,
                        num_generations=self.num_generations,
                    )
            current_summary = summarize_repetition_groups(completion_ids, **summary_kwargs)

        semantic_initial = None
        semantic_final = None
        semantic_retry_rows: tuple[int, ...] = ()
        semantic_retry_generated = False
        if self._semantic_zero_clean_retry_enabled():
            semantic_initial = self._summarize_generated_semantics(completion_ids)
            local_need_semantic_retry = bool(semantic_initial.zero_clean_groups)
            need_semantic_retry = torch.tensor(
                int(local_need_semantic_retry),
                device=self.accelerator.device,
                dtype=torch.int64,
            )
            global_need_semantic_retry = bool(
                self.accelerator.gather(need_semantic_retry).max().item()
            )
            if global_need_semantic_retry:
                semantic_retry_generated = True
                candidate = super()._generate(prompts)
                candidate_repetition = summarize_repetition_groups(
                    candidate[1], **summary_kwargs
                )
                candidate_semantic = self._summarize_generated_semantics(candidate[1])
                semantic_retry_rows = select_zero_clean_retry_rows(
                    initial=semantic_initial,
                    candidate=candidate_semantic,
                    candidate_repetition_keep_mask=candidate_repetition.keep_mask,
                    num_generations=self.num_generations,
                )
                for row_idx in semantic_retry_rows:
                    completion_ids[row_idx] = candidate[1][row_idx]
                    completions[row_idx] = candidate[3][row_idx]
                    if logprobs is not None:
                        if candidate[5] is None:
                            raise RuntimeError(
                                "semantic retry unexpectedly omitted log probabilities"
                            )
                        logprobs[row_idx] = candidate[5][row_idx]
                current_summary = summarize_repetition_groups(
                    completion_ids, **summary_kwargs
                )
            semantic_final = self._summarize_generated_semantics(completion_ids)
            initial_zero = set(semantic_initial.zero_clean_groups)
            final_zero = set(semantic_final.zero_clean_groups)
            recovered = initial_zero - final_zero
            semantic_stats = {
                "semantic_retry_enabled_cfg": 1.0,
                "semantic_retry_trigger_group_ratio": len(initial_zero)
                / max(len(semantic_initial.clean_counts), 1),
                "semantic_retry_extra_batch_count": float(semantic_retry_generated),
                "semantic_retry_replaced_rollout_ratio": len(semantic_retry_rows)
                / max(len(completion_ids), 1),
                "semantic_retry_recovered_group_ratio": len(recovered)
                / max(len(initial_zero), 1),
                "semantic_retry_final_zero_group_ratio": len(final_zero)
                / max(len(semantic_final.clean_counts), 1),
            }
            self._accumulate_running_stats(semantic_stats)
            logger.info(
                "OPD_SEMANTIC_ZERO_CLEAN_RETRY %s",
                json.dumps(
                    {
                        "initial_clean_counts": semantic_initial.clean_counts,
                        "final_clean_counts": semantic_final.clean_counts,
                        "retry_generated": semantic_retry_generated,
                        "replaced_rows": semantic_retry_rows,
                        "recovered_groups": sorted(recovered),
                    }
                ),
            )

        final_deficient = set(current_summary.deficient_groups)
        group_count = len(current_summary.valid_counts)
        initial_valid = sum(initial_summary.valid_counts)
        final_valid = sum(current_summary.valid_counts)
        recovered_count = len(initial_deficient - final_deficient)
        stats = {
            "resampling_initial_valid_rollout_ratio": initial_valid
            / max(len(initial_summary.keep_mask), 1),
            "resampling_initial_zero_group_ratio": len(initial_deficient)
            / max(group_count, 1),
            "resampling_extra_batch_count": float(generated_batch_count - 1),
            "resampling_generated_batch_multiplier": float(generated_batch_count),
            "resampling_final_valid_rollout_ratio": final_valid
            / max(len(current_summary.keep_mask), 1),
            "resampling_recovered_group_ratio": recovered_count
            / max(len(initial_deficient), 1),
            "resampling_final_zero_group_ratio": len(final_deficient)
            / max(group_count, 1),
        }
        self._accumulate_running_stats(stats)
        logger.info(
            "OPD_ADAPTIVE_RESAMPLING %s",
            json.dumps(
                {
                    "initial_valid_counts": initial_summary.valid_counts,
                    "final_valid_counts": current_summary.valid_counts,
                    "generated_batches": generated_batch_count,
                    "recovered_groups": recovered_count,
                    "unresolved_groups": len(final_deficient),
                }
            ),
        )

        # Parent generation counts every retry as a training batch. Restore the
        # accounting to the final accepted batch only.
        local_prompt_tokens = sum(len(ids) for ids in prompt_ids)
        local_completion_tokens = sum(len(ids) for ids in completion_ids)
        final_token_count = self.accelerator.gather(
            torch.tensor(
                local_prompt_tokens + local_completion_tokens,
                device=self.accelerator.device,
                dtype=torch.int64,
            )
        ).sum()
        self.state.num_input_tokens_seen = input_tokens_before + int(final_token_count.item())
        self._metrics["train"]["num_tokens"] = [self.state.num_input_tokens_seen]
        total_completion_tokens = self.accelerator.gather(
            torch.tensor(
                local_completion_tokens,
                device=self.accelerator.device,
                dtype=torch.int64,
            )
        ).sum()

        if final_deficient:
            message = (
                "OPD adaptive resampling exhausted with no valid rollout for "
                f"{len(final_deficient)}/{group_count} prompt groups after "
                f"{generated_batch_count} generation batches; groups={sorted(final_deficient)}"
            )
            if self.fail_on_zero_valid_rollouts:
                raise RuntimeError(message)
            logger.error("%s; their OPD loss remains zero", message)

        return (
            prompt_ids,
            completion_ids,
            tool_mask,
            completions,
            total_completion_tokens,
            logprobs,
            extra_fields,
            images,
            tool_images,
        )

    def _prepare_repetition_prefix_mask(
        self,
        *,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, list[RepetitionDivergence | None]]:
        """Keep KL through repetition onset and mask only its later suffix."""
        prefix_mask = torch.zeros_like(completion_mask, dtype=torch.bool)
        divergences: list[RepetitionDivergence | None] = []
        valid_token_total = 0
        kept_token_total = 0
        divergence_positions = []

        for batch_idx in range(completion_ids.shape[0]):
            valid_length = int(
                completion_mask[batch_idx].to(dtype=torch.int64).sum().item()
            )
            if valid_length <= 0:
                raise ValueError("OPD produced an empty completion")
            token_ids = completion_ids[batch_idx, :valid_length].detach().cpu().tolist()
            divergence = locate_repetition_divergence(
                token_ids=token_ids,
                ngram_n=self.repetition_ngram_n,
                tail_window_size=self.repetition_tail_window_size,
                ratio_threshold=self.repetition_ngram_ratio_threshold,
                min_repeated_span_tokens=self.repetition_corrective_min_span_tokens,
                min_short_span_occurrences=self.repetition_corrective_min_short_occurrences,
                short_span_max_gap_tokens=self.repetition_corrective_short_span_max_gap_tokens,
                long_repeated_span_tokens=self.repetition_corrective_long_span_tokens,
            )
            divergences.append(divergence)
            keep_length = (
                valid_length
                if divergence is None
                else min(divergence.token_index + 1, valid_length)
            )
            prefix_mask[batch_idx, :keep_length] = True
            valid_token_total += valid_length
            kept_token_total += keep_length

            if divergence is not None:
                divergence_positions.append(divergence.token_index / valid_length)
                if self._repetition_corrective_trace_count < 2:
                    trace = {
                        "repetition_ratio": divergence.repetition_ratio,
                        "boundary_token_index": divergence.token_index,
                        "valid_length": valid_length,
                        "repeated_span_tokens": divergence.repeated_span_tokens,
                        "occurrence_count": divergence.occurrence_count,
                        "kept_prefix": self.processing_class.decode(
                            token_ids[:keep_length], skip_special_tokens=True
                        ),
                        "masked_suffix": self.processing_class.decode(
                            token_ids[keep_length:], skip_special_tokens=True
                        ),
                    }
                    logger.info(
                        "OPD_REPETITION_CORRECTIVE_TRACE %s",
                        json.dumps(trace, ensure_ascii=False),
                    )
                    self._repetition_corrective_trace_count += 1

        stats = {
            "repetition_corrective_trigger_ratio": sum(
                item is not None for item in divergences
            )
            / max(len(divergences), 1),
            "repetition_corrective_token_keep_ratio": kept_token_total
            / max(valid_token_total, 1),
            "repetition_corrective_min_span_tokens_cfg": float(
                self.repetition_corrective_min_span_tokens
            ),
            "repetition_corrective_min_short_occurrences_cfg": float(
                self.repetition_corrective_min_short_occurrences
            ),
            "repetition_corrective_short_span_max_gap_tokens_cfg": float(
                self.repetition_corrective_short_span_max_gap_tokens
            ),
            "repetition_corrective_long_span_tokens_cfg": float(
                self.repetition_corrective_long_span_tokens
            ),
        }
        if divergence_positions:
            position_tensor = torch.tensor(divergence_positions, dtype=torch.float32)
            stats.update(
                {
                    "repetition_divergence_position_mean": position_tensor.mean().item(),
                    "repetition_divergence_position_p50": position_tensor.median().item(),
                }
            )
        self._accumulate_running_stats(stats)
        return prefix_mask.to(completion_ids.device), divergences


    def _prepare_textual_prefix_mask(
        self,
        *,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        forbidden_reasoning_terms: list[list[str]],
        required_completion_entities: list[list[str]],
    ) -> tuple[torch.Tensor, list[_SemanticDivergence | None]]:
        batch_size = completion_ids.shape[0]
        if len(forbidden_reasoning_terms) != batch_size:
            raise ValueError("forbidden term batch mismatch for prefix correction")
        if len(required_completion_entities) != batch_size:
            raise ValueError("required entity batch mismatch for prefix correction")

        prefix_mask = torch.zeros_like(completion_mask, dtype=torch.bool)
        divergences: list[_SemanticDivergence | None] = []
        valid_token_total = 0
        kept_token_total = 0
        divergence_positions = []
        divergence_reason_counts = {
            "forbidden": 0,
            "discourse": 0,
            "path_out_of_order": 0,
            "path_missing": 0,
        }
        for batch_idx in range(batch_size):
            valid_length = int(completion_mask[batch_idx].to(dtype=torch.int64).sum().item())
            valid_token_total += valid_length
            divergence = _locate_semantic_divergence(
                tokenizer=self.processing_class,
                completion_ids=completion_ids[batch_idx],
                completion_mask=completion_mask[batch_idx],
                forbidden_terms=forbidden_reasoning_terms[batch_idx],
                required_entities=required_completion_entities[batch_idx],
                missing_path_boundary=self.prefix_missing_path_boundary,
                corrective_discourse_markers=self.corrective_discourse_markers,
            )
            divergences.append(divergence)
            keep_length = valid_length if divergence is None else min(divergence.token_index + 1, valid_length)
            prefix_mask[batch_idx, :keep_length] = True
            kept_token_total += keep_length
            if divergence is not None:
                divergence_positions.append(divergence.token_index / max(valid_length, 1))
                reason_category = divergence.reason.split(":", 1)[0]
                if reason_category in divergence_reason_counts:
                    divergence_reason_counts[reason_category] += 1

        stats = {
            "semantic_divergence_ratio": sum(item is not None for item in divergences)
            / max(batch_size, 1),
            "prefix_token_keep_ratio": kept_token_total / max(valid_token_total, 1),
        }
        stats.update(
            {
                f"semantic_divergence_{reason}_ratio": count / max(batch_size, 1)
                for reason, count in divergence_reason_counts.items()
            }
        )
        if divergence_positions:
            position_tensor = torch.tensor(divergence_positions, dtype=torch.float32)
            stats.update(
                {
                    "divergence_position_mean": position_tensor.mean().item(),
                    "divergence_position_p50": position_tensor.median().item(),
                }
            )
        self._accumulate_running_stats(stats)
        return prefix_mask.to(completion_ids.device), divergences

    @torch.no_grad()
    def _compute_teacher_sequence_ppl_weight(
        self,
        *,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        base_valid_mask = mask.bool()
        # Computing float32 log-softmax for the complete [batch, sequence, vocab]
        # tensor can temporarily allocate multiple GiB.  PPL only needs the
        # label log-probabilities, so evaluate the identical target-logit minus
        # logsumexp expression in small row chunks and only for scored tokens.
        flat_valid_indices = torch.nonzero(
            base_valid_mask.reshape(-1), as_tuple=False
        ).squeeze(-1)
        flat_logits = teacher_logits.reshape(-1, teacher_logits.shape[-1])
        flat_labels = labels.reshape(-1)
        teacher_log_probs_on_labels = torch.zeros(
            labels.numel(), device=teacher_logits.device, dtype=torch.float32
        )
        ppl_row_chunk_size = 32
        for start in range(0, flat_valid_indices.numel(), ppl_row_chunk_size):
            row_indices = flat_valid_indices[start : start + ppl_row_chunk_size]
            row_logits = flat_logits.index_select(0, row_indices).float()
            row_labels = flat_labels.index_select(0, row_indices)
            target_logits = torch.gather(
                row_logits, dim=-1, index=row_labels.unsqueeze(-1)
            ).squeeze(-1)
            target_log_probs = target_logits - torch.logsumexp(row_logits, dim=-1)
            teacher_log_probs_on_labels.index_copy_(
                0, row_indices, target_log_probs
            )
        teacher_log_probs_on_labels = teacher_log_probs_on_labels.reshape_as(labels)
        valid_token_count = base_valid_mask.float().sum(dim=-1).clamp_min(1.0)
        seq_nll = -(teacher_log_probs_on_labels * base_valid_mask.float()).sum(dim=-1) / valid_token_count
        seq_ppl = torch.exp(seq_nll)
        valid_seq_mask = base_valid_mask.any(dim=-1)
        valid_seq_ppl = seq_ppl[valid_seq_mask]
        length_normalized_logprob = -seq_nll
        if seq_ppl.numel() > 0:
            if self.num_generations > 0 and seq_ppl.numel() % self.num_generations == 0:
                seq_weight = normalize_teacher_sequence_scores(
                    scores=length_normalized_logprob,
                    valid_mask=valid_seq_mask,
                    num_generations=self.num_generations,
                    grouping=self.teacher_sequence_ppl_grouping,
                    temperature=self.teacher_seq_ppl_weight_temperature,
                    weighting_enabled=self.teacher_sequence_ppl_weighting,
                    allow_empty_sequences=(
                        self.teacher_sequence_ppl_scope == "clean_prefix"
                    ),
                )
                logger.info(
                    "teacher sequence weighting=%s grouping=%s budget=%.1f",
                    "ppl" if self.teacher_sequence_ppl_weighting else "uniform",
                    self.teacher_sequence_ppl_grouping,
                    float(seq_weight.sum().item()),
                )
            else:
                # seq_weight = torch.softmax(
                #     length_normalized_logprob / self.teacher_seq_ppl_weight_temperature,
                #     dim=0,
                # )
                raise NotImplementedError("not implemented")
        else:
            seq_weight = torch.ones_like(seq_ppl)

        if valid_seq_ppl.numel() > 0:
            seq_ppl_quantiles = torch.quantile(
                valid_seq_ppl.float(),
                torch.tensor([0.25, 0.5, 0.75], device=valid_seq_ppl.device),
            )
            self.latest_teacher_entropy_stats = {
                "teacher_seq_ppl_weighting_enabled_cfg": float(
                    self.teacher_sequence_ppl_weighting
                ),
                "teacher_seq_ppl_empty_clean_prefix_ratio": float(
                    (~valid_seq_mask).float().mean().item()
                ),
                "teacher_seq_ppl_mean": valid_seq_ppl.mean().item(),
                "teacher_seq_ppl_max": valid_seq_ppl.max().item(),
                "teacher_seq_ppl_p25": seq_ppl_quantiles[0].item(),
                "teacher_seq_ppl_p50": seq_ppl_quantiles[1].item(),
                "teacher_seq_ppl_p75": seq_ppl_quantiles[2].item(),
                "teacher_seq_weight_mean": seq_weight.mean().item(),
                "teacher_seq_weight_max": seq_weight.max().item(),
            }
            self._accumulate_running_stats(self.latest_teacher_entropy_stats)

            reported_seq_weight = seq_weight
            seq_weight_quantiles = torch.quantile(
                reported_seq_weight.float(),
                torch.tensor([0.25, 0.5, 0.75], device=reported_seq_weight.device),
            )
            self.latest_teacher_entropy_stats = {
                "teacher_seq_weight_mean": reported_seq_weight.mean().item(),
                "teacher_seq_weight_max": reported_seq_weight.max().item(),
                "teacher_seq_weight_min": reported_seq_weight.min().item(),
                "teacher_seq_weight_p25": seq_weight_quantiles[0].item(),
                "teacher_seq_weight_p50": seq_weight_quantiles[1].item(),
                "teacher_seq_weight_p75": seq_weight_quantiles[2].item(),
            }
            self._accumulate_running_stats(self.latest_teacher_entropy_stats)
        return seq_weight.to(teacher_logits.dtype)

    @torch.no_grad()
    def _record_teacher_student_deviation_traces(
        self,
        *,
        prompt_ids: torch.Tensor,
        teacher_prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        behavior_logps: torch.Tensor,
        teacher_logits: torch.Tensor,
        sequence_keep_mask: torch.Tensor,
        semantic_divergences: list[_SemanticDivergence | None],
        forbidden_reasoning_terms: list[list[str]],
        required_completion_entities: list[list[str]],
    ) -> None:
        """Log detached per-token diagnostics without changing OPD loss weights."""
        if self._deviation_trace_count >= self.deviation_trace_batches:
            return
        if behavior_logps.shape != completion_mask.shape:
            raise ValueError("deviation trace behavior log-probs do not match completions")
        if teacher_logits.shape[:2] != completion_mask.shape:
            raise ValueError("deviation trace teacher logits do not match completions")
        if len(semantic_divergences) != completion_ids.shape[0]:
            raise ValueError("deviation trace semantic boundary batch mismatch")
        if len(forbidden_reasoning_terms) != completion_ids.shape[0]:
            raise ValueError("deviation trace forbidden-term batch mismatch")
        if len(required_completion_entities) != completion_ids.shape[0]:
            raise ValueError("deviation trace required-entity batch mismatch")

        teacher_logits = teacher_logits.float()
        teacher_log_normalizer = torch.logsumexp(teacher_logits, dim=-1)
        sampled_logits = torch.gather(
            teacher_logits,
            dim=-1,
            index=completion_ids.unsqueeze(-1),
        ).squeeze(-1)
        teacher_sampled_logps = sampled_logits - teacher_log_normalizer
        teacher_top_logits, teacher_top_ids = teacher_logits.max(dim=-1)
        teacher_top_logps = teacher_top_logits - teacher_log_normalizer

        decoded_prompts = self.processing_class.batch_decode(
            prompt_ids.detach().cpu(), skip_special_tokens=True
        )
        decoded_teacher_prompts = self.processing_class.batch_decode(
            teacher_prompt_ids.detach().cpu(), skip_special_tokens=True
        )
        decoded_completions = self.processing_class.batch_decode(
            completion_ids.detach().cpu(), skip_special_tokens=True
        )
        for row_idx in range(completion_ids.shape[0]):
            valid_length = int(completion_mask[row_idx].long().sum().item())
            token_ids = completion_ids[row_idx, :valid_length].detach().cpu().tolist()
            top_ids = teacher_top_ids[row_idx, :valid_length].detach().cpu().tolist()
            divergence = semantic_divergences[row_idx]
            boundary = None
            if divergence is not None:
                boundary = {
                    "token_index": int(divergence.token_index),
                    "repair_token_index": int(divergence.repair_token_index),
                    "reason": divergence.reason,
                }
            record = {
                "schema_version": 1,
                "trace_batch": self._deviation_trace_count,
                "rollout_index": row_idx,
                "prompt_tail": decoded_prompts[row_idx][-500:],
                "teacher_prompt_tail": decoded_teacher_prompts[row_idx][-1200:],
                "completion": decoded_completions[row_idx],
                "valid_length": valid_length,
                "sequence_kept": bool(sequence_keep_mask[row_idx].item()),
                "rule_boundary": boundary,
                "forbidden_reasoning_terms": forbidden_reasoning_terms[row_idx],
                "required_completion_entities": required_completion_entities[row_idx],
                "tokens": [
                    {
                        "index": token_idx,
                        "token_id": int(token_id),
                        "token": self.processing_class.convert_ids_to_tokens(int(token_id)),
                        "behavior_logp": float(behavior_logps[row_idx, token_idx].item()),
                        "teacher_logp": float(teacher_sampled_logps[row_idx, token_idx].item()),
                        "excess": float(
                            behavior_logps[row_idx, token_idx].item()
                            - teacher_sampled_logps[row_idx, token_idx].item()
                        ),
                        "teacher_top_token_id": int(top_ids[token_idx]),
                        "teacher_top_token": self.processing_class.convert_ids_to_tokens(
                            int(top_ids[token_idx])
                        ),
                        "teacher_top_logp": float(
                            teacher_top_logps[row_idx, token_idx].item()
                        ),
                    }
                    for token_idx, token_id in enumerate(token_ids)
                ],
            }
            logger.info(
                "SKE_DEVIATION_TRACE %s",
                json.dumps(record, ensure_ascii=False, separators=(",", ":")),
            )
        self._deviation_trace_count += 1

    @torch.no_grad()
    def _record_old_state_signal_traces(
        self,
        *,
        prompt_ids: torch.Tensor,
        teacher_prompt_ids: torch.Tensor,
        control_teacher_prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        effective_token_mask: torch.Tensor,
        semantic_divergences: list[_SemanticDivergence | None],
        signals: dict[str, torch.Tensor],
    ) -> None:
        """Record paired new/old-state token signals without changing the loss."""
        if self._kg_lift_trace_count >= self.kg_lift_trace_batches:
            return
        expected_shape = completion_ids.shape
        for name, values in signals.items():
            if name == "candidate_ids":
                continue
            if values.shape != expected_shape:
                raise ValueError(f"old-state signal {name!r} has invalid shape {tuple(values.shape)}")
        candidate_ids = signals.get("candidate_ids")
        if candidate_ids is None or candidate_ids.shape != expected_shape:
            raise ValueError("old-state signal trace is missing candidate ids")
        if len(semantic_divergences) != expected_shape[0]:
            raise ValueError("old-state signal semantic boundary batch mismatch")

        decoded_prompts = self.processing_class.batch_decode(
            prompt_ids.detach().cpu(), skip_special_tokens=True
        )
        decoded_teacher_prompts = self.processing_class.batch_decode(
            teacher_prompt_ids.detach().cpu(), skip_special_tokens=True
        )
        decoded_control_prompts = self.processing_class.batch_decode(
            control_teacher_prompt_ids.detach().cpu(), skip_special_tokens=True
        )
        decoded_completions = self.processing_class.batch_decode(
            completion_ids.detach().cpu(), skip_special_tokens=True
        )
        scalar_names = [name for name in signals if name != "candidate_ids"]
        for row_idx in range(expected_shape[0]):
            valid_length = int(completion_mask[row_idx].long().sum().item())
            divergence = semantic_divergences[row_idx]
            boundary = None
            if divergence is not None:
                boundary = {
                    "token_index": int(divergence.token_index),
                    "repair_token_index": int(divergence.repair_token_index),
                    "reason": divergence.reason,
                }
            token_rows = []
            for token_idx in range(valid_length):
                token_id = int(completion_ids[row_idx, token_idx].item())
                candidate_id = int(candidate_ids[row_idx, token_idx].item())
                row = {
                    "index": token_idx,
                    "token_id": token_id,
                    "token": self.processing_class.convert_ids_to_tokens(token_id),
                    "candidate_token_id": candidate_id,
                    "candidate_token": self.processing_class.convert_ids_to_tokens(candidate_id),
                    "hard_retained": bool(effective_token_mask[row_idx, token_idx].item()),
                }
                row.update(
                    {
                        name: float(signals[name][row_idx, token_idx].item())
                        for name in scalar_names
                    }
                )
                token_rows.append(row)
            record = {
                "schema_version": 1,
                "trace_batch": self._kg_lift_trace_count,
                "rollout_index": row_idx,
                "control_mode": self.kg_lift_control_mode,
                "prompt_tail": decoded_prompts[row_idx][-500:],
                "teacher_prompt_tail": decoded_teacher_prompts[row_idx][-1400:],
                "control_teacher_prompt_tail": decoded_control_prompts[row_idx][-1400:],
                "completion": decoded_completions[row_idx],
                "valid_length": valid_length,
                "rule_boundary": boundary,
                "tokens": token_rows,
            }
            logger.info(
                "SKE_OLD_STATE_SIGNAL_TRACE %s",
                json.dumps(record, ensure_ascii=False, separators=(",", ":")),
            )
        self._kg_lift_trace_count += 1

    @torch.no_grad()
    def _record_full_ppl_suffix_credit_trace(
        self,
        *,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        teacher_prompt_ids: torch.Tensor,
        teacher_prompt_mask: torch.Tensor,
        teacher_logits: torch.Tensor,
        sequence_keep_mask: torch.Tensor,
        semantic_divergences: list[_SemanticDivergence | None],
    ) -> None:
        """Measure suffix-dependent Full-PPL credit inside exact prefix clusters."""
        if self._ppl_credit_trace_count >= self.ppl_credit_trace_batches:
            return
        if completion_ids.shape != completion_mask.shape:
            raise ValueError("PPL credit trace completion ids and mask must match")
        if teacher_logits.shape[:2] != completion_ids.shape:
            raise ValueError("PPL credit trace teacher logits do not match completions")
        if teacher_prompt_ids.shape != teacher_prompt_mask.shape:
            raise ValueError("PPL credit trace teacher prompt ids and mask must match")
        if teacher_prompt_ids.shape[0] != completion_ids.shape[0]:
            raise ValueError("PPL credit trace teacher prompt batch does not match completions")
        if completion_ids.shape[0] % self.num_generations != 0:
            raise ValueError("PPL credit trace requires complete rollout groups")

        logps = F.log_softmax(teacher_logits.float(), dim=-1)
        sampled_logps = torch.gather(
            logps, dim=-1, index=completion_ids.unsqueeze(-1)
        ).squeeze(-1)
        valid = completion_mask.bool()
        lengths = valid.long().sum(dim=-1)
        scores = (sampled_logps * valid.float()).sum(dim=-1) / lengths.clamp_min(1)
        group_count = completion_ids.shape[0] // self.num_generations
        weights = torch.softmax(
            scores.view(group_count, self.num_generations)
            / self.teacher_seq_ppl_weight_temperature,
            dim=-1,
        ).reshape(-1)
        records = []
        prompt_fingerprints = []
        for row_idx in range(completion_ids.shape[0]):
            prompt_tokens = teacher_prompt_ids[row_idx][teacher_prompt_mask[row_idx].bool()]
            prompt_fingerprints.append(
                hashlib.sha256(prompt_tokens.detach().cpu().numpy().tobytes()).hexdigest()[:16]
            )
        nominal_group_prompt_counts = []
        for group_idx in range(group_count):
            start = group_idx * self.num_generations
            stop = start + self.num_generations
            nominal_group_prompt_counts.append(len(set(prompt_fingerprints[start:stop])))
        depths = (1, 2, 4, 8, 16, 32)
        for depth in depths:
            clusters: dict[tuple[str, tuple[int, ...]], list[int]] = {}
            for row_idx in range(completion_ids.shape[0]):
                if int(lengths[row_idx].item()) < depth:
                    continue
                prefix_ids = tuple(
                    completion_ids[row_idx, :depth].detach().cpu().tolist()
                )
                key = (prompt_fingerprints[row_idx], prefix_ids)
                clusters.setdefault(key, []).append(row_idx)
            for (prompt_fingerprint, prefix_ids), rows in clusters.items():
                if len(rows) < 2:
                    continue
                nominal_groups = sorted({row // self.num_generations for row in rows})
                if len(nominal_groups) != 1:
                    logger.warning(
                        "identical teacher prompt spans multiple nominal PPL groups: %s",
                        nominal_groups,
                    )
                group_idx = nominal_groups[0]
                index = torch.tensor(rows, device=completion_ids.device)
                prefix_score = sampled_logps[index, :depth].mean(dim=-1)
                cluster_scores = scores[index]
                cluster_weights = weights[index]
                valid_suffix = torch.tensor(
                    [
                        semantic_divergences[row] is None
                        and bool(sequence_keep_mask[row].item())
                        for row in rows
                    ],
                    dtype=torch.bool,
                    device=completion_ids.device,
                )
                records.append(
                    {
                        "group": group_idx,
                        "nominal_groups": nominal_groups,
                        "teacher_prompt_fingerprint": prompt_fingerprint,
                        "depth": depth,
                        "cluster_size": len(rows),
                        "prefix": self.processing_class.decode(
                            list(prefix_ids), skip_special_tokens=True
                        ),
                        "prefix_score_range": float(
                            (prefix_score.max() - prefix_score.min()).item()
                        ),
                        "full_score_std": float(
                            cluster_scores.float().std(unbiased=False).item()
                        ),
                        "full_scores": cluster_scores.detach().cpu().tolist(),
                        "full_weights": cluster_weights.detach().cpu().tolist(),
                        "valid_suffix": valid_suffix.detach().cpu().tolist(),
                        "weight_mass": float(cluster_weights.sum().item()),
                        "uniform_mass": len(rows) / self.num_generations,
                    }
                )
        logger.info(
            "SKE_PPL_SUFFIX_CREDIT_TRACE %s",
            json.dumps(
                {
                    "schema_version": 1,
                    "trace_batch": self._ppl_credit_trace_count,
                    "num_generations": self.num_generations,
                    "nominal_group_prompt_counts": nominal_group_prompt_counts,
                    "clusters": records,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        self._ppl_credit_trace_count += 1

    @torch.no_grad()
    def _compute_teacher_entropy_weight(
        self,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        sequence_keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token weights from teacher entropy."""
        teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
        teacher_probs = teacher_log_probs.exp()
        entropy = -(teacher_probs * teacher_log_probs).sum(dim=-1)
        keep_weight = torch.ones_like(entropy)

        base_valid_mask = mask.bool()
        keep_weight = keep_weight * base_valid_mask.float()

        valid_entropy = entropy[base_valid_mask]
        if not self._teacher_token_entropy_threshold_auto_initialized and valid_entropy.numel() > 0:
            if self.teacher_entropy_mask_threshold is None:
                self.teacher_entropy_mask_threshold = max(0.8, valid_entropy.mean().item())
            self._teacher_token_entropy_threshold_auto_initialized = True
        seq_keep_mask = sequence_keep_mask.bool() if sequence_keep_mask is not None else torch.ones(mask.shape[0], dtype=torch.bool, device=mask.device)
        token_valid_mask = base_valid_mask & seq_keep_mask.unsqueeze(-1)
        keep_weight = keep_weight * token_valid_mask.to(keep_weight.dtype)

        masked_token_ratio = 0.0

        valid_keep_weight = keep_weight[base_valid_mask]
        if valid_entropy.numel() > 0:
            entropy_quantiles = torch.quantile(
                valid_entropy.float(),
                torch.tensor([0.25, 0.5, 0.75], device=valid_entropy.device),
            )
            token_entropy_stats = {
                "teacher_entropy_mask_threshold_cfg": self.teacher_entropy_mask_threshold,
                "teacher_entropy_mask_ratio_actual": masked_token_ratio,
                "teacher_entropy_mean": valid_entropy.mean().item(),
                "teacher_entropy_max": valid_entropy.max().item(),
                "teacher_entropy_p25": entropy_quantiles[0].item(),
                "teacher_entropy_p50": entropy_quantiles[1].item(),
                "teacher_entropy_p75": entropy_quantiles[2].item(),
                "teacher_entropy_keep_ratio": valid_keep_weight.mean().item(),
            }
            self.latest_teacher_entropy_stats.update(token_entropy_stats)
            self._accumulate_running_stats(token_entropy_stats)

        return keep_weight.to(teacher_logits.dtype)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        running_stats = self._flush_running_stats()
        if running_stats:
            logs = {**logs, **running_stats}
        super().log(logs, start_time=start_time)

    def _single_step_decomposition_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
        sequence_keep_mask: torch.Tensor | None = None,
        textual_weight: torch.Tensor | None = None,
        teacher_sequence_ppl_mask: torch.Tensor | None = None,
        importance_ratio: torch.Tensor | None = None,
        prefix_weights: torch.Tensor | None = None,
        probabilistic_weight: torch.Tensor | None = None,
        semantic_weight: torch.Tensor | None = None,
        task_loss_weights=None,
        reduction: str = "batchmean",
    ):
        """Apply the three supervision weights to token-level distillation."""
        if prefix_weights is None:
            if self.teacher_sequence_ppl_scope == "clean_prefix":
                if teacher_sequence_ppl_mask is None:
                    raise ValueError(
                        "clean_prefix sequence-PPL scope requires a dedicated PPL mask"
                    )
                if teacher_sequence_ppl_mask.shape != mask.shape:
                    raise ValueError("teacher sequence-PPL mask must match completion mask")
                sequence_ppl_mask = teacher_sequence_ppl_mask.bool() & mask.bool()
            else:
                if teacher_sequence_ppl_mask is not None:
                    raise ValueError(
                        "dedicated teacher sequence-PPL mask is only valid for clean_prefix"
                    )
                sequence_ppl_mask = resolve_teacher_sequence_ppl_mask(
                    completion_mask=mask,
                    token_keep_mask=textual_weight,
                    scope=self.teacher_sequence_ppl_scope,
                )
            sequence_weight = self._compute_teacher_sequence_ppl_weight(
                teacher_logits=teacher_logits,
                labels=labels,
                mask=sequence_ppl_mask,
            )
            self._accumulate_running_stats(
                {
                    "teacher_seq_ppl_corrective_prefix_scope_cfg": float(
                        self.teacher_sequence_ppl_scope
                        in {"corrective_prefix", "clean_prefix"}
                    ),
                    "teacher_seq_ppl_clean_prefix_scope_cfg": float(
                        self.teacher_sequence_ppl_scope == "clean_prefix"
                    ),
                    "teacher_seq_ppl_scored_token_ratio": (
                        sequence_ppl_mask.float().sum()
                        / mask.float().sum().clamp_min(1.0)
                    ).item(),
                }
            )
            entropy_weight = mask.to(dtype=teacher_logits.dtype)
            entropy_weight = entropy_weight * sequence_keep_mask.unsqueeze(-1).to(entropy_weight.dtype)
        else:
            if prefix_weights.shape != mask.shape or prefix_weights.requires_grad:
                raise ValueError("prefix_weights must be detached and match the completion mask")
            sequence_weight = None
            entropy_weight = prefix_weights.to(dtype=teacher_logits.dtype)
        if textual_weight is not None:
            if textual_weight.shape != mask.shape:
                raise ValueError(
                    f"textual_weight shape {tuple(textual_weight.shape)} does not match completion mask "
                    f"{tuple(mask.shape)}"
                )
            entropy_weight = entropy_weight * textual_weight.to(entropy_weight.dtype)
        # The token-level factor is the textual mask times the two soft weights.
        token_multiplier = probabilistic_weight
        if semantic_weight is not None:
            token_multiplier = (
                semantic_weight if token_multiplier is None else token_multiplier * semantic_weight
            )
        if token_multiplier is not None:
            if token_multiplier.shape != mask.shape or token_multiplier.requires_grad:
                raise ValueError(
                    "token_multiplier must be detached and match the completion mask"
                )
            if prefix_weights is not None:
                raise ValueError("token_multiplier cannot be combined with prefix_weights")
            if self.kg_lift_ppl_group_normalize:
                if sequence_weight is None:
                    raise ValueError(
                        "PPL-group soft normalization requires sequence weights"
                    )
                token_multiplier, group_soft_stats = normalize_multiplier_by_ppl_group(
                    multiplier=token_multiplier,
                    valid_mask=entropy_weight.bool() & mask.bool(),
                    sequence_weight=sequence_weight,
                    num_generations=self.num_generations,
                    grouping=self.teacher_sequence_ppl_grouping,
                )
                self._accumulate_running_stats(group_soft_stats)
            entropy_weight = entropy_weight * token_multiplier.to(entropy_weight.dtype)
        if self.rkl_top_k > 0:
            top_k = min(self.rkl_top_k, teacher_logits.shape[-1])
            teacher_topk_indices = teacher_logits.topk(top_k, dim=-1).indices
            student_topk_indices = student_logits.topk(top_k, dim=-1).indices
            union_indices, union_valid_mask, union_size = self._build_compact_topk_union_indices(
                teacher_topk_indices=teacher_topk_indices,
                student_topk_indices=student_topk_indices,
            )

            student_union_logits = torch.gather(student_logits, dim=-1, index=union_indices)
            teacher_union_logits = torch.gather(teacher_logits, dim=-1, index=union_indices)
            neg_inf = torch.finfo(student_union_logits.dtype).min
            student_union_logits = student_union_logits.masked_fill(~union_valid_mask, neg_inf)
            teacher_union_logits = teacher_union_logits.masked_fill(~union_valid_mask, neg_inf)
            student_union_log_probs = F.log_softmax(student_union_logits, dim=-1)
            teacher_union_log_probs = F.log_softmax(teacher_union_logits, dim=-1)
            if self.use_forward_kl:
                pointwise_kl = F.kl_div(
                    student_union_log_probs,
                    teacher_union_log_probs,
                    reduction="none",
                    log_target=True,
                )
            else:
                pointwise_kl = F.kl_div(
                    teacher_union_log_probs,
                    student_union_log_probs,
                    reduction="none",
                    log_target=True,
                )
            pointwise_kl = torch.where(
                union_valid_mask,
                pointwise_kl,
                torch.zeros((), dtype=pointwise_kl.dtype, device=pointwise_kl.device),
            ).sum(dim=-1)
            reg_loss = pointwise_kl
            union_size = union_size.clamp_min(1).to(reg_loss.dtype)
            valid_union_size = union_size[mask] if mask is not None else union_size
            self.latest_rkl_topk_stats = {}
            if valid_union_size.numel() > 0:
                self.latest_rkl_topk_stats = {
                    "union_size_mean": valid_union_size.float().mean().item(),
                }
                self._accumulate_running_stats(self.latest_rkl_topk_stats)
            # reg_loss = reg_loss / union_size
        else:
            self.latest_rkl_topk_stats = {}
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
            if self.use_forward_kl:
                reg_loss = F.kl_div(
                    student_log_probs,
                    teacher_log_probs,
                    reduction="none",
                    log_target=True,
                ).sum(dim=-1)
            else:
                reg_loss = F.kl_div(
                    teacher_log_probs,
                    student_log_probs,
                    reduction="none",
                    log_target=True,
                ).sum(dim=-1)

        if task_loss_weights is not None:
            from .task_loss_weighting import weight_loss_rows
            reg_loss = weight_loss_rows(reg_loss, task_loss_weights)
        weighted_reg_loss = reg_loss * entropy_weight
        if sequence_weight is not None:
            weighted_reg_loss = weighted_reg_loss * sequence_weight.unsqueeze(-1).to(weighted_reg_loss.dtype)
        if importance_ratio is not None:
            weighted_reg_loss = weighted_reg_loss * importance_ratio.to(weighted_reg_loss.dtype)

        reg_loss = weighted_reg_loss[mask]
        if prefix_weights is not None:
            prompt_group_count = mask.shape[0] // self.num_generations
            if prompt_group_count <= 0 or mask.shape[0] % self.num_generations != 0:
                raise ValueError("token-wise loss batch does not contain complete rollout groups")
            if reduction == "batchmean":
                return reg_loss.sum() / prompt_group_count
            if reduction == "sum":
                return reg_loss.sum()
            if reduction == "mean":
                return reg_loss.mean()
            return reg_loss

        total_weight = entropy_weight * sequence_weight.unsqueeze(-1).to(entropy_weight.dtype)
        weight_denom = total_weight[mask].sum().clamp_min(1e-8)

        if reduction == "batchmean":
            return reg_loss.sum() / weight_denom
        if reduction == "sum":
            return reg_loss.sum()
        if reduction == "mean":
            return reg_loss.mean()
        return reg_loss


    def _generate_and_score_completions(self, inputs: list[dict[str, torch.Tensor | Any]]):

        if _has_adapter(self.model, self.teacher_adapter_name):
            raise RuntimeError("Teacher adapter must not be attached during generation; vLLM should only see the student adapter.")
        _activate_adapter(self.model, self.student_adapter_name, trainable=True)
        if self._semantic_retry_inputs is not None:
            raise RuntimeError("semantic retry generation metadata leaked across batches")
        self._semantic_retry_inputs = inputs
        try:
            output = super()._generate_and_score_completions(inputs)
        finally:
            self._semantic_retry_inputs = None
        output["teacher_prompt_ids"] = torch.stack([i["teacher_prompt_ids"] for i in inputs]).to(output["completion_ids"].device)
        output["teacher_prompt_mask"] = torch.stack([i["teacher_prompt_mask"] for i in inputs]).to(output["completion_mask"].device)
        control_ids = [i.get("control_teacher_prompt_ids") for i in inputs]
        control_masks = [i.get("control_teacher_prompt_mask") for i in inputs]
        if any(item is not None for item in control_ids):
            if any(item is None for item in control_ids) or any(item is None for item in control_masks):
                raise ValueError("control teacher prompt tensors must be present for the whole batch")
            output["control_teacher_prompt_ids"] = torch.stack(control_ids).to(
                output["completion_ids"].device
            )
            output["control_teacher_prompt_mask"] = torch.stack(control_masks).to(
                output["completion_mask"].device
            )
        output["forbidden_reasoning_terms"] = [
            i.get("forbidden_reasoning_terms", []) for i in inputs
        ]
        output["required_completion_entities"] = [
            i.get("required_completion_entities", []) for i in inputs
        ]
        if any("opd_task_loss_weight" in item for item in inputs):
            output["opd_task_loss_weights"] = torch.tensor(
                [item["opd_task_loss_weight"] for item in inputs],
                dtype=torch.float32, device=output["completion_mask"].device,
            )
            logger.info("STAGE3_TASK_WEIGHT_BATCH weights=%s",
                        [item["opd_task_loss_weight"] for item in inputs])
        return output


    def _validate_teacher_prompt_groups(self, batch: dict[str, Any]) -> None:
        prompt_ids = batch.get("teacher_prompt_ids")
        prompt_mask = batch.get("teacher_prompt_mask")
        if not isinstance(prompt_ids, torch.Tensor) or not isinstance(
            prompt_mask, torch.Tensor
        ):
            raise RuntimeError(
                "teacher_prompt_aligned PPL requires teacher prompt tensors"
            )
        if prompt_ids.shape != prompt_mask.shape or prompt_ids.ndim != 2:
            raise RuntimeError("teacher prompt ids and mask must be matching rank-2 tensors")
        if prompt_ids.shape[0] % self.num_generations != 0:
            raise RuntimeError(
                "teacher_prompt_aligned PPL found an incomplete rollout group"
            )
        for start in range(0, prompt_ids.shape[0], self.num_generations):
            fingerprints = set()
            for row in range(start, start + self.num_generations):
                tokens = prompt_ids[row][prompt_mask[row].bool()]
                fingerprints.add(tuple(tokens.detach().cpu().tolist()))
            if len(fingerprints) != 1:
                raise RuntimeError(
                    "teacher_prompt_aligned PPL found multiple prompts inside one "
                    "rollout group"
                )

    def _prepare_inputs(self, generation_batch: dict[str, torch.Tensor | Any]):
        if self.teacher_sequence_ppl_grouping != "teacher_prompt_aligned":
            return super()._prepare_inputs(generation_batch)
        mode = "train" if self.model.training else "eval"
        if mode != "train":
            return super()._prepare_inputs(generation_batch)

        generate_every = self.args.steps_per_generation * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            generation_batch = self._generate_and_score_completions(generation_batch)
            generation_batch = split_pixel_values_by_grid(generation_batch)
            self._validate_teacher_prompt_groups(generation_batch)
            generation_batch = shuffle_generation_groups(
                generation_batch,
                num_generations=self.num_generations,
            )
            generation_batches = split_tensor_dict(
                generation_batch, self.args.steps_per_generation
            )
            for batch in generation_batches:
                self._validate_teacher_prompt_groups(batch)
            self._buffered_inputs = [
                unsplit_pixel_values_by_grid(batch) for batch in generation_batches
            ]
            logger.info(
                "teacher sequence-PPL grouping=teacher_prompt_aligned "
                "generation_rows=%d microbatches=%d",
                len(generation_batch["completion_ids"]),
                len(generation_batches),
            )
        return self._buffered_inputs[self._step % self.args.steps_per_generation]


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        _ensure_unsloth_training_mode(
            model,
            use_gradient_checkpointing=getattr(self.args, "gradient_checkpointing", True),
        )
        input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        teacher_input_ids = torch.cat([inputs["teacher_prompt_ids"], inputs["completion_ids"]], dim=1)
        teacher_attention_mask = torch.cat([inputs["teacher_prompt_mask"], inputs["completion_mask"]], dim=1)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        # Compute teacher output first so its inference-only activations do not overlap
        # with the student's autograd graph and inflate peak memory.
        model.eval()
        semantic_weight = None
        hyperbolic_scores = None
        with _temporary_disable_adapter(model):
            with torch.inference_mode():
                teacher_outputs = model(
                    input_ids=teacher_input_ids,
                    attention_mask=teacher_attention_mask,
                    use_cache=False,
                )
                if self.hyperbolic_controller is not None:
                    semantic_weight, hyperbolic_scores = self.hyperbolic_controller.compute(inputs)

        if semantic_weight is not None:
            # The student loss may save this weight for backward; make an ordinary
            # detached tensor outside inference_mode, rather than an inference tensor.
            semantic_weight = semantic_weight.clone()

        control_prompt_ids = inputs.get("control_teacher_prompt_ids")
        control_prompt_mask = inputs.get("control_teacher_prompt_mask")
        if control_prompt_ids is None or control_prompt_mask is None:
            raise RuntimeError("Old-state control prompts are required for Lag-1")
        control_teacher_input_ids = torch.cat([control_prompt_ids, inputs["completion_ids"]], dim=1)
        control_teacher_attention_mask = torch.cat([control_prompt_mask, inputs["completion_mask"]], dim=1)
        with _temporary_disable_adapter(model), torch.inference_mode():
            (
                teacher_union_token_ids,
                teacher_union_valid_mask,
                new_teacher_union_logps,
                old_control_union_logps,
                new_teacher_sampled_logps,
                control_sampled_logps,
            ) = _compute_projected_teacher_union_microbatched(
                model=model,
                new_teacher_logits=teacher_outputs.logits[
                    :, inputs["teacher_prompt_ids"].shape[1] - 1 : -1, :
                ],
                control_input_ids=control_teacher_input_ids,
                control_attention_mask=control_teacher_attention_mask,
                control_prompt_length=control_prompt_ids.shape[1],
                top_k=self.kg_lift_top_k,
                temperature=self.kd_temperature,
                microbatch_size=self.projected_control_microbatch_size,
                sampled_token_ids=inputs["completion_ids"],
            )

        _ensure_unsloth_training_mode(
            model,
            use_gradient_checkpointing=getattr(self.args, "gradient_checkpointing", True),
        )
        model.train()
        _activate_student_teacher_state(model, self.student_adapter_name, self.teacher_adapter_name)

        # Compute student output after teacher inference to reduce peak memory.
        student_outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

        # Slice the logits for the generated tokens using the inputs["prompts"] lengths
        prompt_lengths = inputs["prompt_ids"].shape[1]
        teacher_prompt_lengths = inputs["teacher_prompt_ids"].shape[1]
        student_logits = student_outputs.logits[:, prompt_lengths - 1 : -1, :]
        teacher_logits = teacher_outputs.logits[:, teacher_prompt_lengths - 1 : -1, :]
        shifted_labels = input_ids[:, prompt_lengths:]

        # Apply temperature scaling
        student_logits = student_logits / self.kd_temperature
        teacher_logits = teacher_logits / self.kd_temperature

        mask = inputs["completion_mask"].bool()
        sequence_keep_mask = self._prepare_repetition_filter(
            completion_ids=inputs["completion_ids"],
            completion_mask=inputs["completion_mask"],
        )
        sequence_keep_mask = sequence_keep_mask.to(mask.device)
        textual_mask, semantic_divergences = self._prepare_textual_prefix_mask(
            completion_ids=inputs["completion_ids"],
            completion_mask=inputs["completion_mask"],
            forbidden_reasoning_terms=inputs.get("forbidden_reasoning_terms", []),
            required_completion_entities=inputs.get("required_completion_entities", []),
        )
        textual_weight = textual_mask.to(mask.device)
        effective_token_mask = mask & sequence_keep_mask.unsqueeze(-1) & textual_weight
        self._accumulate_running_stats(
            {
                "combined_sequence_keep_ratio": sequence_keep_mask.float().mean().item(),
                "combined_token_keep_ratio": (
                    effective_token_mask.float().sum() / mask.float().sum().clamp_min(1.0)
                ).item(),
            }
        )

        if self.kg_lift_trace_batches > self._kg_lift_trace_count:
            if control_sampled_logps is None or new_teacher_sampled_logps is None:
                raise RuntimeError("old-state signal trace is missing sampled-token scores")
            control_teacher_prompt_ids = inputs.get("control_teacher_prompt_ids")
            if control_teacher_prompt_ids is None:
                raise RuntimeError("old-edge-swap trace is missing its control prompt")
            signal_components = {
                "candidate_ids": shifted_labels,
                "sampled_old_logp": control_sampled_logps,
                "sampled_new_logp": new_teacher_sampled_logps,
            }
            if (
                teacher_union_token_ids is None
                or teacher_union_valid_mask is None
                or new_teacher_union_logps is None
                or old_control_union_logps is None
            ):
                raise RuntimeError("old-state signal trace is missing teacher-union scores")
            signal_components.update(
                compute_projected_student_old_alignment(
                    student_logits=student_logits,
                    teacher_union_token_ids=teacher_union_token_ids,
                    teacher_union_valid_mask=teacher_union_valid_mask,
                    new_teacher_union_logps=new_teacher_union_logps,
                    old_control_union_logps=old_control_union_logps,
                )
            )
            # The train-time projected-dual controller conditions all three
            # distributions on the top-k union.  Preserve those exact tensor
            # components in diagnostic traces as well; the legacy unprefixed
            # fields above intentionally remain full-vocabulary normalized.
            signal_components.update(
                {
                    f"conditional_{name}": values
                    for name, values in compute_projected_student_old_alignment(
                        student_logits=student_logits,
                        teacher_union_token_ids=teacher_union_token_ids,
                        teacher_union_valid_mask=teacher_union_valid_mask,
                        new_teacher_union_logps=new_teacher_union_logps,
                        old_control_union_logps=old_control_union_logps,
                        normalize_over_projection=True,
                    ).items()
                }
            )
            self._record_old_state_signal_traces(
                prompt_ids=inputs["prompt_ids"],
                teacher_prompt_ids=inputs["teacher_prompt_ids"],
                control_teacher_prompt_ids=control_teacher_prompt_ids,
                completion_ids=inputs["completion_ids"],
                completion_mask=inputs["completion_mask"],
                effective_token_mask=effective_token_mask,
                semantic_divergences=semantic_divergences,
                signals=signal_components,
            )

        if self.deviation_trace_batches > self._deviation_trace_count:
            behavior_logps_for_trace = _extract_unsloth_aligned_old_logps(
                old_per_token_logps=inputs.get("old_per_token_logps"),
                prompt_ids=inputs["prompt_ids"],
                teacher_prompt_ids=inputs["teacher_prompt_ids"],
                completion_ids=inputs["completion_ids"],
                prompt_mask=inputs["prompt_mask"],
                completion_mask=inputs["completion_mask"],
                pad_token_id=self.processing_class.pad_token_id,
            )
            raw_teacher_completion_logits = teacher_outputs.logits[
                :, teacher_prompt_lengths - 1 : -1, :
            ]
            self._record_teacher_student_deviation_traces(
                prompt_ids=inputs["prompt_ids"],
                completion_ids=inputs["completion_ids"],
                completion_mask=inputs["completion_mask"],
                behavior_logps=behavior_logps_for_trace,
                teacher_logits=raw_teacher_completion_logits,
                sequence_keep_mask=sequence_keep_mask,
                semantic_divergences=semantic_divergences,
                forbidden_reasoning_terms=inputs.get("forbidden_reasoning_terms", []),
                required_completion_entities=inputs.get(
                    "required_completion_entities", []
                ),
            )

        if self.ppl_credit_trace_batches > self._ppl_credit_trace_count:
            self._record_full_ppl_suffix_credit_trace(
                completion_ids=inputs["completion_ids"],
                completion_mask=inputs["completion_mask"],
                teacher_prompt_ids=inputs["teacher_prompt_ids"],
                teacher_prompt_mask=inputs["teacher_prompt_mask"],
                teacher_logits=teacher_outputs.logits[
                    :, teacher_prompt_lengths - 1 : -1, :
                ],
                sequence_keep_mask=sequence_keep_mask,
                semantic_divergences=semantic_divergences,
            )

        if self.rkl_advantage:
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
            student_log_probs_on_labels = torch.gather(student_log_probs, dim=-1, index=shifted_labels.unsqueeze(-1)).squeeze(-1)
            teacher_log_probs_on_labels = torch.gather(teacher_log_probs, dim=-1, index=shifted_labels.unsqueeze(-1)).squeeze(-1)
            reverse_kl_advantage = self._compute_advantage(
                student_log_probs_on_labels=student_log_probs_on_labels,
                teacher_log_probs_on_labels=teacher_log_probs_on_labels,
                mask=mask,
            ).detach()

            reverse_kl_advantage = _expand_token_level_advantages_for_unsloth(
                advantages=reverse_kl_advantage,
                prompt_mask=inputs["prompt_mask"],
                completion_mask=inputs["completion_mask"],
                max_left_pad=inputs.get("max_left_pad", 0),
            )
            base_advantages = inputs["advantages"]
            if base_advantages.dim() == 1:
                base_advantages = base_advantages.unsqueeze(1)
            elif base_advantages.dim() == 2:
                base_advantages = _expand_token_level_advantages_for_unsloth(
                    advantages=base_advantages,
                    prompt_mask=inputs["prompt_mask"],
                    completion_mask=inputs["completion_mask"],
                    max_left_pad=inputs.get("max_left_pad", 0),
                )
            inputs["advantages"] = base_advantages + reverse_kl_advantage

        loss = None

        # Compute loss
        if self.single_step_decomposition:
            importance_ratio = None
            old_per_token_logps = inputs.get("old_per_token_logps")
            sampling_per_token_logps = inputs.get("sampling_per_token_logps")
            importance_delta = None
            if (
                self.use_vllm
                and self.vllm_importance_sampling_correction
            ):
                importance_ratio, importance_delta = _compute_unsloth_aligned_importance_ratio(
                    old_per_token_logps=old_per_token_logps,
                    sampling_per_token_logps=sampling_per_token_logps,
                    prompt_ids=inputs["prompt_ids"],
                    completion_ids=inputs["completion_ids"],
                    prompt_mask=inputs["prompt_mask"],
                    completion_mask=inputs["completion_mask"],
                    pad_token_id=self.processing_class.pad_token_id,
                    cap=self.vllm_importance_sampling_cap,
                )
                if hasattr(self, "_metrics") and importance_ratio is not None:
                    mode = "train" if self.model.training else "eval"
                    with torch.no_grad():
                        masked_delta = importance_delta[mask]
                        masked_ratio = importance_ratio[mask]
                        zero = torch.tensor(0.0, device=mask.device)
                        mean_delta = masked_delta.mean() if masked_delta.numel() > 0 else zero
                        max_delta = masked_delta.max() if masked_delta.numel() > 0 else zero
                        mean_ratio = masked_ratio.mean() if masked_ratio.numel() > 0 else zero
                        max_ratio = masked_ratio.max() if masked_ratio.numel() > 0 else zero
                    self._metrics[mode]["sampling/sampling_logp_difference/mean"].append(self.accelerator.gather(mean_delta).mean().item())
                    self._metrics[mode]["sampling/sampling_logp_difference/max"].append(self.accelerator.gather(max_delta).max().item())
                    self._metrics[mode]["sampling/importance_sampling_ratio/mean"].append(self.accelerator.gather(mean_ratio).mean().item())
                    self._metrics[mode]["sampling/importance_sampling_ratio/max"].append(self.accelerator.gather(max_ratio).max().item())

            prefix_weights = None
            teacher_sequence_ppl_mask = None
            if self.teacher_sequence_ppl_scope == "clean_prefix":
                first_error_token_indices = [
                    (
                        None
                        if divergence is None
                        or divergence.reason.startswith("path_missing:")
                        else divergence.repair_token_index
                    )
                    for divergence in semantic_divergences
                ]
                teacher_sequence_ppl_mask = build_clean_prefix_ppl_mask(
                    completion_mask=mask,
                    first_error_token_indices=first_error_token_indices,
                ).to(mask.device)

            kg_lift_valid_mask, eligibility_stats = (
                restrict_soft_mask_to_untruncated_rollouts(
                    effective_token_mask=effective_token_mask,
                    completion_mask=mask,
                    enabled=self.kg_lift_untruncated_only,
                )
            )
            if (
                teacher_union_token_ids is None
                or teacher_union_valid_mask is None
                or new_teacher_union_logps is None
                or old_control_union_logps is None
            ):
                raise RuntimeError(
                    "projected dual-state weighting is missing paired distribution scores"
                )
            if (
                new_teacher_sampled_logps is None
                or control_sampled_logps is None
            ):
                raise RuntimeError(
                    "projected dual-state weighting is missing sampled-token scores"
                )
            probabilistic_weight, kg_lift_stats = (
                compute_projected_dual_state_multiplier(
                    student_logits=student_logits,
                    teacher_union_token_ids=teacher_union_token_ids,
                    teacher_union_valid_mask=teacher_union_valid_mask,
                    new_teacher_union_logps=new_teacher_union_logps,
                    old_control_union_logps=old_control_union_logps,
                    new_teacher_sampled_logps=new_teacher_sampled_logps,
                    old_control_sampled_logps=control_sampled_logps,
                    valid_mask=kg_lift_valid_mask,
                    attenuation_alpha=self.kg_lift_alpha,
                    current_boost_beta=self.kg_lift_current_boost,
                    event_threshold=self.kg_lift_min_raw_score,
                    history_event_threshold=(
                        self.kg_lift_history_min_raw_score
                    ),
                    current_event_threshold=(
                        self.kg_lift_current_min_raw_score
                    ),
                    event_quantile=self.kg_lift_event_quantile,
                    event_scale_quantile=self.kg_lift_event_scale_quantile,
                    top_fraction=self.kg_lift_top_fraction,
                    severity_scale=self.kg_lift_margin_scale,
                    normalize_per_rollout=self.kg_lift_normalize_per_rollout,
                )
            )
            if self.kg_lift_untruncated_only:
                probabilistic_weight = torch.where(
                    effective_token_mask.bool() & ~kg_lift_valid_mask,
                    torch.ones_like(probabilistic_weight),
                    probabilistic_weight,
                )
            kg_lift_stats.update(eligibility_stats)
            self._accumulate_running_stats(kg_lift_stats)

            if semantic_weight is not None:
                if hasattr(self.hyperbolic_controller, "trace_retained"):
                    self.hyperbolic_controller.trace_retained(hyperbolic_scores,effective_token_mask)
                retained_count = effective_token_mask.float().sum().clamp_min(1)
                self._accumulate_running_stats({
                    "hyperbolic_active_retained_fraction": float(((hyperbolic_scores>0)&effective_token_mask).sum()/retained_count),
                    "hyperbolic_mean_retained_score": float((hyperbolic_scores*effective_token_mask).sum()/retained_count),
                    "hyperbolic_mean_retained_factor": float((semantic_weight*effective_token_mask).sum()/retained_count),
                })
                self._hyperbolic_call_count += 1
                if self._hyperbolic_call_count in {1, 5, 20, 40, 80}:
                    logger.info("SKE_HYPERBOLIC_TRACE call=%d active=%d retained=%d score_max=%.6f factor_min=%.6f cached_prompts=%d",
                        self._hyperbolic_call_count, int(((hyperbolic_scores>0)&effective_token_mask).sum()),
                        int(effective_token_mask.sum()), float(hyperbolic_scores.max()),
                        float(semantic_weight.min()), len(self.hyperbolic_controller.cache))
                    if hasattr(self.hyperbolic_controller, "stats"):
                        logger.info("SKE_TEXT_CONE_COST %s", self.hyperbolic_controller.stats)
            single_step_decomposition_loss = self._single_step_decomposition_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                labels=shifted_labels,
                mask=mask,
                sequence_keep_mask=sequence_keep_mask,
                textual_weight=textual_weight,
                teacher_sequence_ppl_mask=teacher_sequence_ppl_mask,
                importance_ratio=importance_ratio,
                prefix_weights=prefix_weights,
                probabilistic_weight=probabilistic_weight,
                semantic_weight=semantic_weight,
                task_loss_weights=inputs.get("opd_task_loss_weights"),
                reduction="batchmean",
            )

            loss = loss + single_step_decomposition_loss if loss is not None else single_step_decomposition_loss

        # Empty cache
        empty_cache()

        # Return loss
        return (loss, student_outputs) if return_outputs else loss


def _print_completions_dummy_reward_func(prompts, completions, **kwargs):
    # Only print completion content
    for idx, (prompt, completion) in enumerate(zip(prompts, completions)):
        logger.info("-" * 20)
        for i in range(len(completion)):
            if completion[i]["role"] == "assistant":
                completion_content = completion[i]["content"]
                break
        logger.info("-" * 20)
        logger.info(f"prompt {idx}: {prompt}")
        logger.info(f"completion {idx}: {completion_content}")

    return [1.0 for _ in completions]


def _apply_stage3_on_policy(
    *,
    student_model,
    tokenizer,
    requests,
    raw_num_edits,
    hparams,
    edit_item=None,
):
    knowledge_edit_data = []
    for r in requests:
        knowledge_edit_data.append(
            {
                "question": r["question"],
                "prompt_variant": r.get("prompt_variant", "stage2_sft"),
                "forbidden_reasoning_terms": r.get("forbidden_reasoning_terms", []),
                "required_completion_entities": r.get("required_completion_entities", []),
                "student_prompt_msg": r["student_prompt_msg"],
                "teacher_prompt_msg": r["teacher_prompt_msg"],
                "control_teacher_prompt_msg": r.get("control_teacher_prompt_msg"),
            }
        )
        if "opd_task_loss_weight" in r:
            knowledge_edit_data[-1]["opd_task_loss_weight"] = r["opd_task_loss_weight"]
    knowledge_edit_data *= hparams.stage3_data_replica_times
    dataset = Dataset.from_list(knowledge_edit_data)
    logger.info(f"Stage3 Dataset size: {len(dataset)}")
    num_edits = int(raw_num_edits)
    if hparams.stage3_max_steps is not None:
        stage3_max_steps = int(hparams.stage3_max_steps)
    else:
        stage3_max_steps = int(hparams.stage3_max_steps_base + max(num_edits - 1, 0) * hparams.stage3_max_steps_per_extra_edit)
    configured_warmup_steps = getattr(hparams, "stage3_warmup_steps", None)
    stage3_warmup_steps = (
        max(1, round(stage3_max_steps * 0.2))
        if configured_warmup_steps is None
        else int(configured_warmup_steps)
    )
    if stage3_warmup_steps > stage3_max_steps:
        raise ValueError(
            "stage3_warmup_steps cannot exceed stage3_max_steps: "
            f"warmup={stage3_warmup_steps}, max_steps={stage3_max_steps}"
        )
    logger.info(
        f"Stage3 step schedule: raw_num_edits={num_edits}, expanded_requests={len(requests)}, max_steps={stage3_max_steps}, warmup_steps={stage3_warmup_steps}"
    )
    minillm_config = MiniLLMConfig(
        bf16=True,
        learning_rate=hparams.stage3_learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=stage3_warmup_steps,
        optim="paged_adamw_8bit",
        max_steps=stage3_max_steps,
        max_grad_norm=0.5,
        per_device_train_batch_size=hparams.stage3_per_device_train_batch_size,
        gradient_accumulation_steps=hparams.stage3_gradient_accumulation_steps,
        num_generations=hparams.stage3_num_generations,
        max_completion_length=hparams.stage3_max_completion_length,
        temperature=hparams.stage3_temperature,
        top_p=hparams.stage3_top_p,
        use_vllm=True,
        vllm_importance_sampling_correction=True,
        rkl_advantage=False,
        single_step_decomposition=hparams.stage3_single_step_decomposition,
        report_to="none",
        logging_steps=1,
        save_strategy="no",
        kd_temperature=hparams.stage3_kd_temperature,
        unsloth_grpo_mini_batch=2,
        unsloth_logit_chunk_multiplier=4,
    )
    minillm_config.rkl_top_k = hparams.stage3_rkl_top_k
    minillm_config.repetition_ngram_n = hparams.stage3_repetition_ngram_n
    minillm_config.repetition_tail_window_size = hparams.stage3_repetition_tail_window_size
    minillm_config.repetition_ngram_ratio_threshold = hparams.stage3_repetition_ngram_ratio_threshold
    minillm_config.repetition_corrective_min_span_tokens = (
        hparams.stage3_repetition_corrective_min_span_tokens
    )
    minillm_config.repetition_corrective_min_short_occurrences = (
        hparams.stage3_repetition_corrective_min_short_occurrences
    )
    minillm_config.repetition_corrective_short_span_max_gap_tokens = (
        hparams.stage3_repetition_corrective_short_span_max_gap_tokens
    )
    minillm_config.repetition_corrective_long_span_tokens = (
        hparams.stage3_repetition_corrective_long_span_tokens
    )
    minillm_config.max_rollout_batches = hparams.stage3_max_rollout_batches
    minillm_config.min_valid_rollouts_per_prompt = (
        hparams.stage3_min_valid_rollouts_per_prompt
    )
    minillm_config.fail_on_zero_valid_rollouts = (
        hparams.stage3_fail_on_zero_valid_rollouts
    )
    minillm_config.resampling_trace_limit = hparams.stage3_resampling_trace_limit
    minillm_config.semantic_zero_clean_retry = (
        hparams.stage3_semantic_zero_clean_retry
    )
    minillm_config.filter_forbidden_reasoning_terms = (
        hparams.stage3_filter_forbidden_reasoning_terms
    )
    minillm_config.filter_required_completion_entities = (
        hparams.stage3_filter_required_completion_entities
    )
    minillm_config.prefix_missing_path_boundary = (
        hparams.stage3_prefix_missing_path_boundary
    )
    minillm_config.teacher_sequence_ppl_weighting = (
        hparams.stage3_teacher_sequence_ppl_weighting
    )
    minillm_config.teacher_sequence_ppl_scope = (
        hparams.stage3_teacher_sequence_ppl_scope
    )
    minillm_config.teacher_seq_ppl_weight_temperature = (
        hparams.stage3_teacher_sequence_ppl_weight_temperature
    )
    minillm_config.teacher_sequence_ppl_grouping = (
        hparams.stage3_teacher_sequence_ppl_grouping
    )
    minillm_config.corrective_discourse_markers = list(
        hparams.stage3_textual_corrective_markers
    )
    minillm_config.deviation_trace_batches = hparams.stage3_deviation_trace_batches
    minillm_config.ppl_credit_trace_batches = hparams.stage3_ppl_credit_trace_batches
    minillm_config.prefix_margin_quantile = hparams.stage3_prefix_margin_quantile
    minillm_config.prefix_weight_temperature = hparams.stage3_prefix_weight_temperature
    minillm_config.iw_opd_weight_max = hparams.stage3_iw_opd_weight_max
    minillm_config.hyperbolic_enabled = hparams.stage3_semantic_enabled
    minillm_config.hyperbolic_gamma = hparams.stage3_semantic_gamma
    minillm_config.hyperbolic_text_artifact = hparams.stage3_semantic_cone_artifact
    minillm_config.hyperbolic_text_stride = hparams.stage3_semantic_cone_stride
    minillm_config.hyperbolic_text_case_id = None if edit_item is None else edit_item.get("case_id")
    minillm_config.kg_lift_control_mode = hparams.stage3_probabilistic_control_mode
    minillm_config.kg_lift_trace_batches = hparams.stage3_probabilistic_trace_batches
    minillm_config.kg_lift_candidate_mode = hparams.stage3_probabilistic_candidate_mode
    minillm_config.kg_lift_normalize_per_rollout = (
        hparams.stage3_probabilistic_normalize_per_rollout
    )
    minillm_config.kg_lift_ppl_group_normalize = (
        hparams.stage3_probabilistic_ppl_group_normalize
    )
    minillm_config.kg_lift_top_fraction = hparams.stage3_probabilistic_selection_fraction
    minillm_config.kg_lift_min_raw_score = hparams.stage3_probabilistic_min_raw_score
    minillm_config.kg_lift_history_min_raw_score = (
        hparams.stage3_probabilistic_history_min_raw_score
    )
    minillm_config.kg_lift_current_min_raw_score = (
        hparams.stage3_probabilistic_current_min_raw_score
    )
    minillm_config.kg_lift_event_quantile = hparams.stage3_probabilistic_event_quantile
    minillm_config.kg_lift_event_scale_quantile = (
        hparams.stage3_probabilistic_event_scale_quantile
    )
    minillm_config.kg_lift_top_k = hparams.stage3_probabilistic_top_k
    minillm_config.kg_lift_alpha = hparams.stage3_probabilistic_alpha
    minillm_config.kg_lift_current_boost = hparams.stage3_probabilistic_current_boost
    minillm_config.kg_lift_margin_scale = hparams.stage3_probabilistic_score_scale
    minillm_config.kg_lift_window_tokens = hparams.stage3_probabilistic_window_tokens
    minillm_config.kg_lift_untruncated_only = (
        hparams.stage3_probabilistic_untruncated_only
    )
    minillm_config.oracle_suffix_weight = hparams.stage3_oracle_suffix_weight
    minillm_config.takeover_max_new_tokens = hparams.stage3_takeover_max_new_tokens
    minillm_config.takeover_resume_max_new_tokens = hparams.stage3_takeover_resume_max_new_tokens
    minillm_config.takeover_trace_limit = hparams.stage3_takeover_trace_limit
    minillm_config.use_forward_kl = hparams.stage3_use_forward_kl

    student_model.config.use_cache = True
    callbacks = [LogMetricsToLogFile(stage="rl")]
    trainer = _MyMiniLLMTrainer(
        model=student_model,
        args=minillm_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=_ContextDistillationDataCollator(tokenizer=tokenizer, max_length=1024),
        hyperbolic_references=(build_factual_reference_pairs(edit_item["requested_rewrite"])
            if hparams.stage3_semantic_enabled and hparams.stage3_semantic_gamma > 0 else None),
        reward_funcs=[_print_completions_dummy_reward_func],
        callbacks=callbacks,
    )
    seed_controller = None
    if getattr(hparams, "stage3_rollout_seed_mode", "legacy") != "legacy":
        from .rollout_request_seed import install
        seed_controller = install(
            trainer, mode=hparams.stage3_rollout_seed_mode,
            case_id=None if edit_item is None else edit_item["case_id"],
            base=hparams.stage3_rollout_seed_base,
        )
        logger.info("STAGE3_REQUEST_SEED mode=%s case_id=%s base=%s",
                    hparams.stage3_rollout_seed_mode, edit_item["case_id"],
                    hparams.stage3_rollout_seed_base)
    try:
        trainer.train()
    finally:
        if seed_controller is not None:
            seed_controller.close()
    return student_model


class StopAtLossCallback(TrainerCallback):
    def __init__(
        self,
        stop_loss,
        consecutive_count=2,
    ):
        self.stop_loss = stop_loss
        self.low_loss_count = 0
        self.consecutive_count = consecutive_count

    def on_log(self, args, state, control, logs=None, **kwargs):
        curr_loss = logs.get("loss")
        if curr_loss is not None:
            if curr_loss < self.stop_loss:
                self.low_loss_count += 1
                if self.low_loss_count >= self.consecutive_count:
                    control.should_training_stop = True
            else:
                self.low_loss_count = 0


class LogMetricsToLogFile(TrainerCallback):
    """Callback to log training metrics to a log file"""

    def __init__(self, stage: str = "", *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stage = stage

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            logger.info(f"Step {state.global_step} {self.stage}-Metrics: {logs}")


def _apply_stage2_sft(*, model, tokenizer, requests, hparams, edit_item=None):
    cache_dir = "./cache/causaledit"
    os.makedirs(cache_dir, exist_ok=True)

    cache_tag = _sanitize_for_filename(getattr(hparams, "data_type"))
    cache_tag = f"{cache_tag}.{ORACLE_FULL_MODE}.sampled_kg.task_paths_v1"
    cache_filename = f"rejection_sampling_cache.{cache_tag}.json"

    global _rejection_sampling_cache
    _load_cache_from_disk(cache_dir, cache_filename=cache_filename)

    sft_data_list = []
    unsloth_generation_batch_controller = UnslothGenerationBatchController()
    reward_batch_controller = RewardBatchController()

    for r in requests:

        z_star_by_replica, cache_misses = _resolve_latent_thoughts_for_request(
            model=model,
            tokenizer=tokenizer,
            request=r,
            hparams=hparams,
            generation_batch_controller=unsloth_generation_batch_controller,
            reward_batch_controller=reward_batch_controller,
        )

        task_type = r.get("task_type")
        repeat = 1
        if task_type == "entity_anchor":
            repeat = int(getattr(hparams, "stage2_entity_anchor_repeat", 1))
        elif task_type == "relation_anchor":
            repeat = int(getattr(hparams, "stage2_relation_anchor_repeat", 1))
        for replica_idx in range(hparams.stage2_data_replica_times):
            for _ in range(repeat):
                sft_data_list.append(
                    {
                        "question": r["question"],
                        "z_star": z_star_by_replica[replica_idx],
                        "new_answer": r["new_answer"],
                    }
                )
        # Final cache save
        if cache_misses > 0:
            _save_cache_to_disk(cache_dir, cache_filename=cache_filename)

    sft_dataset = _prepare_sft_dataset(
        sft_data_list,
        tokenizer,
        student_surface_format=getattr(hparams, "student_surface_format", "tagged_v1"),
    )

    lora_model = _get_lora_model(hparams, model)
    lora_model.train()
    sft_config = SFTConfig(
        per_device_train_batch_size=hparams.stage2_batch_size,
        gradient_accumulation_steps=1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=0.1,
        learning_rate=hparams.stage2_learning_rate,
        num_train_epochs=hparams.stage2_num_train_epochs,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="paged_adamw_8bit",
        seed=3407,
        report_to="none",
        completion_only_loss=True,
        dataset_num_proc=2,
        packing=False,
        save_strategy="no",
        remove_unused_columns=True,
    )
    trainer = SFTTrainer(
        model=lora_model,
        processing_class=tokenizer,
        train_dataset=sft_dataset,
        args=sft_config,
        callbacks=[
            StopAtLossCallback(stop_loss=0.35),
            LogMetricsToLogFile(stage="sft"),
        ],
    )
    trainer.train()
    return lora_model


def _stage2_checkpoint_settings() -> tuple[str, str | None]:
    mode = os.environ.get("SKE_STAGE2_CHECKPOINT_MODE", "off").strip().lower()
    if mode not in {"off", "save", "load"}:
        raise ValueError(
            "SKE_STAGE2_CHECKPOINT_MODE must be one of off/save/load, "
            f"got {mode!r}"
        )
    root = os.environ.get("SKE_STAGE2_CHECKPOINT_ROOT")
    if mode != "off" and not root:
        raise ValueError(
            "SKE_STAGE2_CHECKPOINT_ROOT is required when Stage-2 checkpoint mode is enabled"
        )
    return mode, root


def _stage2_checkpoint_paths(*, root: str, edit_item: dict[str, Any] | None) -> tuple[str, str]:
    if edit_item is None or edit_item.get("case_id") is None:
        raise ValueError("shared Stage-2 checkpoints require an edit_item with case_id")
    case_dir = os.path.join(root, f"case{int(edit_item['case_id'])}")
    return os.path.join(case_dir, "adapter.safetensors"), os.path.join(case_dir, "manifest.json")


def _stage2_request_digest(
    requests: list[dict[str, Any]],
    hparams,
    *,
    include_anchor_repeats: bool = True,
) -> str:
    # OPD-only control prompts must not invalidate an otherwise identical
    # Stage-2 adapter. Keep the digest scoped to fields consumed by Stage-2.
    stage2_requests = [
        {
            key: value
            for key, value in request.items()
            if key not in {"control_teacher_reference", "rephrase_prompt", "learning_prompt"}
        }
        for request in requests
    ]
    payload = {
        "model_name": hparams.model_name,
        "stage2_lora_rank": hparams.stage2_lora_rank,
        "stage2_data_replica_times": hparams.stage2_data_replica_times,
        "stage2_num_samples": hparams.stage2_num_samples,
        "stage2_learning_rate": hparams.stage2_learning_rate,
        "stage2_num_train_epochs": hparams.stage2_num_train_epochs,
        "student_surface_format": hparams.student_surface_format,
        "requests": stage2_requests,
    }
    if include_anchor_repeats:
        payload["stage2_entity_anchor_repeat"] = getattr(
            hparams, "stage2_entity_anchor_repeat", 1
        )
        payload["stage2_relation_anchor_repeat"] = getattr(
            hparams, "stage2_relation_anchor_repeat", 1
        )
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _save_stage2_checkpoint(*, model, requests, hparams, edit_item, root: str) -> str:
    weights_path, manifest_path = _stage2_checkpoint_paths(root=root, edit_item=edit_item)
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    snapshot = _snapshot_adapter(model, "default")
    fingerprint = _adapter_fingerprint(snapshot)
    request_digest = _stage2_request_digest(requests, hparams)
    lock = FileLock(f"{weights_path}.lock")
    with lock:
        if os.path.exists(weights_path) or os.path.exists(manifest_path):
            if not (os.path.isfile(weights_path) and os.path.isfile(manifest_path)):
                raise FileExistsError(
                    f"incomplete Stage-2 checkpoint exists for case {edit_item['case_id']}"
                )
            with open(manifest_path, "r", encoding="utf-8") as stream:
                existing = json.load(stream)
            if existing.get("adapter_fingerprint") != fingerprint or existing.get("request_digest") != request_digest:
                raise FileExistsError(
                    f"Stage-2 checkpoint collision for case {edit_item['case_id']}; "
                    "existing weights or training inputs differ"
                )
            logger.info("Shared Stage-2 checkpoint already matches: %s", weights_path)
            return fingerprint

        cpu_state = {
            name: value.detach().cpu().contiguous()
            for name, value in snapshot["state_dict"].items()
        }
        temp_weights = f"{weights_path}.tmp-{os.getpid()}"
        temp_manifest = f"{manifest_path}.tmp-{os.getpid()}"
        save_safetensors(cpu_state, temp_weights)
        manifest = {
            "format_version": 1,
            "storage_type": "lora_state_dict_safetensors",
            "case_id": int(edit_item["case_id"]),
            "adapter_fingerprint": fingerprint,
            "request_digest": request_digest,
            "model_name": hparams.model_name,
        }
        with open(temp_manifest, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temp_weights, weights_path)
        os.replace(temp_manifest, manifest_path)
    logger.info("Saved shared Stage-2 LoRA checkpoint: %s", weights_path)
    return fingerprint


def _load_stage2_checkpoint(*, model, requests, hparams, edit_item, root: str):
    weights_path, manifest_path = _stage2_checkpoint_paths(root=root, edit_item=edit_item)
    if not os.path.isfile(weights_path) or not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"shared Stage-2 checkpoint is missing for case {edit_item.get('case_id')}: {weights_path}"
        )
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    expected_digest = _stage2_request_digest(requests, hparams)
    accepted_digests = {expected_digest}
    if (
        int(getattr(hparams, "stage2_entity_anchor_repeat", 1)) == 1
        and int(getattr(hparams, "stage2_relation_anchor_repeat", 1)) == 1
    ):
        accepted_digests.add(
            _stage2_request_digest(requests, hparams, include_anchor_repeats=False)
        )
    if manifest.get("request_digest") not in accepted_digests:
        raise ValueError(
            f"shared Stage-2 request digest mismatch for case {edit_item.get('case_id')}"
        )
    lora_model = _get_lora_model(hparams, model)
    state_dict = load_safetensors(weights_path, device="cpu")
    load_result = set_peft_model_state_dict(lora_model, state_dict, adapter_name="default")
    unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
    if unexpected:
        raise ValueError(f"unexpected keys while loading shared Stage-2 adapter: {unexpected}")
    snapshot = _snapshot_adapter(lora_model, "default")
    fingerprint = _adapter_fingerprint(snapshot)
    if fingerprint != manifest.get("adapter_fingerprint"):
        raise ValueError(
            f"shared Stage-2 adapter fingerprint mismatch for case {edit_item.get('case_id')}: "
            f"loaded={fingerprint} expected={manifest.get('adapter_fingerprint')}"
        )
    logger.info(
        "Loaded shared Stage-2 LoRA checkpoint case_id=%s sha256=%s path=%s",
        edit_item.get("case_id"), fingerprint, weights_path,
    )
    lora_model.train()
    return lora_model


def _stage2_checkpoint_exists(*, root: str, edit_item: dict[str, Any] | None) -> bool:
    weights_path, manifest_path = _stage2_checkpoint_paths(root=root, edit_item=edit_item)
    weights_exists = os.path.exists(weights_path)
    manifest_exists = os.path.exists(manifest_path)
    if weights_exists != manifest_exists:
        raise FileExistsError(
            f"incomplete Stage-2 checkpoint exists for case {edit_item.get('case_id')}"
        )
    return weights_exists


def _build_stage2_student(
    *, model, tokenizer, requests, hparams, edit_item, checkpoint_mode: str,
    checkpoint_root: str | None,
):
    should_load = checkpoint_mode == "load"
    if checkpoint_mode == "save" and _stage2_checkpoint_exists(
        root=checkpoint_root, edit_item=edit_item,
    ):
        should_load = True
        logger.info(
            "Resuming interrupted case from existing Stage-2 checkpoint case_id=%s",
            edit_item.get("case_id"),
        )
    if should_load:
        return _load_stage2_checkpoint(
            model=model, requests=requests, hparams=hparams,
            edit_item=edit_item, root=checkpoint_root,
        )

    student_model = _apply_stage2_sft(
        model=model, tokenizer=tokenizer, requests=requests,
        hparams=hparams, edit_item=edit_item,
    )
    if checkpoint_mode == "save":
        _save_stage2_checkpoint(
            model=student_model, requests=requests, hparams=hparams,
            edit_item=edit_item, root=checkpoint_root,
        )
    return student_model


def _activate_student_adapter(model, adapter_name: str = "default"):
    return _activate_adapter(model, adapter_name, trainable=True)


def _build_stage3_models(model, tokenizer, requests, hparams, edit_item=None):
    checkpoint_mode, checkpoint_root = _stage2_checkpoint_settings()
    student_model = _build_stage2_student(
        model=model, tokenizer=tokenizer, requests=requests,
        hparams=hparams, edit_item=edit_item,
        checkpoint_mode=checkpoint_mode, checkpoint_root=checkpoint_root,
    )
    logger.info(
        "STAGE2_ADAPTER_FINGERPRINT case_id=%s sha256=%s",
        None if edit_item is None else edit_item.get("case_id"),
        _adapter_fingerprint(_snapshot_adapter(student_model, "default")),
    )
    return student_model


def run_causaledit(model, tokenizer, requests, hparams, edit_item=None):
    logger.info(f"CausalEdit editing_mode={_EDITING_MODE}")

    if edit_item is None:
        raise ValueError("Oracle-Full requires the complete `edit_item`; received None")
    normalized_requests = build_oracle_full_requests(edit_item)
    stage3_requests = _expand_stage3_requests(normalized_requests, hparams)
    raw_num_edits = len(requests)
    if raw_num_edits != len(edit_item["requested_rewrite"]):
        raise ValueError(
            f"Oracle-Full case_id={edit_item.get('case_id')}: request count changed before training: "
            f"pipeline_requests={raw_num_edits}, case_requests={len(edit_item['requested_rewrite'])}"
        )
    stage2_start_time = time.perf_counter()
    student_model = _build_stage3_models(
        model=model,
        tokenizer=tokenizer,
        requests=normalized_requests,
        hparams=hparams,
        edit_item=edit_item,
    )
    stage2_elapsed_seconds = time.perf_counter() - stage2_start_time
    logger.info(f"Stage2 SFT elapsed time: {stage2_elapsed_seconds:.2f} seconds")

    _activate_student_adapter(student_model)

    stage3_start_time = time.perf_counter()
    student_model = _apply_stage3_on_policy(
        student_model=student_model,
        tokenizer=tokenizer,
        requests=stage3_requests,
        raw_num_edits=raw_num_edits,
        hparams=hparams,
        edit_item=edit_item,
    )
    stage3_elapsed_seconds = time.perf_counter() - stage3_start_time
    logger.info(f"Stage3 on-policy elapsed time: {stage3_elapsed_seconds:.2f} seconds")

    _activate_student_adapter(student_model)

    _activate_student_adapter(student_model)
    student_model.eval()
    student_model.config.use_cache = True
    if hasattr(student_model, "gradient_checkpointing_disable"):
        student_model.gradient_checkpointing_disable()

    return student_model
