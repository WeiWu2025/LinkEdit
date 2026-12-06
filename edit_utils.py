"""Apply and score each edit in the LinkEdit main experiment."""

from contextlib import contextmanager
from copy import deepcopy
import datetime
import gc
import json
import logging
import os
from pathlib import Path
import shutil
from time import time
from typing import Optional
import uuid

import torch
from transformers import GenerationConfig
from vllm import SamplingParams, TokensPrompt
from unsloth import FastLanguageModel

logger = logging.getLogger("mine")


def _has_loaded_peft_adapter(model) -> bool:
    peft_config = getattr(model, "peft_config", None)
    return isinstance(peft_config, dict) and bool(peft_config)


def _parse_csv_filter(name: str) -> set[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return set()
    values = {item.strip() for item in raw.split(",")}
    if "" in values:
        raise ValueError(f"{name} contains an empty item: {raw!r}")
    return values


def save_selected_single_edit_adapter(
    edited_model, edit_item, hparams
) -> Optional[Path]:
    """Save a LoRA adapter only for explicitly selected diagnostic cases."""
    selected_sources = _parse_csv_filter("SAVE_EDITED_ADAPTER_SOURCE_CASE_IDS")
    if not selected_sources:
        return None
    kg = edit_item.get("sampled_local_kg") or {}
    source_case_id = str(kg.get("source_case_id", ""))
    if source_case_id not in selected_sources:
        return None
    variant = str((kg.get("sampling") or {}).get("variant_name", ""))
    selected_variants = _parse_csv_filter("SAVE_EDITED_ADAPTER_VARIANTS")
    if selected_variants and variant not in selected_variants:
        return None
    root_raw = os.environ.get("EDITED_ADAPTER_ROOT", "").strip()
    if not root_raw:
        raise ValueError(
            "EDITED_ADAPTER_ROOT is required when SAVE_EDITED_ADAPTER_SOURCE_CASE_IDS is set"
        )
    if not _has_loaded_peft_adapter(edited_model):
        raise TypeError(
            "selected single-edit checkpoint requested, but edited model has no PEFT adapter"
        )

    case_id = int(edit_item["case_id"])
    adapter_dir = (
        Path(root_raw) / f"source{source_case_id}" / variant / f"case{case_id}"
    )
    manifest_path = adapter_dir / "manifest.json"
    if adapter_dir.exists():
        if manifest_path.is_file():
            logger.info(
                "Selected LoRA adapter already exists; keeping it: %s", adapter_dir
            )
            return adapter_dir
        raise FileExistsError(
            f"incomplete selected adapter directory already exists: {adapter_dir}"
        )

    adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = (
        adapter_dir.parent
        / f".{adapter_dir.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    temp_dir.mkdir(parents=False, exist_ok=False)
    try:
        if hasattr(edited_model, "save_lora"):
            edited_model.save_lora(str(temp_dir))
        else:
            edited_model.save_pretrained(str(temp_dir))
        manifest = {
            "format_version": 1,
            "storage_type": "lora_adapter",
            "base_model": getattr(hparams, "model_name", None),
            "derived_case_id": case_id,
            "source_case_id": int(source_case_id),
            "variant": variant,
            "stage3_enabled": bool(getattr(hparams, "stage3_enabled", True)),
            "stage3_max_steps": getattr(hparams, "stage3_max_steps", None),
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        with (temp_dir / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        temp_dir.rename(adapter_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    logger.info("Selected single-edit LoRA adapter saved to: %s", adapter_dir)
    return adapter_dir


@contextmanager
def _temporary_unsloth_lora_request(model):
    if not _has_loaded_peft_adapter(model):
        yield None
        return
    model.set_adapter("default")
    FastLanguageModel.for_inference(model)

    device_tag = os.environ.get("CUDA_VISIBLE_DEVICES", "0").replace(",", "") or "0"
    temp_dir = (
        Path.cwd()
        / f".tmp_edit_utils_eval_lora_{device_tag}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    )
    temp_dir.mkdir(parents=True, exist_ok=False)

    try:
        model.save_lora(str(temp_dir))
        lora_request = model.load_lora(str(temp_dir))
        yield lora_request
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def check_answer_in_pred(pred, answers):
    pred = pred.lower()
    return any([a.lower() in pred for a in answers])


def check_answer(
    model,
    question,
    tokenizer,
    answer,
    device,
    max_new_tokens=512,
):
    """Check if the model can correctly answer the question"""
    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    logger.info("-" * 50)
    logger.info(f"Question: {question}")
    logger.info(f"Answer: {answer}")
    logger.info(f"Generated: {generated_text}")
    logger.info("-" * 50)

    is_correct = check_answer_in_pred(generated_text, answer)
    return is_correct, generated_text


def is_fast_inference(model):
    current = model
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "vllm_engine"):
            return True
        current = getattr(current, "model", None)
    return False


def is_unsloth_model(model):
    current = model
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "fast_generate"):
            return True
        current = getattr(current, "model", None)
    return False


def _get_compatible_paged_attn_implementation(model):
    original_attn = getattr(
        getattr(model, "config", None), "_attn_implementation", None
    )
    if original_attn is None:
        return None
    if original_attn == "flex_attention":
        return original_attn
    return f"paged|{original_attn}"


def _batch_generate_answers_chunk(
    model,
    tokenizer,
    questions,
    max_new_tokens=512,
):
    """Generate one chunk of chat answers, preferring Unsloth fast_generate when available."""

    texts = []
    for q in questions:
        messages = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        texts.append(text)

    simple_batch_inputs = [
        tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts
    ]

    if is_fast_inference(model):
        logger.info("Using unsloth fast_generate")
        original_padding_side = getattr(tokenizer, "padding_side", "right")
        try:
            tokenizer.padding_side = "left"
            prompt_token_ids_batch = [
                TokensPrompt(prompt_token_ids=list(input_ids))
                for input_ids in simple_batch_inputs
            ]
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=max_new_tokens,
                detokenize=True,
                repetition_penalty=1.1,
            )
            with _temporary_unsloth_lora_request(model) as lora_request:
                with torch.inference_mode():
                    if lora_request is None:
                        outputs = model.fast_generate(
                            prompt_token_ids_batch,
                            sampling_params=sampling_params,
                        )
                    else:
                        outputs = model.fast_generate(
                            prompt_token_ids_batch,
                            sampling_params=sampling_params,
                            lora_request=lora_request,
                        )
        finally:
            tokenizer.padding_side = original_padding_side

        preds = []
        for output in outputs:
            preds.append(output.outputs[0].text)
        return preds

    if is_unsloth_model(model):
        logger.info("Using unsloth model.generate (fast_inference not enabled)")
        preds = []
        for input_ids in simple_batch_inputs:
            inputs = {
                "input_ids": torch.tensor([input_ids], device=model.device),
                "attention_mask": torch.ones(
                    len(input_ids), device=model.device
                ).unsqueeze(0),
            }
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            generated_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
            pred = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            preds.append(pred)
        return preds

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        use_cuda_graph=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
    )
    restore_attn_impl = None
    if hasattr(model, "set_attn_implementation") and hasattr(model, "config"):
        original_attn_impl = getattr(model.config, "_attn_implementation", None)
        if original_attn_impl == "flex_attention":
            for fallback_attn_impl in ("flash_attention_2", "sdpa", "eager"):
                try:
                    model.set_attn_implementation(fallback_attn_impl)
                    restore_attn_impl = original_attn_impl
                    logger.info(
                        "Temporarily switched attn_implementation from %s to %s for generate_batch compatibility.",
                        original_attn_impl,
                        fallback_attn_impl,
                    )
                    break
                except Exception:
                    continue
    try:
        with torch.inference_mode():
            outputs = model.generate_batch(
                inputs=simple_batch_inputs,
                generation_config=generation_config,
            )
    finally:
        if restore_attn_impl is not None:
            model.set_attn_implementation(restore_attn_impl)

    preds = [None] * len(simple_batch_inputs)
    for request_id, output in outputs.items():
        idx = int(request_id.replace("req_", ""))
        generated_tokens = output.generated_tokens
        preds[idx] = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return preds


def batch_check_answer(
    model,
    questions,
    tokenizer,
    answers_list,
    device,
    max_new_tokens=512,
    chunk_size=None,
):
    """Batch check model answers to accelerate evaluation"""

    def _is_oom_error(exc: BaseException) -> bool:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        msg = str(exc).lower()
        oom_markers = [
            "out of memory",
            "cuda out of memory",
            "cudnn_status_not_supported",
            "failed to allocate memory",
        ]
        return any(marker in msg for marker in oom_markers)

    def _cleanup_after_oom():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    if len(questions) == 0:
        return []

    results = []
    n = len(questions)
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n:
        chunk_size = n

    start = 0
    while start < n:
        current_chunk_size = min(chunk_size, n - start)
        while True:
            end = start + current_chunk_size
            q_chunk = questions[start:end]
            a_chunk = answers_list[start:end]

            try:
                preds = _batch_generate_answers_chunk(
                    model=model,
                    tokenizer=tokenizer,
                    questions=q_chunk,
                    max_new_tokens=max_new_tokens,
                )
                missing_idx = next(
                    (idx for idx, pred in enumerate(preds) if pred is None), None
                )
                if missing_idx is not None:
                    absolute_idx = start + missing_idx
                    raise torch.cuda.OutOfMemoryError(
                        "_batch_generate_answers_chunk returned None prediction at "
                        f"absolute_idx={absolute_idx}; retrying with smaller chunk."
                    )
                break
            except torch.cuda.OutOfMemoryError:
                if current_chunk_size <= 1:
                    raise
                new_chunk_size = max(1, current_chunk_size // 2)
                logger.warning(
                    f"batch_check_answer CUDA OOM at range [{start}, {end}), "
                    f"reducing chunk_size from {current_chunk_size} to {new_chunk_size} and retrying."
                )
                _cleanup_after_oom()
                current_chunk_size = new_chunk_size
            except RuntimeError as exc:
                if not _is_oom_error(exc) or current_chunk_size <= 1:
                    raise
                new_chunk_size = max(1, current_chunk_size // 2)
                logger.warning(
                    f"batch_check_answer OOM at range [{start}, {end}), "
                    f"reducing chunk_size from {current_chunk_size} to {new_chunk_size} and retrying."
                )
                _cleanup_after_oom()
                current_chunk_size = new_chunk_size

        for idx, pred in enumerate(preds):
            is_correct = check_answer_in_pred(pred, a_chunk[idx])
            results.append((is_correct, pred))

        start = end
    return results


@contextmanager
def edit_test_context(model):
    """Context manager: automatically manage model's evaluation context state"""
    model.eval()
    original_attn = getattr(model.config, "_attn_implementation")
    model.config.use_cache = True
    if not hasattr(model, "fast_generate"):  # If not an unsloth model
        compatible_attn = _get_compatible_paged_attn_implementation(model)
        if compatible_attn is not None:
            model.set_attn_implementation(compatible_attn)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    try:
        yield
    finally:
        model.train()
        model.set_attn_implementation(original_attn)


def compute_edit_quality(model, tokenizer, edit_item, hparams, test_generation=False):
    """Generate answers for single-hop and multi-hop questions."""
    with edit_test_context(model):
        chunk_size = getattr(hparams, "eval_chunk_size", None)

        metrics = {
            "hop_wise": [],
            "hop_wise_pred": [],
            "accuracy": [],
            "accuracy_pred": [],
        }
        # Collect all questions, generate in one batch
        all_questions = []
        all_answers = []
        all_meta = []

        hop_count = len(edit_item["new_single_hops"])
        hop_metrics = [[None, None, None] for _ in range(hop_count)]
        hop_preds = [[None, None, None] for _ in range(hop_count)]

        for hop_i, i in enumerate(edit_item["new_single_hops"]):
            ans = [*i["answer_alias"], i["answer"]]

            q1 = f"Now, {i['cloze']} ? Let's think step by step."
            q2 = f"Now, {i['question']} Let's think step by step."
            q3 = f"Now, {i['question']} Why? Let's think step by step."
            for slot, q in enumerate([q1, q2, q3]):
                all_questions.append(q)
                all_answers.append(ans)
                all_meta.append(
                    {
                        "type": "hop",
                        "hop_i": hop_i,
                        "slot": slot,
                        "q_raw": i["cloze"] if slot == 0 else i["question"],
                    }
                )

        answer = [*edit_item["new_answer_alias"], edit_item["new_answer"]]

        logger.info(f"\nMulti-hop question\n")
        for i in range(len(edit_item["questions"])):
            q = f"Now, {edit_item['questions'][i]} Let's think step by step."
            all_questions.append(q)
            all_answers.append(answer)
            all_meta.append(
                {
                    "type": "mh",
                    "mh_i": i,
                    "q_raw": edit_item["questions"][i],
                }
            )

        all_results = batch_check_answer(
            model,
            all_questions,
            tokenizer,
            all_answers,
            None,
            max_new_tokens=768,
            chunk_size=chunk_size,
        )

        for idx, (meta, (is_ok, pred)) in enumerate(zip(all_meta, all_results)):
            q = all_questions[idx]
            ans = all_answers[idx]
            if meta["type"] == "hop":
                hop_i = meta["hop_i"]
                slot = meta["slot"]
                logger.info("-" * 50)
                logger.info(f"Hop {hop_i} Q{slot + 1}")
                logger.info(f"Question: {q}")
                logger.info(f"Answer: {ans}")
                logger.info(f"Generated: {pred}")
                logger.info("-" * 50)
                hop_metrics[hop_i][slot] = is_ok
                hop_preds[hop_i][slot] = {
                    "q": meta["q_raw"],
                    "prompt": q,
                    "ref": list(ans),
                    "pred": pred,
                }
            elif meta["type"] == "mh":
                logger.info("-" * 50)
                logger.info("Multi-hop")
                logger.info(f"Question: {q}")
                logger.info(f"Answer: {ans}")
                logger.info(f"Generated: {pred}")
                logger.info("-" * 50)
                metrics["accuracy"].append(is_ok)
                metrics["accuracy_pred"].append(
                    {
                        "q": meta["q_raw"],
                        "prompt": q,
                        "ref": list(ans),
                        "pred": pred,
                    }
                )

        metrics["hop_wise"] = hop_metrics
        metrics["hop_wise_pred"] = hop_preds
        return metrics


def edit(model, tokenizer, edit_item, hparams, apply_algo):
    start = time()
    # Normalize the requests on a copy to preserve the original benchmark case.
    requests = deepcopy(edit_item["requested_rewrite"])
    for request in requests:
        if isinstance(request.get("target_new"), dict):
            request["target_new"] = request["target_new"].get("str")
    if hasattr(hparams, "batch_size"):
        hparams.batch_size = len(requests)
    edited_model, _ = apply_algo(
        model,
        tokenizer,
        requests,
        hparams,
        copy=False,
        return_orig_weights=True,
        keep_original_weight=True,
        edit_item=edit_item,
    )
    elapsed = time() - start
    metrics = {
        "case_id": edit_item["case_id"],
        "requested_rewrite": requests,
        "time": elapsed,
        "post": compute_edit_quality(edited_model, tokenizer, edit_item, hparams),
    }
    save_selected_single_edit_adapter(edited_model, edit_item, hparams)
    edited_model = edited_model.unload()
    del edited_model.peft_config
    return edited_model, metrics
