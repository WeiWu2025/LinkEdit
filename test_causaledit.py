"""Run the LinkEdit main experiment on a prepared evaluation dataset."""

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("mine")


def sanitize_path_segment(raw_value, default="unknown"):
    """Convert any string to a path-safe segment."""
    value = str(raw_value).strip() if raw_value is not None else ""
    if not value:
        value = default
    for bad in ["\\", "/", ":", "*", "?", '"', "<", ">", "|"]:
        value = value.replace(bad, "-")
    value = value.replace(" ", "_")
    return value


def resolve_run_output_dir(args, exp_tag, case_count):
    """
    Resolve the output directory for this experiment run.
    - Otherwise, write to a standardized run directory: output/experiments/{datatype}/{model}/{method}/...
    """

    run_id = (args.run_id or "").strip() or datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    exp_tag_clean = exp_tag.strip() if isinstance(exp_tag, str) else str(exp_tag)
    if not exp_tag_clean or exp_tag_clean == "-":
        exp_tag_clean = "base"

    run_suffix = f"n{case_count}"
    run_suffix += f"_seed{args.shuffle_seed}_{sanitize_path_segment(run_id, 'run')}"
    run_dir = os.path.join(
        args.output_root,
        sanitize_path_segment(args.datatype, "unknown_dataset"),
        sanitize_path_segment(args.model_type, "unknown_model"),
        sanitize_path_segment(args.editing_method, "unknown_method"),
        f"tag-{sanitize_path_segment(exp_tag_clean, 'base')}",
        run_suffix,
    )
    return os.path.abspath(run_dir)


def calculate_averages(data):
    """
    Compute average metrics across all edit results

    Args:
        data: List of metrics containing post fields, each with hop_wise and accuracy

    Returns:
        dict: Contains total_cases, overall_hop_wise_average, accuracy_averages
    """
    total_cases = len(data)
    hop_wise_case_averages = []

    accuracy_count = 0
    for case in data:
        hop_wise = case["post"]["hop_wise"]
        accuracy = case["post"]["accuracy"]
        case_hop_true_count = 0
        total_hops = 0
        for hop_pair in hop_wise:
            case_hop_true_count += sum(1 for x in hop_pair if x)
            total_hops += len(hop_pair)

        case_hop_average = case_hop_true_count / total_hops
        hop_wise_case_averages.append(case_hop_average)
        if any(accuracy):
            accuracy_count += 1

    overall_hop_wise_avg = sum(hop_wise_case_averages) / total_cases
    accuracy_avg = accuracy_count / total_cases

    return {
        "total_cases": total_cases,
        "overall_hop_wise_average": f"{overall_hop_wise_avg}",
        "accuracy_averages": {
            "qa": f"{accuracy_avg}",
        },
    }


def atomic_dump_json(obj, path, indent=2):
    """Atomically write JSON to avoid corrupt checkpoints after interruption."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    os.replace(tmp_path, path)


def truthy_cli_flag(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def checkpoint_paths(run_output_dir):
    checkpoint_dir = os.path.join(run_output_dir, "checkpoint")
    return {
        "dir": checkpoint_dir,
        "metrics": os.path.join(checkpoint_dir, "partial_metrics.json"),
        "requests": os.path.join(checkpoint_dir, "partial_requests.json"),
        "progress": os.path.join(checkpoint_dir, "progress.json"),
    }


def checkpoint_signature(args):
    signature = {
        "datatype": args.datatype,
        "model_type": args.model_type,
        "editing_method": args.editing_method,
        "hop": args.hop,
        "max_cases": args.max_cases,
        "shuffle_seed": args.shuffle_seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "skip_cases": args.skip_cases,
        "hparams_sha256": args.hparams_sha256,
        "cone_bundle_sha256": args.cone_bundle_sha256,
        "semantic_context_policy": "current_clause_with_recent_context",
    }
    if args.case_local_seed == "on":
        signature["case_local_seed"] = "on"
    if args.dataset_path:
        signature["dataset_path"] = args.dataset_path
        signature["dataset_sha256"] = getattr(args, "dataset_sha256", None)
    return signature


def load_checkpoint_if_compatible(args, data):
    """Load per-case checkpoint for the current shard/run when the signature matches."""
    paths = checkpoint_paths(args.run_output_dir)
    if not truthy_cli_flag(args.resume_checkpoint):
        return [], [], set()
    if not (
        os.path.exists(paths["metrics"])
        and os.path.exists(paths["requests"])
        and os.path.exists(paths["progress"])
    ):
        return [], [], set()

    try:
        with open(paths["progress"], "r", encoding="utf-8") as f:
            progress = json.load(f)
        if progress.get("signature") != checkpoint_signature(args):
            logger.warning(
                "Ignoring checkpoint with mismatched signature: %s", paths["progress"]
            )
            return [], [], set()
        with open(paths["metrics"], "r", encoding="utf-8") as f:
            metrics = json.load(f)
        with open(paths["requests"], "r", encoding="utf-8") as f:
            requests = json.load(f)
    except Exception as exc:
        logger.warning("Failed to load checkpoint from %s: %s", paths["dir"], exc)
        return [], [], set()

    valid_case_ids = {item.get("case_id") for item in data}
    completed_case_ids = [
        cid for cid in progress.get("completed_case_ids", []) if cid in valid_case_ids
    ]
    completed_set = set(completed_case_ids)
    metrics = [m for m in metrics if m.get("case_id") in completed_set]
    requests = [r for r in requests if r.get("case_id") in completed_set]
    logger.info(
        "Resumed checkpoint: %s completed cases loaded from %s",
        len(completed_set),
        paths["dir"],
    )
    return metrics, requests, completed_set


def save_case_checkpoint(args, all_metrics, all_requests, total_cases):
    if not truthy_cli_flag(args.resume_checkpoint):
        return
    completed_case_ids = [m.get("case_id") for m in all_metrics]
    progress = {
        "signature": checkpoint_signature(args),
        "run_output_dir": args.run_output_dir,
        "total_cases": total_cases,
        "completed_cases": len(completed_case_ids),
        "completed_case_ids": completed_case_ids,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    paths = checkpoint_paths(args.run_output_dir)
    atomic_dump_json(all_metrics, paths["metrics"], indent=2)
    atomic_dump_json(all_requests, paths["requests"], indent=2)
    atomic_dump_json(progress, paths["progress"], indent=2)


def apply_sharding(data, args):
    if args.num_shards <= 1:
        return data
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"--shard_index must be in [0, {args.num_shards}), got {args.shard_index}"
        )
    total = len(data)
    start = total * args.shard_index // args.num_shards
    end = total * (args.shard_index + 1) // args.num_shards
    logger.info(
        "Shard slicing after hop/max_cases: shard_index=%s num_shards=%s total=%s range=[%s,%s) shard_cases=%s",
        args.shard_index,
        args.num_shards,
        total,
        start,
        end,
        end - start,
    )
    return data[start:end]


def setup_logging(log_file="training.log"):
    """
    Configure the logging system to output to both console and file

    Args:
        log_file: Log file path

    Returns:
        logger: Configured logger instance
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("mine")
    logger.setLevel(logging.INFO)

    logger.handlers = []

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def change_chat_template(tokenizer):
    """
    Change the tokenizer's chat template, removing Cutting Knowledge Date related content

    Args:
        tokenizer: Tokenizer instance
    """
    if "llama" in tokenizer.name_or_path.lower():
        pure_chat_template = """{{- bos_token }}
{%- for message in messages %}
    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}"""

        tokenizer.chat_template = pure_chat_template
        logger.info(
            f"Changed {tokenizer.name_or_path.lower()} chat template to: {pure_chat_template}"
        )
    if "qwen" in tokenizer.name_or_path.lower():
        pure_chat_template = """{%- for message in messages %}
    {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"""
        tokenizer.chat_template = pure_chat_template
        logger.info(
            f"Changed {tokenizer.name_or_path.lower()} chat template to: {pure_chat_template}"
        )


@contextmanager
def resolved_model_load_path(model_name):
    """
    Prefer a local Hugging Face cache snapshot, otherwise fall back to the repo id.
    """

    def _iter_model_cache_roots():
        """Yield candidate Hugging Face cache roots in priority order."""
        seen = set()
        candidates = [
            os.path.join(os.path.dirname(__file__), "huggface_cache"),
            os.environ.get("HF_HOME"),
            os.environ.get("HUGGINGFACE_HUB_CACHE"),
            os.path.expanduser("~/.cache/huggingface"),
        ]
        for candidate in candidates:
            if not candidate:
                continue
            resolved = os.path.abspath(candidate)
            if resolved in seen or not os.path.isdir(resolved):
                continue
            seen.add(resolved)
            yield resolved

    def _find_local_model_snapshot(repo_id):
        """
        Resolve a repo id to a local cached snapshot directory when possible.

        Returns:
            str | None: local snapshot path if found, otherwise None
        """
        repo_cache_dir = "models--" + repo_id.replace("/", "--")
        for cache_root in _iter_model_cache_roots():
            snapshot_root = os.path.join(cache_root, "hub", repo_cache_dir, "snapshots")
            if not os.path.isdir(snapshot_root):
                continue

            for snapshot_name in sorted(os.listdir(snapshot_root), reverse=True):
                snapshot_path = os.path.join(snapshot_root, snapshot_name)
                if not os.path.isdir(snapshot_path):
                    continue
                if os.path.isfile(os.path.join(snapshot_path, "config.json")):
                    return snapshot_path
        return None

    local_snapshot = _find_local_model_snapshot(model_name)
    if local_snapshot:
        logger.info(f"Loading from local model cache: {local_snapshot}")
        yield local_snapshot
        return

    logger.info(
        f"Local model cache not found, falling back to original model name: {model_name}"
    )
    yield model_name


def _preserve_model_source_name(model, model_name):
    """
    Keep the logical model name stable even if the actual load source is a local path.
    """
    model.___my_real_repod_id = model_name
    if hasattr(model, "name_or_path"):
        model.name_or_path = model_name

    model_config = getattr(model, "config", None)
    if model_config is not None:
        if hasattr(model_config, "_name_or_path"):
            model_config._name_or_path = model_name
        if hasattr(model_config, "name_or_path"):
            model_config.name_or_path = model_name


def save_results(args, all_metrics, all_requests, exp_tag, data, hparams):
    """Write predictions, aggregate metrics, and run metadata."""
    res = calculate_averages(all_metrics)
    run_dir = getattr(args, "run_output_dir", None) or resolve_run_output_dir(
        args, exp_tag, len(data)
    )
    args.run_output_dir = run_dir
    os.makedirs(run_dir, exist_ok=True)

    metrics_path = os.path.join(run_dir, "metrics.json")
    res_path = os.path.join(run_dir, "res.json")
    requests_path = os.path.join(run_dir, "requests.json")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=4)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=4)
    with open(requests_path, "w", encoding="utf-8") as f:
        json.dump(all_requests, f, ensure_ascii=False, indent=4)

    meta_dir = os.path.join(run_dir, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    run_args = {k: v for k, v in vars(args).items() if k != "run_output_dir"}
    run_info = dict(vars(args))
    run_info.update(
        {
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "exp_tag": exp_tag,
            "case_count": len(data),
            "run_dir": run_dir,
            "is_resume": args.skip_cases > 0,
        }
    )
    if hparams is not None:
        run_info["hparams"] = hparams.to_dict()
    with open(os.path.join(meta_dir, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump(run_args, f, ensure_ascii=False, indent=2)
    with open(os.path.join(meta_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to run directory: {run_dir}")
    return res


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--editing_method", choices=("SKE", "CausalEdit"), default="SKE"
    )
    parser.add_argument(
        "--model_type",
        choices=("qwen2.5-7b-instruct", "llama3.1-8b-instruct"),
        default="qwen2.5-7b-instruct",
    )
    parser.add_argument(
        "--dataset_path",
        required=True,
        help="Prepared dataset with crawled training facts",
    )
    parser.add_argument(
        "--hparams_path", help="Override the model's default training configuration"
    )
    parser.add_argument("--datatype", default="MQuAKE-CF-3k-v2")
    parser.add_argument("--hop", type=int, choices=(2, 3, 4))
    parser.add_argument(
        "--max_cases",
        type=int,
        default=0,
        help="Case limit, or 0 for the full selection",
    )
    parser.add_argument("--skip_cases", type=int, default=0)
    parser.add_argument("--shuffle_seed", type=int, default=70)
    parser.add_argument("--case_local_seed", choices=("on", "off"), default="on")
    parser.add_argument("--output_root", default="./output/experiments")
    parser.add_argument("--run_id", default="")
    parser.add_argument("--exp_tag", default="text-two-cone")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--resume_checkpoint", choices=("on", "off"), default="on")
    parser.add_argument("--checkpoint_every", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard_index must be in [0, num_shards)")
    if min(args.max_cases, args.skip_cases) < 0 or args.checkpoint_every < 1:
        parser.error("Case counts must be nonnegative and checkpoint interval positive")
    return args


def load_inputs(args):
    from EasyEdit.easyeditor.models.causaledit import CausalEditHyperParams

    config_path = Path(
        args.hparams_path
        or ROOT / "EasyEdit" / "hparams" / "SKE" / f"{args.model_type}.yaml"
    )
    hparams = CausalEditHyperParams.from_hparams(str(config_path))
    hparams.data_type = args.datatype
    args.hparams_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if (
        not hparams.stage3_enabled
        or not hparams.stage3_semantic_enabled
        or hparams.stage3_semantic_gamma <= 0
    ):
        raise ValueError(
            "The main experiment requires the Old/New text two-cone objective"
        )

    artifact = ROOT / hparams.stage3_semantic_cone_artifact
    bundle_path = artifact / "bundle.json"
    bundle_bytes = bundle_path.read_bytes()
    bundle = json.loads(bundle_bytes)
    if bundle.get("score_mode") != "old_new_contrast":
        raise ValueError(f"Expected an Old/New contrast bundle: {bundle_path}")
    if not (artifact / bundle["checkpoint"]).is_file():
        raise FileNotFoundError(artifact / bundle["checkpoint"])
    hparams.stage3_semantic_cone_artifact = str(artifact)
    args.cone_bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()

    dataset_path = Path(args.dataset_path).resolve()
    dataset_bytes = dataset_path.read_bytes()
    data = json.loads(dataset_bytes)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Dataset must contain a nonempty JSON list: {dataset_path}")
    args.dataset_path = str(dataset_path)
    args.dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    return hparams, data, bundle


def configure_runtime():
    for key, value in {
        "UNSLOTH_RETURN_LOGITS": "1",
        "UNSLOTH_VLLM_STANDBY": "0",
        "UNSLOTH_VLLM_NO_FLASHINFER": "1",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        "VLLM_USE_FLASHINFER": "0",
        "VLLM_USE_ASCEND": "0",
    }.items():
        os.environ.setdefault(key, value)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_info = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        gpus = [tuple(map(int, row.split(","))) for row in gpu_info.splitlines()]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(max(gpus, key=lambda gpu: gpu[1])[0])


def load_model_tokenizer(hparams):
    from unsloth import FastLanguageModel
    import torch
    from transformers import PreTrainedTokenizerFast

    if not hasattr(PreTrainedTokenizerFast, "all_special_tokens_extended"):
        PreTrainedTokenizerFast.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )

    model_name = hparams.model_name
    options = {}
    if "llama" in model_name.lower():
        from scripts.llama_runtime import configure_llama_runtime

        configure_llama_runtime()
        options = {"load_in_4bit": False, "load_in_8bit": True}

    with resolved_model_load_path(model_name) as load_path:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_path,
            max_seq_length=1536,
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            max_lora_rank=16,
            local_files_only=True,
            max_model_len=1536,
            fast_inference=True,
            gpu_memory_utilization=0.35,
            **options,
        )

    _preserve_model_source_name(model, model_name)
    change_chat_template(tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def run_editing_loop(args, model, tokenizer, hparams, data):
    import numpy as np
    import torch
    from tqdm import tqdm

    from EasyEdit.easyeditor.models.causaledit import apply_causaledit_to_model
    from edit_utils import edit

    all_metrics, all_requests, completed = load_checkpoint_if_compatible(args, data)
    newly_completed = 0
    for item in tqdm(data, desc="LinkEdit"):
        case_id = item["case_id"]
        if case_id in completed:
            continue
        if args.case_local_seed == "on":
            material = f"{args.shuffle_seed}:{args.hop}:{case_id}".encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(material).digest()[:4], "big")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            logger.info("CASE_LOCAL_SEED case_id=%s seed=%s", case_id, seed)

        save_dir = Path(args.run_output_dir) / "cases" / str(case_id)
        save_dir.mkdir(parents=True, exist_ok=True)
        item["requested_rewrite"][0]["save_dir"] = str(save_dir)
        model, metrics = edit(
            model, tokenizer, item, hparams, apply_causaledit_to_model
        )
        all_metrics.append(metrics)
        all_requests.append(item)
        completed.add(case_id)
        newly_completed += 1
        if newly_completed % args.checkpoint_every == 0:
            save_case_checkpoint(args, all_metrics, all_requests, len(data))

    save_case_checkpoint(args, all_metrics, all_requests, len(data))
    return all_metrics, all_requests


def main():
    args = parse_args()
    hparams, data, bundle = load_inputs(args)
    from experiment_data import filter_data, shuffle_data

    data = filter_data(data, datatype=args.datatype)
    data, _ = shuffle_data(data, seed=args.shuffle_seed, hop=args.hop)
    data = apply_sharding(data[: args.max_cases or None][args.skip_cases :], args)
    if not data:
        raise ValueError("The selected dataset shard has no cases")
    missing = [
        item["case_id"] for item in data if str(item["case_id"]) not in bundle["cases"]
    ]
    if missing:
        raise ValueError(
            f"Missing text cone anchors for {len(missing)} selected cases, including {missing[:5]}"
        )
    from EasyEdit.easyeditor.models.causaledit.hyperbolic_corruption import (
        validate_calibrated_rewrites,
    )

    for item in data:
        validate_calibrated_rewrites(
            bundle["cases"][str(item["case_id"])],
            item["requested_rewrite"],
            case_id=item["case_id"],
        )

    if "llama" in hparams.model_name.lower():
        for item in data:
            graph = item.get("sampled_local_kg")
            if graph is not None:
                graph["teacher_context_variant"] = "llama_fact_derivation_v2"
                graph["teacher_fact_rendering"] = "llama_literal_roles_v1"

    args.run_output_dir = resolve_run_output_dir(args, args.exp_tag, len(data))
    setup_logging(os.path.join(args.run_output_dir, "training.log"))
    configure_runtime()
    model, tokenizer = load_model_tokenizer(hparams)
    metrics, requests = run_editing_loop(args, model, tokenizer, hparams, data)
    result = save_results(args, metrics, requests, args.exp_tag, data, hparams)
    logger.info("Final results: %s", result)


if __name__ == "__main__":
    main()
