from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import yaml
if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM, AutoTokenizer

from ...util.hparams import HyperParams


WEIGHT_SETTING_ALIASES = {
    "stage3_rollout_handling": "stage3_textual_mask_mode",
    "stage3_corrective_discourse_markers": "stage3_textual_corrective_markers",
    "stage3_semantic_suffix_weight": "stage3_textual_suffix_weight",
    "stage3_kg_lift_soft_enabled": "stage3_probabilistic_enabled",
    "stage3_kg_lift_top_fraction": "stage3_probabilistic_selection_fraction",
    "stage3_kg_lift_margin_scale": "stage3_probabilistic_score_scale",
    "stage3_hyperbolic_enabled": "stage3_semantic_enabled",
    "stage3_hyperbolic_gamma": "stage3_semantic_gamma",
    "stage3_hyperbolic_backend": "stage3_semantic_backend",
    "stage3_hyperbolic_text_artifact": "stage3_semantic_cone_artifact",
    "stage3_hyperbolic_text_stride": "stage3_semantic_cone_stride",
}


MAIN_EXPERIMENT_SETTINGS = {
    "editing_mode": 'oracle_full',
    "oracle_context_mode": 'sampled_kg',
    "oracle_rollout_validation": 'entity_path',
    "student_use_sft": True,
    "teacher_use_sft": False,
    "stage3_enabled": True,
    "student_surface_format": 'natural_reasoning_v1',
    "stage3_textual_suffix_weight": 0.0,
    "stage3_single_step_decomposition": True,
    "stage3_textual_mask_mode": 'prefix_corrective',
    "stage3_probabilistic_enabled": True,
    "stage3_probabilistic_control_mode": 'old_edge_swap',
    "stage3_probabilistic_aggregation": 'projected_dual_state',
    "stage3_probabilistic_state_aggregation": 'lag1_raw',
    "stage3_probabilistic_state_mapping": 'rational',
    "stage3_semantic_enabled": True,
    "stage3_semantic_backend": 'text_two_cone',
}


@dataclass
class CausalEditHyperParams(HyperParams):
    model_name: str
    alg_name: str = "CausalEdit"
    device: int = 0
    editing_mode: str = 'oracle_full'
    oracle_context_mode: str = 'sampled_kg'
    oracle_rollout_validation: str = 'entity_path'
    student_use_sft: bool = True
    teacher_use_sft: bool = False
    stage3_enabled: bool = True
    student_surface_format: str = 'natural_reasoning_v1'

    # SFTconfig
    stage2_lora_rank: int = 12
    stage2_num_train_epochs: int = 125
    stage2_learning_rate: float = 3e-5
    stage2_batch_size: int = 12
    stage2_num_samples: int = 48
    stage2_max_candidate_batches: int = 1
    stage2_max_new_tokens: int = 256 * 8
    stage2_data_replica_times: int = 25
    stage2_entity_anchor_repeat: int = 1
    stage2_relation_anchor_repeat: int = 1

    stage3_max_steps: int | None = None
    stage3_warmup_steps: int | None = None
    stage3_max_steps_base: int = 20
    stage3_max_steps_per_extra_edit: int = 5
    stage3_oracle_entity_anchor_repeat: int = 1
    stage3_entity_anchor_loss_weight: float = 1.0
    stage3_rollout_seed_mode: str = "legacy"
    stage3_rollout_seed_base: int = 3407
    stage3_learning_rate: float = 9e-5
    stage3_per_device_train_batch_size: int = 18
    stage3_gradient_accumulation_steps: int = 2
    stage3_num_generations: int = 9
    stage3_temperature: float = 1
    stage3_top_p: float = 0.9
    stage3_max_completion_length: int = 180
    stage3_use_forward_kl: bool = True
    stage3_single_step_decomposition: bool = True
    stage3_kd_temperature: float = 1.0
    # Filter low quality samples
    stage3_repetition_ngram_n: int = 3
    stage3_repetition_tail_window_size: int = 48
    stage3_repetition_ngram_ratio_threshold: float = 0.15
    stage3_repetition_corrective_min_span_tokens: int = 6
    stage3_repetition_corrective_min_short_occurrences: int = 3
    stage3_repetition_corrective_short_span_max_gap_tokens: int = 12
    stage3_repetition_corrective_long_span_tokens: int = 16
    stage3_max_rollout_batches: int = 1
    stage3_min_valid_rollouts_per_prompt: int = 1
    stage3_fail_on_zero_valid_rollouts: bool = False
    stage3_resampling_trace_limit: int = 2
    stage3_semantic_zero_clean_retry: bool = False
    stage3_filter_forbidden_reasoning_terms: bool = False
    stage3_filter_required_completion_entities: bool = False
    stage3_textual_mask_mode: str = 'prefix_corrective'
    stage3_prefix_missing_path_boundary: str = "end_of_completion"
    stage3_teacher_sequence_ppl_weighting: bool = True
    stage3_teacher_sequence_ppl_scope: str = "completion"
    stage3_teacher_sequence_ppl_weight_temperature: float = 1.0
    stage3_teacher_sequence_ppl_grouping: str = "legacy_contiguous"
    stage3_textual_corrective_markers: List[str] = field(default_factory=list)
    stage3_deviation_trace_batches: int = 0
    stage3_ppl_credit_trace_batches: int = 0
    stage3_prefix_margin_quantile: float = 0.90
    stage3_prefix_weight_temperature: float = 1.0
    stage3_iw_opd_weight_max: float = 1.5
    stage3_probabilistic_enabled: bool = True
    stage3_semantic_enabled: bool = True
    stage3_semantic_gamma: float = 0.03
    stage3_semantic_backend: str = 'text_two_cone'
    stage3_semantic_cone_artifact: str = "assets/text_cones"
    stage3_semantic_cone_stride: int = 1
    stage3_probabilistic_control_mode: str = 'old_edge_swap'
    stage3_probabilistic_trace_batches: int = 0
    stage3_probabilistic_candidate_mode: str = "kg_lift_topk"
    stage3_probabilistic_aggregation: str = 'projected_dual_state'
    stage3_probabilistic_normalize_per_rollout: bool = False
    stage3_probabilistic_ppl_group_normalize: bool = False
    stage3_probabilistic_selection_fraction: float = 1.0
    stage3_probabilistic_min_raw_score: float = 0.0
    stage3_probabilistic_history_min_raw_score: float | None = None
    stage3_probabilistic_current_min_raw_score: float | None = None
    stage3_probabilistic_event_quantile: float | None = None
    stage3_probabilistic_event_scale_quantile: float = 0.999
    stage3_probabilistic_state_aggregation: str = 'lag1_raw'
    stage3_probabilistic_state_mapping: str = 'rational'
    stage3_probabilistic_top_k: int = 16
    stage3_probabilistic_alpha: float = 0.25
    stage3_probabilistic_current_boost: float = 0.0
    stage3_probabilistic_score_scale: float = 1.0
    stage3_probabilistic_window_tokens: int = 16
    stage3_probabilistic_untruncated_only: bool = False
    stage3_oracle_suffix_weight: float = 1.0
    stage3_textual_suffix_weight: float = 0.0
    stage3_takeover_max_new_tokens: int = 32
    stage3_takeover_resume_max_new_tokens: int = 96
    stage3_takeover_trace_limit: int = 2
    stage3_data_replica_times: int = 1
    # train
    stage3_rkl_top_k: int = 24


    @classmethod
    def from_hparams(cls, hparams_name_or_path: str):
        if ".yaml" not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + ".yaml"
        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)
        for old_name in tuple(config):
            new_name = WEIGHT_SETTING_ALIASES.get(old_name)
            if new_name is None and old_name.startswith("stage3_kg_lift_"):
                new_name = old_name.replace("stage3_kg_lift_", "stage3_probabilistic_", 1)
            if new_name is None:
                continue
            value = config.pop(old_name)
            if new_name in config and (
                type(config[new_name]) is not type(value) or config[new_name] != value
            ):
                raise ValueError(f"Conflicting values for {old_name} and {new_name}")
            config[new_name] = value
        assert (config and config["alg_name"] == "CausalEdit") or print(
            f"CausalEditHyperParams can not load from {hparams_name_or_path}, alg_name is {config['alg_name']}"
        )
        for key, expected in MAIN_EXPERIMENT_SETTINGS.items():
            if key in config and (type(config[key]) is not type(expected) or config[key] != expected):
                raise ValueError(f"{key} must be {expected!r} for the LinkEdit main experiment")
        stage3_max_steps = config.get("stage3_max_steps")
        if stage3_max_steps is not None and int(stage3_max_steps) <= 0:
            raise ValueError(
                f"stage3_max_steps must be positive when Stage 3 is enabled, got {stage3_max_steps!r}"
            )
        stage3_warmup_steps = config.get("stage3_warmup_steps")
        if stage3_warmup_steps is not None and (
            type(stage3_warmup_steps) is not int or stage3_warmup_steps < 0
        ):
            raise ValueError(
                "stage3_warmup_steps must be a non-negative integer or null, "
                f"got {stage3_warmup_steps!r}"
            )
        entity_anchor_repeat = config.get("stage3_oracle_entity_anchor_repeat", 1)
        from .task_loss_weighting import normalized_task_weights
        normalized_task_weights([], config.get("stage3_entity_anchor_loss_weight", 1.0))
        from .rollout_request_seed import validate_mode
        validate_mode(config.get("stage3_rollout_seed_mode", "legacy"),
                      config.get("stage3_rollout_seed_base", 3407))
        if type(entity_anchor_repeat) is not int or entity_anchor_repeat <= 0:
            raise ValueError(
                "stage3_oracle_entity_anchor_repeat must be a positive integer, "
                f"got {entity_anchor_repeat!r}"
            )
        stage2_max_candidate_batches = config.get("stage2_max_candidate_batches", 1)
        if type(stage2_max_candidate_batches) is not int or stage2_max_candidate_batches <= 0:
            raise ValueError(
                "stage2_max_candidate_batches must be a positive integer, "
                f"got {stage2_max_candidate_batches!r}"
            )
        for field_name in ("stage2_entity_anchor_repeat", "stage2_relation_anchor_repeat"):
            repeat = config.get(field_name, 1)
            if type(repeat) is not int or repeat <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {repeat!r}")
        filter_forbidden = config.get("stage3_filter_forbidden_reasoning_terms", False)
        if not isinstance(filter_forbidden, bool):
            raise TypeError(
                "stage3_filter_forbidden_reasoning_terms must be a boolean, "
                f"got {filter_forbidden!r}"
            )
        filter_required_entities = config.get(
            "stage3_filter_required_completion_entities", False
        )
        if not isinstance(filter_required_entities, bool):
            raise TypeError(
                "stage3_filter_required_completion_entities must be a boolean, "
                f"got {filter_required_entities!r}"
            )
        missing_path_boundary = config.get(
            "stage3_prefix_missing_path_boundary", "end_of_completion"
        )
        if missing_path_boundary not in {"end_of_completion", "last_verified_entity"}:
            raise ValueError(
                "stage3_prefix_missing_path_boundary must be one of "
                "{'end_of_completion', 'last_verified_entity'}, "
                f"got {missing_path_boundary!r}"
            )
        teacher_sequence_ppl_weighting = config.get(
            "stage3_teacher_sequence_ppl_weighting", True
        )
        if not isinstance(teacher_sequence_ppl_weighting, bool):
            raise TypeError(
                "stage3_teacher_sequence_ppl_weighting must be a boolean, "
                f"got {teacher_sequence_ppl_weighting!r}"
            )
        teacher_sequence_ppl_scope = config.get(
            "stage3_teacher_sequence_ppl_scope", "completion"
        )
        if teacher_sequence_ppl_scope not in {
            "completion",
            "corrective_prefix",
            "clean_prefix",
        }:
            raise ValueError(
                "stage3_teacher_sequence_ppl_scope must be one of "
                "{'completion', 'corrective_prefix', 'clean_prefix'}, "
                f"got {teacher_sequence_ppl_scope!r}"
            )
        teacher_sequence_ppl_weight_temperature = float(
            config.get("stage3_teacher_sequence_ppl_weight_temperature", 1.0)
        )
        if teacher_sequence_ppl_weight_temperature <= 0.0:
            raise ValueError(
                "stage3_teacher_sequence_ppl_weight_temperature must be positive, "
                f"got {teacher_sequence_ppl_weight_temperature!r}"
            )
        teacher_sequence_ppl_grouping = config.get(
            "stage3_teacher_sequence_ppl_grouping", "legacy_contiguous"
        )
        if teacher_sequence_ppl_grouping not in {
            "legacy_contiguous",
            "teacher_prompt_aligned",
            "microbatch_global",
        }:
            raise ValueError(
                "stage3_teacher_sequence_ppl_grouping must be one of "
                "{'legacy_contiguous', 'teacher_prompt_aligned', "
                "'microbatch_global'}, "
                f"got {teacher_sequence_ppl_grouping!r}"
            )
        semantic_suffix_weight = float(
            config.get("stage3_textual_suffix_weight", 0.0)
        )
        if not 0.0 <= semantic_suffix_weight <= 1.0:
            raise ValueError(
                "stage3_textual_suffix_weight must be in [0, 1], "
                f"got {semantic_suffix_weight!r}"
            )
        corrective_discourse_markers = config.get(
            "stage3_textual_corrective_markers", []
        )
        if not isinstance(corrective_discourse_markers, list) or any(
            not isinstance(marker, str) or not marker.strip()
            for marker in corrective_discourse_markers
        ):
            raise TypeError(
                "stage3_textual_corrective_markers must be a list of non-empty strings, "
                f"got {corrective_discourse_markers!r}"
            )
        normalized_markers = [marker.strip() for marker in corrective_discourse_markers]
        if len({marker.casefold() for marker in normalized_markers}) != len(normalized_markers):
            raise ValueError("stage3_textual_corrective_markers contains duplicates")
        config["stage3_textual_corrective_markers"] = normalized_markers
        deviation_trace_batches = config.get("stage3_deviation_trace_batches", 0)
        if type(deviation_trace_batches) is not int or deviation_trace_batches < 0:
            raise ValueError(
                "stage3_deviation_trace_batches must be a non-negative integer, "
                f"got {deviation_trace_batches!r}"
            )
        ppl_credit_trace_batches = config.get("stage3_ppl_credit_trace_batches", 0)
        if type(ppl_credit_trace_batches) is not int or ppl_credit_trace_batches < 0:
            raise ValueError(
                "stage3_ppl_credit_trace_batches must be a non-negative integer, "
                f"got {ppl_credit_trace_batches!r}"
            )
        prefix_margin_quantile = float(config.get("stage3_prefix_margin_quantile", 0.90))
        if not 0.0 <= prefix_margin_quantile <= 1.0:
            raise ValueError(
                "stage3_prefix_margin_quantile must be in [0, 1], "
                f"got {prefix_margin_quantile!r}"
            )
        prefix_weight_temperature = float(config.get("stage3_prefix_weight_temperature", 1.0))
        if prefix_weight_temperature <= 0.0:
            raise ValueError(
                "stage3_prefix_weight_temperature must be positive, "
                f"got {prefix_weight_temperature!r}"
            )
        iw_opd_weight_max = float(config.get("stage3_iw_opd_weight_max", 1.5))
        if iw_opd_weight_max < 1.0:
            raise ValueError(
                "stage3_iw_opd_weight_max must be at least 1, "
                f"got {iw_opd_weight_max!r}"
            )
        kg_lift_trace_batches = config.get("stage3_probabilistic_trace_batches", 0)
        if type(kg_lift_trace_batches) is not int or kg_lift_trace_batches < 0:
            raise ValueError("stage3_probabilistic_trace_batches must be a non-negative integer")
        kg_lift_candidate_mode = config.get(
            "stage3_probabilistic_candidate_mode", "kg_lift_topk"
        )
        if kg_lift_candidate_mode not in {"kg_lift_topk", "teacher_top1"}:
            raise ValueError(
                "stage3_probabilistic_candidate_mode must be one of "
                "{'kg_lift_topk', 'teacher_top1'}"
            )
        kg_lift_normalize = config.get(
            "stage3_probabilistic_normalize_per_rollout", False
        )
        if type(kg_lift_normalize) is not bool:
            raise ValueError(
                "stage3_probabilistic_normalize_per_rollout must be a boolean"
            )
        kg_lift_ppl_group_normalize = config.get(
            "stage3_probabilistic_ppl_group_normalize", False
        )
        if type(kg_lift_ppl_group_normalize) is not bool:
            raise ValueError("stage3_probabilistic_ppl_group_normalize must be a boolean")
        if kg_lift_normalize and kg_lift_ppl_group_normalize:
            raise ValueError(
                "per-rollout and PPL-group soft normalization are mutually exclusive"
            )
        kg_lift_top_fraction = float(
            config.get("stage3_probabilistic_selection_fraction", 1.0)
        )
        if not 0.0 < kg_lift_top_fraction <= 1.0:
            raise ValueError("stage3_probabilistic_selection_fraction must be in (0, 1]")
        kg_lift_min_raw_score = float(
            config.get("stage3_probabilistic_min_raw_score", 0.0)
        )
        if kg_lift_min_raw_score < 0.0:
            raise ValueError("stage3_probabilistic_min_raw_score must be non-negative")
        for key in (
            "stage3_probabilistic_history_min_raw_score",
            "stage3_probabilistic_current_min_raw_score",
        ):
            value = config.get(key)
            if value is not None and float(value) < 0.0:
                raise ValueError(f"{key} must be non-negative when provided")
        kg_lift_event_quantile = config.get("stage3_probabilistic_event_quantile")
        kg_lift_event_scale_quantile = float(
            config.get("stage3_probabilistic_event_scale_quantile", 0.999)
        )
        if kg_lift_event_quantile is not None:
            kg_lift_event_quantile = float(kg_lift_event_quantile)
            if not 0.0 < kg_lift_event_quantile < kg_lift_event_scale_quantile < 1.0:
                raise ValueError(
                    "Probabilistic weighting quantiles must satisfy "
                    "0 < event_quantile < event_scale_quantile < 1"
                )
            if any(
                config.get(key) is not None
                for key in (
                    "stage3_probabilistic_history_min_raw_score",
                    "stage3_probabilistic_current_min_raw_score",
                )
            ):
                raise ValueError(
                    "Fixed probabilistic weighting thresholds cannot be combined with quantiles"
                )
        kg_lift_top_k = config.get("stage3_probabilistic_top_k", 16)
        if type(kg_lift_top_k) is not int or kg_lift_top_k <= 0:
            raise ValueError("stage3_probabilistic_top_k must be a positive integer")
        kg_lift_alpha = float(config.get("stage3_probabilistic_alpha", 0.25))
        if not 0.0 < kg_lift_alpha <= 1.0:
            raise ValueError("stage3_probabilistic_alpha must be in (0, 1]")
        kg_lift_margin_scale = float(config.get("stage3_probabilistic_score_scale", 1.0))
        if kg_lift_margin_scale <= 0.0:
            raise ValueError("stage3_probabilistic_score_scale must be positive")
        kg_lift_current_boost = float(
            config.get("stage3_probabilistic_current_boost", 0.0)
        )
        if not 0.0 <= kg_lift_current_boost <= 1.0:
            raise ValueError("stage3_probabilistic_current_boost must be in [0, 1]")
        kg_lift_window_tokens = config.get("stage3_probabilistic_window_tokens", 16)
        if type(kg_lift_window_tokens) is not int or kg_lift_window_tokens <= 0:
            raise ValueError("stage3_probabilistic_window_tokens must be a positive integer")
        kg_lift_untruncated_only = config.get(
            "stage3_probabilistic_untruncated_only", False
        )
        if type(kg_lift_untruncated_only) is not bool:
            raise ValueError("stage3_probabilistic_untruncated_only must be a boolean")
        repetition_corrective_min_span = config.get(
            "stage3_repetition_corrective_min_span_tokens", 6
        )
        if (
            type(repetition_corrective_min_span) is not int
            or repetition_corrective_min_span < 3
        ):
            raise ValueError(
                "stage3_repetition_corrective_min_span_tokens must be an integer >= 3, "
                f"got {repetition_corrective_min_span!r}"
            )
        for field_name, minimum in (
            ("stage3_repetition_corrective_min_short_occurrences", 3),
            ("stage3_repetition_corrective_short_span_max_gap_tokens", 6),
            ("stage3_repetition_corrective_long_span_tokens", 7),
        ):
            defaults = {
                "stage3_repetition_corrective_min_short_occurrences": 3,
                "stage3_repetition_corrective_short_span_max_gap_tokens": 12,
                "stage3_repetition_corrective_long_span_tokens": 16,
            }
            value = config.get(field_name, defaults[field_name])
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"{field_name} must be an integer >= {minimum}, got {value!r}"
                )
        for field_name, default_value in (
            ("stage3_takeover_max_new_tokens", 32),
            ("stage3_takeover_resume_max_new_tokens", 96),
        ):
            value = config.get(field_name, default_value)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        trace_limit = config.get("stage3_takeover_trace_limit", 2)
        if type(trace_limit) is not int or trace_limit < 0:
            raise ValueError(
                "stage3_takeover_trace_limit must be a non-negative integer, "
                f"got {trace_limit!r}"
            )
        max_rollout_batches = config.get("stage3_max_rollout_batches", 1)
        if type(max_rollout_batches) is not int or max_rollout_batches <= 0:
            raise ValueError(
                "stage3_max_rollout_batches must be a positive integer, "
                f"got {max_rollout_batches!r}"
            )
        min_valid_rollouts = config.get("stage3_min_valid_rollouts_per_prompt", 1)
        num_generations = config.get("stage3_num_generations", 9)
        if (
            type(min_valid_rollouts) is not int
            or min_valid_rollouts <= 0
            or min_valid_rollouts > num_generations
        ):
            raise ValueError(
                "stage3_min_valid_rollouts_per_prompt must be in "
                f"[1, stage3_num_generations={num_generations}], got {min_valid_rollouts!r}"
            )
        fail_on_zero = config.get("stage3_fail_on_zero_valid_rollouts", False)
        if not isinstance(fail_on_zero, bool):
            raise TypeError(
                "stage3_fail_on_zero_valid_rollouts must be a boolean, "
                f"got {fail_on_zero!r}"
            )
        resampling_trace_limit = config.get("stage3_resampling_trace_limit", 2)
        if type(resampling_trace_limit) is not int or resampling_trace_limit < 0:
            raise ValueError(
                "stage3_resampling_trace_limit must be a non-negative integer, "
                f"got {resampling_trace_limit!r}"
            )
        semantic_zero_clean_retry = config.get(
            "stage3_semantic_zero_clean_retry", False
        )
        if not isinstance(semantic_zero_clean_retry, bool):
            raise TypeError(
                "stage3_semantic_zero_clean_retry must be a boolean, "
                f"got {semantic_zero_clean_retry!r}"
            )
        gamma = float(config.get("stage3_semantic_gamma", 0.03))
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("stage3_semantic_gamma must be finite and positive")
        if int(config.get("stage3_semantic_cone_stride", 1)) < 1:
            raise ValueError("text cone stride must be positive")
        if not config.get("stage3_semantic_cone_artifact", "assets/text_cones"):
            raise ValueError("text cone artifact required")
        return cls(**config)


def apply_causaledit_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: CausalEditHyperParams,
    copy: bool = False,
    return_orig_weights: bool = False,
    keep_original_weight: bool = False,
    **kwargs: Any,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    from .pipeline import run_causaledit

    edit_item = kwargs.get("edit_item", getattr(hparams, "_debug_edit_item", None))
    edited_model = run_causaledit(
        model=model,
        tokenizer=tok,
        requests=requests,
        hparams=hparams,
        edit_item=edit_item,
    )
    return edited_model, None
