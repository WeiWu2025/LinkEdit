from __future__ import annotations

import math

import torch


@torch.no_grad()
def normalize_multiplier_by_ppl_group(
    *,
    multiplier: torch.Tensor,
    valid_mask: torch.Tensor,
    sequence_weight: torch.Tensor,
    num_generations: int,
    grouping: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Preserve each existing PPL group's weighted retained-token budget."""
    if multiplier.shape != valid_mask.shape or multiplier.ndim != 2:
        raise ValueError("multiplier and valid mask must be matching rank-2 tensors")
    if sequence_weight.ndim != 1 or sequence_weight.shape[0] != multiplier.shape[0]:
        raise ValueError("sequence weight must match the multiplier batch dimension")
    if num_generations <= 0 or multiplier.shape[0] % num_generations != 0:
        raise ValueError("batch must contain complete generation groups")
    if grouping not in {"legacy_contiguous", "teacher_prompt_aligned", "microbatch_global"}:
        raise ValueError(f"unsupported sequence-PPL grouping: {grouping!r}")

    valid = valid_mask.bool()
    raw = multiplier.float().masked_fill(~valid, 0.0)
    base_mass = valid.float() * sequence_weight.float().unsqueeze(-1)
    group_width = multiplier.shape[0] if grouping == "microbatch_global" else num_generations
    base_group = base_mass.reshape(-1, group_width, multiplier.shape[1]).sum(dim=(1, 2))
    adjusted_group = (base_mass * raw).reshape(
        -1, group_width, multiplier.shape[1]
    ).sum(dim=(1, 2))
    inconsistent = base_group.gt(0) & adjusted_group.le(0)
    if inconsistent.any():
        raise RuntimeError(
            "PPL-group multiplier removed a non-empty retained-token budget"
        )
    nonempty = base_group.gt(0)
    group_scale = torch.where(
        nonempty,
        base_group / adjusted_group.clamp_min(1e-30),
        torch.ones_like(base_group),
    )
    scale = group_scale.repeat_interleave(group_width).unsqueeze(-1)
    normalized = (raw * scale).masked_fill(~valid, 0.0)
    restored_group = (base_mass * normalized).reshape(
        -1, group_width, multiplier.shape[1]
    ).sum(dim=(1, 2))
    relative_error = torch.where(
        nonempty,
        (restored_group - base_group).abs() / base_group.clamp_min(1e-30),
        torch.zeros_like(base_group),
    ).max()
    values = normalized[valid]
    return normalized.detach(), {
        "ppl_group_soft_normalize_cfg": 1.0,
        "ppl_group_soft_empty_group_ratio": float((~nonempty).float().mean().item()),
        "ppl_group_soft_scale_mean": float(scale[:, 0].mean().item()),
        "ppl_group_soft_scale_min": float(scale[:, 0].min().item()),
        "ppl_group_soft_scale_max": float(scale[:, 0].max().item()),
        "ppl_group_soft_multiplier_mean": float(values.mean().item()),
        "ppl_group_soft_budget_max_relative_error": float(relative_error.item()),
    }


@torch.no_grad()
def restrict_soft_mask_to_untruncated_rollouts(
    *,
    effective_token_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    enabled: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Keep soft weighting only where hard handling retained every valid token."""
    if effective_token_mask.shape != completion_mask.shape:
        raise ValueError("effective and completion masks must have matching shapes")
    if effective_token_mask.ndim != 2:
        raise ValueError("soft eligibility masks must be rank-2 tensors")
    effective = effective_token_mask.bool()
    completion = completion_mask.bool()
    if (effective & ~completion).any():
        raise ValueError("effective token mask cannot include completion padding")

    untruncated = effective.eq(completion).all(dim=-1)
    selected = effective
    if enabled:
        selected = effective & untruncated.unsqueeze(-1)
    return selected, {
        "kg_lift_untruncated_only_cfg": float(enabled),
        "kg_lift_untruncated_rollout_ratio": float(untruncated.float().mean().item()),
        "kg_lift_soft_eligible_rollout_ratio": float(
            selected.any(dim=-1).float().mean().item()
        ),
    }


@torch.no_grad()
def normalize_teacher_sequence_scores(
    *,
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    num_generations: int,
    grouping: str,
    temperature: float,
    weighting_enabled: bool,
    allow_empty_sequences: bool,
) -> torch.Tensor:
    """Normalize sequence scores while preserving the legacy weight budget."""
    if scores.ndim != 1 or valid_mask.ndim != 1 or scores.shape != valid_mask.shape:
        raise ValueError("sequence scores and valid mask must be matching rank-1 tensors")
    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    if scores.numel() == 0 or scores.numel() % num_generations != 0:
        raise ValueError(
            "sequence count must be non-zero and divisible by num_generations"
        )
    if temperature <= 0.0:
        raise ValueError("sequence-PPL temperature must be positive")
    if grouping not in {
        "legacy_contiguous",
        "teacher_prompt_aligned",
        "microbatch_global",
    }:
        raise ValueError(f"unsupported sequence-PPL grouping: {grouping!r}")

    group_width = (
        scores.numel() if grouping == "microbatch_global" else num_generations
    )
    grouped_scores = scores.view(-1, group_width)
    grouped_valid = valid_mask.bool().view(-1, group_width)
    if (~grouped_valid).any():
        if not allow_empty_sequences:
            raise RuntimeError(
                "empty sequence-PPL mask is only supported for clean_prefix scope"
            )
        if (~grouped_valid.any(dim=-1)).any():
            raise RuntimeError(
                "clean-prefix PPL found a normalization group with no clean sampled token"
            )
        neutral_score = (
            (grouped_scores * grouped_valid.float()).sum(dim=-1, keepdim=True)
            / grouped_valid.float().sum(dim=-1, keepdim=True)
        )
        grouped_scores = torch.where(grouped_valid, grouped_scores, neutral_score)

    budget_per_group = group_width / num_generations
    if weighting_enabled:
        grouped_weights = torch.softmax(grouped_scores / temperature, dim=-1)
        grouped_weights = grouped_weights * budget_per_group
    else:
        grouped_weights = torch.full_like(
            grouped_scores,
            1.0 / num_generations,
        )
    return grouped_weights.reshape(-1)


def shuffle_generation_groups(
    sequence_dict: dict,
    *,
    num_generations: int,
    group_order: torch.Tensor | None = None,
) -> dict:
    """Shuffle complete prompt rollout groups while preserving row alignment."""
    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    batch_size = None
    for value in sequence_dict.values():
        if value is None or (isinstance(value, torch.Tensor) and value.ndim == 0):
            continue
        batch_size = len(value)
        break
    if batch_size is None:
        raise ValueError("sequence_dict has no batched value")
    if batch_size % num_generations != 0:
        raise ValueError(
            f"batch size {batch_size} is not divisible by num_generations={num_generations}"
        )
    group_count = batch_size // num_generations
    if group_order is None:
        group_order = torch.randperm(group_count)
    if group_order.ndim != 1 or group_order.numel() != group_count:
        raise ValueError("group_order must contain exactly one entry per rollout group")
    order_list = [int(item) for item in group_order.detach().cpu().tolist()]
    if sorted(order_list) != list(range(group_count)):
        raise ValueError("group_order must be a permutation of rollout group indices")
    row_order = [
        group_idx * num_generations + offset
        for group_idx in order_list
        for offset in range(num_generations)
    ]

    def permute(value):
        if value is None or (isinstance(value, torch.Tensor) and value.ndim == 0):
            return value
        if len(value) != batch_size:
            raise ValueError("all batched sequence_dict values must have the same length")
        if isinstance(value, torch.Tensor):
            index = torch.tensor(row_order, dtype=torch.long, device=value.device)
            return value[index]
        return [value[index] for index in row_order]

    return {key: permute(value) for key, value in sequence_dict.items()}


@torch.no_grad()
def compute_projected_student_old_alignment(
    *,
    student_logits: torch.Tensor,
    teacher_union_token_ids: torch.Tensor,
    teacher_union_valid_mask: torch.Tensor,
    new_teacher_union_logps: torch.Tensor,
    old_control_union_logps: torch.Tensor,
    normalize_over_projection: bool = False,
    log_ratio_clip: float = 30.0,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Calibrate student old-state alignment against the clean new teacher.

    The vocabulary projection is the deduplicated union of the new-teacher and
    old-control top-k candidates.  Within that projection, the signal compares
    the expected old-vs-new log likelihood ratio under the student distribution
    with the same expectation under the new-KG teacher distribution.  The
    latter is a same-prefix clean reference, so generic prompt and position
    effects shared by the new teacher are subtracted rather than interpreted as
    knowledge conflict.

    This is deliberately named a projected signal: it is not an exact
    full-vocabulary KL gap.  With full-vocabulary-normalized inputs, returned
    probability masses expose how much of each distribution the projection
    covers.  ``normalize_over_projection=True`` instead performs conditional
    normalization inside the union and returns unit masses; this avoids
    materializing full-vocabulary softmax tensors during training.
    """
    if student_logits.dim() != 3:
        raise ValueError("student logits must have shape [batch, length, vocab]")
    expected_shape = student_logits.shape[:2]
    union_shape = teacher_union_token_ids.shape
    if len(union_shape) != 3 or union_shape[:2] != expected_shape:
        raise ValueError("teacher union ids must match student batch and length")
    for name, value in {
        "teacher union valid mask": teacher_union_valid_mask,
        "new-teacher union log-probabilities": new_teacher_union_logps,
        "old-control union log-probabilities": old_control_union_logps,
    }.items():
        if value.shape != union_shape:
            raise ValueError(f"{name} must match teacher union ids")
    if log_ratio_clip <= 0.0 or eps <= 0.0:
        raise ValueError("log-ratio clip and epsilon must be positive")
    valid = teacher_union_valid_mask.bool()
    if (~valid.any(dim=-1)).any():
        raise ValueError("each decision must have at least one valid union candidate")

    if normalize_over_projection:
        student_union_logps = torch.gather(
            student_logits.float(), dim=-1, index=teacher_union_token_ids
        )
        student_union_logps = student_union_logps.masked_fill(~valid, -torch.inf)
        student_union_logps = student_union_logps - torch.logsumexp(
            student_union_logps, dim=-1, keepdim=True
        )
    else:
        student_logps = torch.log_softmax(student_logits.float(), dim=-1)
        student_union_logps = torch.gather(
            student_logps, dim=-1, index=teacher_union_token_ids
        )
    new_logps = new_teacher_union_logps.float()
    old_logps = old_control_union_logps.float()
    if normalize_over_projection:
        new_logps = new_logps.masked_fill(~valid, -torch.inf)
        old_logps = old_logps.masked_fill(~valid, -torch.inf)
        new_logps = new_logps - torch.logsumexp(new_logps, dim=-1, keepdim=True)
        old_logps = old_logps - torch.logsumexp(old_logps, dim=-1, keepdim=True)
    valid_float = valid.float()
    student_probs = student_union_logps.exp() * valid_float
    new_probs = new_logps.exp() * valid_float
    old_probs = old_logps.exp() * valid_float
    student_mass = student_probs.sum(dim=-1)
    new_mass = new_probs.sum(dim=-1)
    old_mass = old_probs.sum(dim=-1)

    student_conditional = student_probs / student_mass.unsqueeze(-1).clamp_min(eps)
    new_conditional = new_probs / new_mass.unsqueeze(-1).clamp_min(eps)
    old_vs_new_log_ratio = torch.zeros_like(new_logps)
    old_vs_new_log_ratio[valid] = (
        old_logps[valid] - new_logps[valid]
    ).clamp(min=-float(log_ratio_clip), max=float(log_ratio_clip))
    student_alignment = (student_conditional * old_vs_new_log_ratio).sum(dim=-1)
    clean_alignment = (new_conditional * old_vs_new_log_ratio).sum(dim=-1)
    old_alignment = (old_probs / old_mass.unsqueeze(-1).clamp_min(eps) * old_vs_new_log_ratio).sum(dim=-1)
    centered_alignment = student_alignment - clean_alignment
    clean_variance = (
        new_conditional
        * (old_vs_new_log_ratio - clean_alignment.unsqueeze(-1)).square()
    ).sum(dim=-1)
    centered_alignment_z = centered_alignment / clean_variance.clamp_min(eps).sqrt()
    projected_teacher_total_variation = (
        0.5 * (new_probs - old_probs).abs().sum(dim=-1)
    )

    return {
        "projected_student_old_alignment": student_alignment,
        "projected_clean_old_alignment": clean_alignment,
        "projected_old_old_alignment": old_alignment,
        "projected_clean_centered_old_alignment": centered_alignment,
        "projected_clean_centered_old_alignment_z": centered_alignment_z,
        "projected_student_probability_mass": student_mass,
        "projected_new_teacher_probability_mass": new_mass,
        "projected_old_control_probability_mass": old_mass,
        "projected_clean_old_alignment_std": clean_variance.clamp_min(0.0).sqrt(),
        "projected_teacher_total_variation": projected_teacher_total_variation,
    }


@torch.no_grad()
def compute_projected_dual_state_multiplier(
    *,
    student_logits: torch.Tensor,
    teacher_union_token_ids: torch.Tensor,
    teacher_union_valid_mask: torch.Tensor,
    new_teacher_union_logps: torch.Tensor,
    old_control_union_logps: torch.Tensor,
    new_teacher_sampled_logps: torch.Tensor,
    old_control_sampled_logps: torch.Tensor,
    valid_mask: torch.Tensor,
    attenuation_alpha: float = 0.25,
    current_boost_beta: float = 0.0,
    event_threshold: float = 0.0,
    history_event_threshold: float | None = None,
    current_event_threshold: float | None = None,
    event_quantile: float | None = None,
    event_scale_quantile: float = 0.999,
    top_fraction: float = 1.0,
    severity_scale: float = 1.0,
    normalize_per_rollout: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine current correction demand with exclusive prefix contamination.

    A current event is strong only when (a) the student's distribution is more
    oldward than the clean KG teacher and (b) the realized sampled token is
    more likely under the old-state control.  The event may boost only its own
    decision. Lag-1 attenuation depends on the immediately preceding token.
    The first decision receives no attenuation from earlier tokens.
    """
    if not 0.0 <= float(attenuation_alpha) <= 1.0:
        raise ValueError("dual-state attenuation alpha must be in [0, 1]")
    if not 0.0 <= float(current_boost_beta) <= 1.0:
        raise ValueError("dual-state current boost beta must be in [0, 1]")
    resolved_history_threshold = (
        float(event_threshold)
        if history_event_threshold is None
        else float(history_event_threshold)
    )
    resolved_current_threshold = (
        float(event_threshold)
        if current_event_threshold is None
        else float(current_event_threshold)
    )
    if min(
        float(event_threshold),
        resolved_history_threshold,
        resolved_current_threshold,
    ) < 0.0:
        raise ValueError("dual-state event thresholds must be non-negative")
    if event_quantile is not None and not (
        0.0 < event_quantile < event_scale_quantile < 1.0
    ):
        raise ValueError(
            "dual-state quantiles must satisfy "
            "0 < event_quantile < event_scale_quantile < 1"
        )
    if event_quantile is not None and (
        history_event_threshold is not None or current_event_threshold is not None
    ):
        raise ValueError(
            "dual-state split fixed thresholds cannot be combined with quantiles"
        )
    if not 0.0 < float(top_fraction) <= 1.0:
        raise ValueError("dual-state top fraction must be in (0, 1]")
    if severity_scale <= 0.0:
        raise ValueError("dual-state severity scale must be positive")
    if valid_mask.shape != student_logits.shape[:2]:
        raise ValueError("dual-state valid mask must match student decisions")
    for name, values in (
        ("new-teacher sampled log-probabilities", new_teacher_sampled_logps),
        ("old-control sampled log-probabilities", old_control_sampled_logps),
    ):
        if values.shape != valid_mask.shape:
            raise ValueError(f"{name} must match the valid mask")
    alignment = compute_projected_student_old_alignment(
        student_logits=student_logits,
        teacher_union_token_ids=teacher_union_token_ids,
        teacher_union_valid_mask=teacher_union_valid_mask,
        new_teacher_union_logps=new_teacher_union_logps,
        old_control_union_logps=old_control_union_logps,
        normalize_over_projection=True,
    )
    valid = valid_mask.bool()
    current_demand = torch.log1p(
        torch.relu(alignment["projected_clean_centered_old_alignment"])
        * alignment["projected_teacher_total_variation"].clamp_min(0.0)
    )
    realized_old_support = torch.relu(
        old_control_sampled_logps.float() - new_teacher_sampled_logps.float()
    )
    raw_current_event = (
        current_demand * torch.log1p(realized_old_support)
    ).masked_fill(~valid, 0.0)
    observed_history_threshold = raw_current_event.new_tensor(
        resolved_history_threshold
    )
    observed_current_threshold = raw_current_event.new_tensor(
        resolved_current_threshold
    )
    observed_upper = observed_current_threshold + float(severity_scale)
    if event_quantile is None:
        current_event = torch.relu(raw_current_event - observed_current_threshold)
        current_severity = 1.0 - torch.exp(
            -current_event / float(severity_scale)
        )
        history_event = torch.relu(raw_current_event - observed_history_threshold)
        history_severity = 1.0 - torch.exp(
            -history_event / float(severity_scale)
        )
    else:
        valid_raw = raw_current_event[valid]
        if valid_raw.numel() == 0:
            observed_history_threshold = raw_current_event.new_zeros(())
            observed_current_threshold = raw_current_event.new_zeros(())
            observed_upper = raw_current_event.new_zeros(())
        else:
            observed_current_threshold = torch.quantile(
                valid_raw.float(), event_quantile
            )
            observed_history_threshold = observed_current_threshold
            observed_upper = torch.quantile(
                valid_raw.float(), event_scale_quantile
            )
        current_event = torch.relu(raw_current_event - observed_current_threshold)
        quantile_span = (
            observed_upper - observed_current_threshold
        ).clamp_min(1e-8)
        current_severity = (current_event / quantile_span).clamp(max=1.0)
        history_event = current_event
        history_severity = current_severity

    prior_state = torch.zeros_like(history_severity)
    prior_state[:, 1:] = history_severity[:, :-1]
    positive_state = torch.relu(prior_state)
    state_severity = positive_state / (1.0 + positive_state)

    selected = valid & state_severity.gt(0)
    if top_fraction < 1.0:
        selected = torch.zeros_like(valid)
        for row_idx in range(state_severity.shape[0]):
            valid_count = int(valid[row_idx].sum().item())
            positive_indices = torch.nonzero(
                valid[row_idx] & state_severity[row_idx].gt(0), as_tuple=False
            ).flatten()
            if valid_count == 0 or positive_indices.numel() == 0:
                continue
            keep_count = min(
                positive_indices.numel(),
                max(1, math.ceil(valid_count * float(top_fraction))),
            )
            chosen = positive_indices[
                torch.topk(state_severity[row_idx, positive_indices], keep_count).indices
            ]
            selected[row_idx, chosen] = True
        state_severity = state_severity.masked_fill(~selected, 0.0)

    multiplier = (
        (1.0 - float(attenuation_alpha) * state_severity)
        * (1.0 + float(current_boost_beta) * current_severity)
    ).masked_fill(~valid, 0.0)

    if normalize_per_rollout:
        valid_count = valid.sum(dim=-1, keepdim=True)
        valid_mean = multiplier.sum(dim=-1, keepdim=True) / valid_count.clamp_min(1)
        multiplier = torch.where(
            valid,
            multiplier / valid_mean.clamp_min(1e-8),
            torch.zeros_like(multiplier),
        )

    valid_event = current_event[valid]
    valid_history_event = history_event[valid]
    valid_state = prior_state[valid]
    valid_multiplier = multiplier[valid]
    stats = {
        "dual_state_attenuation_alpha_cfg": float(attenuation_alpha),
        "dual_state_current_boost_beta_cfg": float(current_boost_beta),
        "dual_state_event_threshold_cfg": float(event_threshold),
        "dual_state_history_event_threshold_cfg": resolved_history_threshold,
        "dual_state_current_event_threshold_cfg": resolved_current_threshold,
        "dual_state_event_quantile_cfg": (
            float(event_quantile) if event_quantile is not None else -1.0
        ),
        "dual_state_event_scale_quantile_cfg": float(event_scale_quantile),
        "dual_state_state_is_cumulative_cfg": 0.0,
        "dual_state_state_aggregation_cfg": 3.0,
        "dual_state_state_mapping_cfg": 1.0,
        "dual_state_top_fraction_cfg": float(top_fraction),
        "dual_state_observed_threshold": float(observed_current_threshold.item()),
        "dual_state_observed_history_threshold": float(
            observed_history_threshold.item()
        ),
        "dual_state_observed_current_threshold": float(
            observed_current_threshold.item()
        ),
        "dual_state_observed_upper": float(observed_upper.item()),
        "dual_state_severity_scale_cfg": float(severity_scale),
        "dual_state_normalize_cfg": float(normalize_per_rollout),
        "dual_state_valid_tokens": float(valid_event.numel()),
    }
    if valid_event.numel() > 0:
        stats.update(
            {
                "dual_state_current_event_mean": float(valid_event.mean().item()),
                "dual_state_current_event_active_ratio": float(
                    valid_event.gt(0).float().mean().item()
                ),
                "dual_state_history_event_mean": float(
                    valid_history_event.mean().item()
                ),
                "dual_state_history_event_active_ratio": float(
                    valid_history_event.gt(0).float().mean().item()
                ),
                "dual_state_prior_state_mean": float(valid_state.mean().item()),
                "dual_state_prior_state_active_ratio": float(
                    valid_state.gt(0).float().mean().item()
                ),
                # Keep the legacy names for existing analysis consumers.
                "dual_state_prior_max_mean": float(valid_state.mean().item()),
                "dual_state_prior_max_active_ratio": float(
                    valid_state.gt(0).float().mean().item()
                ),
                "dual_state_raw_event_above_threshold_ratio": float(
                    raw_current_event[valid]
                    .gt(observed_current_threshold)
                    .float()
                    .mean()
                    .item()
                ),
                "dual_state_raw_event_above_history_threshold_ratio": float(
                    raw_current_event[valid]
                    .gt(observed_history_threshold)
                    .float()
                    .mean()
                    .item()
                ),
                "dual_state_selected_token_ratio": float(
                    selected[valid].float().mean().item()
                ),
                "dual_state_multiplier_mean": float(valid_multiplier.mean().item()),
                "dual_state_multiplier_min": float(valid_multiplier.min().item()),
                "dual_state_multiplier_max": float(valid_multiplier.max().item()),
            }
        )
    return multiplier.detach(), stats


def resolve_teacher_sequence_ppl_mask(
    *,
    completion_mask: torch.Tensor,
    token_keep_mask: torch.Tensor | None,
    scope: str,
) -> torch.Tensor:
    """Select the tokens used to score each rollout for sequence-PPL weighting."""
    if completion_mask.dim() != 2:
        raise ValueError("sequence-PPL masking expects a [batch, completion_length] mask")
    completion_mask = completion_mask.bool()
    if scope == "completion":
        return completion_mask
    if scope != "corrective_prefix":
        raise ValueError(f"unsupported teacher sequence-PPL scope: {scope!r}")
    if token_keep_mask is None:
        raise ValueError(
            "teacher sequence-PPL scope 'corrective_prefix' requires a corrective token mask"
        )
    if token_keep_mask.shape != completion_mask.shape:
        raise ValueError(
            "corrective token mask must match the completion mask for sequence-PPL scoring"
        )
    selected = completion_mask & token_keep_mask.bool()
    if (~selected.any(dim=-1)).any():
        raise RuntimeError(
            "teacher sequence-PPL scope 'corrective_prefix' found a rollout with no retained token"
        )
    return selected


def build_clean_prefix_ppl_mask(
    *,
    completion_mask: torch.Tensor,
    first_error_token_indices: list[int | None],
) -> torch.Tensor:
    """Keep sampled labels strictly before each explicitly located bad token."""
    if completion_mask.dim() != 2:
        raise ValueError("clean-prefix PPL masking expects a 2D completion mask")
    if len(first_error_token_indices) != completion_mask.shape[0]:
        raise ValueError("clean-prefix error-index batch does not match completion mask")
    selected = completion_mask.bool().clone()
    valid_lengths = selected.long().sum(dim=-1).tolist()
    for row_idx, raw_error_index in enumerate(first_error_token_indices):
        if raw_error_index is None:
            continue
        error_index = int(raw_error_index)
        if error_index < 0 or error_index >= valid_lengths[row_idx]:
            raise ValueError(
                f"clean-prefix error token index {error_index} is outside rollout "
                f"length {valid_lengths[row_idx]} at row {row_idx}"
            )
        selected[row_idx, error_index:] = False
    return selected
