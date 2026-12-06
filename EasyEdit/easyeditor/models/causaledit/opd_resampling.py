from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RepetitionGroupSummary:
    keep_mask: tuple[bool, ...]
    valid_counts: tuple[int, ...]
    deficient_groups: tuple[int, ...]


@dataclass(frozen=True)
class SemanticGroupSummary:
    boundary_free_mask: tuple[bool, ...]
    clean_counts: tuple[int, ...]
    zero_clean_groups: tuple[int, ...]


def repetition_ratio(
    token_ids: Sequence[int],
    *,
    ngram_n: int,
    tail_window_size: int,
) -> float:
    """Return the same tail duplicate-ngram ratio used by OPD filtering."""
    n = max(int(ngram_n), 1)
    tail_size = max(int(tail_window_size), n)
    if len(token_ids) < n:
        return 0.0
    tail = list(token_ids[-tail_size:])
    total = len(tail) - n + 1
    ngrams = [tuple(tail[pos : pos + n]) for pos in range(total)]
    return 1.0 - (len(set(ngrams)) / max(total, 1))


def summarize_repetition_groups(
    completion_ids: Sequence[Sequence[int]],
    *,
    num_generations: int,
    min_valid_rollouts: int,
    ngram_n: int,
    tail_window_size: int,
    ratio_threshold: float,
) -> RepetitionGroupSummary:
    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    if min_valid_rollouts <= 0 or min_valid_rollouts > num_generations:
        raise ValueError(
            "min_valid_rollouts must be in [1, num_generations], "
            f"got {min_valid_rollouts} for {num_generations} generations"
        )
    if len(completion_ids) % num_generations != 0:
        raise ValueError(
            f"completion count {len(completion_ids)} is not divisible by "
            f"num_generations={num_generations}"
        )
    keep_mask = tuple(
        repetition_ratio(
            ids,
            ngram_n=ngram_n,
            tail_window_size=tail_window_size,
        )
        <= float(ratio_threshold)
        for ids in completion_ids
    )
    valid_counts = tuple(
        sum(keep_mask[start : start + num_generations])
        for start in range(0, len(keep_mask), num_generations)
    )
    deficient = tuple(
        group_idx
        for group_idx, valid_count in enumerate(valid_counts)
        if valid_count < min_valid_rollouts
    )
    return RepetitionGroupSummary(
        keep_mask=keep_mask,
        valid_counts=valid_counts,
        deficient_groups=deficient,
    )


def summarize_semantic_groups(
    boundary_free_mask: Sequence[bool],
    *,
    num_generations: int,
) -> SemanticGroupSummary:
    """Summarize existing hard-boundary decisions without inventing a score."""
    if num_generations <= 0:
        raise ValueError("num_generations must be positive")
    mask = tuple(bool(value) for value in boundary_free_mask)
    if len(mask) % num_generations != 0:
        raise ValueError(
            f"rollout count {len(mask)} is not divisible by "
            f"num_generations={num_generations}"
        )
    clean_counts = tuple(
        sum(mask[start : start + num_generations])
        for start in range(0, len(mask), num_generations)
    )
    return SemanticGroupSummary(
        boundary_free_mask=mask,
        clean_counts=clean_counts,
        zero_clean_groups=tuple(
            group_idx
            for group_idx, clean_count in enumerate(clean_counts)
            if clean_count == 0
        ),
    )


def select_zero_clean_retry_rows(
    *,
    initial: SemanticGroupSummary,
    candidate: SemanticGroupSummary,
    candidate_repetition_keep_mask: Sequence[bool],
    num_generations: int,
) -> tuple[int, ...]:
    """Select only clean, non-repetitive matched retries for zero-clean groups."""
    if len(initial.boundary_free_mask) != len(candidate.boundary_free_mask):
        raise ValueError("initial and candidate semantic masks must have equal length")
    repetition_mask = tuple(bool(value) for value in candidate_repetition_keep_mask)
    if len(repetition_mask) != len(candidate.boundary_free_mask):
        raise ValueError("candidate repetition mask must match semantic mask length")
    selected = []
    for group_idx in initial.zero_clean_groups:
        start = group_idx * num_generations
        stop = start + num_generations
        for row_idx in range(start, stop):
            if candidate.boundary_free_mask[row_idx] and repetition_mask[row_idx]:
                selected.append(row_idx)
    return tuple(selected)
