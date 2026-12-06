from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RepetitionDivergence:
    token_index: int
    repetition_ratio: float
    repeated_ngram: tuple[int, ...]
    repeated_span_tokens: int
    occurrence_count: int


def locate_repetition_divergence(
    *,
    token_ids: list[int],
    ngram_n: int,
    tail_window_size: int,
    ratio_threshold: float,
    min_repeated_span_tokens: int,
    min_short_span_occurrences: int,
    short_span_max_gap_tokens: int,
    long_repeated_span_tokens: int,
) -> RepetitionDivergence | None:
    """Locate repetition onset after the existing tail-ratio gate fires.

    Only n-grams repeated in the diagnostic tail are eligible.  Their second
    occurrence is then located over the full completion so a loop that began
    before the tail window is corrected from its earliest observable onset.
    """
    n = max(int(ngram_n), 1)
    tail_size = max(int(tail_window_size), n)
    valid_length = len(token_ids)
    if valid_length < n:
        return None

    tail_start = max(0, valid_length - tail_size)
    tail = token_ids[tail_start:]
    tail_ngrams = [
        tuple(tail[pos : pos + n]) for pos in range(len(tail) - n + 1)
    ]
    repetition_ratio = 1.0 - (
        len(set(tail_ngrams)) / max(len(tail_ngrams), 1)
    )
    if repetition_ratio <= float(ratio_threshold):
        return None

    short_span = max(int(min_repeated_span_tokens), n)
    short_occurrences = max(int(min_short_span_occurrences), 3)
    long_span = max(int(long_repeated_span_tokens), short_span + 1)

    def locate_nth_occurrence(
        span_length: int,
        required_count: int,
        max_gap_tokens: int | None = None,
    ):
        positions: dict[tuple[int, ...], list[int]] = {}
        for position in range(valid_length - span_length + 1):
            span = tuple(token_ids[position : position + span_length])
            span_positions = positions.setdefault(span, [])
            span_positions.append(position)
            if len(span_positions) < required_count:
                continue
            recent = span_positions[-required_count:]
            if max_gap_tokens is not None and any(
                right - left > max_gap_tokens
                for left, right in zip(recent, recent[1:])
            ):
                continue
            if len(recent) == required_count:
                return position
        return None

    candidates = []
    short_position = locate_nth_occurrence(
        short_span,
        short_occurrences,
        max_gap_tokens=max(int(short_span_max_gap_tokens), short_span),
    )
    if short_position is not None:
        candidates.append((short_position, short_span, short_occurrences))
    long_position = locate_nth_occurrence(long_span, 2)
    if long_position is not None:
        candidates.append((long_position, long_span, 2))
    if not candidates:
        return None

    position, span_length, occurrence_count = min(candidates, key=lambda item: item[0])
    return RepetitionDivergence(
        token_index=position,
        repetition_ratio=repetition_ratio,
        repeated_ngram=tuple(token_ids[position : position + n]),
        repeated_span_tokens=span_length,
        occurrence_count=occurrence_count,
    )
