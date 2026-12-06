"""Build calibrated reference sentences from benchmark rewrites."""


def build_factual_reference_pairs(requested_rewrites):
    """Every rewrite, same template, object-only change; no graph completion."""
    pairs = []
    for index, rewrite in enumerate(requested_rewrites):
        subject = str(rewrite.get("subject", "")).strip()
        relation = str(
            rewrite.get("relation_label")
            or rewrite.get("relation")
            or rewrite.get("relation_id")
            or ""
        ).strip()
        prompt = str(rewrite.get("prompt", "")).strip()
        if "{}" in prompt:
            fact_prefix = prompt.replace("{}", subject)
        elif relation:
            fact_prefix = f'The value of "{relation}" for {subject} is'
        else:
            raise ValueError(f"rewrite {index}: missing relation or subject template")
        values = []
        for key in ("target_true", "target_new"):
            value = rewrite.get(key)
            if isinstance(value, dict):
                value = value.get("str")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"rewrite {index}: missing {key}")
            values.append(value.strip())
        if not subject or values[0] == values[1]:
            raise ValueError(
                f"rewrite {index}: missing subject or identical old/new values"
            )
        pairs.append(
            {
                "rewrite_index": index,
                "old": f"{fact_prefix} {values[0]}.",
                "new": f"{fact_prefix} {values[1]}.",
            }
        )
    if not pairs:
        raise ValueError("case must contain at least one requested rewrite")
    return pairs


def validate_calibrated_rewrites(case, requested_rewrites, *, case_id):
    """Check that the bundle belongs to the selected benchmark case."""

    def reference_keys(references):
        def normalize(text):
            return " ".join(text.casefold().split()).rstrip(".!?")

        return {(normalize(pair["old"]), normalize(pair["new"])) for pair in references}

    if reference_keys(case["references"]) != reference_keys(
        build_factual_reference_pairs(requested_rewrites)
    ):
        raise ValueError(
            f"Case {case_id}: calibrated anchors do not match the requested rewrites. "
            "Use a text cone bundle prepared for this dataset."
        )
