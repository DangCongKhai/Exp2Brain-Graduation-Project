"""Rewrite short HCP queries into the training sentence shape."""

from __future__ import annotations

import re

_CONTRAST_SPLIT = re.compile(r"\s+(?:versus|minus|vs\.?)\s+", re.IGNORECASE)


def to_training_style_query(query_text: str) -> str:
    """Turn a short contrast label into a training-style sentence.

    A query with ``vs``, ``versus``, or ``minus`` becomes a greater-than
    sentence. The split is the first contrast word only. A query with none
    of those words becomes a single-condition sentence, with no baseline added.

    Args:
        query_text (str): Short HCP or IBC query.

    Returns:
        str: Sentence in the training style.
    """
    stripped_query = query_text.strip()
    parts = _CONTRAST_SPLIT.split(stripped_query, maxsplit=1)
    if len(parts) == 2:
        left_condition, right_condition = (part.strip() for part in parts)
        return (
            f"Activation was greater for {left_condition} than for {right_condition}."
        )
    return f"Activation during {stripped_query}."
