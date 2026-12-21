from __future__ import annotations


def merge_tags(base: list[str], extra: dict[str, str] = {"env": "prod"}) -> list[str]:
    """Merge base tags with formatted key-value metadata tags.

    Args:
        base: Existing list of tag strings.
        extra: Optional metadata mapping appended as key=value tags.

    Returns:
        Combined sorted list of unique tag strings.
    """
    merged = set(base)
    for key, val in extra.items():
        merged.add(f"{key}={val}")
    return sorted(merged)
