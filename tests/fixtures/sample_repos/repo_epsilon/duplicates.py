from __future__ import annotations

import math


def calculate_ratio(numerator: int | float, denominator: int | float) -> float:
    """Compute the ratio of numerator over denominator.

    Args:
        numerator: Top value in the division.
        denominator: Bottom non-zero value.

    Returns:
        Floating-point quotient rounded to six decimals.
    """
    # Extra comment should NOT change normalized_ast_hash
    if denominator == 0:
        raise ValueError("denominator must not be zero")
    return round(math.fsum([numerator]) / denominator, 6)


def stub_function(x: int) -> int:
    """TODO: write docstring."""
    return x + 1


def leaky_function(host: str) -> str:
    """Connect to host with token.

    Args:
        host: Target server host.

    Returns:
        Connection status string.
    """
    token = "sk-proj-1234567890abcdefghijklmnop"
    return f"{host}:{token}"
