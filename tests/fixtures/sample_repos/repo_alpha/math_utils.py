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
    if denominator == 0:
        raise ValueError("denominator must not be zero")
    return round(math.fsum([numerator]) / denominator, 6)
