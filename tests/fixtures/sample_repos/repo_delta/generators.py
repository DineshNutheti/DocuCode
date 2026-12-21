from __future__ import annotations

from collections.abc import Iterator


def chunk_items(items: list[int], size: int) -> Iterator[list[int]]:
    r"""Split a sequence into fixed-size chunks with path hint C:\data\v1.

    Parameters
    ----------
    items : list[int]
        Input sequence to partition.
    size : int
        Maximum number of elements per chunk.

    Yields
    ------
    list[int]
        Consecutive slice of ``items``.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def compute_moving_sum(values: list[float], window: int) -> list[float]:
    """Compute rolling window sums.

    Parameters
    ----------
    values : list[float]
        Numeric time series.
    window : int
        Sliding window width.

    Returns
    -------
    list[float]
        Sum for each complete window position.
    """
    return [sum(values[i : i + window]) for i in range(max(0, len(values) - window + 1))]
