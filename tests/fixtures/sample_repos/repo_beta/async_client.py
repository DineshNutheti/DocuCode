from __future__ import annotations

import asyncio
import os  # unused import to test relevant_imports filtering
from typing import Any


def custom_retry(times: int):
    def decorator(fn):
        return fn

    return decorator


@custom_retry(times=3)
async def fetch_payload(
    url: str,
    /,
    timeout: float = 5.0,
    *args: str,
    retries: int = 2,
    **kwargs: Any,
) -> dict[str, Any]:
    """Fetch a JSON payload asynchronously from a URL.

    Args:
        url: Target HTTP endpoint URL.
        timeout: Request timeout in seconds.
        *args: Additional positional path segments.
        retries: Number of retry attempts on transient errors.
        **kwargs: Extra keyword arguments forwarded to transport.

    Returns:
        Parsed JSON response mapping.
    """
    await asyncio.sleep(0)
    if not url.startswith("http"):
        raise ValueError("Invalid URL")
    return {"url": url, "timeout": timeout, "args": args, "retries": retries, "extra": kwargs}
