"""Quality filtering, docstring-style detection, and secret/PII scrubbing."""

from __future__ import annotations

import re
from typing import Literal

from docucode.schemas import FunctionRecord

_GOOGLE_SECTION_RE = re.compile(
    r"^\s*(Args|Arguments|Returns|Yields|Raises|Attributes|Examples|Note|Notes)\s*:",
    re.MULTILINE,
)
_NUMPY_SECTION_RE = re.compile(
    r"^\s*(Parameters|Returns|Yields|Raises|Attributes|Examples|Notes)\s*\n\s*-{3,}\s*$",
    re.MULTILINE,
)
_STUB_RE = re.compile(r"^\s*(todo|fixme|tbd|placeholder|pass)\b", re.IGNORECASE)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
)


def detect_docstring_style(docstring: str | None) -> Literal["google", "numpy", "unknown"]:
    """Classify a docstring as Google, NumPy, or unknown based on section headers."""
    if not docstring or not docstring.strip():
        return "unknown"
    numpy_hits = len(_NUMPY_SECTION_RE.findall(docstring))
    google_hits = len(_GOOGLE_SECTION_RE.findall(docstring))
    if numpy_hits > 0 and numpy_hits >= google_hits:
        return "numpy"
    if google_hits > 0:
        return "google"
    return "unknown"


def has_secret(text: str) -> bool:
    """Return True if text matches a high-confidence API key or private key pattern."""
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def filter_record(
    record: FunctionRecord,
    *,
    min_docstring_chars: int = 12,
    max_source_chars: int = 6000,
    drop_tests: bool = True,
    require_known_style: bool = True,
) -> tuple[bool, str | None]:
    """Evaluate quality gates for a single ``FunctionRecord``.

    Returns ``(keep, drop_reason)`` where ``drop_reason`` is ``None`` when kept.
    """
    if drop_tests and (
        record.contract.name.startswith("test_")
        or PathLikeTestCheck.is_test_path(record.file_path)
    ):
        return False, "test_function"

    doc = (record.docstring or "").strip()
    if not doc:
        return False, "no_docstring"

    if _STUB_RE.match(doc):
        return False, "stub_or_todo"

    if len(doc) < min_docstring_chars:
        return False, "too_short"

    if len(record.source_without_docstring) + len(doc) > max_source_chars:
        return False, "too_long"

    if has_secret(record.source_without_docstring) or has_secret(doc):
        return False, "secret_detected"

    style = detect_docstring_style(doc)
    record.style = style
    if require_known_style and style == "unknown":
        return False, "unknown_style"

    return True, None


class PathLikeTestCheck:
    @staticmethod
    def is_test_path(file_path: str) -> bool:
        normalized = file_path.replace("\\", "/").lower()
        name = normalized.rsplit("/", 1)[-1]
        return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in normalized
