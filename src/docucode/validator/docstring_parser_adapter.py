"""Adapter around ``docstring_parser`` with strict section & hygiene checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from docstring_parser import DocstringStyle as DPStyle
from docstring_parser import ParseError, parse

from docucode.data.filters import detect_docstring_style
from docucode.schemas import DocstringStyle

_LEAKED_TOKENS: tuple[str, ...] = (
    "### Instruction:",
    "### Response:",
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
)

_GOOGLE_RETURNS_RE = re.compile(r"^\s*Returns\s*:", re.MULTILINE)
_GOOGLE_YIELDS_RE = re.compile(r"^\s*Yields\s*:", re.MULTILINE)
_NUMPY_RETURNS_RE = re.compile(r"^\s*Returns\s*\n\s*-{3,}\s*$", re.MULTILINE)
_NUMPY_YIELDS_RE = re.compile(r"^\s*Yields\s*\n\s*-{3,}\s*$", re.MULTILINE)
_FENCE_RE = re.compile(r"```")


@dataclass
class ParsedDocstring:
    """Normalized structural view of a candidate docstring."""

    summary: str
    params: list[str] = field(default_factory=list)
    raw_params: list[str] = field(default_factory=list)
    has_returns_section: bool = False
    has_yields_section: bool = False
    raises: list[str] = field(default_factory=list)
    detected_style: str = "unknown"
    has_any_section: bool = False
    hygiene_issues: list[str] = field(default_factory=list)


def normalize_param_name(name: str) -> str:
    """Normalize parameter identifiers by stripping leading stars and whitespace."""
    return name.strip().lstrip("*").strip()


def _check_hygiene(docstring: str) -> list[str]:
    issues: list[str] = []
    stripped = docstring.strip()
    if not stripped:
        issues.append("empty_docstring")
        return issues

    if (stripped.startswith('"""') or stripped.endswith('"""')) or (
        stripped.startswith("'''") or stripped.endswith("'''")
    ):
        issues.append("contains_triple_quotes")

    if _FENCE_RE.search(stripped):
        issues.append("contains_markdown_fence")

    for token in _LEAKED_TOKENS:
        if token in stripped:
            issues.append(f"leaked_delimiter:{token}")

    first_line = stripped.splitlines()[0].strip()
    if not first_line:
        issues.append("empty_summary")

    return issues


def parse_docstring(docstring: str, *, style: DocstringStyle) -> ParsedDocstring:
    """Parse a docstring strictly according to ``style`` and collect hygiene findings."""
    hygiene_issues = _check_hygiene(docstring)
    stripped = docstring.strip()
    if not stripped:
        return ParsedDocstring(summary="", hygiene_issues=hygiene_issues)

    detected_style = detect_docstring_style(stripped)
    dp_style = DPStyle.GOOGLE if style == "google" else DPStyle.NUMPYDOC
    try:
        parsed = parse(stripped, style=dp_style)
    except ParseError as exc:
        hygiene_issues.append(f"parse_error:{exc}")
        first_line = stripped.splitlines()[0].strip()
        return ParsedDocstring(
            summary=first_line,
            detected_style=detected_style,
            has_any_section=detected_style != "unknown",
            hygiene_issues=hygiene_issues,
        )

    raw_params = [p.arg_name.strip() for p in parsed.params if p.arg_name]
    norm_params = [normalize_param_name(name) for name in raw_params if normalize_param_name(name)]

    if style == "google":
        has_returns = bool(_GOOGLE_RETURNS_RE.search(stripped))
        has_yields = bool(_GOOGLE_YIELDS_RE.search(stripped))
    else:
        has_returns = bool(_NUMPY_RETURNS_RE.search(stripped))
        has_yields = bool(_NUMPY_YIELDS_RE.search(stripped))

    # Also catch cases where docstring_parser found returns/yields inside valid target style
    if detected_style in (style, "unknown") and parsed.returns is not None:
        if parsed.returns.is_generator:
            has_yields = True
        else:
            has_returns = True

    raises: list[str] = []
    for item in parsed.raises:
        if item.type_name:
            exc_name = item.type_name.strip().split()[0].rstrip(":")
            if exc_name:
                raises.append(exc_name)

    has_any_section = detected_style != "unknown" or bool(norm_params) or has_returns or has_yields or bool(raises)
    summary = (parsed.short_description or "").strip()
    if not summary and "empty_summary" not in hygiene_issues:
        hygiene_issues.append("empty_summary")

    return ParsedDocstring(
        summary=summary,
        params=norm_params,
        raw_params=raw_params,
        has_returns_section=has_returns,
        has_yields_section=has_yields,
        raises=sorted(set(raises)),
        detected_style=detected_style,
        has_any_section=has_any_section,
        hygiene_issues=hygiene_issues,
    )
