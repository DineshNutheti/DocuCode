"""Dataset loading and completion-only loss masking helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Protocol

from docucode.prompts import build_messages, format_for_tokenizer
from docucode.schemas import DocstringStyle, FunctionRecord


class EncodeTokenizer(Protocol):
    """Minimal tokenizer protocol for deterministic CPU masking tests."""

    eos_token: str | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def load_jsonl_records(path: Path) -> list[FunctionRecord]:
    """Load validated ``FunctionRecord`` rows from a JSONL split file."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    records: list[FunctionRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(FunctionRecord.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid FunctionRecord at {path}:{line_no}: {exc}") from exc
    return records


def build_completion_only_example(
    *,
    code: str,
    docstring: str,
    style: DocstringStyle,
    tokenizer: EncodeTokenizer,
    max_seq_length: int,
    relevant_imports: list[str] | None = None,
    class_context: str | None = None,
) -> dict[str, Any]:
    """Tokenize a sample with prompt tokens masked to ``-100`` in ``labels``."""
    full_messages = build_messages(
        code=code,
        style=style,
        docstring=docstring,
        relevant_imports=relevant_imports,
        class_context=class_context,
    )
    prompt_messages = full_messages[:2]

    prompt_text = format_for_tokenizer(prompt_messages, tokenizer=tokenizer, add_generation_prompt=True)
    full_text = format_for_tokenizer(full_messages, tokenizer=tokenizer, add_generation_prompt=False)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]

    # Ensure completion tokens stay aligned even if tokenizer merges boundary tokens
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    attention_mask = [1] * len(full_ids)

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "prompt_length": prompt_len,
    }


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def summarize_record_lengths(records: list[FunctionRecord]) -> dict[str, int]:
    """Estimate character and rough token lengths (chars / 4) for dry-run checks."""
    char_lengths = [
        len(r.source_without_docstring) + len(r.docstring or "") + len(" ".join(r.relevant_imports))
        for r in records
    ]
    approx_tokens = [max(1, c // 4) for c in char_lengths]
    return {
        "min_chars": min(char_lengths, default=0),
        "p50_chars": _percentile(char_lengths, 0.50),
        "p95_chars": _percentile(char_lengths, 0.95),
        "max_chars": max(char_lengths, default=0),
        "p95_approx_tokens": _percentile(approx_tokens, 0.95),
        "max_approx_tokens": max(approx_tokens, default=0),
    }
