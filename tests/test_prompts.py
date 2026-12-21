"""Unit tests for canonical prompt formatting parity."""

from __future__ import annotations

import pytest

from docucode.prompts import (
    DEFAULT_EOS_TOKEN,
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    format_for_tokenizer,
)


class _DummyTokenizer:
    eos_token = "<|eos|>"

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        out = "|".join(f"{m['role']}:{m['content']}" for m in conversation)
        if add_generation_prompt:
            out += "|assistant:"
        return out


def test_train_and_inference_prompts_share_identical_prefix() -> None:
    code = "def add(a: int, b: int) -> int:\n    return a + b"
    infer_msgs = build_messages(
        code=code,
        style="google",
        relevant_imports=["import math"],
        class_context="class Calc:",
    )
    train_msgs = build_messages(
        code=code,
        style="google",
        docstring="Add two integers.",
        relevant_imports=["import math"],
        class_context="class Calc:",
    )
    assert infer_msgs == train_msgs[:2]
    assert train_msgs[0]["content"] == SYSTEM_PROMPT
    assert train_msgs[2]["role"] == "assistant"
    assert train_msgs[2]["content"] == "Add two integers."


def test_invalid_style_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported docstring style"):
        build_user_prompt("def f(): pass", style="rst")  # type: ignore[arg-type]


def test_format_for_tokenizer_appends_eos_on_train_sequence() -> None:
    tok = _DummyTokenizer()
    msgs = build_messages("def f(): pass", style="numpy", docstring="Do nothing.")
    rendered = format_for_tokenizer(msgs, tokenizer=tok, add_generation_prompt=False)
    assert rendered.endswith("<|eos|>")

    infer_rendered = format_for_tokenizer(msgs[:2], tokenizer=tok, add_generation_prompt=True)
    assert infer_rendered.endswith("|assistant:")
    assert not infer_rendered.endswith("<|eos|>")


def test_fallback_format_includes_eos_when_no_tokenizer() -> None:
    msgs = build_messages("def f(): pass", style="google", docstring="Summary.")
    rendered = format_for_tokenizer(msgs, tokenizer=None, add_generation_prompt=False)
    assert f"Summary.{DEFAULT_EOS_TOKEN}" in rendered
