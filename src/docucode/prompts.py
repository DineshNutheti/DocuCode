"""Single source of truth for prompt and chat-message formatting.

Shared across training, evaluation, CLI inference, and Colab notebooks to
eliminate train/inference prompt drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from docucode.schemas import DocstringStyle

DEFAULT_EOS_TOKEN = "<|im_end|>"

SYSTEM_PROMPT = (
    "You are a Python documentation assistant. Write a concise, accurate docstring "
    "in the requested style. Document every real parameter and return/yield value, "
    "and never invent parameters not present in the signature. Output only the raw "
    "docstring body without triple quotes or markdown fences."
)


class ChatTemplateTokenizer(Protocol):
    """Minimal tokenizer protocol supporting Hugging Face chat templates."""

    eos_token: str | None

    def apply_chat_template(
        self,
        conversation: Sequence[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> Any: ...


def build_user_prompt(
    code: str,
    style: DocstringStyle = "google",
    *,
    relevant_imports: Sequence[str] | None = None,
    class_context: str | None = None,
    retry_feedback: str | None = None,
) -> str:
    """Build the canonical user message for docstring generation."""
    if style not in ("google", "numpy"):
        raise ValueError(f"Unsupported docstring style: {style!r}. Expected 'google' or 'numpy'.")

    parts: list[str] = [f"Write a {style}-style docstring for the following Python function."]

    if relevant_imports:
        imports_block = "\n".join(imp.strip() for imp in relevant_imports if imp.strip())
        if imports_block:
            parts.append(f"Imports:\n```python\n{imports_block}\n```")

    if class_context and class_context.strip():
        parts.append(f"Enclosing class context:\n```python\n{class_context.strip()}\n```")

    parts.append(f"Function:\n```python\n{code.strip()}\n```")

    if retry_feedback and retry_feedback.strip():
        parts.append(
            "Your previous docstring failed deterministic AST validation. "
            f"Fix these exact issues and output only the corrected docstring body:\n"
            f"{retry_feedback.strip()}"
        )

    return "\n\n".join(parts)


def build_messages(
    code: str,
    style: DocstringStyle = "google",
    *,
    docstring: str | None = None,
    relevant_imports: Sequence[str] | None = None,
    class_context: str | None = None,
    retry_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages list for training (with docstring) or inference (without)."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                code=code,
                style=style,
                relevant_imports=relevant_imports,
                class_context=class_context,
                retry_feedback=retry_feedback,
            ),
        },
    ]
    if docstring is not None:
        messages.append({"role": "assistant", "content": docstring.strip()})
    return messages


def render_fallback_chat(
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    eos_token: str = DEFAULT_EOS_TOKEN,
) -> str:
    """Deterministic Qwen-style ChatML fallback when tokenizer lacks a chat template."""
    rendered_parts: list[str] = []
    for msg in messages:
        rendered_parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}{eos_token}\n")
    if add_generation_prompt:
        rendered_parts.append("<|im_start|>assistant\n")
    return "".join(rendered_parts)


def format_for_tokenizer(
    messages: Sequence[dict[str, str]],
    tokenizer: ChatTemplateTokenizer | None = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages via tokenizer.apply_chat_template or deterministic fallback."""
    eos_token = (tokenizer.eos_token if tokenizer and tokenizer.eos_token else None) or DEFAULT_EOS_TOKEN
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(text, str):
                if not add_generation_prompt and not text.rstrip().endswith(eos_token):
                    text = f"{text}{eos_token}"
                return text
        except ValueError:
            pass
    return render_fallback_chat(
        messages,
        add_generation_prompt=add_generation_prompt,
        eos_token=eos_token,
    )
