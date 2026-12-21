"""TDD tests for docucode generator wrapper, CLI commands, and MODEL_CARD.md."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from docucode.cli import main as cli_main
from docucode.inference.generator import DocstringGenerator

runner = CliRunner()
FIXTURES = Path(__file__).parent / "fixtures" / "sample_repos"
ROOT = Path(__file__).parent.parent


def test_validate_cli_passes_valid_google_file_and_outputs_json() -> None:
    target = FIXTURES / "repo_alpha" / "math_utils.py"
    result = runner.invoke(
        cli_main.app,
        ["validate", "--file", str(target), "--style", "google", "--strict", "--format", "json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert len(payload) == 1
    assert payload[0]["function"] == "calculate_ratio"
    assert payload[0]["validation"]["passed"] is True


def test_validate_cli_strict_exits_1_on_missing_doc_or_param(tmp_path: Path) -> None:
    target = tmp_path / "bad.py"
    target.write_text(
        '''def mul(a: int, b: int) -> int:
    """Multiply numbers.

    Args:
        a: First value.

    Returns:
        Product.
    """
    return a * b
''',
        encoding="utf-8",
    )
    strict = runner.invoke(
        cli_main.app,
        ["validate", "--file", str(target), "--style", "google", "--strict", "--format", "json"],
    )
    assert strict.exit_code == 1
    data = json.loads(strict.output)
    assert data[0]["validation"]["missing_params"] == ["b"]

    non_strict = runner.invoke(
        cli_main.app,
        ["validate", "--file", str(target), "--style", "google", "--format", "json"],
    )
    assert non_strict.exit_code == 0


def test_validate_cli_exits_2_on_syntax_error() -> None:
    broken = FIXTURES / "repo_alpha" / "broken_syntax.py"
    result = runner.invoke(
        cli_main.app,
        ["validate", "--file", str(broken), "--style", "google"],
    )
    assert result.exit_code == 2


def test_generator_skips_retry_when_raw_passes() -> None:
    calls: list[str] = []

    def fake_generate(prompt: str, max_new_tokens: int) -> str:
        del max_new_tokens
        calls.append(prompt)
        return "Add two ints.\n\nArgs:\n    a: First.\n    b: Second.\n\nReturns:\n    Sum."

    gen = DocstringGenerator(model_id="mock", generate_fn=fake_generate)
    res = gen.generate_for_source(
        "def add(a: int, b: int) -> int:\n    return a + b",
        style="google",
        retry_once=True,
    )
    assert len(calls) == 1
    assert res.retried is False
    assert res.raw_validation.passed is True
    assert res.final_validation.passed is True


def test_generator_retries_once_with_ast_feedback_and_recovers() -> None:
    prompts: list[str] = []

    def fake_generate(prompt: str, max_new_tokens: int) -> str:
        del max_new_tokens
        prompts.append(prompt)
        if len(prompts) == 1:
            return "Add two ints.\n\nArgs:\n    a: First.\n\nReturns:\n    Sum."
        return "Add two ints.\n\nArgs:\n    a: First.\n    b: Second.\n\nReturns:\n    Sum."

    gen = DocstringGenerator(model_id="mock", generate_fn=fake_generate)
    res = gen.generate_for_source(
        "def add(a: int, b: int) -> int:\n    return a + b",
        style="google",
        retry_once=True,
    )
    assert len(prompts) == 2
    assert "b" in prompts[1]
    assert "AST validation" in prompts[1]
    assert res.retried is True
    assert res.raw_validation.passed is False
    assert res.raw_validation.missing_params == ["b"]
    assert res.final_validation.passed is True


def test_generate_cli_strict_and_invalid_style(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "fn.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    # Invalid style rejected with exit code 2
    bad_style = runner.invoke(
        cli_main.app,
        ["generate", "--file", str(target), "--style", "rst"],
    )
    assert bad_style.exit_code == 2

    # Mock generator returning incomplete docstring even after retry
    monkeypatch.setattr(
        cli_main,
        "_build_generator",
        lambda **kwargs: DocstringGenerator(
            model_id="mock",
            generate_fn=lambda prompt, max_new_tokens: "Incomplete summary.\n\nArgs:\n    a: Only a.",
        ),
    )
    res = runner.invoke(
        cli_main.app,
        [
            "generate",
            "--file",
            str(target),
            "--style",
            "google",
            "--retry-once",
            "--strict",
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 1
    payload = json.loads(res.output)
    assert payload["retried"] is True
    assert payload["final_validation"]["passed"] is False


def test_model_card_has_valid_hf_frontmatter() -> None:
    card = ROOT / "MODEL_CARD.md"
    text = card.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    _, frontmatter, body = text.split("---", 2)
    meta = yaml.safe_load(frontmatter)
    assert meta["base_model"] == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert meta["library_name"] == "peft"
    assert meta["license"] == "mit"
    assert "docstring-generation" in meta["tags"]
    assert "TBD" in body
