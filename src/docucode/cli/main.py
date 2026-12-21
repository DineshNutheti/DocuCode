"""DocuCode CLI: ``docucode generate`` and ``docucode validate``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from docucode.data.ast_extractor import extract_functions_from_source
from docucode.inference.generator import DocstringGenerator
from docucode.schemas import DocstringStyle
from docucode.validator.ast_validator import validate_docstring

app = typer.Typer(
    name="docucode",
    help="AST-verified Python docstring generation and validation.",
    no_args_is_help=True,
)


def _validate_style(style: str) -> DocstringStyle:
    normalized = style.strip().lower()
    if normalized not in ("google", "numpy"):
        typer.echo(
            f"Error: invalid style {style!r}. Expected 'google' or 'numpy'.",
            err=True,
        )
        raise typer.Exit(code=2)
    return normalized  # type: ignore[return-value]


def _build_generator(
    *,
    model_id: str,
    adapter_path: str | None,
    revision: str,
    device: str,
    load_in_4bit: bool,
) -> DocstringGenerator:
    return DocstringGenerator(
        model_id=model_id,
        adapter_path=adapter_path,
        revision=revision,
        device=device,
        load_in_4bit=load_in_4bit,
    )


@app.command("validate")
def validate_cmd(
    file: Annotated[Path, typer.Option("--file", exists=True, readable=True, help="Python file to audit.")],
    function: Annotated[str | None, typer.Option("--function", help="Filter to one function or qualname.")] = None,
    style: Annotated[str, typer.Option("--style", help="Expected style: google or numpy.")] = "google",
    strict: Annotated[bool, typer.Option("--strict", help="Exit 1 if any function fails validation.")] = False,
    check_raises: Annotated[bool, typer.Option("--check-raises", help="Fail if raised exceptions are undocumented.")] = False,
    lenient_none: Annotated[bool, typer.Option("--lenient-none", help="Allow Returns: None on void functions.")] = False,
    output_format: Annotated[Literal["text", "json"], typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    """Audit existing docstrings in a Python file deterministically via stdlib AST."""
    validated_style = _validate_style(style)
    source = file.read_text(encoding="utf-8")
    records, had_error = extract_functions_from_source(
        source,
        repo=file.parent.name or "<local>",
        file_path=file.as_posix(),
    )
    if had_error:
        typer.echo(f"Error: failed to parse {file} (SyntaxError).", err=True)
        raise typer.Exit(code=2)

    if function is not None:
        records = [
            r for r in records if r.contract.name == function or r.contract.qualname == function
        ]
        if not records:
            typer.echo(f"Error: function {function!r} not found in {file}.", err=True)
            raise typer.Exit(code=2)

    results: list[dict[str, Any]] = []
    any_failed = False
    for rec in records:
        val = validate_docstring(
            rec.contract,
            rec.docstring or "",
            style=validated_style,
            strict_none_return=not lenient_none,
            check_raises=check_raises,
        )
        if not val.passed:
            any_failed = True
        results.append(
            {
                "function": rec.contract.name,
                "qualname": rec.contract.qualname,
                "validation": val.model_dump(),
            }
        )

    if output_format == "json":
        typer.echo(json.dumps(results, indent=2))
    else:
        for item in results:
            status = "PASS" if item["validation"]["passed"] else "FAIL"
            typer.echo(f"[{status}] {item['qualname']}")
            feedback = item["validation"]["retry_feedback"]
            if feedback:
                typer.echo(feedback)

    if strict and any_failed:
        raise typer.Exit(code=1)


@app.command("generate")
def generate_cmd(
    file: Annotated[Path, typer.Option("--file", exists=True, readable=True, help="Python file containing target function.")],
    function: Annotated[str | None, typer.Option("--function", help="Target function name or qualname.")] = None,
    style: Annotated[str, typer.Option("--style", help="Target style: google or numpy.")] = "google",
    base_model: Annotated[str, typer.Option("--base-model", help="Base HF model ID.")] = "Qwen/Qwen2.5-Coder-3B-Instruct",
    adapter: Annotated[str | None, typer.Option("--adapter", help="Local path or HF Hub ID of LoRA adapter.")] = None,
    revision: Annotated[str, typer.Option("--revision", help="Base model HF revision/commit SHA.")] = "main",
    device: Annotated[str, typer.Option("--device", help="Device: auto, cuda, mps, or cpu.")] = "auto",
    no_4bit: Annotated[bool, typer.Option("--no-4bit", help="Disable 4-bit quantization on CUDA.")] = False,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", help="Maximum generated tokens.")] = 384,
    retry_once: Annotated[bool, typer.Option("--retry-once", help="Retry once with AST feedback on failure.")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="Exit 1 if final docstring fails AST validation.")] = False,
    check_raises: Annotated[bool, typer.Option("--check-raises", help="Require Raises entries in validation.")] = False,
    lenient_none: Annotated[bool, typer.Option("--lenient-none", help="Allow Returns: None on void functions.")] = False,
    output_format: Annotated[Literal["text", "json"], typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    """Generate a Python docstring and validate it deterministically with stdlib AST."""
    validated_style = _validate_style(style)
    source = file.read_text(encoding="utf-8")

    generator = _build_generator(
        model_id=base_model,
        adapter_path=adapter,
        revision=revision,
        device=device,
        load_in_4bit=not no_4bit,
    )
    try:
        res = generator.generate_for_source(
            source,
            function_name=function,
            style=validated_style,
            max_new_tokens=max_new_tokens,
            retry_once=retry_once,
            strict_none_return=not lenient_none,
            check_raises=check_raises,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
    else:
        status = "PASS" if res.final_validation.passed else "FAIL"
        typer.echo(f'"""\n{res.final_docstring}\n"""')
        typer.echo(f"\n[{status}] {res.qualname} (retried={res.retried})")
        if res.final_validation.retry_feedback:
            typer.echo(res.final_validation.retry_feedback)

    if strict and not res.final_validation.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
