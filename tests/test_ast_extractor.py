"""TDD tests for hardened Python stdlib AST extractor."""

from __future__ import annotations

import ast
from pathlib import Path

from docucode.data.ast_extractor import extract_functions_from_file, extract_functions_from_source

FIXTURES = Path(__file__).parent / "fixtures" / "sample_repos"


def test_extracts_typed_function_with_union_raise_and_strips_docstring() -> None:
    records = extract_functions_from_file(
        FIXTURES / "repo_alpha" / "math_utils.py",
        repo="org/repo_alpha",
        license_name="MIT",
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.contract.name == "calculate_ratio"
    assert rec.contract.qualname == "calculate_ratio"
    assert rec.contract.return_annotation == "float"
    assert rec.contract.has_value_return is True
    assert rec.contract.expects_return_section is True
    assert rec.contract.raised_exceptions == ["ValueError"]
    assert [p.name for p in rec.contract.documented_params] == ["numerator", "denominator"]
    assert rec.contract.params[0].annotation == "int | float"
    assert "import math" in rec.relevant_imports
    assert rec.docstring is not None and "Compute the ratio" in rec.docstring
    # Docstring must be stripped from input code and remain valid Python
    assert "Compute the ratio" not in rec.source_without_docstring
    ast.parse(rec.source_without_docstring)


def test_syntax_error_file_returns_empty_and_sets_error_flag() -> None:
    src = (FIXTURES / "repo_alpha" / "broken_syntax.py").read_text(encoding="utf-8")
    records, had_error = extract_functions_from_source(
        src,
        repo="org/repo_alpha",
        file_path="broken_syntax.py",
    )
    assert records == []
    assert had_error is True


def test_async_decorators_posonly_varargs_kwonly_kwargs_and_import_filtering() -> None:
    records = extract_functions_from_file(
        FIXTURES / "repo_beta" / "async_client.py",
        repo="org/repo_beta",
    )
    by_name = {r.contract.name: r for r in records}
    assert "fetch_payload" in by_name
    rec = by_name["fetch_payload"]
    c = rec.contract
    assert c.is_async is True
    assert any("custom_retry" in d for d in c.decorators)
    assert c.return_annotation == "dict[str, Any]"
    assert c.raised_exceptions == ["ValueError"]

    param_map = {p.name: p for p in c.params}
    assert param_map["url"].kind == "POSITIONAL_ONLY"
    assert param_map["timeout"].kind == "POSITIONAL_OR_KEYWORD"
    assert param_map["timeout"].default == "5.0"
    assert param_map["args"].kind == "VAR_POSITIONAL"
    assert param_map["retries"].kind == "KEYWORD_ONLY"
    assert param_map["retries"].default == "2"
    assert param_map["kwargs"].kind == "VAR_KEYWORD"

    # Unused `import os` should not pollute relevant_imports
    assert any("asyncio" in imp for imp in rec.relevant_imports)
    assert any("Any" in imp for imp in rec.relevant_imports)
    assert not any(imp.strip() == "import os" for imp in rec.relevant_imports)
    # Decorator preserved in stripped source
    assert "@custom_retry" in rec.source_without_docstring
    assert "async def fetch_payload" in rec.source_without_docstring
    assert "Fetch a JSON payload" not in rec.source_without_docstring
    ast.parse(rec.source_without_docstring)


def test_nested_classes_method_decorators_and_scope_isolated_return() -> None:
    records = extract_functions_from_file(
        FIXTURES / "repo_gamma" / "models.py",
        repo="org/repo_gamma",
    )
    by_qual = {r.contract.qualname: r for r in records}
    assert set(by_qual.keys()) == {
        "Outer.Inner.normalize",
        "Outer.Inner.from_pair",
        "Outer.Inner.tag",
        "Outer.Inner.record_event",
    }

    norm = by_qual["Outer.Inner.normalize"]
    assert norm.contract.is_staticmethod is True
    assert norm.contract.enclosing_classes == ["Outer", "Inner"]
    assert [p.name for p in norm.contract.documented_params] == ["value"]

    from_pair = by_qual["Outer.Inner.from_pair"]
    assert from_pair.contract.is_classmethod is True
    assert [p.name for p in from_pair.contract.documented_params] == ["left", "right"]
    assert from_pair.contract.params[0].is_implicit_self_or_cls is True

    tag = by_qual["Outer.Inner.tag"]
    assert tag.contract.is_property is True
    assert tag.contract.documented_params == []
    assert tag.contract.expects_return_section is True

    # Inner `_helper()` returns 42, outer is `-> None`: outer must NOT be marked value-returning
    evt = by_qual["Outer.Inner.record_event"]
    assert evt.contract.has_value_return is False
    assert evt.contract.expects_return_section is False
    assert [p.name for p in evt.contract.documented_params] == ["name"]
    assert evt.class_context is not None and "Inner" in evt.class_context


def test_generator_yield_and_raw_docstring_strip() -> None:
    records = extract_functions_from_file(
        FIXTURES / "repo_delta" / "generators.py",
        repo="org/repo_delta",
    )
    by_name = {r.contract.name: r for r in records}
    chunk = by_name["chunk_items"]
    assert chunk.contract.has_yield is True
    assert chunk.contract.expects_return_section is False
    assert chunk.contract.raised_exceptions == ["ValueError"]
    assert "Parameters" not in chunk.source_without_docstring
    ast.parse(chunk.source_without_docstring)


def test_normalized_ast_hash_ignores_comments_and_whitespace() -> None:
    r_alpha = extract_functions_from_file(
        FIXTURES / "repo_alpha" / "math_utils.py", repo="org/repo_alpha"
    )[0]
    r_eps = [
        r
        for r in extract_functions_from_file(
            FIXTURES / "repo_epsilon" / "duplicates.py", repo="org/repo_epsilon"
        )
        if r.contract.name == "calculate_ratio"
    ][0]
    assert r_alpha.normalized_ast_hash == r_eps.normalized_ast_hash


def test_default_value_with_dict_literal_is_preserved() -> None:
    records = extract_functions_from_file(
        FIXTURES / "repo_zeta" / "clean_service.py", repo="org/repo_zeta"
    )
    assert len(records) == 1
    p_extra = {p.name: p for p in records[0].contract.params}["extra"]
    assert p_extra.default == "{'env': 'prod'}"
