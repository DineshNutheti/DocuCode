"""Deterministic Python AST docstring contract validator."""

from __future__ import annotations

from docucode.data.ast_extractor import extract_functions_from_source
from docucode.schemas import DocstringStyle, FunctionContract, ValidationResult
from docucode.validator.docstring_parser_adapter import normalize_param_name, parse_docstring


def _resolve_contract(contract_or_code: FunctionContract | str) -> FunctionContract:
    if isinstance(contract_or_code, FunctionContract):
        return contract_or_code
    records, had_error = extract_functions_from_source(
        contract_or_code,
        repo="<inline>",
        file_path="<inline>.py",
    )
    if had_error:
        raise ValueError("Failed to parse Python source with stdlib ast.")
    if not records:
        raise ValueError("No Python function or method found in source.")
    return records[0].contract


def _build_retry_feedback(
    *,
    style: DocstringStyle,
    missing_params: list[str],
    hallucinated_params: list[str],
    return_issue: str | None,
    yield_issue: str | None,
    style_valid: bool,
    hygiene_issues: list[str],
    missing_raises: list[str],
    check_raises: bool,
) -> str:
    lines: list[str] = []
    if missing_params:
        lines.append(f"- Missing required parameters: {', '.join(missing_params)}")
    if hallucinated_params:
        lines.append(f"- Remove hallucinated parameters not in signature: {', '.join(hallucinated_params)}")
    if return_issue:
        lines.append(f"- Return section issue: {return_issue}")
    if yield_issue:
        lines.append(f"- Yield section issue: {yield_issue}")
    if not style_valid:
        lines.append(f"- Docstring sections do not match requested '{style}' style.")
    if hygiene_issues:
        lines.append(f"- Formatting/hygiene issues: {', '.join(hygiene_issues)}")
    if check_raises and missing_raises:
        lines.append(f"- Missing raised exceptions: {', '.join(missing_raises)}")
    return "\n".join(lines)


def validate_docstring(
    contract_or_code: FunctionContract | str,
    docstring: str,
    *,
    style: DocstringStyle = "google",
    strict_none_return: bool = True,
    check_raises: bool = False,
) -> ValidationResult:
    """Validate a docstring deterministically against a function's AST contract."""
    if style not in ("google", "numpy"):
        raise ValueError(f"Unsupported docstring style: {style!r}. Expected 'google' or 'numpy'.")

    contract = _resolve_contract(contract_or_code)
    parsed = parse_docstring(docstring, style=style)

    expected_set = {normalize_param_name(p.name) for p in contract.documented_params}
    documented_set = set(parsed.params)

    missing_params = sorted(expected_set - documented_set)
    hallucinated_params = sorted(documented_set - expected_set)

    matched = len(expected_set & documented_set)
    param_recall = 1.0 if not expected_set else matched / len(expected_set)
    param_precision = 1.0 if not documented_set else matched / len(documented_set)

    return_contract_ok = True
    return_issue: str | None = None
    yield_contract_ok = True
    yield_issue: str | None = None

    if contract.has_yield:
        if not parsed.has_yields_section:
            yield_contract_ok = False
            yield_issue = "Generator function must include a Yields section."
        if parsed.has_returns_section:
            return_contract_ok = False
            yield_contract_ok = False
            return_issue = "Generator function must use Yields, not Returns."
    elif contract.expects_return_section:
        if not parsed.has_returns_section:
            return_contract_ok = False
            return_issue = "Function returns a value and must include a Returns section."
        if parsed.has_yields_section:
            yield_contract_ok = False
            yield_issue = "Non-generator function must not include a Yields section."
    else:
        if strict_none_return and parsed.has_returns_section:
            return_contract_ok = False
            return_issue = "Function returns None and must not include a Returns section."
        if parsed.has_yields_section:
            yield_contract_ok = False
            yield_issue = "Non-generator function must not include a Yields section."

    # Style valid if detected matches target, or if no sections were needed/present (e.g. 1-line summary)
    if parsed.detected_style == "unknown":
        style_valid = not parsed.has_any_section
    else:
        style_valid = parsed.detected_style == style

    missing_raises = sorted(set(contract.raised_exceptions) - set(parsed.raises))
    raises_ok = (not check_raises) or (not missing_raises)

    passed = (
        not missing_params
        and not hallucinated_params
        and return_contract_ok
        and yield_contract_ok
        and style_valid
        and not parsed.hygiene_issues
        and raises_ok
    )

    feedback = ""
    if not passed:
        feedback = _build_retry_feedback(
            style=style,
            missing_params=missing_params,
            hallucinated_params=hallucinated_params,
            return_issue=return_issue,
            yield_issue=yield_issue,
            style_valid=style_valid,
            hygiene_issues=parsed.hygiene_issues,
            missing_raises=missing_raises,
            check_raises=check_raises,
        )

    return ValidationResult(
        passed=passed,
        missing_params=missing_params,
        hallucinated_params=hallucinated_params,
        param_recall=round(param_recall, 4),
        param_precision=round(param_precision, 4),
        return_contract_ok=return_contract_ok,
        return_issue=return_issue,
        yield_contract_ok=yield_contract_ok,
        missing_raises=missing_raises,
        style_valid=style_valid,
        hygiene_issues=parsed.hygiene_issues,
        retry_feedback=feedback,
    )
