"""Comprehensive TDD test matrix for deterministic AST docstring validation."""

from __future__ import annotations

import pytest

from docucode.validator.ast_validator import validate_docstring


def test_valid_google_docstring_passes() -> None:
    code = """
def calculate_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ValueError("denominator must be non-zero")
    return numerator / denominator
"""
    doc = """Compute the ratio of two numbers.

Args:
    numerator: Dividend value.
    denominator: Non-zero divisor value.

Returns:
    Floating-point quotient.

Raises:
    ValueError: If denominator is zero.
"""
    res = validate_docstring(code, doc, style="google")
    assert res.passed is True
    assert res.missing_params == []
    assert res.hallucinated_params == []
    assert res.param_recall == 1.0
    assert res.param_precision == 1.0
    assert res.return_contract_ok is True
    assert res.yield_contract_ok is True
    assert res.missing_raises == []
    assert res.style_valid is True
    assert res.hygiene_issues == []
    assert res.retry_feedback == ""


def test_valid_numpy_docstring_passes() -> None:
    code = """
def scale(values: list[float], factor: float) -> list[float]:
    return [v * factor for v in values]
"""
    doc = """Scale every element by a constant factor.

Parameters
----------
values : list[float]
    Numeric inputs.
factor : float
    Multiplier applied to each element.

Returns
-------
list[float]
    Scaled values.
"""
    res = validate_docstring(code, doc, style="numpy")
    assert res.passed is True
    assert res.param_recall == 1.0
    assert res.param_precision == 1.0
    assert res.style_valid is True


def test_missing_param_varargs_kwonly_and_kwargs_flagged() -> None:
    code = """
def send(url: str, *args: str, retries: int = 2, **kwargs: object) -> bool:
    return bool(url or args or retries or kwargs)
"""
    doc = """Send a request to the endpoint.

Args:
    url: Endpoint URL.

Returns:
    True when dispatched.
"""
    res = validate_docstring(code, doc, style="google")
    assert res.passed is False
    assert res.missing_params == ["args", "kwargs", "retries"]
    assert res.param_recall == pytest.approx(0.25)
    assert res.param_precision == 1.0
    assert "args" in res.retry_feedback
    assert "kwargs" in res.retry_feedback
    assert "retries" in res.retry_feedback


def test_complete_varargs_and_kwargs_with_stars_pass() -> None:
    code = """
def send(url: str, *args: str, retries: int = 2, **kwargs: object) -> bool:
    return bool(url or args or retries or kwargs)
"""
    doc = """Send a request to the endpoint.

Args:
    url: Endpoint URL.
    *args: Additional positional items.
    retries: Retry count.
    **kwargs: Extra keyword options.

Returns:
    True when dispatched.
"""
    res = validate_docstring(code, doc, style="google")
    assert res.passed is True
    assert res.missing_params == []
    assert res.hallucinated_params == []


def test_hallucinated_param_fails_with_zero_tolerance() -> None:
    code = "def add(a: int, b: int) -> int:\n    return a + b"
    doc = """Add two integers.

Args:
    a: First integer.
    b: Second integer.
    rounding: Optional decimal rounding mode.

Returns:
    Sum of a and b.
"""
    res = validate_docstring(code, doc, style="google")
    assert res.passed is False
    assert res.hallucinated_params == ["rounding"]
    assert res.param_recall == 1.0
    assert res.param_precision == pytest.approx(2 / 3, abs=1e-4)
    assert "rounding" in res.retry_feedback


def test_staticmethod_classmethod_instance_and_property_rules() -> None:
    cls_code = """
class Box:
    @staticmethod
    def norm(value: str) -> str:
        return value.strip()

    @classmethod
    def make(cls, size: int) -> str:
        return str(size)

    def rename(self, title: str) -> None:
        self.title = title

    @property
    def label(self) -> str:
        return "box"
"""
    from docucode.data.ast_extractor import extract_functions_from_source

    recs, err = extract_functions_from_source(cls_code, repo="r", file_path="box.py")
    assert not err
    by_name = {r.contract.name: r.contract for r in recs}

    # @staticmethod must document `value` (first arg is NOT implicit)
    res_static_miss = validate_docstring(
        by_name["norm"],
        "Strip whitespace.\n\nReturns:\n    Stripped text.",
        style="google",
    )
    assert res_static_miss.passed is False
    assert res_static_miss.missing_params == ["value"]

    # @classmethod excludes `cls`
    res_cls_ok = validate_docstring(
        by_name["make"],
        "Create label.\n\nArgs:\n    size: Box size.\n\nReturns:\n    String size.",
        style="google",
    )
    assert res_cls_ok.passed is True

    # instance method excludes `self` and forbids spurious Returns on -> None
    res_inst_halluc_self = validate_docstring(
        by_name["rename"],
        "Rename box.\n\nArgs:\n    self: Instance.\n    title: New title.",
        style="google",
    )
    assert res_inst_halluc_self.passed is False
    assert res_inst_halluc_self.hallucinated_params == ["self"]

    # @property expects Returns and 0 params
    res_prop = validate_docstring(
        by_name["label"],
        "Return label.\n\nReturns:\n    Constant label.",
        style="google",
    )
    assert res_prop.passed is True


def test_none_return_strict_vs_lenient_and_missing_return() -> None:
    void_code = "def log(msg: str) -> None:\n    print(msg)"
    spurious_doc = """Log a message.

Args:
    msg: Text to print.

Returns:
    Nothing.
"""
    strict_res = validate_docstring(void_code, spurious_doc, style="google", strict_none_return=True)
    assert strict_res.passed is False
    assert strict_res.return_contract_ok is False
    assert strict_res.return_issue is not None

    lenient_res = validate_docstring(void_code, spurious_doc, style="google", strict_none_return=False)
    assert lenient_res.passed is True

    val_code = "def double(x: int) -> int:\n    return x * 2"
    missing_ret_doc = "Double an integer.\n\nArgs:\n    x: Input number."
    miss_res = validate_docstring(val_code, missing_ret_doc, style="google")
    assert miss_res.passed is False
    assert miss_res.return_contract_ok is False


def test_generator_requires_yields_and_disallows_returns() -> None:
    gen_code = """
def count_up(limit: int):
    for i in range(limit):
        yield i
"""
    ok_doc = """Generate integers from zero up to limit.

Args:
    limit: Exclusive upper bound.

Yields:
    Next integer in the sequence.
"""
    bad_doc = """Generate integers from zero up to limit.

Args:
    limit: Exclusive upper bound.

Returns:
    Next integer in the sequence.
"""
    assert validate_docstring(gen_code, ok_doc, style="google").passed is True
    bad_res = validate_docstring(gen_code, bad_doc, style="google")
    assert bad_res.passed is False
    assert bad_res.yield_contract_ok is False


def test_nested_helper_return_does_not_leak_into_outer_contract() -> None:
    code = """
def process(item: str) -> None:
    def _helper() -> int:
        return 42

    _ = (item, _helper())
"""
    doc = """Process an item in place.

Args:
    item: Item identifier.
"""
    assert validate_docstring(code, doc, style="google").passed is True


def test_style_mismatch_detected() -> None:
    code = "def inc(x: int) -> int:\n    return x + 1"
    numpy_doc = """Increment x.

Parameters
----------
x : int
    Input integer.

Returns
-------
int
    Incremented value.
"""
    res = validate_docstring(code, numpy_doc, style="google")
    assert res.passed is False
    assert res.style_valid is False


@pytest.mark.parametrize(
    "bad_doc",
    [
        "",
        '"""Wrapped in triple quotes."""',
        "```python\nSummary.\n```",
        "Summary.\n\n### Response:\nLeaked.",
        "Summary.<|im_end|>",
    ],
)
def test_hygiene_issues_fail_validation(bad_doc: str) -> None:
    code = "def noop() -> None:\n    pass"
    res = validate_docstring(code, bad_doc, style="google")
    assert res.passed is False
    assert len(res.hygiene_issues) >= 1


def test_raises_warning_by_default_and_strict_toggle() -> None:
    code = """
def parse(text: str) -> int:
    if not text.isdigit():
        raise ValueError("not numeric")
    return int(text)
"""
    doc = """Parse digits into an integer.

Args:
    text: Numeric string.

Returns:
    Parsed integer.
"""
    warn_res = validate_docstring(code, doc, style="google", check_raises=False)
    assert warn_res.passed is True
    assert warn_res.missing_raises == ["ValueError"]

    strict_res = validate_docstring(code, doc, style="google", check_raises=True)
    assert strict_res.passed is False
    assert strict_res.missing_raises == ["ValueError"]


def test_clean_one_line_summary_for_noop_passes() -> None:
    code = "def noop() -> None:\n    pass"
    res = validate_docstring(code, "Do nothing.", style="google")
    assert res.passed is True


def test_unparseable_source_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Failed to parse"):
        validate_docstring("def broken(x:", "Summary.", style="google")


def test_malformed_docstring_parse_error_fails_gracefully() -> None:
    code = "def inc(x: int) -> int:\n    return x + 1"
    bad_doc = "Increment value.\n\nParameters:\n"
    res = validate_docstring(code, bad_doc, style="google")
    assert res.passed is False
    assert any(issue.startswith("parse_error:") for issue in res.hygiene_issues)
