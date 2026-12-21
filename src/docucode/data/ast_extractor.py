"""Hardened pure-stdlib Python AST function and contract extractor.

Executes zero target code: relies solely on ``ast.parse`` and ``ast.unparse``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import textwrap
from pathlib import Path

from docucode.schemas import FunctionContract, FunctionRecord, ParamSpec

_STATICMETHOD_NAMES = frozenset({"staticmethod", "builtins.staticmethod"})
_CLASSMETHOD_NAMES = frozenset({"classmethod", "builtins.classmethod"})
_PROPERTY_NAMES = frozenset({"property", "builtins.property"})


class _ScopeIsolatedBodyScanner(ast.NodeVisitor):
    """Scans returns, yields, and raises inside a function without entering child scopes."""

    def __init__(self) -> None:
        self.has_value_return = False
        self.has_explicit_none_return = False
        self.has_yield = False
        self.raised_exceptions: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        return

    def visit_Return(self, node: ast.Return) -> None:  # noqa: N802
        if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
            self.has_explicit_none_return = True
        else:
            self.has_value_return = True
        self.generic_visit(node)

    def visit_Yield(self, node: ast.Yield) -> None:  # noqa: N802
        self.has_yield = True
        self.generic_visit(node)

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:  # noqa: N802
        self.has_yield = True
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:  # noqa: N802
        exc_name = _extract_exception_name(node.exc)
        if exc_name:
            self.raised_exceptions.add(exc_name)
        self.generic_visit(node)


def _extract_exception_name(exc: ast.expr | None) -> str | None:
    if exc is None:
        return None
    if isinstance(exc, ast.Call):
        return _extract_exception_name(exc.func)
    if isinstance(exc, ast.Name):
        return exc.id
    if isinstance(exc, ast.Attribute):
        return ast.unparse(exc)
    return None


def _collect_imports(tree: ast.Module) -> tuple[list[str], list[tuple[str, set[str]]]]:
    """Return all import strings and ``(import_line, bound_names)`` pairs."""
    all_imports: list[str] = []
    bindings: list[tuple[str, set[str]]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            text = ast.unparse(node)
            all_imports.append(text)
            names = {alias.asname or alias.name.split(".")[0] for alias in node.names}
            bindings.append((text, names))
        elif isinstance(node, ast.ImportFrom):
            text = ast.unparse(node)
            all_imports.append(text)
            if node.module == "__future__":
                continue
            names = {alias.asname or alias.name for alias in node.names if alias.name != "*"}
            bindings.append((text, names))
    return all_imports, bindings


def _collect_referenced_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
    return names


def _unparse_or_none(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    return ast.unparse(node)


def _extract_params(
    args: ast.arguments,
    *,
    is_method: bool,
    is_staticmethod: bool,
    is_classmethod: bool,
) -> list[ParamSpec]:
    params: list[ParamSpec] = []

    positional = list(args.posonlyargs) + list(args.args)
    default_offset = len(positional) - len(args.defaults)
    posonly_count = len(args.posonlyargs)

    for idx, arg in enumerate(positional):
        default_node = args.defaults[idx - default_offset] if idx >= default_offset else None
        kind = "POSITIONAL_ONLY" if idx < posonly_count else "POSITIONAL_OR_KEYWORD"
        params.append(
            ParamSpec(
                name=arg.arg,
                kind=kind,
                annotation=_unparse_or_none(arg.annotation),
                default=_unparse_or_none(default_node),
            )
        )

    if args.vararg is not None:
        params.append(
            ParamSpec(
                name=args.vararg.arg,
                kind="VAR_POSITIONAL",
                annotation=_unparse_or_none(args.vararg.annotation),
            )
        )

    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(
            ParamSpec(
                name=arg.arg,
                kind="KEYWORD_ONLY",
                annotation=_unparse_or_none(arg.annotation),
                default=_unparse_or_none(default_node),
            )
        )

    if args.kwarg is not None:
        params.append(
            ParamSpec(
                name=args.kwarg.arg,
                kind="VAR_KEYWORD",
                annotation=_unparse_or_none(args.kwarg.annotation),
            )
        )

    if params and is_method and not is_staticmethod:
        first = params[0]
        if (is_classmethod and first.name == "cls") or (
            not is_classmethod and first.name == "self"
        ):
            first.is_implicit_self_or_cls = True

    return params


def _find_docstring_node(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.Expr | None:
    if not node.body:
        return None
    first = node.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return first
    return None


def _strip_docstring_from_source(
    source_lines: list[str],
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    """Slice function source (including decorators) with its docstring removed."""
    start_line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    end_line = node.end_lineno or node.lineno
    snippet_lines = list(source_lines[start_line - 1 : end_line])

    doc_node = _find_docstring_node(node)
    if doc_node is not None and doc_node.end_lineno is not None:
        rel_start = doc_node.lineno - start_line
        rel_end = doc_node.end_lineno - start_line
        if rel_start > 0 or (rel_start == 0 and doc_node.lineno > node.lineno):
            doc_indent = snippet_lines[rel_start][: len(snippet_lines[rel_start]) - len(snippet_lines[rel_start].lstrip())]
            if len(node.body) == 1:
                snippet_lines[rel_start : rel_end + 1] = [f"{doc_indent}pass"]
            else:
                del snippet_lines[rel_start : rel_end + 1]
            candidate = textwrap.dedent("\n".join(snippet_lines)).rstrip()
            try:
                ast.parse(candidate)
                return candidate
            except SyntaxError:
                pass
        # Fallback for single-line `def f(): """doc."""` forms
        node_copy = copy.deepcopy(node)
        node_copy.body = node_copy.body[1:] if len(node_copy.body) > 1 else [ast.Pass()]
        return ast.unparse(node_copy)

    return textwrap.dedent("\n".join(snippet_lines)).rstrip()


def _compute_normalized_ast_hash(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Compute SHA-256 of the docstring-stripped AST (invariant to comments/whitespace)."""
    node_copy = copy.deepcopy(node)
    if _find_docstring_node(node_copy) is not None:
        node_copy.body = node_copy.body[1:] if len(node_copy.body) > 1 else [ast.Pass()]
    dumped = ast.dump(node_copy, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _build_class_context(enclosing_classes: list[str]) -> str | None:
    if not enclosing_classes:
        return None
    lines = [f"{'    ' * idx}class {cls_name}:" for idx, cls_name in enumerate(enclosing_classes)]
    return "\n".join(lines)


def _extract_contract_and_record(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    source_lines: list[str],
    repo: str,
    license_name: str,
    file_path: str,
    enclosing_classes: list[str],
    all_imports: list[str],
    import_bindings: list[tuple[str, set[str]]],
) -> FunctionRecord:
    decorators = [ast.unparse(dec) for dec in node.decorator_list]
    is_staticmethod = any(d in _STATICMETHOD_NAMES for d in decorators)
    is_classmethod = any(d in _CLASSMETHOD_NAMES for d in decorators)
    is_property = any(d in _PROPERTY_NAMES for d in decorators)
    is_method = bool(enclosing_classes)

    params = _extract_params(
        node.args,
        is_method=is_method,
        is_staticmethod=is_staticmethod,
        is_classmethod=is_classmethod,
    )

    scanner = _ScopeIsolatedBodyScanner()
    for stmt in node.body:
        scanner.visit(stmt)

    qualname = ".".join([*enclosing_classes, node.name]) if enclosing_classes else node.name
    contract = FunctionContract(
        name=node.name,
        qualname=qualname,
        enclosing_classes=list(enclosing_classes),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        is_method=is_method,
        decorators=decorators,
        is_staticmethod=is_staticmethod,
        is_classmethod=is_classmethod,
        is_property=is_property,
        params=params,
        return_annotation=_unparse_or_none(node.returns),
        has_value_return=scanner.has_value_return,
        has_explicit_none_return=scanner.has_explicit_none_return,
        has_yield=scanner.has_yield,
        raised_exceptions=sorted(scanner.raised_exceptions),
    )

    referenced = _collect_referenced_names(node)
    relevant_imports = [line for line, names in import_bindings if names & referenced]

    docstring = ast.get_docstring(node, clean=True)
    stripped_source = _strip_docstring_from_source(source_lines, node)
    ast_hash = _compute_normalized_ast_hash(node)
    id_material = f"{repo}:{file_path}:{qualname}:{ast_hash}".encode()
    record_id = hashlib.sha256(id_material).hexdigest()[:16]

    return FunctionRecord(
        record_id=record_id,
        repo=repo,
        license=license_name,
        file_path=file_path,
        imports=all_imports,
        relevant_imports=relevant_imports,
        class_context=_build_class_context(enclosing_classes),
        contract=contract,
        source_without_docstring=stripped_source,
        docstring=docstring,
        normalized_ast_hash=ast_hash,
    )


def extract_functions_from_source(
    source: str,
    *,
    repo: str,
    file_path: str,
    license_name: str = "UNKNOWN",
    include_nested_functions: bool = False,
) -> tuple[list[FunctionRecord], bool]:
    """Parse Python source with stdlib ``ast`` and extract ``FunctionRecord`` entries.

    Returns ``(records, had_syntax_error)``.
    """
    try:
        tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError):
        return [], True

    source_lines = source.splitlines()
    all_imports, import_bindings = _collect_imports(tree)
    records: list[FunctionRecord] = []

    def _visit_block(body: list[ast.stmt], classes: list[str]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                _visit_block(stmt.body, [*classes, stmt.name])
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                records.append(
                    _extract_contract_and_record(
                        stmt,
                        source_lines=source_lines,
                        repo=repo,
                        license_name=license_name,
                        file_path=file_path,
                        enclosing_classes=classes,
                        all_imports=all_imports,
                        import_bindings=import_bindings,
                    )
                )
                if include_nested_functions:
                    _visit_block(stmt.body, [*classes, stmt.name])

    _visit_block(tree.body, [])
    return records, False


def extract_functions_from_file(
    path: Path,
    *,
    repo: str,
    license_name: str = "UNKNOWN",
    include_nested_functions: bool = False,
) -> list[FunctionRecord]:
    """Read a Python file and return extracted ``FunctionRecord`` entries."""
    source = path.read_text(encoding="utf-8", errors="replace")
    records, _ = extract_functions_from_source(
        source,
        repo=repo,
        file_path=path.as_posix(),
        license_name=license_name,
        include_nested_functions=include_nested_functions,
    )
    return records
