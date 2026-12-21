# ADR-003: Deterministic Python `ast` Post-Generation Guardrail

- **Status:** Proposed (Stage 1 — awaiting approval)
- **Date:** 2026-12-21

## Context

Even well-tuned 3B LLMs occasionally omit an argument (especially `*args`, `**kwargs`, or keyword-only params), invent a plausible-sounding parameter name from surrounding context, forget `Returns:` on non-`None` functions, or emit a spurious `Returns:` section on `-> None` functions. Without a deterministic guardrail, the CLI cannot guarantee trustworthy output—and the evaluation harness cannot rigorously quantify contract hallucinations.

Also, [src/parsing/parser.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/src/parsing/parser.py#L1-L2) currently imports `tree-sitter` (missing from [requirements.txt](file:///c:/Users/HP%20user/Dinesh/DocuCode/requirements.txt)) while our target scope is strictly Python 3.x codebases with exact extraction/validation parity.

## Chosen Option

Implement **one shared pure-Python stdlib `ast` contract analyzer + docstring validator** (`src/validator/`) used across extraction, evaluation, and `docucode generate`:

1. **Ground-truth signature extraction (`ast.FunctionDef` / `ast.AsyncFunctionDef`):**
   - Collect all declared parameter names across `posonlyargs`, `args`, `vararg` (`*args`), `kwonlyargs`, and `kwarg` (`**kwargs`).
   - Apply decorator-aware implicit-arg exclusion: drop first arg (`self`) on instance methods and (`cls`) on `@classmethod`, **keep** first arg on `@staticmethod` and module-level functions.
   - Determine return contract from return annotation (`-> None` vs. typed) plus AST body scan scoped to the function itself (excluding nested `def`/`class`/`lambda` scopes) for value-bearing `return <expr>`, `yield`, and `yield from`.
2. **Generated docstring parsing (`docstring_parser` + strict section checks):**
   - Parse strictly according to the requested target style (`google` or `numpy`).
   - Normalize `*args`/`**kwargs` notation (stripping leading `*` for set comparison while warning on inconsistent formatting).
   - Check hygiene invariants: no leaked `### Response:` / chat tokens, no unclosed triple quotes or markdown fences, non-empty summary line.
3. **Hard pass/fail rules:**
   - **Pass** iff `missing_params == ∅`, `hallucinated_params == ∅`, `return_contract_ok == True`, `style_valid == True`, and `artifact_clean == True`.
   - **Guardrail behavior in CLI:** Emit structured JSON diagnostics on failure; optionally perform **1 bounded corrective retry** feeding exact missing/hallucinated names back to the model. Never silently invent, delete, or rewrite docstring prose. If still failing, mark output `validation_status: "failed"` and return a documented non-zero exit code under `--strict`.

## Runner-Up

- **`tree-sitter` for extraction + `ast` for validation:** Introduces C-binding version churn (already broken across `0.22–0.25`) and risks subtle contract drift between two separate parsers.
- **Regex-only docstring/signature matching:** Fails on multi-line typed signatures, defaults containing commas/brackets, decorators, nested functions, and `return` statements inside inner helpers.
- **Second LLM self-critique pass:** Adds latency/VRAM cost and can still hallucinate; fails to provide deterministic guarantees.

## Why Chosen

- **Zero external parser risk:** stdlib `ast` ships with Python, handles every valid Python 3.x construct (`async def`, `/`, `*`, `*args`, `**kwargs`, PEP 604 unions, decorators), and executes with zero code execution (`ast.parse` only).
- **Single contract across lifecycle:** Exact same `FunctionContract` model governs dataset curation, eval scoring, and CLI post-validation—zero train/eval/serve skew.
- **Honest reporting:** In evaluation, raw pass-1 scores remain the headline metric; `+1x retry` is reported as a separate guardrail row.

## Trade-Offs

- Rejects syntactically invalid Python snippets (e.g., partial diffs or Python 2 code), which is acceptable and desirable for a Python 3 docstring tool (`SyntaxError` surfaces cleanly instead of producing garbage docs).
- Cannot detect *semantically wrong* descriptions of valid parameters (e.g., swapping the meanings of `start` and `end`); mitigated by pairing with Tier 2 semantic metrics and Tier 3 manual audit ([ADR-002](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/002-evaluation-metrics-replacing-codebleu.md)).

## Migration Trigger Threshold

Add an optional `tree-sitter` frontend behind a `ContractExtractor` protocol **only if** DocuCode expands beyond valid Python 3.x (e.g., TypeScript, Go, or incomplete IDE cursor fragments requiring error-tolerant parsing).
