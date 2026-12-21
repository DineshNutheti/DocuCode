# DocuCode — Low-Level Design (`LLM_LLD`)

- **Status:** Active v1 (paired with [LLM_HLD.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/LLM_HLD.md))
- **Compute Split:**
  - **Local machine (CPU only):** AST extraction, filtering, dedup/split, validator, CLI unit/mock tests, `ruff`, `pytest`, config `--dry-run`.
  - **Free Google Colab (T4 16 GB, `fp16`):** Real QLoRA SFT training, base-vs-adapter A/B eval, and SafeTensors push to Hugging Face Hub.
  - **Optional L4 24 GB (`bf16`):** Supported via separate YAML config without code changes.
- **Anti-Hallucination Note:** Version-sensitive library APIs, CLI flags, and Hub commit SHAs are marked `[VERIFY]`. Confirm against your installed Colab/venv lockfile before running real GPU training. No throughput numbers are fabricated.

---

## 1. Pinned Runtime & Stack Matrix

| Component | Target Version / Spec | Extra Group | Notes |
| :--- | :--- | :--- | :--- |
| Python | `>=3.10,<3.13` (local: `3.12.10`) | core | Stdlib `ast` parsing (`ast.unparse` requires `>=3.9`) |
| `pydantic` | `>=2.7,<3.0` | core | Config & record schema validation |
| `pyyaml` | `>=6.0,<7.0` | core | Training YAML loader |
| `docstring-parser` | `>=0.16,<1.0` | core | Google & NumPy docstring section parser `[VERIFY]` |
| `typer` | `>=0.12,<1.0` | core | `docucode` CLI (`generate`, `validate`, `build-data`) |
| `torch` | `>=2.4,<2.7` `[VERIFY]` | `train` / `eval` | Colab CUDA wheel matched to runtime CUDA |
| `transformers` | `>=4.46,<5.0` `[VERIFY]` | `train` / `eval` | `Qwen2.5-Coder` + `sdpa` + chat templates |
| `peft` | `>=0.13,<1.0` `[VERIFY]` | `train` / `eval` | LoRA injection & `safe_serialization=True` |
| `trl` | `>=0.12,<1.0` `[VERIFY]` | `train` | `SFTTrainer` + `SFTConfig` API shifts across minor versions |
| `bitsandbytes` | `>=0.44,<1.0` `[VERIFY]` | `train` | 4-bit NF4 double-quant + `paged_adamw_8bit` (Linux/CUDA) |
| `datasets` | `>=3.0,<4.0` `[VERIFY]` | `train` / `data` | Streaming/JSONL loading |
| `accelerate` | `>=1.0,<2.0` `[VERIFY]` | `train` | Device placement & mixed precision |
| `sacrebleu` / `rouge-score` / `bert-score` | pinned at Milestone Eval `[VERIFY]` | `eval` | Tier 2 NL & semantic metrics |
| `pytest` / `ruff` | `pytest>=8.0`, `ruff>=0.6` | `dev` | CPU CI lint & unit test suite |

---

## 2. Target Repository Layout

```text
DocuCode/
├── pyproject.toml
├── LICENSE
├── .gitignore
├── MODEL_CARD.md                         # HF Hub template (Milestone 4)
├── README.md                             # Rewritten from verified artifacts (final)
├── configs/
│   ├── train_t4_fp16.yaml                # Free Colab T4 16 GB (primary)
│   ├── train_l4_bf16.yaml                # Optional L4 24 GB
│   └── train_cpu_smoke.yaml              # Local CPU mock smoke test
├── docs/
│   ├── LLM_HLD.md
│   ├── LLM_LLD.md
│   ├── STATUS.md                         # Milestone progress tracker
│   ├── BLOG_POST.md                      # Case study write-up (final)
│   └── adr/
│       ├── 001-base-model-and-lora-targets.md
│       ├── 002-evaluation-metrics-replacing-codebleu.md
│       └── 003-deterministic-ast-post-validator.md
├── notebooks/
│   └── docucode_colab_train_eval.ipynb   # Free Colab T4 runner (follow-on)
├── src/docucode/
│   ├── __init__.py
│   ├── schemas.py                        # Pydantic v2 models (single source)
│   ├── prompts.py                        # Canonical prompt & chat template builder
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ast_extractor.py              # Pure stdlib ast extractor -> FunctionRecord
│   │   ├── filters.py                    # Quality, style detection, secret/PII scrub
│   │   └── dataset_builder.py            # Exact + MinHash dedup + repo-grouped split
│   ├── training/
│   │   ├── __init__.py
│   │   ├── callbacks.py                  # Metrics + peak VRAM JSONL logger
│   │   ├── train.py                      # Config-driven SFTTrainer + PEFT QLoRA
│   │   └── verify_adapter.py             # Vanilla transformers+peft reload check
│   ├── validator/
│   │   ├── __init__.py
│   │   ├── docstring_parser_adapter.py   # Google/NumPy parser + hygiene checks
│   │   └── ast_validator.py              # Deterministic contract & retry feedback
│   ├── inference/
│   │   ├── __init__.py
│   │   └── generator.py                  # Lazy loader, token-slice decode, 1x retry
│   ├── eval/
│   │   └── benchmark.py                  # 3-arm A/B harness + bootstrap CIs (follow-on)
│   └── cli/
│       ├── __init__.py
│       └── main.py                       # `docucode generate` / `docucode validate`
└── tests/
    ├── fixtures/sample_repos/            # Multi-repo synthetic AST edge cases
    ├── test_prompts.py
    ├── test_ast_extractor.py
    ├── test_dataset_builder.py
    ├── test_training_config.py
    ├── test_training_smoke.py
    ├── test_ast_validator.py
    └── test_cli.py
```

---

## 3. Data & Schema Contracts (`src/docucode/schemas.py`)

### 3.1 `ParamSpec` & `FunctionContract`

```python
class ParamSpec(BaseModel):
    name: str                                  # e.g. "revenue", "args", "kwargs"
    kind: Literal[
        "POSITIONAL_ONLY",
        "POSITIONAL_OR_KEYWORD",
        "VAR_POSITIONAL",
        "KEYWORD_ONLY",
        "VAR_KEYWORD",
    ]
    annotation: str | None = None              # ast.unparse(node.annotation)
    default: str | None = None                 # ast.unparse(default)
    is_implicit_self_or_cls: bool = False      # True only for instance `self` / classmethod `cls`

class FunctionContract(BaseModel):
    name: str
    qualname: str                              # e.g. "Outer.Inner.process"
    enclosing_classes: list[str] = []
    is_async: bool = False
    is_method: bool = False
    decorators: list[str] = []                 # ast.unparse(dec)
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_property: bool = False
    params: list[ParamSpec] = []
    return_annotation: str | None = None
    has_value_return: bool = False             # `return <non-None expr>` in own scope
    has_explicit_none_return: bool = False     # `return` or `return None`
    has_yield: bool = False                    # `yield` / `yield from` in own scope
    raised_exceptions: list[str] = []          # sorted unique exception names in own scope

    @property
    def documented_params(self) -> list[ParamSpec]:
        return [p for p in self.params if not p.is_implicit_self_or_cls]

    @property
    def expects_return_section(self) -> bool:
        if self.has_yield:
            return False  # Generators expect `Yields:`, not `Returns:`
        if self.return_annotation in {"None", "typing.None", "NoReturn", "typing.NoReturn"}:
            return False
        if self.return_annotation is not None:
            return True
        return self.has_value_return
```

### 3.2 `FunctionRecord` (JSONL row for `train.jsonl` / `val.jsonl` / `test.jsonl`)

```json
{
  "record_id": "sha256_prefix_16",
  "repo": "org/repo-name",
  "license": "MIT",
  "file_path": "pkg/module.py",
  "imports": ["from __future__ import annotations", "import math"],
  "relevant_imports": ["import math"],
  "class_context": "class Calculator:",
  "contract": { "...FunctionContract..." },
  "source_without_docstring": "def calculate_net_income(revenue: float, costs: float) -> float:\n    return revenue - costs",
  "docstring": "Calculate net income from revenue and costs.\n\nArgs:\n    revenue: Total revenue amount.\n    costs: Total operating costs.\n\nReturns:\n    Net income (`revenue - costs`).",
  "style": "google",
  "normalized_ast_hash": "64-hex-sha256",
  "split": "train"
}
```

### 3.3 `dataset_manifest.json`

Records: `schema_version`, `seed`, `source_description`, `created_at_utc`, `total_files_seen`, `syntax_error_files`, `total_functions_extracted`, `filter_drop_counts` (dict by reason: `no_docstring`, `stub_or_todo`, `unknown_style`, `secret_detected`, `too_short`, `too_long`, `test_function`), `exact_duplicates_dropped`, `near_duplicates_dropped`, `splits` (`{split: {repos, rows, style_counts, file_sha256}}`), and leakage audit assertions (`repo_overlap_count: 0`, `exact_hash_overlap_count: 0`).

### 3.4 Canonical Prompt Format (`src/docucode/prompts.py`)

Uses structured chat messages rendered identically across training, eval, CLI, and Colab via `tokenizer.apply_chat_template(...)` (with a deterministic fallback formatter for non-chat/mock smoke-test tokenizers):

- **System:** Concise contract instruction ("You are a Python documentation assistant. Write a concise, accurate docstring in the requested style. Document every real parameter and return/yield value, and never invent parameters not present in the signature. Output only the raw docstring body without triple quotes or markdown fences.")
- **User:** Includes requested style (`google` or `numpy`), optional `relevant_imports`, optional `class_context`, and `source_without_docstring`.
- **Assistant (training target only):** Raw cleaned docstring text + EOS token.
- **Loss masking:** Prompt tokens masked to `-100` so cross-entropy loss applies strictly to assistant docstring tokens.

---

## 4. AST Extractor & Validator Rules

### 4.1 Extraction Edge Cases (`src/docucode/data/ast_extractor.py`)
- **Zero execution:** Only `ast.parse(source, filename=...)`; never imports or evaluates target code.
- **Decorators:** Inspects `node.decorator_list` with `ast.unparse`. Recognizes `staticmethod`, `classmethod`, `property`, and dotted equivalents (`builtins.staticmethod`).
- **Implicit arg rule:** First parameter is marked `is_implicit_self_or_cls=True` iff `is_method and not is_staticmethod` and (`name == "self"` for instance methods/properties or `name == "cls"` for `@classmethod`). Keeps first arg on `@staticmethod` and module-level functions.
- **Nested classes:** Maintains `enclosing_classes` stack (`["Outer", "Inner"]`) → `qualname = "Outer.Inner.method"`.
- **Nested functions & lambdas:** Scope-isolated visitor skips descending into child `FunctionDef`, `AsyncFunctionDef`, `ClassDef`, and `Lambda` nodes when scanning `return`, `yield`, and `raise` for the outer function. Inner functions are skipped by default (`include_nested_functions=False`) to avoid duplicate training targets overlapping with the outer function body.
- **Complex signatures:** Preserves `posonlyargs` (`/`), `args`, `vararg` (`*args`), `kwonlyargs` (`*`), `kwarg` (`**kwargs`), annotations (including PEP 604 `X | Y`), and default values.
- **Docstring stripping:** Removes the leading `ast.Expr(ast.Constant(str))` statement by line/column span (preserving decorators, `async def`, annotations, comments, and body indentation) and verifies the stripped source re-parses cleanly via `ast.parse`!
- **Normalized AST hash:** SHA-256 of `ast.dump(stripped_fn_node, annotate_fields=True, include_attributes=False)` for exact structural deduplication immune to formatting/comment edits.

### 4.2 Near-Deduplication & Repo-Level Split (`src/docucode/data/dataset_builder.py`)
- **Exact dedup:** Group by `normalized_ast_hash`, keep deterministic minimum by `(repo, file_path, qualname)`.
- **Near dedup:** Tokenize stripped source into identifier/operator tokens → 5-gram shingles → 64-hash deterministic MinHash signature → LSH banding (`b=16, r=4`, candidate check exact Jaccard `>= 0.85`). Pure Python (zero extra C dependency required).
- **Repo-level split:** Group records by `repo`, sort repo names deterministically, shuffle with `random.Random(seed)`, assign repos greedily into `train`/`val`/`test` matching target ratios (default `0.80 / 0.10 / 0.10`) balanced by sample count. Hard assertion verifies `set(train_repos).isdisjoint(val_repos)`, `train/test`, `val/test`, and zero `normalized_ast_hash` overlap across splits.

### 4.3 Post-Generation Validator (`src/docucode/validator/ast_validator.py`)
- **Pass condition:**
  - `missing_params == []`
  - `hallucinated_params == []`
  - `return_contract_ok == True`
  - `yield_contract_ok == True`
  - `style_valid == True`
  - `hygiene_issues == []`
- **Param normalization:** Strip leading `*`/`**` from both AST (`*args` → `args`) and docstring parser outputs before set comparison so formatting variants do not trigger false mismatches (style warning emitted if stars differ inconsistently).
- **Strict `None` return rule (default `strict_none_return=True`):**
  - If `contract.has_yield`: require `Yields:` section (and disallow `Returns:`).
  - Else if `contract.expects_return_section`: require non-empty `Returns:` section.
  - Else (`-> None` or no value-bearing `return`): forbid `Returns:` section.
- **`Raises:`:** Tracked in `missing_raises` as warning by default (`check_raises=False`), optional hard gate.
- **Hygiene rules:** Non-empty summary line; reject leaked tokens (`### Instruction:`, `### Response:`, `<|im_end|>`, `<|im_start|>`, `<|endoftext|>`); reject wrapping markdown fences (`` ``` ``) or leading/trailing triple quotes (`"""`).

---

## 5. Inference & Guardrail Sequence Diagram (`docucode generate`)

```mermaid
sequenceDiagram
    participant U as Developer / CI
    participant CLI as docucode CLI
    participant AST as stdlib ast Extractor
    participant GEN as HF+PEFT Generator
    participant VAL as AST Post-Validator

    U->>CLI: docucode generate --file foo.py --style google --retry-once
    CLI->>AST: ast.parse + extract FunctionContract
    alt SyntaxError
        AST-->>CLI: error
        CLI-->>U: exit code 2 (parse error JSON)
    end
    CLI->>GEN: render canonical prompt + greedy generate (max_new_tokens=384)
    GEN-->>CLI: token-sliced docstring (outputs[0, input_len:])
    CLI->>VAL: validate(contract, docstring, style="google")
    alt Validation passed
        VAL-->>CLI: passed=True
        CLI-->>U: docstring + validation JSON (exit 0)
    else Validation failed & --retry-once
        VAL-->>CLI: missing/hallucinated params + retry_feedback
        CLI->>GEN: single bounded corrective retry
        GEN-->>CLI: revised docstring
        CLI->>VAL: re-validate revised docstring
        VAL-->>CLI: final ValidationResult (raw + final logged)
        CLI-->>U: docstring + diagnostics (exit 0 or 1 under --strict)
    end
```

---

## 6. Pinned Training YAML Configs (With `[VERIFY]` Tags)

### 6.1 Free Colab T4 16 GB — `configs/train_t4_fp16.yaml`

```yaml
model:
  name_or_path: "Qwen/Qwen2.5-Coder-3B-Instruct"
  revision: "main"                         # [VERIFY] Pin exact 40-char HF commit SHA before final run
  trust_remote_code: false
  attn_implementation: "sdpa"              # [VERIFY] Use "eager" if older torch/transformers warns on sm_75

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_use_double_quant: true
  bnb_4bit_compute_dtype: "float16"        # T4 sm_75 lacks native bf16

lora:
  r: 16
  lora_alpha: 16                           # 1x scaling; optional ablation vs. 32
  lora_dropout: 0.05
  bias: "none"
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

training:
  num_train_epochs: 2
  per_device_train_batch_size: 2
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 8           # Effective batch size = 16
  learning_rate: 1.5e-4                    # Slightly conservative for T4 fp16 stability
  lr_scheduler_type: "cosine"
  warmup_ratio: 0.05
  weight_decay: 0.01
  max_grad_norm: 0.3                       # QLoRA paper stability default
  optim: "paged_adamw_8bit"                # [VERIFY] bitsandbytes CUDA wheel on Colab
  fp16: true
  bf16: false
  gradient_checkpointing: true
  group_by_length: true                    # Safe padding reduction without packing leakage
  packing: false
  max_seq_length: 2048                     # [VERIFY] SFTConfig arg name in installed TRL version
  eval_strategy: "steps"                   # [VERIFY] `evaluation_strategy` in transformers <4.41
  eval_steps: 50
  save_strategy: "steps"
  save_steps: 50
  save_total_limit: 2
  load_best_model_at_end: true
  metric_for_best_model: "eval_loss"
  logging_steps: 10
  seed: 42
  data_seed: 42
  report_to: "none"

data:
  train_path: "data/processed/train.jsonl"
  val_path: "data/processed/val.jsonl"
  manifest_path: "data/manifests/dataset_manifest.json"

output:
  adapter_dir: "models/docucode_qwen25_coder_3b_lora"
  runs_dir: "runs/t4_fp16_r16"
```

### 6.2 Optional L4 24 GB — `configs/train_l4_bf16.yaml`
Diff vs. T4: `bnb_4bit_compute_dtype: "bfloat16"`, `fp16: false`, `bf16: true`, `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 4`, `learning_rate: 2.0e-4`, `runs_dir: "runs/l4_bf16_r16"`.

### 6.3 Colab Profiling & Verification Commands
```bash
# In Colab cell before/during training (no fabricated benchmarks — record actuals):
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
nvidia-smi dmon -s mu -d 5 -o TD | tee runs/gpu_dmon.log &
python -m docucode.training.train --config configs/train_t4_fp16.yaml
python -m docucode.training.verify_adapter --adapter models/docucode_qwen25_coder_3b_lora
```

---

## 7. Evaluation Metrics Spec (`src/eval/benchmark.py`)

Evaluated on the frozen repo-disjoint `test.jsonl` under identical greedy decoding (`do_sample=False`, `max_new_tokens=384`) across:
1. `base_0shot` (untuned `Qwen2.5-Coder-3B-Instruct`)
2. `base_2shot` (2 fixed style exemplars from `train` only, never `test`)
3. `qlora_raw` (DocuCode adapter, single pass — **headline metric**)
4. `qlora_retry1` (DocuCode adapter + 1x AST-guided retry — **guardrail metric, reported separately**)

| Tier | Metric | Direction | Definition |
| :--- | :--- | :---: | :--- |
| **1 (Primary)** | Exact Contract Pass Rate | ↑ | Fraction passing ALL param, return/yield, style & hygiene checks |
| **1 (Primary)** | Param Recall / Precision | ↑ | Micro & macro recall/precision on `documented_params` |
| **1 (Primary)** | Hallucinated Param Rate | ↓ | Fraction of functions documenting >= 1 non-existent parameter |
| **1 (Primary)** | Return / Yield Contract Acc. | ↑ | Exact match on `expects_return_section` / `Yields:` |
| **1 (Primary)** | Style Compliance & Hygiene | ↑ | Valid Google/NumPy section parse + zero leaked delimiters |
| **2 (Secondary)** | `sacrebleu` / `ROUGE-L` | ↑ | Lexical overlap (CodeSearchNet comparability only, caveat noted) |
| **2 (Secondary)** | `BERTScore` (F1) | ↑ | Semantic similarity tolerating valid paraphrases |
| **3 (Rigor)** | 95% Paired Bootstrap CI | — | 1,000 resamples on `qlora_raw - base_2shot` and `qlora_raw - base_0shot` |
| **3 (Rigor)** | Complexity Slices | — | `async`, decorated, nested class, `*args/**kwargs`, typed vs. untyped |

**Explicitly excluded:** CodeBLEU is **not** run on docstring prose (see [ADR-002](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/002-evaluation-metrics-replacing-codebleu.md)).

---

## 8. Failure & Edge-Case Matrix

| Failure Mode | Detection | Mitigation / Recovery |
| :--- | :--- | :--- |
| **T4 `fp16` loss NaN / grad overflow** | `MetricsAndVRAMCallback` checks `math.isfinite(loss)` and `grad_norm` | Fail fast with snapshot; lower `lr` (`1.5e-4 → 1.0e-4`), keep `max_grad_norm=0.3`, ensure `bnb_4bit_compute_dtype=float16` |
| **VRAM OOM during training** | `torch.cuda.OutOfMemoryError` | Reduce `per_device_train_batch_size` to `1`, increase `gradient_accumulation_steps`, cap `max_seq_length` (e.g., `1536`) |
| **Free Colab session disconnect** | Periodic `save_steps=50` to Google Drive mount | Pass `--resume-from-checkpoint auto` (supports continuing from latest checkpoint) |
| **TRL / Transformers API drift** | `[VERIFY]` version check + CPU smoke test | Inspect `SFTConfig` / `SFTTrainer` signature; lock verified Colab versions into `requirements-colab.lock` |
| **Missing EOS / runaway generation** | Token-length hit `max_new_tokens` in validator | Canonical chat template appends EOS; validator flags truncated docstrings |
| **Prompt template skew** | `tests/test_prompts.py` + single `docucode.prompts` module | Zero duplicate prompt strings allowed anywhere in `src/` |
| **Data leakage across splits** | Hard assert in `dataset_builder.py` & `test_dataset_builder.py` | Abort build if `repo_overlap > 0` or `exact_hash_overlap > 0` |
| **Secret / PII in OSS source** | `filters.py` regex + entropy scanner | Drop flagged records and log count in `dataset_manifest.json` |
| **Unparseable Python input** | `ast.parse` raises `SyntaxError` / `ValueError` | Skip & count during build; return exit code `2` in CLI |
| **Adapter reload fails outside Unsloth** | `verify_adapter.py` | Uses `PeftModel.from_pretrained(..., trust_remote_code=False)` + SHA-256 check |

---

## 9. Pre-Execution Edge Cases (Tracked in Tests)

1. **Docstring stripping offset accuracy:** Functions with multi-line triple-quoted docstrings containing escaped quotes, raw strings (`r"""..."""`), or leading comments must strip cleanly **and** re-parse identically via `ast.parse`.
2. **Completion-only loss masking correctness:** Verify `labels` tensors contain `-100` for every prompt token and non-`-100` IDs strictly for assistant docstring tokens + EOS (`test_training_smoke.py`).
3. **Nested helper isolation:** A `-> None` outer function containing an inner helper `def _helper(): return 42` must have `has_value_return == False` and must reject a spurious `Returns:` section.
