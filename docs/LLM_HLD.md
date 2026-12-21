# DocuCode — High-Level Design (`LLM_HLD`)

- **Status:** Draft v1 (Stage 1 of 2 — awaiting approval before `docs/LLM_LLD.md`)
- **Mode:** Brownfield Extension (`[EXTEND]`) of DocuCode (`main` @ `51f647c`)
- **Goal:** Upgrade the existing 141-line skeleton into a reproducible, publication-grade Senior AI Engineer case study: GitHub repo + Hugging Face SafeTensors adapter & Model Card + `docs/BLOG_POST.md`.
- **Non-Goal:** Zero live web/API/GPU cloud deployment (no Kubernetes, vLLM fleet, autoscaling, or FastAPI production server).

---

## 1. Brownfield State & Migration Path

Current repo (`51f647c`) contains 4 Python stubs and unpinned dependencies with README/code drift. The upgrade replaces stubs incrementally without leaving broken half-states:

| Existing File | Current Role / Issue | Target Migration Path |
| :--- | :--- | :--- |
| [src/parsing/parser.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/src/parsing/parser.py) | Stubbed `tree-sitter` query returning raw captures; misses decorators, `async`, returns, dedup | Replace with stdlib `ast` extractor (`src/data/ast_extractor.py`) emitting typed `FunctionRecord` schemas |
| [src/training/train.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/src/training/train.py) | Hardcoded 60-step Unsloth script; no eval split, no seed, missing tokenizer save | Refactor to config-driven HF `transformers` + `peft` + `trl` (`SFTTrainer`) + `bitsandbytes` script (`src/training/train.py`) |
| [src/inference/app.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/src/inference/app.py) | CUDA-locked FastAPI stub with mismatched prompt template | Archive/remove from core path; replace with `docucode generate` CLI (`src/cli/main.py`) + Colab notebook |
| [tests/test_metrics.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/tests/test_metrics.py) | CodeBLEU demo comparing Python functions, no assertions | Replace with CPU `pytest` suite covering AST extraction, leakage invariants, prompt parity, validator & metrics; add `src/eval/` A/B harness |
| [requirements.txt](file:///c:/Users/HP%20user/Dinesh/DocuCode/requirements.txt) | Unpinned, missing 5 imported packages | Replace with `pyproject.toml` (extras: `data`, `train`, `eval`, `dev`) + pinned lockfile |
| [README.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/README.md) | Contradicts code on model, LoRA targets, optimizer, parser, precision | Rewrite in final stage directly from verified configs, manifests, and measured A/B results |

---

## 2. End-to-End Architecture & Pipeline

```mermaid
flowchart LR
    A["Raw Repos<br/>(Permissive-License Python)"] --> B["AST Extractor<br/>(Python stdlib ast)"]
    B --> C["Quality Filter &<br/>Secret/PII Scrub"]
    C --> D["Dedup & Repo-Level Split<br/>(SHA-256 + MinHash LSH)"]
    D --> E["QLoRA SFT<br/>(HF + PEFT + TRL + BnB)"]
    E --> F["SafeTensors Adapter<br/>+ Tokenizer + Manifest"]
    F --> G["AST Post-Validator<br/>(100% Real / 0 Fake Params)"]
    D --> H["Frozen Test Split<br/>(Repo-Disjoint)"]
    H --> I["A/B Eval Suite<br/>(Base vs. Adapter)"]
    F --> I
    G --> I
    F --> J["HF Hub Export<br/>(Adapter + Model Card)"]
    I --> J
    I --> K["CLI & Colab Notebook<br/>(docucode generate)"]
    G --> K
    I --> L["README & BLOG_POST<br/>(Verified Results)"]
```

### Stage Responsibilities

1. **Raw Repos → AST Extractor (`src/data/`):**
   - Ingests permissively licensed Python corpora (e.g., filtered CodeSearchNet Python subset or curated OSS repos with recorded commit SHAs and licenses).
   - Parses strictly with Python stdlib `ast` (`FunctionDef`, `AsyncFunctionDef`, `ClassDef`, `Import`, `ImportFrom`). Unparseable files (`SyntaxError`) are dropped and counted in the data manifest.
   - Extracts full contract metadata: enclosing class chain (`Outer.Inner.method`), decorators (`@staticmethod`, `@classmethod`, `@property`, etc.), `async` flag, typed/untyped parameters (positional-only, normal, keyword-only, `*args`, `**kwargs`, defaults), return annotation, `yield`/`yield from` presence, `raise` targets, relevant imports, **existing docstring (target)**, and **docstring-stripped code (input)** to prevent trivial target leakage.
2. **Quality Filter, Deduplication & Repo-Level Split (`src/data/`):**
   - Filters stubs/TODOs, auto-generated files, test helpers, non-English prose, oversized examples exceeding `max_seq_length`, and mismatched docstring styles.
   - Applies lightweight regex/entropy scrubbing for API keys, tokens, emails, and internal URLs before dataset packaging.
   - Runs **two-stage deduplication**: exact SHA-256 on normalized AST/body + MinHash LSH near-dedup (eliminates forks and boilerplate copies).
   - Splits **strictly by repository** (`train` / `val` / `test`) and writes `data/manifests/dataset_manifest.json` with SHA-256 checksums, repo counts, drop reasons, and style distribution.
3. **Single-Source Prompt Formatting (`src/prompts.py`):**
   - One shared module feeds training, eval, CLI, and Colab inference (eliminating the current train/inference prompt drift).
   - Uses `Qwen2.5-Coder` native chat template via `tokenizer.apply_chat_template(...)` with explicit EOS handling and **completion-only loss masking** so gradients train on docstring output tokens, not input source code.
4. **QLoRA SFT (`src/training/`):**
   - Base model: `Qwen/Qwen2.5-Coder-3B-Instruct` (or base variant—see [ADR-001](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/001-base-model-and-lora-targets.md)) loaded in 4-bit NF4 double-quantized via `bitsandbytes`, pinned to an immutable Hub revision SHA.
   - LoRA adapters applied across **all 7 linear projections** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
   - Standard Hugging Face stack: `transformers` + `peft` + `trl` (`SFTTrainer` + `SFTConfig` `[VERIFY]`) + `bitsandbytes`. Config-driven via YAML + Pydantic validation.
   - Logs train/val loss curves, resolved GPU compute capability & precision (`fp16` on T4 / `bf16` on L4), RNG seeds, dataset hash, and library versions into `run_manifest.json`.
   - Exports `adapter_model.safetensors` (`safe_serialization=True`), `adapter_config.json`, tokenizer/chat template, and checksums.
5. **Deterministic AST Post-Generation Validator (`src/validator/`):**
   - Acts as both an **inference-time guardrail** in `docucode generate` and an **evaluation metric** in `src/eval/`.
   - Parses target Python function via stdlib `ast` and generated docstring via style parser (Google / NumPy).
   - Enforces the hard contract (details in [ADR-003](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/003-deterministic-ast-post-validator.md)):
     - **100% real parameter recall** (respecting `@staticmethod`/`@classmethod`/`@property` rules for `self`/`cls`, plus `*args`/`**kwargs`).
     - **100% return/yield contract adherence** (value-returning or `yield` functions document `Returns:`/`Yields:`; explicit `-> None` / no-value functions do not hallucinate return descriptions).
     - **0 hallucinated parameters** (every documented parameter exists in the AST signature).
     - Cleanliness checks: valid section grammar, zero leaked chat/prompt tokens, no unclosed fences or quotes.
   - On failure: emits structured JSON diagnostics; CLI supports an optional **bounded single corrective retry** with the missing/extra parameter list appended, or exits non-zero / flags draft output—never silently mutates docstrings.
6. **Automated A/B Evaluation Suite (`src/eval/`):**
   - Benchmarks **3 arms** on the exact same frozen repo-disjoint `test` split under identical greedy decoding:
     1. Untuned base model (0-shot)
     2. Untuned base model (2-shot style-exemplar prompt)
     3. DocuCode QLoRA adapter (raw + optional single AST-guided retry reported separately so raw adaptation quality is never masked)
   - Replaces CodeBLEU as the primary metric with deterministic AST contract metrics + NL/semantic metrics + paired bootstrap CIs + complexity-sliced breakdowns (details in [ADR-002](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/002-evaluation-metrics-replacing-codebleu.md)).
7. **Delivery Artifacts (No Live Deployment):**
   - **`docucode generate` CLI (`src/cli/`):** Accepts a Python file, function snippet, or JSONL batch; outputs formatted docstring + AST validation report + optional base-vs-adapter diff; `--device auto` supports CUDA/MPS/CPU fallback.
   - **Reproducible Colab Notebook (`notebooks/docucode_inference.ipynb`):** Loads published SafeTensors adapter directly from HF Hub on a free T4 GPU with 0 manual repo patching.
   - **Hugging Face Hub Repo:** `adapter_model.safetensors`, `adapter_config.json`, tokenizer files, `run_manifest.json`, and complete `MODEL_CARD.md` with provenance, license, measured A/B tables, and failure modes.
   - **Documentation:** Evidence-backed `README.md` and `docs/BLOG_POST.md` (with training curves, ablation results if run, and real error taxonomy).

---

## 3. Target Hardware & VRAM Sizing (Single Commodity GPU)

Back-of-the-envelope memory budget for `Qwen2.5-Coder-3B` (~3.09B params) under 4-bit NF4 QLoRA (no fabricated throughput claims—measure actual peak VRAM and step time via `nvidia-smi dmon` and `torch.cuda.max_memory_allocated()` during LLD smoke runs):

| Component | T4 16 GB (`fp16`, no FA2) | L4 24 GB (`bf16`, SDPA/FA2) | Notes |
| :--- | :---: | :---: | :--- |
| Frozen 4-bit NF4 weights + quant metadata | ~2.0–2.4 GB | ~2.0–2.4 GB | ~0.55–0.75 B/param w/ double quant |
| LoRA adapters (all 7 linear layers, `r=16`, trainable fp32/bf16/fp16) | ~0.1–0.2 GB | ~0.1–0.2 GB | ~30M trainable params (~1% of base) |
| Paged 8-bit AdamW optimizer states | ~0.1 GB | ~0.1 GB | Scales with trainable LoRA params only |
| Activations (`grad_ckpt=True`, `seq_len=2048`, `micro_bs=2`) | ~3–5 GB | ~4–6 GB | Controlled via micro-batch & `group_by_length` |
| CUDA context, buffers & logits peak | ~2–3 GB | ~2–3 GB | `fp16` loss/logits upcast adds spike on T4 |
| **Estimated Peak VRAM** | **~7–11 GB** | **~8–12 GB** | Safe headroom on both GPUs; `micro_bs=4` viable on L4 |

**Precision & Attention Strategy:**
- **T4 (sm_75):** Force `fp16=True, bf16=False`, `attn_implementation="sdpa"` or `"eager"` `[VERIFY]`, `group_by_length=True` (no FlashAttention-2 required, zero cross-example packing leakage), lower LR overflow risk via `max_grad_norm=0.3–1.0` and monitored grad norms.
- **L4 (sm_89):** Force `bf16=True, fp16=False`, `attn_implementation="sdpa"` (or `"flash_attention_2"` if installed `[VERIFY]`), optional controlled packing benchmark.
- Config validation fails fast if the YAML requests `bf16=True` on a non-bf16 GPU (never silently switches precision without updating `run_manifest.json`).

---

## 4. Safety, Provenance & Data Hygiene

- **License & Provenance Gate:** Only ingest permissive-license OSS Python repos (MIT, Apache-2.0, BSD-2/3); record license tags and source dataset commit SHA in `dataset_manifest.json` and `MODEL_CARD.md`.
- **Secret / PII Scrubbing:** Regex + entropy checks drop or redact hardcoded tokens, private keys, AWS/HF/GitHub keys, and emails prior to training/HF publishing.
- **Zero Code Execution:** Neither extraction, training, validation, nor evaluation executes untrusted repository code (`ast.parse` only—never `import` or `eval`).
- **Prompt-Injection / Style Validation:** CLI restricts `--style` to `Literal["google", "numpy"]` and wraps input source strictly inside chat message boundaries.
- **Adapter Integrity:** SHA-256 checksum recorded for `adapter_model.safetensors`; reload test verifies adapter loads cleanly via vanilla `transformers` + `peft` with no custom remote code (`trust_remote_code=False`).

---

## 5. Architecture Decision Records

- [ADR-001: Base Model, Hugging Face Stack & All-Linear LoRA Targets](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/001-base-model-and-lora-targets.md)
- [ADR-002: Replacing CodeBLEU with Deterministic AST & Semantic Evaluation](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/002-evaluation-metrics-replacing-codebleu.md)
- [ADR-003: Deterministic Python `ast` Post-Generation Guardrail](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/003-deterministic-ast-post-validator.md)

---

## 6. Extensibility Hooks

- **Style plugin interface:** Add `sphinx`/`reST` docstring parsers/formatters without changing training or eval loops.
- **Multi-language future hook:** Abstract `ContractExtractor` protocol so a `tree-sitter` extractor for TS/Go can plug in later without altering dedup/split/eval orchestration.
- **Preference alignment hook (out of v1 scope):** Failure cases captured by the AST validator naturally form `(chosen, rejected)` pairs for a future DPO/GRPO follow-up post (no unverified rewards needed).

---

## 7. Pre-LLD Verification Checks (Approve Before Writing `docs/LLM_LLD.md`)

1. **Docstring style scope & target dataset:** Should v1 train on **both Google and NumPy styles** (prompt-conditioned) or start with **Google-style only** for cleaner supervision and stronger AST compliance? And confirm source dataset choice (e.g., filtered CodeSearchNet Python subset vs. curated permissive GitHub repos).
2. **Return-annotation contract edge case:** For functions with no `return` annotation and no explicit value `return` (implicit `None`), should the AST validator *forbid* a `Returns:` section (strict) or *allow* `Returns: None` (lenient)? Confirm handling for `yield` generators (`Yields:` vs `Returns:`).
3. **Retry reporting policy in eval:** Confirm that headline HF Model Card / blog-post metrics report **raw single-pass QLoRA output** separately from **QLoRA + 1x AST-guided retry** so reviewers see the model's true learned capability independently of the guardrail.
