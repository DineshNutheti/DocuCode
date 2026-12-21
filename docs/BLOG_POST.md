# Turning a Toy QLoRA Repo into a Verifiable Python Docstring System

> **Draft Status:** Structure & verified engineering lessons complete; `TBD` metric tables will be populated directly from `runs/t4_fp16_r16/run_manifest.json` and `runs/eval/eval_report.json` after the full Colab T4 run.

## 1. Why I Audited My Own Repo First

Most LLM fine-tuning portfolio repos look impressive on the README and fall apart on line 10 of `train.py`. An architectural audit of DocuCode's initial 141-line skeleton caught six credibility killers immediately:

1. **Metric mismatch:** We were advertising **CodeBLEU** (which puts 50% of its weight on Python AST + dataflow graphs) to score *English prose docstrings*.
2. **Train/inference prompt drift:** `train.py` formatted prompts as `Generate a {} style docstring for the following code.` while `app.py` omitted `for the following code.`
3. **Missing curation & leakage controls:** Zero deduplication, zero repo-level splitting, and raw function bodies still containing target docstrings.
4. **No eval split or base-model baseline:** Hardcoded `max_steps=60` with no validation loop and no comparison against untuned `Qwen2.5-Coder-3B`.
5. **README vs. code drift:** Docs claimed `CodeLLaMA-7B`, `q_proj/v_proj`, `alpha=32`, and `8-bit AdamW`; code ran `Qwen2.5-Coder-3B`, all 7 linear layers, `alpha=16`, and default optimizer.
6. **Fragile environment:** Unpinned `requirements.txt` missing 5 directly imported libraries.

## 2. Upgraded Architecture (No Live Cloud Infra Required)

See [LLM_HLD.md](LLM_HLD.md) and ADRs [001](adr/001-base-model-and-lora-targets.md), [002](adr/002-evaluation-metrics-replacing-codebleu.md), [003](adr/003-deterministic-ast-post-validator.md).

- **Pure stdlib `ast` extractor:** Zero code execution; captures `async def`, decorators (`@staticmethod`, `@classmethod`, `@property`, custom), nested classes, pos-only `/`, kw-only `*`, `*args`/`**kwargs`, scope-isolated `return`/`yield`/`raise`, and strips docstrings cleanly from inputs.
- **Leak-free dataset builder:** Permissive-license OSS repos (`configs/oss_repos.yaml`), exact AST SHA-256 + MinHash/LSH near-dedup, and strict repository-level `train`/`val`/`test` splits verified by hard zero-overlap assertions.
- **Standard HF QLoRA stack:** `transformers` + `peft` + `trl` + `bitsandbytes` (4-bit NF4, all 7 linear projections, completion-only `-100` loss masking, SafeTensors-only export, verified vanilla reload without Unsloth).
- **Deterministic AST post-generation guardrail:** Checks 100% real parameter coverage, return/yield contract adherence, zero hallucinated arguments, style compliance, and supports 1 bounded corrective retry.

## 3. Real-World Engineering Catches From Free Colab T4

Even before full training, running a 2-step smoke test on a free Colab `Tesla T4` (`sm_75`, 15.36 GB VRAM) surfaced real production-like friction:

- **Python 3.13 on Colab:** `requires-python = "<3.13"` blocked editable install entirely until relaxed (`>=3.10`).
- **`transformers 5.24.1` / `trl 1.20.0` API shifts:** `warmup_ratio` was removed from `SFTConfig` (mapped cleanly to `warmup_steps` via dataclass introspection), `gradient_checkpointing` warned in favor of `activation_checkpointing`, and `torch_dtype` warned in favor of `dtype`.
- **`docstring-parser 0.18.0` enum quirk:** NumPy style is `DocstringStyle.NUMPYDOC`, not `NUMPY` — caught immediately by TDD.
- **4-bit packed parameter count:** During QLoRA training, `model.parameters()` reported `1.73B` total (`29.9M` trainable) because 4-bit packs two weights per byte; reloading in `fp16` via vanilla `transformers+peft` showed the true `3.12B` parameters.
- **Verified T4 smoke peak VRAM:** `3,157.33 MB` (~3.08 GB on 15.36 GB T4, `seq_len=1024`, `bs=2`).

## 4. Training Curves & Resource Profile (Full Run)

- `TBD — insert runs/t4_fp16_r16/training_curves.png`
- `TBD — dataset_manifest.json split sizes, dedup drops, and exact commit SHA`
- `TBD — final train_loss, eval_loss, peak VRAM MB, wall-clock duration`

## 5. A/B Evaluation: Base vs. QLoRA vs. AST-Guided Retry

`TBD — paste runs/eval/eval_report.md table and 95% paired bootstrap CIs`

*(Headline quality is strictly `qlora_raw`; `qlora_retry1` is reported separately so the guardrail never masks the underlying model's learned behavior.)*

## 6. Error Taxonomy & Honest Failure Modes

`TBD — insert top failure examples from runs/eval/eval_report.json`

## 7. Reproduce Everything Locally or on Free Colab

- Local CPU suite (zero GPU required): `pip install -e ".[dev]" && ruff check src tests && pytest -v`
- CLI audit on any Python file: `docucode validate --file path/to/file.py --style google --strict`
- Full T4 training + A/B eval: open `notebooks/docucode_colab_train_eval.ipynb` on free Google Colab.
