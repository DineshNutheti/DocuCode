# Turning a Toy QLoRA Repo into a Verifiable Python Docstring System

> **Status:** Complete through full v2 Colab T4 training + verified SafeTensors export + preliminary `n=9` pilot eval. Full `n=50+` eval metrics will replace the pilot table once free Colab GPU quota resets.

## 1. Why I Audited My Own Repo First

Most LLM fine-tuning portfolio repos look polished in the README and break on line 10 of `train.py`. An architectural audit of DocuCode's original 141-line skeleton caught six real issues immediately:

1. **Metric mismatch:** Advertising **CodeBLEU** (50% Python AST + dataflow graphs) to score *English prose docstrings*.
2. **Train/inference prompt drift:** `train.py` formatted prompts as `Generate a {} style docstring for the following code.` while `app.py` omitted `for the following code.`
3. **Zero curation or leakage controls:** No deduplication, no repo-level splitting, and raw function bodies still containing target docstrings.
4. **No validation split or base-model baseline:** Hardcoded `max_steps=60` with no eval loop and no comparison against untuned `Qwen2.5-Coder-3B`.
5. **README vs. code drift:** Docs claimed `CodeLLaMA-7B`, `q_proj/v_proj`, `alpha=32`, and `8-bit AdamW`; code ran `Qwen2.5-Coder-3B`, all 7 linear layers, `alpha=16`, and default optimizer.
6. **Unrunnable dependencies:** Unpinned `requirements.txt` missing 5 imported libraries.

## 2. Upgraded Architecture

See [LLM_HLD.md](LLM_HLD.md), [LLM_LLD.md](LLM_LLD.md), and ADRs [001](adr/001-base-model-and-lora-targets.md), [002](adr/002-evaluation-metrics-replacing-codebleu.md), [003](adr/003-deterministic-ast-post-validator.md).

- **Pure stdlib `ast` extractor:** Zero code execution; handles `async def`, decorators (`@staticmethod`, `@classmethod`, `@property`, custom), nested classes, pos-only `/`, kw-only `*`, `*args`/`**kwargs`, scope-isolated `return`/`yield`/`raise`, and strips docstrings from inputs.
- **Leak-free dataset builder:** 14 permissive OSS repos (`configs/oss_repos.yaml`), exact AST SHA-256 + MinHash/LSH near-dedup, and row-count-balanced **repository-level** splits (`repo_overlap=0`, `exact_hash_overlap=0`).
- **Standard HF QLoRA stack:** `transformers` + `peft` + `trl` + `bitsandbytes` (4-bit NF4, all 7 linear layers, completion-only `-100` loss masking, SafeTensors export, vanilla reload verified without Unsloth).
- **Deterministic AST post-generation guardrail:** Checks 100% real param coverage, return/yield contract accuracy, zero hallucinated params, style validity, and supports 1 bounded corrective retry.

## 3. Real-World Bugs & Hardware Lessons From Free Colab T4

Every one of these surfaced only by running real code on real hardware:

- **Python 3.13 & `transformers 5.24.1` / `trl 1.20.0` drift:** `requires-python = "<3.13"` blocked Colab install; `warmup_ratio` was removed from `SFTConfig` (mapped to `warmup_steps` via dataclass introspection); `gradient_checkpointing` warned in favor of `activation_checkpointing`; `torch_dtype` warned in favor of `dtype`.
- **`docstring-parser 0.18.0` quirks:** NumPy enum is `DocstringStyle.NUMPYDOC` (not `NUMPY`), and malformed LLM headers (`Parameters:\n`) threw uncaught `ParseError` until wrapped into `hygiene_issues`.
- **v1 data lesson (`308 / 298 / 1`):** Pallets/PSF repos dropped **1,924** Sphinx/reST docstrings, and repo-count shuffling starved `test` to **1 row**. Switching to 14 Google/NumPy OSS repos + greedy row-count-balanced repo assignment grew training to **`2,286` train / `440` val** (7.4× larger).
- **4-bit packed parameter count:** During QLoRA training, `model.parameters()` reported `1.73B` total (`29.9M` trainable) due to 4-bit packing; reloading in `fp16` showed the true `3.12B` parameters.
- **Empirical Tesla T4 compute ceiling:**

| Config (`seq_len=1280`, all 7 linear layers) | Peak VRAM | Speed (longest bucket) | Result |
| :--- | :---: | :---: | :--- |
| `bs=4`, `grad_ckpt=False` | `14.48 / 14.56 GiB` | — | OOM by 216 MB |
| `bs=2`, `grad_ckpt=False` | `14.49 / 14.56 GiB` | — | OOM (fused LM head activations) |
| `bs=4`, `grad_ckpt=True` | `6.5 / 15.0 GB` | `~27.6s/it` | Safe |
| `bs=8`, `grad_ckpt=True` | **`9.6 / 15.0 GB`** | `~32.0s/it` | **Safe — completed 143 steps in `1h 31m 53s`** |

Increasing VRAM usage from `6.5 GB` → `9.6 GB` gave zero speedup — confirming T4 (`sm_75`) is **compute/4-bit-dequant bound**, not VRAM-bound.

## 4. Measured v2 Training Results

- **Pinned base SHA:** `488639f1ff808d1d3d0ba301aef8c11461451ec5`
- **Training loss (1 epoch, 143 steps, 1.22M tokens):** `1.207 → 0.922` (avg `1.006`)
- **Validation loss (440 rows):** `1.334` (step 70) → `1.331` (epoch 1)
- **Exported SafeTensors adapter:** `119,801,528` bytes · SHA-256 `7d2b54c2e9ce68ab38c86158c97d5fd78722526a0d1b792a137fde06f61b5bce`
- **Vanilla reload check:** `ok: true` (`transformers+peft`, `trust_remote_code=False`)

## 5. Preliminary A/B Eval Pilot (`n=9` unseen `huggingface_hub` functions)

Free Colab hit its usage limit mid-eval; these first 9 rows printed before disconnect (explicitly preliminary — full `n=50+` resumable eval pending quota reset):

| Arm | Pass Rate (`n=9`) | Observation |
| :--- | :---: | :--- |
| `base_0shot` | `0/9` (`0.0%`) | Fails strict AST/style contracts without exemplars |
| `base_2shot` | `8/9` (`88.9%`) | Strong prompting baseline! Proves why 0-shot-only evals mislead |
| **`qlora_raw`** | `7/9` (`77.8%`) | Zero-exemplar prompt; beat `base_2shot` on `CommitOperationAdd.as_file` |
| `qlora_retry1` | `8/9` (`88.9%`) | Deterministic AST guardrail recovered `_list_local_files` in 1 retry |

### Key Takeaway
Comparing QLoRA only against `base_0shot` would have looked like a landslide (`0% → 78%`). Adding a strong **`base_2shot` baseline** immediately revealed the honest trade-off: **QLoRA removes few-shot prompt tokens and matches 2-shot prompting when paired with a zero-LLM deterministic AST guardrail** (`88.9%`). That's also why `benchmark.py` now checkpoints every sample to `eval_items.jsonl` for resumable evals.

## 6. Reproduce Everything

- Local CPU suite (zero GPU required): `pip install -e ".[dev]" && ruff check src tests && pytest -v`
- CLI audit: `docucode validate --file path/to/file.py --style google --strict`
- Full Colab T4 workflow: [docucode_colab_train_eval.ipynb](../notebooks/docucode_colab_train_eval.ipynb)
