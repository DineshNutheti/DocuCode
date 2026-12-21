---
language:
  - en
  - code
license: mit
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - qlora
  - lora
  - code
  - python
  - docstring-generation
  - safetensors
---

# DocuCode — QLoRA Python Docstring Generator

> **Status:** Full v2 QLoRA adapter trained & verified on free Google Colab `Tesla T4` (`2,286` train / `440` val, pinned SHA `488639f1ff808d1d3d0ba301aef8c11461451ec5`). Full `n=50+` evaluation is pending Colab free-tier GPU reset; preliminary `n=9` pilot results are clearly flagged below (zero fabricated metrics).

## Model Summary

DocuCode is a SafeTensors LoRA adapter fine-tuned on top of [`Qwen/Qwen2.5-Coder-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) to generate concise, contract-complete Python docstrings in **Google** or **NumPy** style. It is paired with a deterministic pure-stdlib `ast` post-generation validator that verifies 100% real parameter coverage, return/yield contract accuracy, and zero hallucinated parameters.

## Intended Use & Non-Goals

- **Intended use:** Offline/local CLI Python docstring drafting (`docucode generate`), repository documentation audits (`docucode validate`), and portfolio/research evaluation.
- **Out of scope:** Unreviewed blind commits, non-Python languages, or live high-QPS production API serving.

## Training Data & Leakage Controls

- **Source corpus:** 14 permissively licensed Python OSS repositories (`configs/oss_repos.yaml` — MIT, Apache-2.0, BSD-3-Clause), including `pydantic`, `rich`, `huggingface_hub`, `peft`, `optuna`, `fastapi`, `black`, `marshmallow`, `seaborn`, `networkx`, `joblib`, `dask`, `shapely`, and `dateutil`.
- **Extraction:** Pure Python stdlib `ast` (`async def`, decorators, `@staticmethod`/`@classmethod`/`@property`, nested classes, pos-only `/`, kw-only `*`, `*args`/`**kwargs`, PEP 604 unions, docstring-stripped inputs).
- **Filtering:** Quality filter, Google/NumPy style classifier, and regex secret/API-key scanner.
- **Deduplication & split:** Exact AST SHA-256 + MinHash/LSH near-dedup (Jaccard ≥ 0.85), split strictly at the **repository level** using greedy row-count balancing (`repo_overlap_count: 0`, `exact_hash_overlap_count: 0`).
- **v2 split sizes (measured):** `2,286` train / `440` val (1.22M tokens seen in 1 epoch). `test` split SHA-256 & exact counts: `TBD — copy from Drive dataset_manifest.json`.

## Training Configuration & Measured T4 Run (v2)

| Setting | Value |
| :--- | :--- |
| Base model revision | `488639f1ff808d1d3d0ba301aef8c11461451ec5` |
| Quantization | 4-bit NF4 double-quant (`bitsandbytes`, `bnb_4bit_compute_dtype=float16`) |
| LoRA targets | All 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| LoRA `r` / `alpha` / `dropout` | `16` / `16` / `0.05` (`29,933,568` trainable params) |
| Effective batch size | `16` (`per_device_train_batch_size=8`, `gradient_accumulation_steps=2`, `gradient_checkpointing=true`) |
| Optimizer / Schedule | `paged_adamw_8bit`, cosine LR (`1.5e-4`), `max_grad_norm=0.3`, `group_by_length=true`, `max_seq_length=1280` |
| Hardware | Free Google Colab `Tesla T4` (`sm_75`, 15.36 GB VRAM, `fp16`) |
| Library versions | `python 3.13.18`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `trl 1.20.0`, `bitsandbytes 0.51.0` |
| Epochs / Steps / Runtime | `1.0` epoch / `143` steps / `5,513s` (`1h 31m 53s`) |
| Final losses (measured) | `train_loss`: `1.207 → 0.922` (avg `1.006`) · `eval_loss`: `1.334 → 1.331` |
| Peak VRAM (`bs=8`, `gc=True`) | `~9.6 GB / 15 GB` (verified zero OOM) |
| Adapter size / SHA-256 | `119,801,528` bytes · `7d2b54c2e9ce68ab38c86158c97d5fd78722526a0d1b792a137fde06f61b5bce` |
| Vanilla reload check | `ok: true` (`transformers+peft`, `vocab_size: 151665`, `3,115,872,256` fp16 params) |

## Evaluation Results (Frozen Repo-Disjoint Test Split)

CodeBLEU is **intentionally excluded** for natural-language docstrings (see `docs/adr/002-evaluation-metrics-replacing-codebleu.md`). Raw single-pass scores are reported separately from `+1x AST-guided retry`.

### Preliminary Pilot Slice (`n=9` unseen `huggingface_hub` functions — interrupted by Colab quota limit)

| Arm | Exact Contract Pass (Pilot `n=9`) | Note |
| :--- | :---: | :--- |
| Base `Qwen2.5-Coder-3B-Instruct` (0-shot) | `0/9` (`0.0%`) | Fails strict AST/style contracts without exemplars |
| Base `Qwen2.5-Coder-3B-Instruct` (2-shot) | `8/9` (`88.9%`) | Strong prompting baseline; missed `CommitOperationAdd.as_file` |
| **DocuCode QLoRA (raw pass-1)** | `7/9` (`77.8%`) | Zero-exemplar prompt; passed `CommitOperationAdd.as_file` |
| DocuCode QLoRA (+1x AST retry) | `8/9` (`88.9%`) | Guardrail recovered `_list_local_files` in 1 retry |

> **Caveat:** `n=9` is too small for statistical significance. Run `python -m docucode.eval.benchmark --test data/processed/test.jsonl --train data/processed/train.jsonl --adapter models/docucode_v2_lora --output runs/eval_v2 --max-samples 50` (now checkpointed & resumable per sample via `eval_items.jsonl`) once Colab GPU quota resets to replace this table with full `n=50+` metrics and 95% paired bootstrap CIs.

## Quickstart (Vanilla `transformers` + `peft`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-Coder-3B-Instruct"
adapter_id = "TBD/<your-hf-username>/docucode-qwen25-coder-3b-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_id, trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained(
    base_id,
    dtype=torch.float16,
    device_map="auto",
    trust_remote_code=False,
)
model = PeftModel.from_pretrained(base, adapter_id, trust_remote_code=False)
```

Or via the CLI with deterministic AST post-validation:

```bash
docucode generate --file path/to/module.py --function my_func --style google --adapter "$adapter_id" --retry-once --strict
```

## Limitations & Failure Modes

- Deterministic AST checks guarantee *structural contract completeness* (real params, returns/yields, zero fake arg names), not *semantic accuracy* of subtle algorithmic prose.
- Rejects syntactically invalid Python snippets (`SyntaxError`).
- Trained primarily on Google/NumPy-style docstrings; Sphinx/reST is out of scope for v1.
- Full `n=50+` error taxonomy: `TBD — resume eval_v2 once Colab quota resets`.

## License

MIT License. Ensure downstream use also complies with the base model license (`Qwen/Qwen2.5-Coder-3B-Instruct`).
