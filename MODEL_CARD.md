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

> **Status:** Template ready. Replace every `TBD` placeholder below strictly from verified `run_manifest.json` and `eval_report.json` outputs after the full Colab T4 training and A/B evaluation run.

## Model Summary

DocuCode is a SafeTensors LoRA adapter fine-tuned on top of [`Qwen/Qwen2.5-Coder-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) to generate concise, contract-complete Python docstrings in **Google** or **NumPy** style. It is paired with a deterministic pure-stdlib `ast` post-generation validator that verifies 100% real parameter coverage, return/yield contract accuracy, and zero hallucinated parameters.

## Intended Use & Non-Goals

- **Intended use:** Offline/local CLI Python docstring drafting (`docucode generate`), repository documentation audits (`docucode validate`), and portfolio/research evaluation.
- **Out of scope:** Unreviewed blind commits, non-Python languages, or live high-QPS production API serving.

## Training Data & Leakage Controls

- **Source corpus:** `TBD — dataset name, license filter (MIT/Apache-2.0/BSD), and Hub commit SHA`
- **Extraction:** Pure Python stdlib `ast` (`async def`, decorators, `@staticmethod`/`@classmethod`/`@property`, nested classes, pos-only `/`, kw-only `*`, `*args`/`**kwargs`, PEP 604 unions, docstring-stripped inputs).
- **Filtering:** Quality filter, Google/NumPy style classifier, and regex secret/API-key scanner.
- **Deduplication & split:** Exact AST SHA-256 + MinHash/LSH near-dedup (Jaccard ≥ 0.85), split strictly at the **repository level** (`repo_overlap_count: 0`, `exact_hash_overlap_count: 0`).
- **Split counts & SHA-256:** `TBD — copy from dataset_manifest.json`

## Training Configuration

| Setting | Value |
| :--- | :--- |
| Base model revision | `TBD — pin 40-char HF commit SHA` |
| Quantization | 4-bit NF4 double-quant (`bitsandbytes`, `bnb_4bit_compute_dtype=float16`) |
| LoRA targets | All 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| LoRA `r` / `alpha` / `dropout` | `16` / `16` / `0.05` (`29,933,568` trainable params) |
| Optimizer / Schedule | `paged_adamw_8bit`, cosine LR, `max_grad_norm=0.3`, `group_by_length=true` |
| Hardware | Free Google Colab `Tesla T4` (`sm_75`, 15.36 GB VRAM, `fp16`) |
| Library versions | `python 3.13.18`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `trl 1.20.0`, `bitsandbytes 0.51.0` |
| Final `train_loss` / `eval_loss` / Peak VRAM | `TBD — copy from runs/t4_fp16_r16/` |
| Adapter SHA-256 | `TBD — copy from run_manifest.json` |

## Evaluation Results (Frozen Repo-Disjoint Test Split)

CodeBLEU is **intentionally excluded** for natural-language docstrings (see `docs/adr/002-evaluation-metrics-replacing-codebleu.md`). All arms are evaluated with identical greedy decoding (`do_sample=False`, `max_new_tokens=384`). Raw single-pass scores are reported separately from `+1x AST-guided retry`.

| Arm | Exact Contract Pass ↑ | Param Recall ↑ | Hallucinated Param Rate ↓ | Return/Yield Acc. ↑ | Style Compliance ↑ | `sacrebleu` / `ROUGE-L` ↑ | `BERTScore` F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen2.5-Coder-3B-Instruct` (0-shot) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Base `Qwen2.5-Coder-3B-Instruct` (2-shot) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **DocuCode QLoRA (raw pass-1)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| DocuCode QLoRA (+1x AST retry) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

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
- Concrete error taxonomy from the held-out test split: `TBD — populate after A/B eval`.

## License

MIT License. Ensure downstream use also complies with the base model license (`Qwen/Qwen2.5-Coder-3B-Instruct`).
