# DocuCode — AST-Verified QLoRA Python Docstring Generator

A reproducible LLM systems case study upgrading a 141-line skeleton into a tested, repo-split, QLoRA fine-tuning and evaluation pipeline with **zero live cloud deployment**.

## Architecture

```mermaid
flowchart LR
    A["14 Permissive OSS Repos<br/>(configs/oss_repos.yaml)"] --> B["Pure stdlib ast Extractor<br/>(async, decorators, types)"]
    B --> C["Filter & Secret Scrub<br/>(Google / NumPy styles)"]
    C --> D["Dedup & Balanced Repo Split<br/>(SHA-256 + MinHash LSH)"]
    D --> E["QLoRA SFT on Colab T4<br/>(HF + PEFT + TRL + BnB)"]
    E --> F["SafeTensors Adapter<br/>(119.8 MB, verified reload)"]
    F --> G["Deterministic AST Validator<br/>(100% real / 0 fake params)"]
    G --> H["4-Arm A/B Eval Harness<br/>(resumable + bootstrap CIs)"]
    G --> I["docucode CLI<br/>(generate / validate)"]
```

- **Design Docs & ADRs:** [LLM_HLD.md](docs/LLM_HLD.md) · [LLM_LLD.md](docs/LLM_LLD.md) · [ADR-001 (Model & LoRA)](docs/adr/001-base-model-and-lora-targets.md) · [ADR-002 (Replacing CodeBLEU)](docs/adr/002-evaluation-metrics-replacing-codebleu.md) · [ADR-003 (AST Validator)](docs/adr/003-deterministic-ast-post-validator.md) · [BLOG_POST.md](docs/BLOG_POST.md) · [STATUS.md](docs/STATUS.md)

## Verified Results (Free Google Colab `Tesla T4`)

| Artifact / Metric | Measured Value |
| :--- | :--- |
| Base model (pinned SHA) | `Qwen/Qwen2.5-Coder-3B-Instruct` @ `488639f1ff808d1d3d0ba301aef8c11461451ec5` |
| LoRA config | 4-bit NF4 double-quant (`fp16`), all 7 linear layers, `r=16, alpha=16` (`29.9M` trainable params) |
| Dataset (v2, repo-disjoint) | `2,286` train / `440` val (1.22M tokens seen, `repo_overlap=0`, `exact_hash_overlap=0`) |
| Training curve (1 epoch / 143 steps) | `train_loss`: `1.207 → 0.922` (avg `1.006`) · `eval_loss`: `1.334 → 1.331` · `1h 31m 53s` |
| Peak VRAM (`bs=8`, `grad_ckpt=True`) | `~9.6 GB / 15.36 GB` (compute-bound on `sm_75`) |
| Exported adapter | `119,801,528` bytes SafeTensors · SHA-256 `7d2b54c2e9ce68ab38c86158c97d5fd78722526a0d1b792a137fde06f61b5bce` |
| Vanilla `transformers+peft` reload | Verified (`ok: true`, zero Unsloth dependency, `trust_remote_code=False`) |

### Preliminary Eval Pilot (`n=9` unseen `huggingface_hub` functions)

CodeBLEU is **intentionally excluded** for natural-language docstrings ([ADR-002](docs/adr/002-evaluation-metrics-replacing-codebleu.md)). Full `n=50+` resumable evaluation is pending Colab free-tier GPU reset:

- `base_0shot`: **`0/9` (0.0%)**
- `base_2shot`: **`8/9` (88.9%)** — shows why few-shot baselines are mandatory!
- `qlora_raw`: **`7/9` (77.8%)** — zero-exemplar prompt; passed `CommitOperationAdd.as_file` where `base_2shot` failed
- `qlora_retry1`: **`8/9` (88.9%)** — AST validator recovered `_list_local_files` in 1 retry

## Quickstart (Local CPU — Zero GPU Required)

```bash
git clone https://github.com/DineshNutheti/DocuCode.git
cd DocuCode
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Lint & test (58 passing unit tests)
ruff check src tests
pytest -v

# Audit any existing Python file's docstrings via deterministic AST checks
docucode validate --file path/to/module.py --style google --strict

# Generate + validate with optional bounded 1x AST-guided retry
docucode generate --file path/to/module.py --function my_func --style google \
  --adapter models/docucode_v2_lora --retry-once --strict
```

## Reproduce Full Training & Eval on Free Colab T4

Open [notebooks/docucode_colab_train_eval.ipynb](notebooks/docucode_colab_train_eval.ipynb) on Google Colab (**Runtime → T4 GPU**). `python -m docucode.eval.benchmark` checkpoints every sample to `eval_items.jsonl` so interrupted Colab sessions resume automatically without losing progress.

## License

MIT License. See [LICENSE](LICENSE).
