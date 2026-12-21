# ADR-001: Base Model, Hugging Face Stack & All-Linear LoRA Targets

- **Status:** Proposed (Stage 1 — awaiting approval)
- **Date:** 2026-12-21

## Context

The repository currently contradicts itself: [README.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/README.md#L9) specifies `StarCoder / CodeLLaMA-7B` with `q_proj, v_proj` LoRA (`alpha=32`), while [src/training/train.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/src/training/train.py#L11-L21) uses `unsloth/Qwen2.5-Coder-3B-bnb-4bit` with all 7 linear layers (`r=16, alpha=16`). We need a single reproducible choice that trains comfortably on a T4 (16 GB) or L4 (24 GB) GPU, exports portable SafeTensors adapters to Hugging Face Hub, and maximizes docstring fidelity without unnecessary memory cost.

## Chosen Option

- **Base model:** `Qwen/Qwen2.5-Coder-3B-Instruct` (pinned by exact Hub commit SHA), loaded in 4-bit NF4 double-quantized precision via `bitsandbytes`. *(Pre-training/base variant `Qwen2.5-Coder-3B` may be compared only if Instruct shows unwanted chat verbosity; default to Instruct for native chat template alignment.)*
- **Fine-tuning stack:** Standard Hugging Face `transformers` + `peft` + `trl` (`SFTTrainer`) + `bitsandbytes` — no mandatory `unsloth` runtime dependency.
- **LoRA targets:** **All 7 linear projections** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), starting at `r=16`, `lora_alpha=16` (1x scaling) or `32` (2x scaling, locked in LLD), `lora_dropout=0.05`.

## Runner-Up

- **Model runner-up:** `Qwen/Qwen2.5-Coder-7B-Instruct` (stronger raw reasoning, tighter headroom on T4 16 GB at `seq_len=2048` and slower iteration/eval loops for ablations).
- **Stack runner-up:** Unsloth (faster single-GPU kernel throughput, but couples adapter/training scripts to fast-moving monkey-patches and version lags across `trl`/`transformers`).
- **LoRA runner-up:** Attention-only `q_proj, v_proj` (fewer trainable parameters, historically weaker adaptation on structured formatting and domain tasks per Dettmers et al., 2023).

## Why Chosen

- **VRAM & iteration speed:** 3B 4-bit weights (~2.0–2.4 GB) leave ample headroom on T4 16 GB for `seq_len=2048`, evaluation batches, and controlled ablations without OOM firefighting.
- **Portability & auditability:** Vanilla `transformers` + `peft` + `trl` guarantees any reviewer or Colab user can load the published `adapter_model.safetensors` with zero custom forks or `trust_remote_code=True`.
- **Adaptation capacity:** Targeting all linear layers (attention + MLP projections) adds minimal VRAM (~30M trainable params, ~1% of base) while materially improving structured docstring compliance and style adherence over `q_proj`/`v_proj` alone.
- **Optional empirical check:** Because 3B runs fast, we can include one controlled ablation (`all-linear` vs. `q_proj,v_proj`) on the validation split as a high-signal blog-post result.

## Trade-Offs

- Slightly lower zero-shot ceiling than a 7B model, traded for fast, reproducible T4/L4 training, multi-seed/ablation feasibility, and lower consumer inference footprint.
- Slightly slower wall-clock training step time than Unsloth, traded for strict `trl`/`peft` API transparency and guaranteed SafeTensors portability.

## Migration Trigger Threshold

Upgrade to `Qwen2.5-Coder-7B-Instruct` (on L4 24 GB) **only if** the 3B QLoRA adapter plateaus below **90% raw AST parameter recall** or fails to outperform the 2-shot 3B base baseline by a statistically significant margin (95% paired bootstrap CI excluding 0) after fixing data quality.
