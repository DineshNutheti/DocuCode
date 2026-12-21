# DocuCode — Upgrade Status Tracker

- **Branch / Worktree Strategy:** One feature branch/worktree per milestone, TDD (failing tests → minimal implementation → green gates), local CPU verification + free Google Colab T4 for real GPU training.
- **Last Updated:** 2026-12-21 (**v2 QLoRA trained & backed up to Drive!** Full `n=50+` resumable eval pending Colab free-tier GPU reset.)

## Design Docs
- [x] Audit Report completed
- [x] [docs/LLM_HLD.md](LLM_HLD.md)
- [x] ADRs ([001](adr/001-base-model-and-lora-targets.md), [002](adr/002-evaluation-metrics-replacing-codebleu.md), [003](adr/003-deterministic-ast-post-validator.md))
- [x] [docs/LLM_LLD.md](LLM_LLD.md)
- [x] [docs/BLOG_POST.md](BLOG_POST.md) (real T4 metrics + `n=9` pilot; full `n=50+` pending)

## Milestones

| Milestone | Status | Worktree / Branch | Verification Gate | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Flight + Milestone 1:** Shared foundation + stdlib AST extractor + Dedup & balanced repo-level split | Done (`23711d1`, balanced in `aace3ab`) | `..\DocuCode-m1` | `ruff` pass · `pytest` green · zero leakage | 14 Google/NumPy OSS repos → `2,286` train / `440` val |
| **Milestone 2:** Config-driven QLoRA training (`SFTTrainer` + `PEFT`) + VRAM/loss logging + SafeTensors export | Done & **Full v2 T4 Run Complete** | `..\DocuCode-m2` | Train `1.207→0.922` (avg `1.006`), `eval_loss 1.331`, `5,513s`, `~9.6 GB` peak, SHA-256 `7d2b54c2...`, reload `ok: true` | Backed up to Drive `MyDrive/docucode_runs/` |
| **Milestone 3:** Deterministic AST docstring validator (Google/NumPy + param/return/yield + `ParseError` guard) | Done (`aade831` + `aace3ab`) | `..\DocuCode-m3` | `ruff` pass · 19 validator tests green | Handles malformed LLM headers gracefully |
| **Milestone 4:** Clean CLI (`docucode generate` / `validate`) + `MODEL_CARD.md` | Done (`0ba4677`, populated w/ v2 facts) | `..\DocuCode-m4` | `ruff` pass · CLI smoke tests green | Legacy stubs removed |
| **Milestone 5:** OSS ingest + 4-arm resumable A/B eval (`disable_adapter()`) + Colab notebook + CI + docs | Done (CPU complete) | `..\DocuCode-m5` (`feat/m5-eval-ingest-colab`) | `ruff` pass · `pytest` green · per-sample `eval_items.jsonl` resume | Pilot `n=9`: b0=`0/9`, b2=`8/9`, raw=`7/9`, retry1=`8/9` |
| **Remaining (after Colab quota resets):** Finish full `n=50+` resumable eval + merge `feat/m5-eval-ingest-colab` → `main` + optional HF Hub push | Pending Colab quota | — | `eval_report.json` (`n=50+`) + 95% paired bootstrap CIs | All training artifacts safely in Google Drive |

## Compute Notes
- **Local Machine:** Python 3.12.10, CPU only (no CUDA GPU).
- **Training GPU:** Free Google Colab `Tesla T4` (`sm_75`, 15.36 GB, `fp16`). Empirically compute/dequant-bound at `bs=4..8` with `gradient_checkpointing=True`.
