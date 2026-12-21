# DocuCode — Upgrade Status Tracker

- **Branch / Worktree Strategy:** One feature branch/worktree per milestone, TDD (failing tests -> minimal implementation -> green gates), local CPU verification + free Google Colab T4 for real GPU training.
- **Last Updated:** 2026-12-21 (**All local CPU code complete — 56/56 passing!** Next step: run `notebooks/docucode_colab_train_eval.ipynb` on free Colab T4)

## Design Docs
- [x] Audit Report completed
- [x] [docs/LLM_HLD.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/LLM_HLD.md)
- [x] ADRs ([001](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/001-base-model-and-lora-targets.md), [002](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/002-evaluation-metrics-replacing-codebleu.md), [003](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/adr/003-deterministic-ast-post-validator.md))
- [x] [docs/LLM_LLD.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/docs/LLM_LLD.md)

## Milestones

| Milestone | Status | Worktree / Branch | Verification Gate | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-Flight + Milestone 1:** Shared foundation + Hardened AST extractor + Dedup & repo-level split builder | Done (`23711d1`) | `..\DocuCode-m1` (`feat/m1-ast-data-pipeline`) | `ruff` pass · `pytest` **15 passed (0.33s)** · CLI build exit `0` (`repo_overlap_count=0`, `exact_hash_overlap_count=0`) | Local CPU; zero warnings |
| **Milestone 2:** Config-driven QLoRA training (`SFTTrainer` + `PEFT`) + VRAM/loss logging + SafeTensors export + CPU/mock smoke test | Done & T4-Verified | `..\DocuCode-m2` (`feat/m2-qlora-training`, pushed) | Local: `ruff` pass · `pytest` **25 passed** · Colab T4: 2-step smoke (`loss` `2.7055 → 1.7763`, `eval_loss` `2.0984`, peak VRAM `3157.33 MB`, SafeTensors `119.8 MB`, vanilla `transformers+peft` reload `ok: true`) | Verified versions locked in `configs/colab_verified_versions.txt` |
| **Milestone 3:** Deterministic AST docstring validator (Google/NumPy + param/return coverage + 0 hallucinated args) | Done (`aade831`) | `..\DocuCode-m3` (`feat/m3-ast-validator`, pushed) | `ruff` pass · `pytest` **43 passed (0.61s)** | Local CPU; caught `DPStyle.NUMPYDOC` in `docstring-parser` 0.18 |
| **Milestone 4:** Clean CLI (`docucode generate` / `validate`) + `MODEL_CARD.md` template | Done (`0ba4677`) | `..\DocuCode-m4` (`feat/m4-cli-and-model-card`, pushed) | `ruff` pass · `pytest` **50 passed (1.26s)** · `docucode --help` & `validate --strict` pass | Legacy stubs removed (`parser.py`, `train.py`, `app.py`, `test_metrics.py`) |
| **Follow-On / M5 (CPU parts):** OSS ingest (`ingest_oss.py`) + 4-arm A/B eval harness (`benchmark.py`) + Colab T4 notebook + GitHub Actions CI + `BLOG_POST.md` draft | Done | `..\DocuCode-m5` (`feat/m5-eval-ingest-colab`, pushed) | `ruff` pass · `pytest` **56 passed (1.30s)** · `ingest_oss --dry-run` exit `0` · notebook JSON valid (10 cells) | 15 permissive OSS repos configured; zero broken HF loading scripts |
| **Follow-On (Colab T4 GPU run):** Real dataset build + full QLoRA training + 4-arm A/B eval + HF Hub push + finalize `MODEL_CARD.md`/`README.md`/`BLOG_POST.md` | Pending | — | Real Colab T4 run + `eval_report.json` + `run_manifest.json` | Requires free Colab T4 |

## Compute Notes
- **Local Machine:** Python 3.12.10, CPU only (no CUDA GPU). All unit/mock/dry-run tests execute locally.
- **Training / Eval GPU:** Free Google Colab T4 16 GB (`configs/train_t4_fp16.yaml`).
