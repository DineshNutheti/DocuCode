# ADR-002: Replacing CodeBLEU with Deterministic AST & Semantic Evaluation

- **Status:** Proposed (Stage 1 — awaiting approval)
- **Date:** 2026-12-21

## Context

The current repo evaluates with `calc_codebleu(..., lang="python", weights=(0.25, 0.25, 0.25, 0.25))` in [tests/test_metrics.py](file:///c:/Users/HP%20user/Dinesh/DocuCode/tests/test_metrics.py#L7) and markets CodeBLEU in [README.md](file:///c:/Users/HP%20user/Dinesh/DocuCode/README.md#L12) as validating docstring quality. CodeBLEU assigns 50% of its weight to Python **AST syntax match (25%)** and **dataflow graph match (25%)**, plus 25% to **code-keyword-weighted n-gram match**. Natural-language docstrings (English prose with Google/NumPy sections) are not valid Python programs—running CodeBLEU on docstrings yields invalid ASTs, degenerate dataflow scores, and scientifically meaningless numbers.

## Chosen Option

Replace CodeBLEU as the docstring evaluation metric with a **three-tier A/B evaluation suite** run identically across (1) untuned base 0-shot, (2) untuned base 2-shot, and (3) DocuCode QLoRA adapter on a frozen, repo-disjoint `test` split:

1. **Tier 1 — Deterministic Contract & Format Metrics (Primary):**
   - Parameter recall & precision, hallucinated-parameter rate, return/yield contract accuracy, optional `Raises:` coverage, Google/NumPy section grammar compliance, and artifact-cleanliness rate (no leaked prompt delimiters, unclosed quotes, or truncation).
   - Strict **Exact Contract Pass Rate**: fraction of functions with 100% real params, 100% return/yield compliance, and 0 hallucinated params.
2. **Tier 2 — Natural-Language & Semantic Similarity Metrics (Secondary):**
   - `sacrebleu` and `ROUGE-L` (explicitly labeled as lexical overlap for CodeSearchNet literature comparability, not standalone quality).
   - `BERTScore` (or lightweight sentence-embedding cosine similarity) to capture paraphrases that lexical n-grams penalize unfairly.
3. **Tier 3 — Human-Audited Error Taxonomy & Statistical Rigor:**
   - 95% paired bootstrap confidence intervals on all base-vs-adapter deltas.
   - Stratified slices by AST complexity (`async def`, decorated methods, nested classes, `*args/**kwargs`, untyped vs. typed functions).
   - Small manually audited golden slice (e.g., 50–100 functions) documenting accuracy, conciseness, and concrete failure modes for `docs/BLOG_POST.md`.

## Runner-Up

- **CodeBLEU (current):** Invalid on prose docstrings. Kept *out* of docstring scoring; only ever applicable if we add a future code-generation round-trip benchmark (docstring → code → CodeBLEU/execution).
- **LLM-as-a-Judge only (GPT-4 / Claude / large judge):** Adds external API cost, reproducibility drift, and non-determinism; conflicts with zero-cloud/offline reproducibility. Best treated as an optional supplementary check using a pinned local open-weight judge, never the primary gate.

## Why Chosen

- Directly measures what engineers actually care about when trusting auto-generated docstrings: factual contract completeness and zero hallucinated arguments.
- 100% deterministic, zero-cost, offline-reproducible in CI and Colab.
- Paired A/B deltas with bootstrap CIs prove whether fine-tuning genuinely beats prompting on unseen repositories.

## Trade-Offs

- Deterministic AST checks verify *structural completeness* (every param/return documented, zero fake names), not *prose nuance* or whether a description accurately captures subtle loop logic—hence pairing with Tier 2 semantic metrics and Tier 3 manual audit.
- Slight implementation overhead vs. a single `calc_codebleu` call, offset by high portfolio/engineering credibility.

## Migration Trigger Threshold

Introduce a pinned local LLM-as-a-Judge rubric (evaluating factual semantic accuracy against function body logic) **if** two candidate checkpoints tie within overlapping 95% CIs on Tier 1 exact-contract pass rate and Tier 2 BERTScore/ROUGE-L, or **if** manual audit reveals >10% "structurally valid but semantically wrong" descriptions.
