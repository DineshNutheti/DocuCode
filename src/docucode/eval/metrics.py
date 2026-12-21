"""Tier 1 AST metrics, optional Tier 2 NL/semantic metrics, and bootstrap CIs."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from docucode.schemas import FunctionRecord


def record_slices(record: FunctionRecord) -> list[str]:
    """Return complexity and style slice labels for stratified eval reporting."""
    c = record.contract
    slices = ["all", record.style]
    if c.is_async:
        slices.append("async")
    if c.decorators:
        slices.append("decorated")
    if len(c.enclosing_classes) >= 2:
        slices.append("nested_class")
    if any(p.kind in ("VAR_POSITIONAL", "VAR_KEYWORD") for p in c.params):
        slices.append("varargs_or_kwargs")
    has_types = c.return_annotation is not None or any(
        p.annotation is not None for p in c.documented_params
    )
    slices.append("typed" if has_types else "untyped")
    return slices


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap confidence interval for ``mean(scores_a - scores_b)``."""
    if len(scores_a) != len(scores_b):
        raise ValueError("Paired bootstrap requires equal-length score vectors.")
    n = len(scores_a)
    if n == 0:
        return {"mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "significant": False}

    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    mean_delta = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()

    alpha = (1.0 - ci) / 2.0
    low_idx = max(0, int(alpha * n_resamples))
    high_idx = min(n_resamples - 1, int((1.0 - alpha) * n_resamples) - 1)
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]
    significant = (ci_low > 0.0) or (ci_high < 0.0)

    return {
        "mean_delta": round(mean_delta, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "significant": significant,
    }


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def compute_optional_nl_metrics(predictions: list[str], references: list[str]) -> dict[str, float | None]:
    """Compute Tier 2 NL/semantic metrics when optional ``.[eval]`` packages exist."""
    results: dict[str, float | None] = {
        "sacrebleu": None,
        "rouge_l": None,
        "bertscore_f1": None,
    }
    if not predictions or len(predictions) != len(references):
        return results

    try:
        import sacrebleu

        results["sacrebleu"] = round(float(sacrebleu.corpus_bleu(predictions, [references]).score), 4)
    except ImportError:
        pass

    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(references, predictions, strict=True)]
        results["rouge_l"] = _avg(scores)
    except ImportError:
        pass

    try:
        from bert_score import score as bert_score_fn

        _, _, f1 = bert_score_fn(predictions, references, lang="en", verbose=False)
        results["bertscore_f1"] = round(float(f1.mean().item()), 4)
    except ImportError:
        pass

    return results


def summarize_arm_results(
    items: list[dict[str, Any]],
    *,
    nl_metrics: dict[str, float | None] | None = None,
    max_failure_examples: int = 5,
) -> dict[str, Any]:
    """Aggregate per-function validation records into metrics, slices, and taxonomy."""
    error_counts: Counter[str] = Counter()
    slice_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failures: list[dict[str, Any]] = []

    for item in items:
        if item.get("missing_params"):
            error_counts["missing_param"] += 1
        if item.get("hallucinated_params"):
            error_counts["hallucinated_param"] += 1
        if not item.get("return_contract_ok", True):
            error_counts["return_issue"] += 1
        if not item.get("yield_contract_ok", True):
            error_counts["yield_issue"] += 1
        if not item.get("style_valid", True):
            error_counts["style_mismatch"] += 1
        if item.get("hygiene_issues"):
            error_counts["hygiene_issue"] += 1

        if not item.get("passed", False) and len(failures) < max_failure_examples:
            failures.append(
                {
                    "qualname": item.get("qualname"),
                    "missing_params": item.get("missing_params", []),
                    "hallucinated_params": item.get("hallucinated_params", []),
                    "retry_feedback": item.get("retry_feedback", ""),
                }
            )

        for slice_name in item.get("slices", ["all"]):
            slice_buckets[slice_name].append(item)

    def _agg(bucket: list[dict[str, Any]]) -> dict[str, float | int]:
        return {
            "count": len(bucket),
            "exact_contract_pass_rate": _avg([1.0 if x["passed"] else 0.0 for x in bucket]),
            "param_recall_macro": _avg([float(x["param_recall"]) for x in bucket]),
            "param_precision_macro": _avg([float(x["param_precision"]) for x in bucket]),
            "hallucinated_param_rate": _avg([1.0 if x["hallucinated_params"] else 0.0 for x in bucket]),
            "return_yield_accuracy": _avg(
                [1.0 if (x["return_contract_ok"] and x["yield_contract_ok"]) else 0.0 for x in bucket]
            ),
            "style_compliance_rate": _avg([1.0 if x["style_valid"] else 0.0 for x in bucket]),
            "hygiene_clean_rate": _avg([0.0 if x["hygiene_issues"] else 1.0 for x in bucket]),
        }

    metrics: dict[str, Any] = _agg(items)
    if nl_metrics:
        metrics.update(nl_metrics)

    slice_summary = {name: _agg(bucket) for name, bucket in sorted(slice_buckets.items())}
    return {
        "metrics": metrics,
        "error_taxonomy": dict(error_counts),
        "slices": slice_summary,
        "failure_examples": failures,
    }
