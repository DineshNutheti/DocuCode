"""TDD tests for automated A/B evaluation harness, bootstrap CIs, and slices."""

from __future__ import annotations

import json
from pathlib import Path

from docucode.data.dataset_builder import build_dataset_from_directory
from docucode.eval.benchmark import format_markdown_report, run_benchmark
from docucode.eval.metrics import paired_bootstrap_ci, summarize_arm_results
from docucode.schemas import FunctionRecord

FIXTURES = Path(__file__).parent / "fixtures" / "sample_repos"


def test_paired_bootstrap_ci_detects_clear_improvement() -> None:
    base = [0.0] * 20
    tuned = [1.0] * 20
    res = paired_bootstrap_ci(tuned, base, n_resamples=500, seed=42)
    assert res["mean_delta"] == 1.0
    assert res["ci_low"] == 1.0
    assert res["ci_high"] == 1.0
    assert res["significant"] is True

    same = paired_bootstrap_ci([0.5] * 20, [0.5] * 20, n_resamples=500, seed=42)
    assert same["mean_delta"] == 0.0
    assert same["significant"] is False


def test_benchmark_runs_four_arms_writes_json_and_markdown(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_dataset_from_directory(FIXTURES, data_dir, seed=42, train_ratio=0.6, val_ratio=0.2)

    test_rows = [
        FunctionRecord.model_validate(json.loads(line))
        for line in (data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(test_rows) >= 1

    # Mock generator callbacks: base misses params, qlora_raw hits all params cleanly
    def base_fn(prompt: str, max_new_tokens: int) -> str:
        del prompt, max_new_tokens
        return "Summary only with no parameter docs."

    def qlora_fn(prompt: str, max_new_tokens: int) -> str:
        del max_new_tokens
        # Reuse target docstring for deterministic test of pass-1 scoring
        for row in test_rows:
            if row.contract.name in prompt:
                return row.docstring or "Summary."
        return "Summary."

    out_dir = tmp_path / "eval_out"
    report = run_benchmark(
        test_path=data_dir / "test.jsonl",
        train_path=data_dir / "train.jsonl",
        output_dir=out_dir,
        base_generate_fn=base_fn,
        adapter_generate_fn=qlora_fn,
        compute_nl_metrics=False,
        n_bootstrap=200,
    )

    assert (out_dir / "eval_report.json").exists()
    assert (out_dir / "eval_report.md").exists()
    assert set(report["arms"].keys()) == {"base_0shot", "base_2shot", "qlora_raw", "qlora_retry1"}
    assert report["arms"]["qlora_raw"]["metrics"]["exact_contract_pass_rate"] == 1.0
    assert report["arms"]["base_0shot"]["metrics"]["exact_contract_pass_rate"] == 0.0
    assert "qlora_raw_vs_base_0shot" in report["deltas"]

    md = format_markdown_report(report)
    assert "| Arm |" in md
    assert "qlora_raw" in md
    assert "CodeBLEU" in md


def test_summarize_arm_results_handles_error_taxonomy_and_slices() -> None:
    sample_items = [
        {
            "passed": False,
            "param_recall": 0.5,
            "param_precision": 0.5,
            "hallucinated_params": ["fake"],
            "missing_params": ["real"],
            "return_contract_ok": False,
            "yield_contract_ok": True,
            "style_valid": False,
            "hygiene_issues": ["contains_markdown_fence"],
            "slices": ["all", "async", "google"],
            "qualname": "fetch",
            "retry_feedback": "Missing real",
        }
    ]
    summary = summarize_arm_results(sample_items)
    assert summary["metrics"]["exact_contract_pass_rate"] == 0.0
    assert summary["metrics"]["hallucinated_param_rate"] == 1.0
    assert summary["error_taxonomy"]["missing_param"] == 1
    assert summary["error_taxonomy"]["hallucinated_param"] == 1
    assert summary["error_taxonomy"]["return_issue"] == 1
    assert summary["error_taxonomy"]["style_mismatch"] == 1
    assert summary["error_taxonomy"]["hygiene_issue"] == 1
    assert "async" in summary["slices"]
    assert len(summary["failure_examples"]) == 1


def test_benchmark_resumes_from_checkpoint_without_recomputing(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_dataset_from_directory(FIXTURES, data_dir, seed=42, train_ratio=0.6, val_ratio=0.2)

    test_rows = [
        FunctionRecord.model_validate(json.loads(line))
        for line in (data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_dir = tmp_path / "eval_resume"
    calls = {"count": 0}

    def counting_fn(prompt: str, max_new_tokens: int) -> str:
        del prompt, max_new_tokens
        calls["count"] += 1
        return "Summary only."

    run_benchmark(
        test_path=data_dir / "test.jsonl",
        train_path=data_dir / "train.jsonl",
        output_dir=out_dir,
        base_generate_fn=counting_fn,
        adapter_generate_fn=counting_fn,
        compute_nl_metrics=False,
        n_bootstrap=100,
    )
    first_count = calls["count"]
    assert first_count > 0
    assert (out_dir / "eval_items.jsonl").exists()

    # Re-run against same output_dir — zero additional model calls should occur
    report = run_benchmark(
        test_path=data_dir / "test.jsonl",
        train_path=data_dir / "train.jsonl",
        output_dir=out_dir,
        base_generate_fn=counting_fn,
        adapter_generate_fn=counting_fn,
        compute_nl_metrics=False,
        n_bootstrap=100,
    )
    assert calls["count"] == first_count
    assert report["test_rows"] == len(test_rows)
