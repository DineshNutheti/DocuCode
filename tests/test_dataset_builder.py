"""TDD tests for filtering, secret scrubbing, dedup, and repo-level splitting."""

from __future__ import annotations

import json
from pathlib import Path

from docucode.data.ast_extractor import extract_functions_from_source
from docucode.data.dataset_builder import build_dataset_from_directory, deduplicate_near
from docucode.data.filters import detect_docstring_style, has_secret

FIXTURES = Path(__file__).parent / "fixtures" / "sample_repos"


def test_detect_docstring_style() -> None:
    google = "Summary line.\n\nArgs:\n    x: Value.\n\nReturns:\n    Result."
    numpy = "Summary line.\n\nParameters\n----------\nx : int\n    Value."
    assert detect_docstring_style(google) == "google"
    assert detect_docstring_style(numpy) == "numpy"
    assert detect_docstring_style("Just a short sentence.") == "unknown"


def test_secret_detector_catches_api_key_pattern() -> None:
    assert has_secret('token = "sk-proj-1234567890abcdefghijklmnop"') is True
    assert has_secret("def add(a: int, b: int) -> int:\n    return a + b") is False


def test_build_dataset_zero_leakage_dedup_and_determinism(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    manifest_a = build_dataset_from_directory(
        FIXTURES,
        out_a,
        seed=42,
        train_ratio=0.6,
        val_ratio=0.2,
    )
    manifest_b = build_dataset_from_directory(
        FIXTURES,
        out_b,
        seed=42,
        train_ratio=0.6,
        val_ratio=0.2,
    )

    assert manifest_a.syntax_error_files == 1
    assert manifest_a.exact_duplicates_dropped >= 1
    assert manifest_a.filter_drop_counts.get("stub_or_todo", 0) >= 1
    assert manifest_a.filter_drop_counts.get("secret_detected", 0) >= 1
    assert manifest_a.repo_overlap_count == 0
    assert manifest_a.exact_hash_overlap_count == 0

    # Verify splits exist and are actually disjoint on repos and AST hashes
    split_repos: dict[str, set[str]] = {}
    split_hashes: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        path = out_a / f"{split}.jsonl"
        assert path.exists()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        split_repos[split] = {r["repo"] for r in rows}
        split_hashes[split] = {r["normalized_ast_hash"] for r in rows}
        for r in rows:
            assert r["split"] == split
            assert r["style"] in ("google", "numpy")

    assert split_repos["train"].isdisjoint(split_repos["val"])
    assert split_repos["train"].isdisjoint(split_repos["test"])
    assert split_repos["val"].isdisjoint(split_repos["test"])
    assert split_hashes["train"].isdisjoint(split_hashes["val"])
    assert split_hashes["train"].isdisjoint(split_hashes["test"])
    assert split_hashes["val"].isdisjoint(split_hashes["test"])

    # Deterministic across identical runs
    assert manifest_a.splits == manifest_b.splits
    assert (out_a / "train.jsonl").read_text(encoding="utf-8") == (
        out_b / "train.jsonl"
    ).read_text(encoding="utf-8")


def test_deduplicate_near_drops_high_similarity_copy() -> None:
    src_a = """
def summarize_metrics(values: list[float], scale: float) -> float:
    total = 0.0
    for item in values:
        adjusted = item * scale
        total += adjusted
    count = max(1, len(values))
    return total / count
"""
    src_b = """
def summarize_metrics(values: list[float], scale: float) -> float:
    total = 0.0
    for item in values:
        adjusted = item * scale
        total += adjusted
    count = max(1, len(values))
    return total / count + 0.0
"""
    recs_a, _ = extract_functions_from_source(src_a, repo="org/a", file_path="a.py")
    recs_b, _ = extract_functions_from_source(src_b, repo="org/b", file_path="b.py")
    assert recs_a[0].normalized_ast_hash != recs_b[0].normalized_ast_hash

    kept, dropped = deduplicate_near([recs_a[0], recs_b[0]], jaccard_threshold=0.80)
    assert len(kept) == 1
    assert dropped == 1
