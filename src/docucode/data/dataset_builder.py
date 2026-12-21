"""Two-stage deduplication, repo-level splitting, and manifest generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from docucode.data.ast_extractor import extract_functions_from_source
from docucode.data.filters import filter_record
from docucode.schemas import DatasetManifest, FunctionRecord, SplitName, SplitStats

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_LARGE_PRIME = (1 << 61) - 1
_MINHASH_NUM_HASHES = 64
_LSH_BANDS = 16
_LSH_ROWS = 4


def _shingles(text: str, k: int = 5) -> set[str]:
    tokens = _TOKEN_RE.findall(text)
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _minhash_signature(shingles: set[str], num_hashes: int = _MINHASH_NUM_HASHES) -> tuple[int, ...]:
    if not shingles:
        return (0,) * num_hashes
    rng = random.Random(1337)
    coeffs = [(rng.randrange(1, _LARGE_PRIME), rng.randrange(0, _LARGE_PRIME)) for _ in range(num_hashes)]
    hashed = [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big") for s in shingles]
    return tuple(min((a * h + b) % _LARGE_PRIME for h in hashed) for a, b in coeffs)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def deduplicate_exact(records: list[FunctionRecord]) -> tuple[list[FunctionRecord], int]:
    """Keep deterministic winner per ``normalized_ast_hash``."""
    ordered = sorted(records, key=lambda r: (r.repo, r.file_path, r.contract.qualname, r.record_id))
    seen: set[str] = set()
    kept: list[FunctionRecord] = []
    dropped = 0
    for rec in ordered:
        if rec.normalized_ast_hash in seen:
            dropped += 1
            continue
        seen.add(rec.normalized_ast_hash)
        kept.append(rec)
    return kept, dropped


def deduplicate_near(
    records: list[FunctionRecord],
    *,
    jaccard_threshold: float = 0.85,
) -> tuple[list[FunctionRecord], int]:
    """Drop near-duplicate functions using deterministic MinHash + LSH banding."""
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    kept_indices: list[int] = []
    kept_shingles: dict[int, set[str]] = {}
    dropped = 0

    for idx, rec in enumerate(records):
        sh = _shingles(rec.source_without_docstring)
        sig = _minhash_signature(sh)

        candidates: set[int] = set()
        for band in range(_LSH_BANDS):
            key = (band, sig[band * _LSH_ROWS : (band + 1) * _LSH_ROWS])
            candidates.update(buckets.get(key, ()))

        is_dup = any(_jaccard(sh, kept_shingles[c]) >= jaccard_threshold for c in candidates)
        if is_dup:
            dropped += 1
            continue

        kept_indices.append(idx)
        kept_shingles[idx] = sh
        for band in range(_LSH_BANDS):
            key = (band, sig[band * _LSH_ROWS : (band + 1) * _LSH_ROWS])
            buckets[key].append(idx)

    return [records[i] for i in kept_indices], dropped


def split_by_repo(
    records: list[FunctionRecord],
    *,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[SplitName, list[FunctionRecord]]:
    """Assign entire repositories to disjoint, row-count-balanced train/val/test splits."""
    by_repo: dict[str, list[FunctionRecord]] = defaultdict(list)
    for rec in records:
        by_repo[rec.repo].append(rec)

    repos = sorted(by_repo.keys())
    splits: dict[SplitName, list[FunctionRecord]] = {"train": [], "val": [], "test": []}
    if not repos:
        return splits

    total_repos = len(repos)
    if total_repos == 1:
        active_splits: list[SplitName] = ["train"]
    elif total_repos == 2:
        active_splits = ["train", "test"]
    else:
        active_splits = ["train", "val", "test"]

    target_ratios: dict[SplitName, float] = {
        "train": train_ratio,
        "val": val_ratio,
        "test": max(0.0, 1.0 - train_ratio - val_ratio),
    }
    total_rows = len(records)
    target_rows: dict[SplitName, float] = {
        name: total_rows * target_ratios[name] for name in active_splits
    }

    # Deterministically shuffle ties, then place largest repos first so no single
    # huge repo can starve val/test into 1 row.
    rng = random.Random(seed)
    rng.shuffle(repos)
    repos.sort(key=lambda r: len(by_repo[r]), reverse=True)

    assigned_repos: dict[SplitName, list[str]] = {name: [] for name in ("train", "val", "test")}
    current_rows: dict[SplitName, int] = {name: 0 for name in ("train", "val", "test")}

    for repo in repos:
        repo_len = len(by_repo[repo])
        # Guarantee every active split gets at least 1 repo before filling by deficit
        empty_splits = [name for name in active_splits if not assigned_repos[name]]
        if len(repos) - sum(len(v) for v in assigned_repos.values()) <= len(empty_splits):
            chosen = empty_splits[0]
        else:
            # Prefer split with largest remaining ratio deficit (target - current) / max(target, 1)
            chosen = max(
                active_splits,
                key=lambda s: (target_rows[s] - current_rows[s]) / max(target_rows[s], 1.0),
            )
        assigned_repos[chosen].append(repo)
        current_rows[chosen] += repo_len

    for split_name in ("train", "val", "test"):
        for repo in sorted(assigned_repos[split_name]):
            for rec in sorted(by_repo[repo], key=lambda r: (r.file_path, r.contract.qualname)):
                rec.split = split_name
                splits[split_name].append(rec)

    return splits


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_zero_leakage(splits: dict[SplitName, list[FunctionRecord]]) -> tuple[int, int]:
    repo_sets = {name: {r.repo for r in rows} for name, rows in splits.items()}
    hash_sets = {name: {r.normalized_ast_hash for r in rows} for name, rows in splits.items()}

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    repo_overlap = sum(len(repo_sets[a] & repo_sets[b]) for a, b in pairs)
    hash_overlap = sum(len(hash_sets[a] & hash_sets[b]) for a, b in pairs)
    if repo_overlap > 0:
        raise AssertionError(f"Repository leakage detected across splits: {repo_overlap}")
    if hash_overlap > 0:
        raise AssertionError(f"Exact AST hash leakage detected across splits: {hash_overlap}")
    return repo_overlap, hash_overlap


def build_dataset_from_directory(
    input_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    jaccard_threshold: float = 0.85,
    license_name: str = "MIT",
    source_description: str | None = None,
    drop_tests: bool = True,
) -> DatasetManifest:
    """Extract, filter, dedup, split by repository, and write JSONL + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    py_files = sorted(input_dir.rglob("*.py"))

    syntax_errors = 0
    extracted: list[FunctionRecord] = []

    for py_file in py_files:
        rel = py_file.relative_to(input_dir)
        repo = rel.parts[0] if len(rel.parts) > 1 else input_dir.name
        source = py_file.read_text(encoding="utf-8", errors="replace")
        recs, had_error = extract_functions_from_source(
            source,
            repo=repo,
            file_path=rel.as_posix(),
            license_name=license_name,
        )
        if had_error:
            syntax_errors += 1
            continue
        extracted.extend(recs)

    drop_counts: Counter[str] = Counter()
    filtered: list[FunctionRecord] = []
    for rec in extracted:
        keep, reason = filter_record(rec, drop_tests=drop_tests)
        if keep:
            filtered.append(rec)
        elif reason:
            drop_counts[reason] += 1

    deduped_exact, exact_dropped = deduplicate_exact(filtered)
    deduped_near, near_dropped = deduplicate_near(
        deduped_exact,
        jaccard_threshold=jaccard_threshold,
    )

    splits = split_by_repo(
        deduped_near,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    repo_overlap, hash_overlap = _verify_zero_leakage(splits)

    split_stats: dict[str, SplitStats] = {}
    for split_name in ("train", "val", "test"):
        rows = splits[split_name]
        out_path = output_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(row.model_dump_json() + "\n")
        style_counts = dict(Counter(r.style for r in rows))
        split_stats[split_name] = SplitStats(
            repos=len({r.repo for r in rows}),
            rows=len(rows),
            style_counts=style_counts,
            file_sha256=_sha256_file(out_path),
        )

    manifest = DatasetManifest(
        seed=seed,
        source_description=source_description or input_dir.as_posix(),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        total_files_seen=len(py_files),
        syntax_error_files=syntax_errors,
        total_functions_extracted=len(extracted),
        filter_drop_counts=dict(drop_counts),
        exact_duplicates_dropped=exact_dropped,
        near_duplicates_dropped=near_dropped,
        splits=split_stats,
        repo_overlap_count=repo_overlap,
        exact_hash_overlap_count=hash_overlap,
    )
    (output_dir / "dataset_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free DocuCode JSONL splits.")
    parser.add_argument("--input", type=Path, required=True, help="Directory of repo subfolders.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for JSONL + manifest.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--jaccard-threshold", type=float, default=0.85)
    parser.add_argument("--license", type=str, default="MIT")
    parser.add_argument("--keep-tests", action="store_true", help="Do not drop test_ functions/files.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = build_dataset_from_directory(
        args.input,
        args.output,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        jaccard_threshold=args.jaccard_threshold,
        license_name=args.license,
        drop_tests=not args.keep_tests,
    )
    print(json.dumps(manifest.model_dump(), indent=2))


if __name__ == "__main__":
    main()
