"""Reproducible permissive-license Python OSS repository ingestion helper.

Shallow-clones pinned public repositories (``--depth 1``), records exact commit
SHAs in ``repos_manifest.json``, and copies Python source files under ``output_dir``
grouped by repository so ``dataset_builder`` enforces strict repo-level splits.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

ALLOWED_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"})
CloneFn = Callable[[str, Path], str]


class RepoEntry(BaseModel):
    """One permissively licensed Python OSS repository entry."""

    name: str
    url: str
    license: str
    subdir: str = ""

    @field_validator("license")
    @classmethod
    def _check_permissive_license(cls, value: str) -> str:
        if value not in ALLOWED_LICENSES:
            raise ValueError(
                f"Non-permissive or unsupported license {value!r}. Allowed: {sorted(ALLOWED_LICENSES)}"
            )
        return value


class RepoListConfig(BaseModel):
    """Schema for ``configs/oss_repos.yaml``."""

    repos: list[RepoEntry] = Field(default_factory=list)


def load_repo_list_config(path: Path) -> RepoListConfig:
    """Load and validate an OSS repository list YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
    return RepoListConfig.model_validate(raw)


def _git_shallow_clone(url: str, dest: Path) -> str:
    subprocess.run(
        ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
        check=True,
    )
    proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def ingest_repos(
    config_path: Path,
    output_dir: Path,
    *,
    clone_fn: CloneFn = _git_shallow_clone,
) -> dict[str, Any]:
    """Clone configured repos and copy Python files into repo-scoped subfolders."""
    cfg = load_repo_list_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_repos: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="docucode_ingest_") as tmp_root:
        tmp_path = Path(tmp_root)
        for entry in cfg.repos:
            safe_name = entry.name.replace("/", "__")
            clone_dir = tmp_path / safe_name
            commit_sha = clone_fn(entry.url, clone_dir)

            src_root = clone_dir / entry.subdir if entry.subdir else clone_dir
            if not src_root.is_dir():
                manifest_repos.append(
                    {
                        "name": entry.name,
                        "dir_name": safe_name,
                        "url": entry.url,
                        "license": entry.license,
                        "commit_sha": commit_sha,
                        "py_files_copied": 0,
                        "status": "missing_subdir",
                    }
                )
                continue

            target_dir = output_dir / safe_name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            copied = 0
            for py_file in sorted(src_root.rglob("*.py")):
                rel = py_file.relative_to(src_root)
                dest_file = target_dir / rel
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(py_file, dest_file)
                copied += 1

            manifest_repos.append(
                {
                    "name": entry.name,
                    "dir_name": safe_name,
                    "url": entry.url,
                    "license": entry.license,
                    "commit_sha": commit_sha,
                    "py_files_copied": copied,
                    "status": "ok",
                }
            )

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": config_path.as_posix(),
        "total_repos": len(manifest_repos),
        "total_py_files": sum(r["py_files_copied"] for r in manifest_repos),
        "repos": manifest_repos,
    }
    (output_dir / "repos_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shallow-clone permissive OSS Python repos.")
    parser.add_argument("--config", type=Path, default=Path("configs/oss_repos.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML config without cloning.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.dry_run:
        cfg = load_repo_list_config(args.config)
        print(json.dumps({"mode": "dry_run", "repo_count": len(cfg.repos), "repos": [r.model_dump() for r in cfg.repos]}, indent=2))
        return
    manifest = ingest_repos(args.config, args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
