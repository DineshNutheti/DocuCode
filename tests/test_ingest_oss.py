"""TDD tests for reproducible OSS repository ingestion helper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docucode.data.ingest_oss import ingest_repos, load_repo_list_config

CONFIGS_DIR = Path(__file__).parent.parent / "configs"


def test_oss_repos_yaml_contains_only_permissive_licenses() -> None:
    cfg = load_repo_list_config(CONFIGS_DIR / "oss_repos.yaml")
    assert len(cfg.repos) >= 10
    allowed = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
    for repo in cfg.repos:
        assert repo.license in allowed
        assert repo.url.startswith("https://")
        assert "/" in repo.name


def test_ingest_repos_copies_py_files_and_writes_manifest(tmp_path: Path) -> None:
    src_cfg = tmp_path / "repos.yaml"
    src_cfg.write_text(
        """
repos:
  - name: "org/alpha"
    url: "https://example.com/alpha.git"
    license: "MIT"
    subdir: "src"
  - name: "org/beta"
    url: "https://example.com/beta.git"
    license: "Apache-2.0"
    subdir: ""
""",
        encoding="utf-8",
    )

    def fake_clone(url: str, dest: Path) -> str:
        if "alpha" in url:
            (dest / "src").mkdir(parents=True, exist_ok=True)
            (dest / "src" / "mod.py").write_text("def f():\n    pass\n", encoding="utf-8")
            return "a" * 40
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "lib.py").write_text("def g():\n    pass\n", encoding="utf-8")
        return "b" * 40

    out_dir = tmp_path / "raw"
    manifest = ingest_repos(src_cfg, out_dir, clone_fn=fake_clone)

    assert len(manifest["repos"]) == 2
    assert (out_dir / "org__alpha" / "mod.py").exists()
    assert (out_dir / "org__beta" / "lib.py").exists()
    saved = json.loads((out_dir / "repos_manifest.json").read_text(encoding="utf-8"))
    assert saved["repos"][0]["commit_sha"] == "a" * 40
    assert saved["repos"][0]["license"] == "MIT"


def test_ingest_repos_rejects_non_permissive_license(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        """
repos:
  - name: "org/gpl"
    url: "https://example.com/gpl.git"
    license: "GPL-3.0"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="license"):
        load_repo_list_config(bad_cfg)
