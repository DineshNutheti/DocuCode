"""SafeTensors adapter bundle verification and run manifest export."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docucode.schemas import TrainConfig

_LEGACY_WEIGHT_SUFFIXES = (".bin", ".pth", ".pt")
_REQUIRED_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "tokenizer_config.json")
_TRACKED_PACKAGES = (
    "docucode",
    "torch",
    "transformers",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "pydantic",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_adapter_bundle(adapter_dir: Path) -> dict[str, Any]:
    """Ensure adapter directory contains SafeTensors + tokenizer and zero legacy .bin/.pth files."""
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")

    missing = [name for name in _REQUIRED_ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required adapter artifacts in {adapter_dir}: {missing}")

    legacy_files = [
        p.name for p in adapter_dir.iterdir() if p.is_file() and p.suffix in _LEGACY_WEIGHT_SUFFIXES
    ]
    if legacy_files:
        raise ValueError(f"Unsafe legacy weight files found in {adapter_dir}: {legacy_files}")

    safetensors_path = adapter_dir / "adapter_model.safetensors"
    return {
        "adapter_dir": adapter_dir.as_posix(),
        "files": sorted(p.name for p in adapter_dir.iterdir() if p.is_file()),
        "safetensors_bytes": safetensors_path.stat().st_size,
        "safetensors_sha256": sha256_file(safetensors_path),
    }


def _installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def write_run_manifest(
    config: TrainConfig,
    *,
    adapter_dir: Path,
    runtime_info: dict[str, Any],
) -> Path:
    """Write ``run_manifest.json`` alongside the exported adapter and in ``runs_dir``."""
    bundle = verify_adapter_bundle(adapter_dir)
    train_path = Path(config.data.train_path)
    val_path = Path(config.data.val_path)

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.model_dump(),
        "precision": {
            "fp16": config.training.fp16,
            "bf16": config.training.bf16,
            "compute_dtype": config.quantization.bnb_4bit_compute_dtype,
            "dtype": runtime_info.get("dtype", "unknown"),
        },
        "device": runtime_info.get("device", "unknown"),
        "gpu_name": runtime_info.get("gpu_name"),
        "gpu_compute_cap": runtime_info.get("gpu_compute_cap"),
        "trainable_params": runtime_info.get("trainable_params"),
        "total_params": runtime_info.get("total_params"),
        "data_sha256": {
            "train": sha256_file(train_path) if train_path.is_file() else None,
            "val": sha256_file(val_path) if val_path.is_file() else None,
        },
        "adapter_sha256": bundle["safetensors_sha256"],
        "adapter_bytes": bundle["safetensors_bytes"],
        "versions": _installed_versions(),
    }

    runs_dir = Path(config.output.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "run_manifest.json"
    serialized = json.dumps(manifest, indent=2) + "\n"
    out_path.write_text(serialized, encoding="utf-8")
    (adapter_dir / "run_manifest.json").write_text(serialized, encoding="utf-8")
    return out_path
