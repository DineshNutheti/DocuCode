"""TDD CPU/mock smoke tests for masking, callbacks, dry-run, export, and reload."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docucode.data.dataset_builder import build_dataset_from_directory
from docucode.training.callbacks import MetricsJSONLLogger
from docucode.training.config import load_train_config
from docucode.training.data_utils import build_completion_only_example, load_jsonl_records
from docucode.training.export import verify_adapter_bundle, write_run_manifest
from docucode.training.train import run_dry_run
from docucode.training.verify_adapter import verify_adapter_files

FIXTURES = Path(__file__).parent / "fixtures" / "sample_repos"
CONFIGS_DIR = Path(__file__).parent.parent / "configs"


class _WordTokenizer:
    """Minimal deterministic tokenizer for pure-CPU masking tests."""

    eos_token = "<|im_end|>"
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (abs(hash(tok)) % 5000) for tok in text.split()]


def test_completion_only_masking_masks_prompt_and_keeps_assistant_tokens() -> None:
    tok = _WordTokenizer()
    ex = build_completion_only_example(
        code="def add(a: int, b: int) -> int:\n    return a + b",
        docstring="Add two integers and return their sum.",
        style="google",
        tokenizer=tok,
        max_seq_length=512,
    )
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])
    assert all(m == 1 for m in ex["attention_mask"])

    prompt_len = ex["prompt_length"]
    assert prompt_len > 0
    assert ex["labels"][:prompt_len] == [-100] * prompt_len
    assert all(lbl != -100 for lbl in ex["labels"][prompt_len:])
    assert ex["labels"][prompt_len:] == ex["input_ids"][prompt_len:]


def test_metrics_jsonl_logger_records_loss_and_vram_and_flags_non_finite(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics.jsonl"
    logger = MetricsJSONLLogger(log_path, vram_probe=lambda: (1024.0, 2048.5))
    logger.record(step=1, epoch=0.5, logs={"loss": 1.25, "learning_rate": 1e-4, "grad_norm": 0.4})
    logger.record(step=2, epoch=1.0, logs={"eval_loss": 0.95})

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["step"] == 1
    assert lines[0]["train_loss"] == 1.25
    assert lines[0]["gpu_mem_allocated_mb"] == 1024.0
    assert lines[0]["gpu_mem_peak_mb"] == 2048.5
    assert lines[1]["eval_loss"] == 0.95

    with pytest.raises(FloatingPointError, match="Non-finite"):
        logger.record(step=3, epoch=1.5, logs={"loss": float("nan")})


def test_dry_run_validates_data_and_reports_token_estimates(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_dataset_from_directory(FIXTURES, data_dir, seed=42, train_ratio=0.6, val_ratio=0.2)

    cfg = load_train_config(CONFIGS_DIR / "train_cpu_smoke.yaml")
    cfg.data.train_path = str(data_dir / "train.jsonl")
    cfg.data.val_path = str(data_dir / "val.jsonl")
    cfg.data.manifest_path = str(data_dir / "dataset_manifest.json")
    cfg.output.adapter_dir = str(tmp_path / "adapter")
    cfg.output.runs_dir = str(tmp_path / "runs")

    train_records = load_jsonl_records(Path(cfg.data.train_path))
    assert len(train_records) >= 1

    summary = run_dry_run(cfg)
    assert summary["mode"] == "dry_run"
    assert summary["train_rows"] == len(train_records)
    assert summary["val_rows"] >= 1
    assert summary["effective_batch_size"] == 2
    assert summary["max_seq_length"] == 512
    assert "train_sha256" in summary


def test_export_bundle_and_run_manifest_verify_safetensors_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_dataset_from_directory(FIXTURES, data_dir, seed=42, train_ratio=0.6, val_ratio=0.2)

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-safetensors-bytes")
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 16}), encoding="utf-8")
    (adapter_dir / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")

    bundle = verify_adapter_bundle(adapter_dir)
    assert bundle["safetensors_sha256"]
    assert verify_adapter_files(adapter_dir)["ok"] is True

    cfg = load_train_config(CONFIGS_DIR / "train_cpu_smoke.yaml")
    cfg.data.train_path = str(data_dir / "train.jsonl")
    cfg.data.val_path = str(data_dir / "val.jsonl")
    cfg.output.adapter_dir = str(adapter_dir)
    cfg.output.runs_dir = str(tmp_path / "runs")

    manifest_path = write_run_manifest(
        cfg,
        adapter_dir=adapter_dir,
        runtime_info={"device": "cpu", "dtype": "float32", "trainable_params": 1000, "total_params": 10000},
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["adapter_sha256"] == bundle["safetensors_sha256"]
    assert manifest["trainable_params"] == 1000
    assert manifest["precision"]["dtype"] == "float32"

    # Drop a legacy .bin file and confirm strict SafeTensors check catches it
    (adapter_dir / "pytorch_model.bin").write_bytes(b"legacy")
    with pytest.raises(ValueError, match="Unsafe legacy"):
        verify_adapter_bundle(adapter_dir)
