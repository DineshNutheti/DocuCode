"""YAML configuration loader and hardware/precision validation guards."""

from __future__ import annotations

from pathlib import Path

import yaml

from docucode.schemas import TrainConfig


def load_train_config(path: Path) -> TrainConfig:
    """Load and validate a training YAML file against ``TrainConfig``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}.")
    return TrainConfig.model_validate(raw)


def validate_precision_for_device(
    config: TrainConfig,
    *,
    cuda_available: bool,
    bf16_supported: bool,
) -> None:
    """Fail fast on invalid or unsupported precision/quantization combinations."""
    if config.training.fp16 and config.training.bf16:
        raise ValueError("training.fp16 and training.bf16 are mutually exclusive.")

    if config.quantization.load_in_4bit and not cuda_available:
        raise ValueError("4-bit bitsandbytes QLoRA requires CUDA; disable load_in_4bit on CPU.")

    if config.training.fp16 and not cuda_available:
        raise ValueError("training.fp16 requires CUDA.")

    if config.training.bf16 and (not cuda_available or not bf16_supported):
        raise ValueError(
            "training.bf16 is enabled, but this device does not support native bf16. "
            "Use configs/train_t4_fp16.yaml on T4 GPUs."
        )

    if config.training.packing and config.training.group_by_length:
        raise ValueError("Do not combine packing=True with group_by_length=True.")
