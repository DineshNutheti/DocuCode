"""TDD tests for YAML training configs and precision/hardware guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from docucode.training.config import (
    load_train_config,
    validate_precision_for_device,
)

CONFIGS_DIR = Path(__file__).parent.parent / "configs"


def test_t4_and_l4_configs_parse_and_target_all_linear_modules() -> None:
    expected_modules = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }

    t4 = load_train_config(CONFIGS_DIR / "train_t4_fp16.yaml")
    assert t4.training.fp16 is True
    assert t4.training.bf16 is False
    assert t4.quantization.bnb_4bit_compute_dtype == "float16"
    assert t4.training.group_by_length is True
    assert t4.training.packing is False
    assert set(t4.lora.target_modules) == expected_modules
    assert t4.model.trust_remote_code is False
    assert t4.training.report_to == "none"

    l4 = load_train_config(CONFIGS_DIR / "train_l4_bf16.yaml")
    assert l4.training.bf16 is True
    assert l4.training.fp16 is False
    assert l4.quantization.bnb_4bit_compute_dtype == "bfloat16"
    assert set(l4.lora.target_modules) == expected_modules


def test_precision_guard_rejects_bf16_on_unsupported_gpu() -> None:
    l4 = load_train_config(CONFIGS_DIR / "train_l4_bf16.yaml")
    with pytest.raises(ValueError, match="bf16"):
        validate_precision_for_device(l4, cuda_available=True, bf16_supported=False)


def test_precision_guard_rejects_both_fp16_and_bf16_enabled() -> None:
    cfg = load_train_config(CONFIGS_DIR / "train_t4_fp16.yaml")
    cfg.training.bf16 = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_precision_for_device(cfg, cuda_available=True, bf16_supported=True)


def test_precision_guard_allows_fp16_on_t4_and_fp32_on_cpu() -> None:
    t4 = load_train_config(CONFIGS_DIR / "train_t4_fp16.yaml")
    validate_precision_for_device(t4, cuda_available=True, bf16_supported=False)

    cpu_cfg = load_train_config(CONFIGS_DIR / "train_cpu_smoke.yaml")
    validate_precision_for_device(cpu_cfg, cuda_available=False, bf16_supported=False)


def test_precision_guard_rejects_4bit_without_cuda() -> None:
    t4 = load_train_config(CONFIGS_DIR / "train_t4_fp16.yaml")
    with pytest.raises(ValueError, match="CUDA"):
        validate_precision_for_device(t4, cuda_available=False, bf16_supported=False)


def test_build_training_args_falls_back_from_warmup_ratio_to_warmup_steps(tmp_path: Path) -> None:
    from dataclasses import dataclass

    from docucode.training.train import _build_training_args

    @dataclass
    class _ModernSFTConfig:
        output_dir: str
        warmup_steps: int = 0
        eval_strategy: str = "no"
        max_length: int = 512

    cfg = load_train_config(CONFIGS_DIR / "train_t4_fp16.yaml")
    args = _build_training_args(
        cfg,
        tmp_path,
        num_train_examples=160,
        sft_config_cls=_ModernSFTConfig,
    )
    assert args.warmup_steps == 1
    assert args.eval_strategy == "steps"
    assert args.max_length == 2048
