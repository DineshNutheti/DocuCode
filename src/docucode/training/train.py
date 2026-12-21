"""Config-driven QLoRA SFT trainer (HF transformers + peft + trl + bitsandbytes).

Local CPU supports ``--dry-run`` validation; full 4-bit QLoRA training runs on
free Google Colab T4 16 GB (``configs/train_t4_fp16.yaml``) or L4 24 GB.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from docucode.schemas import TrainConfig
from docucode.training.callbacks import MetricsJSONLLogger, build_hf_metrics_callback
from docucode.training.config import load_train_config, validate_precision_for_device
from docucode.training.data_utils import (
    build_completion_only_example,
    load_jsonl_records,
    summarize_record_lengths,
)
from docucode.training.export import sha256_file, write_run_manifest


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    ckpts = [
        p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")
    ]
    if not ckpts:
        return None
    ckpts.sort(key=lambda p: int(p.name.rsplit("-", 1)[-1]) if p.name.rsplit("-", 1)[-1].isdigit() else -1)
    return str(ckpts[-1])


def run_dry_run(config: TrainConfig) -> dict[str, Any]:
    """Validate YAML config, data JSONL splits, and estimate token lengths on CPU."""
    train_path = Path(config.data.train_path)
    val_path = Path(config.data.val_path)
    train_records = load_jsonl_records(train_path)
    val_records = load_jsonl_records(val_path)

    if not train_records:
        raise ValueError(f"Training split is empty: {train_path}")
    if not val_records:
        raise ValueError(f"Validation split is empty: {val_path}")

    eff_bs = config.training.per_device_train_batch_size * config.training.gradient_accumulation_steps
    return {
        "mode": "dry_run",
        "model": config.model.name_or_path,
        "revision": config.model.revision,
        "target_modules": config.lora.target_modules,
        "effective_batch_size": eff_bs,
        "max_seq_length": config.training.max_seq_length,
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "train_length_stats": summarize_record_lengths(train_records),
        "val_length_stats": summarize_record_lengths(val_records),
    }


def _resolve_dtype(dtype_name: str) -> Any:
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def _build_training_args(
    config: TrainConfig,
    output_dir: Path,
    *,
    num_train_examples: int = 0,
    sft_config_cls: Any | None = None,
) -> Any:
    """Build ``SFTConfig`` with compatibility shims for TRL/transformers versions."""
    import dataclasses
    import inspect
    import math

    if sft_config_cls is None:
        from trl import SFTConfig

        sft_config_cls = SFTConfig

    tr = config.training
    sig_params = set(inspect.signature(sft_config_cls.__init__).parameters)
    if dataclasses.is_dataclass(sft_config_cls):
        sig_params |= {f.name for f in dataclasses.fields(sft_config_cls)}

    def _supports(name: str) -> bool:
        return name in sig_params

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": tr.num_train_epochs,
        "max_steps": tr.max_steps,
        "per_device_train_batch_size": tr.per_device_train_batch_size,
        "per_device_eval_batch_size": tr.per_device_eval_batch_size,
        "gradient_accumulation_steps": tr.gradient_accumulation_steps,
        "learning_rate": tr.learning_rate,
        "lr_scheduler_type": tr.lr_scheduler_type,
        "weight_decay": tr.weight_decay,
        "max_grad_norm": tr.max_grad_norm,
        "optim": tr.optim,
        "fp16": tr.fp16,
        "bf16": tr.bf16,
        "group_by_length": tr.group_by_length,
        "packing": tr.packing,
        "eval_steps": tr.eval_steps,
        "save_strategy": tr.save_strategy,
        "save_steps": tr.save_steps,
        "save_total_limit": tr.save_total_limit,
        "load_best_model_at_end": tr.load_best_model_at_end,
        "metric_for_best_model": tr.metric_for_best_model,
        "logging_steps": tr.logging_steps,
        "seed": tr.seed,
        "data_seed": tr.data_seed,
        "report_to": tr.report_to,
        "remove_unused_columns": False,
    }

    # [VERIFY] transformers>=5 / newer TRL removed `warmup_ratio` in favor of `warmup_steps`
    if _supports("warmup_ratio"):
        kwargs["warmup_ratio"] = tr.warmup_ratio
    elif _supports("warmup_steps"):
        if tr.warmup_ratio <= 0:
            kwargs["warmup_steps"] = 0
        else:
            eff_bs = max(1, tr.per_device_train_batch_size * tr.gradient_accumulation_steps)
            steps_per_epoch = max(1, math.ceil(num_train_examples / eff_bs)) if num_train_examples else 1
            total_steps = tr.max_steps if tr.max_steps > 0 else max(1, math.ceil(steps_per_epoch * tr.num_train_epochs))
            kwargs["warmup_steps"] = max(1, round(total_steps * tr.warmup_ratio))

    if _supports("eval_strategy"):
        kwargs["eval_strategy"] = tr.eval_strategy
    elif _supports("evaluation_strategy"):
        kwargs["evaluation_strategy"] = tr.eval_strategy

    if _supports("max_length"):
        kwargs["max_length"] = tr.max_seq_length
    elif _supports("max_seq_length"):
        kwargs["max_seq_length"] = tr.max_seq_length

    if _supports("activation_checkpointing"):
        kwargs["activation_checkpointing"] = tr.gradient_checkpointing
    elif _supports("gradient_checkpointing"):
        kwargs["gradient_checkpointing"] = tr.gradient_checkpointing

    # Drop any keys not accepted by this specific SFTConfig version (unless **kwargs)
    if "kwargs" not in sig_params:
        kwargs = {k: v for k, v in kwargs.items() if k in sig_params}

    return sft_config_cls(**kwargs)


def run_training(config: TrainConfig, *, resume_from_checkpoint: str | None = None) -> Path:
    """Execute config-driven QLoRA fine-tuning and export SafeTensors adapter bundle."""
    import inspect

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    cuda_available = torch.cuda.is_available()
    bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
    validate_precision_for_device(config, cuda_available=cuda_available, bf16_supported=bf16_supported)

    _seed_everything(config.training.seed)

    train_records = load_jsonl_records(Path(config.data.train_path))
    val_records = load_jsonl_records(Path(config.data.val_path))

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name_or_path,
        revision=config.model.revision,
        trust_remote_code=config.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def _tokenize_records(records: list[Any]) -> Dataset:
        rows = [
            build_completion_only_example(
                code=rec.source_without_docstring,
                docstring=rec.docstring or "",
                style=rec.style if rec.style in ("google", "numpy") else "google",
                tokenizer=tokenizer,
                max_seq_length=config.training.max_seq_length,
                relevant_imports=rec.relevant_imports,
                class_context=rec.class_context,
            )
            for rec in records
        ]
        return Dataset.from_list(
            [
                {
                    "input_ids": r["input_ids"],
                    "labels": r["labels"],
                    "attention_mask": r["attention_mask"],
                }
                for r in rows
            ]
        )

    train_ds = _tokenize_records(train_records)
    val_ds = _tokenize_records(val_records)

    bnb_config = None
    if config.quantization.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=_resolve_dtype(config.quantization.bnb_4bit_compute_dtype),
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.model.name_or_path,
        revision=config.model.revision,
        quantization_config=bnb_config,
        attn_implementation=config.model.attn_implementation,
        device_map="auto" if cuda_available else None,
        trust_remote_code=config.model.trust_remote_code,
    )
    model.config.use_cache = False

    if config.quantization.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )

    lora_cfg = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type="CAUSAL_LM",
        target_modules=config.lora.target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    runs_dir = Path(config.output.runs_dir)
    checkpoints_dir = runs_dir / "checkpoints"
    logger = MetricsJSONLLogger(runs_dir / "metrics.jsonl")
    callback = build_hf_metrics_callback(logger)
    sft_args = _build_training_args(
        config,
        checkpoints_dir,
        num_train_examples=len(train_records),
    )

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        pad_id = tokenizer.pad_token_id or 0
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": _collate,
        "callbacks": [callback],
    }
    # [VERIFY] TRL renamed `tokenizer` -> `processing_class` in >=0.12
    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    resume_path = resume_from_checkpoint
    if resume_path == "auto":
        resume_path = _find_latest_checkpoint(checkpoints_dir)

    trainer.train(resume_from_checkpoint=resume_path)

    adapter_dir = Path(config.output.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)

    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    gpu_cc = ".".join(str(x) for x in torch.cuda.get_device_capability(0)) if cuda_available else None
    runtime_info = {
        "device": "cuda" if cuda_available else "cpu",
        "dtype": "bfloat16" if config.training.bf16 else ("float16" if config.training.fp16 else "float32"),
        "gpu_name": gpu_name,
        "gpu_compute_cap": gpu_cc,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    return write_run_manifest(config, adapter_dir=adapter_dir, runtime_info=runtime_info)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DocuCode QLoRA adapter from YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data without GPU.")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint path or 'auto' to resume latest in runs_dir/checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_train_config(args.config)
    if args.dry_run:
        print(json.dumps(run_dry_run(config), indent=2))
        return
    manifest_path = run_training(config, resume_from_checkpoint=args.resume_from_checkpoint)
    print(f"Exported SafeTensors adapter bundle and manifest: {manifest_path}")


if __name__ == "__main__":
    main()
