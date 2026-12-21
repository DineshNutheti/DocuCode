"""Verify exported SafeTensors LoRA adapter integrity and vanilla PEFT reload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from docucode.training.export import verify_adapter_bundle


def verify_adapter_files(adapter_dir: Path) -> dict[str, Any]:
    """CPU-only verification that SafeTensors adapter, config, and tokenizer exist cleanly."""
    bundle = verify_adapter_bundle(adapter_dir)
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    return {
        "ok": True,
        "bundle": bundle,
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "target_modules": adapter_cfg.get("target_modules"),
    }


def verify_adapter_reload(
    adapter_dir: Path,
    *,
    base_model: str,
    revision: str = "main",
    device_map: str = "auto",
) -> dict[str, Any]:
    """Verify vanilla ``transformers`` + ``peft`` reload without Unsloth or remote code."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    file_check = verify_adapter_files(adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=False)
    import inspect

    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "device_map": device_map,
        "trust_remote_code": False,
    }
    dtype_val = torch.float16 if torch.cuda.is_available() else torch.float32
    if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
        load_kwargs["dtype"] = dtype_val
    else:
        load_kwargs["torch_dtype"] = dtype_val

    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    peft_model = PeftModel.from_pretrained(model, adapter_dir, trust_remote_code=False)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    return {
        **file_check,
        "reloaded_with": "transformers+peft",
        "vocab_size": len(tokenizer),
        "trainable_params": trainable,
        "total_params": total,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify DocuCode SafeTensors LoRA adapter.")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default=None, help="If set, also run full PEFT reload check.")
    parser.add_argument("--revision", type=str, default="main")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = (
        verify_adapter_reload(args.adapter, base_model=args.base_model, revision=args.revision)
        if args.base_model
        else verify_adapter_files(args.adapter)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
