"""Structured JSONL loss and GPU VRAM logging callbacks."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def default_vram_probe() -> tuple[float, float]:
    """Return ``(allocated_mb, peak_allocated_mb)``; returns ``(0.0, 0.0)`` on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024**2)
            peak = torch.cuda.max_memory_allocated() / (1024**2)
            return round(alloc, 2), round(peak, 2)
    except ImportError:
        pass
    return 0.0, 0.0


class MetricsJSONLLogger:
    """Append step/eval metrics + VRAM telemetry to JSONL and catch non-finite loss."""

    def __init__(
        self,
        log_path: Path,
        *,
        vram_probe: Callable[[], tuple[float, float]] = default_vram_probe,
        fail_on_non_finite: bool = True,
    ) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.vram_probe = vram_probe
        self.fail_on_non_finite = fail_on_non_finite
        self._start_time = time.monotonic()

    def record(self, *, step: int, epoch: float | None, logs: dict[str, Any]) -> dict[str, Any]:
        alloc_mb, peak_mb = self.vram_probe()
        entry: dict[str, Any] = {
            "step": step,
            "epoch": round(epoch, 4) if epoch is not None else None,
            "elapsed_s": round(time.monotonic() - self._start_time, 3),
            "gpu_mem_allocated_mb": alloc_mb,
            "gpu_mem_peak_mb": peak_mb,
        }

        if "loss" in logs:
            loss_val = float(logs["loss"])
            if self.fail_on_non_finite and not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite train_loss={loss_val} at step {step}.")
            entry["train_loss"] = loss_val

        if "eval_loss" in logs:
            eval_val = float(logs["eval_loss"])
            if self.fail_on_non_finite and not math.isfinite(eval_val):
                raise FloatingPointError(f"Non-finite eval_loss={eval_val} at step {step}.")
            entry["eval_loss"] = eval_val

        if "grad_norm" in logs and logs["grad_norm"] is not None:
            grad_val = float(logs["grad_norm"])
            if self.fail_on_finite_check(grad_val):
                raise FloatingPointError(f"Non-finite grad_norm={grad_val} at step {step}.")
            entry["grad_norm"] = grad_val

        if "learning_rate" in logs:
            entry["learning_rate"] = float(logs["learning_rate"])

        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def fail_on_finite_check(self, value: float) -> bool:
        return self.fail_on_non_finite and not math.isfinite(value)


def build_hf_metrics_callback(logger: MetricsJSONLLogger) -> Any:
    """Wrap ``MetricsJSONLLogger`` as a Hugging Face ``TrainerCallback`` (lazy import)."""
    from transformers import TrainerCallback

    class _DocuCodeTrainerCallback(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            del args, control, kwargs
            if logs:
                logger.record(step=int(state.global_step), epoch=state.epoch, logs=logs)

    return _DocuCodeTrainerCallback()
