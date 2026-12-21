"""Lazy HF+PEFT docstring generator with token-slice decoding and bounded retry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from docucode.data.ast_extractor import extract_functions_from_source
from docucode.prompts import build_messages, format_for_tokenizer
from docucode.schemas import DocstringStyle, FunctionRecord, ValidationResult
from docucode.validator.ast_validator import validate_docstring

GenerateFn = Callable[[str, int], str]


class GenerationResult(BaseModel):
    """Structured output for one docstring generation (raw + optional 1x retry)."""

    function_name: str
    qualname: str
    style: DocstringStyle
    raw_docstring: str
    final_docstring: str
    raw_validation: ValidationResult
    final_validation: ValidationResult
    retried: bool
    model_id: str
    adapter_path: str | None = None


def _select_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DocstringGenerator:
    """Generates and deterministically validates docstrings for Python functions.

    Heavy ML dependencies (``torch``, ``transformers``, ``peft``) are imported
    lazily so the module remains importable and unit-testable on CPU-only CI.
    """

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
        adapter_path: str | None = None,
        revision: str = "main",
        device: str = "auto",
        load_in_4bit: bool = True,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.revision = revision
        self.device = device
        self.load_in_4bit = load_in_4bit
        self._generate_fn = generate_fn
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._generate_fn is not None or self._model is not None:
            return

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        resolved_device = _select_device(self.device)
        use_4bit = self.load_in_4bit and resolved_device == "cuda"

        tokenizer_source = self.adapter_path or self.model_id
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "revision": self.revision,
            "device_map": "auto" if resolved_device == "cuda" else None,
            "trust_remote_code": False,
        }
        if use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            import transformers

            dtype_val = torch.float16 if resolved_device in ("cuda", "mps") else torch.float32
            major = int(transformers.__version__.split(".", 1)[0])
            if major >= 5:
                load_kwargs["dtype"] = dtype_val
            else:
                load_kwargs["torch_dtype"] = dtype_val

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        if self.adapter_path:
            model = PeftModel.from_pretrained(model, self.adapter_path, trust_remote_code=False)
        if resolved_device != "cuda":
            model = model.to(resolved_device)
        model.eval()

        self._model = model
        self._tokenizer = tokenizer
        self._resolved_device = resolved_device

    def _run_model(self, prompt: str, max_new_tokens: int) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(prompt, max_new_tokens).strip()

        import torch

        self._ensure_loaded()
        inputs = self._tokenizer([prompt], return_tensors="pt")
        target_device = self._resolved_device or "cpu"
        if target_device != "cuda" or hasattr(self._model, "device"):
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        generated_ids = outputs[0, input_len:]
        return str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()

    def generate_for_record(
        self,
        record: FunctionRecord,
        *,
        style: DocstringStyle = "google",
        max_new_tokens: int = 384,
        retry_once: bool = False,
        strict_none_return: bool = True,
        check_raises: bool = False,
    ) -> GenerationResult:
        """Generate and validate a docstring for an extracted ``FunctionRecord``."""
        prompt_msgs = build_messages(
            code=record.source_without_docstring,
            style=style,
            relevant_imports=record.relevant_imports,
            class_context=record.class_context,
        )
        prompt_text = format_for_tokenizer(
            prompt_msgs,
            tokenizer=self._tokenizer,
            add_generation_prompt=True,
        )
        raw_doc = self._run_model(prompt_text, max_new_tokens)
        raw_val = validate_docstring(
            record.contract,
            raw_doc,
            style=style,
            strict_none_return=strict_none_return,
            check_raises=check_raises,
        )

        final_doc = raw_doc
        final_val = raw_val
        retried = False

        if not raw_val.passed and retry_once:
            retry_msgs = build_messages(
                code=record.source_without_docstring,
                style=style,
                relevant_imports=record.relevant_imports,
                class_context=record.class_context,
                retry_feedback=raw_val.retry_feedback,
            )
            retry_text = format_for_tokenizer(
                retry_msgs,
                tokenizer=self._tokenizer,
                add_generation_prompt=True,
            )
            final_doc = self._run_model(retry_text, max_new_tokens)
            final_val = validate_docstring(
                record.contract,
                final_doc,
                style=style,
                strict_none_return=strict_none_return,
                check_raises=check_raises,
            )
            retried = True

        return GenerationResult(
            function_name=record.contract.name,
            qualname=record.contract.qualname,
            style=style,
            raw_docstring=raw_doc,
            final_docstring=final_doc,
            raw_validation=raw_val,
            final_validation=final_val,
            retried=retried,
            model_id=self.model_id,
            adapter_path=self.adapter_path,
        )

    def generate_for_source(
        self,
        source: str,
        *,
        function_name: str | None = None,
        style: DocstringStyle = "google",
        max_new_tokens: int = 384,
        retry_once: bool = False,
        strict_none_return: bool = True,
        check_raises: bool = False,
    ) -> GenerationResult:
        """Parse Python source, select target function, generate and validate docstring."""
        records, had_error = extract_functions_from_source(
            source,
            repo="<cli>",
            file_path="<cli>.py",
        )
        if had_error:
            raise ValueError("Failed to parse Python source with stdlib ast.")
        if not records:
            raise ValueError("No Python function or method found in source.")

        selected = records[0]
        if function_name is not None:
            matches = [
                r
                for r in records
                if r.contract.name == function_name or r.contract.qualname == function_name
            ]
            if not matches:
                raise ValueError(f"Function {function_name!r} not found.")
            selected = matches[0]

        return self.generate_for_record(
            selected,
            style=style,
            max_new_tokens=max_new_tokens,
            retry_once=retry_once,
            strict_none_return=strict_none_return,
            check_raises=check_raises,
        )
