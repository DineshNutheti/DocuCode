"""Shared Pydantic v2 schemas for DocuCode data, validation, and training."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DocstringStyle = Literal["google", "numpy"]
SplitName = Literal["train", "val", "test"]
ParamKind = Literal[
    "POSITIONAL_ONLY",
    "POSITIONAL_OR_KEYWORD",
    "VAR_POSITIONAL",
    "KEYWORD_ONLY",
    "VAR_KEYWORD",
]

NO_RETURN_ANNOTATIONS = frozenset({"None", "typing.None", "NoReturn", "typing.NoReturn"})


class ParamSpec(BaseModel):
    """Canonical representation of a single Python function parameter."""

    name: str
    kind: ParamKind
    annotation: str | None = None
    default: str | None = None
    is_implicit_self_or_cls: bool = False


class FunctionContract(BaseModel):
    """Deterministic AST contract extracted from a Python function or method."""

    name: str
    qualname: str
    enclosing_classes: list[str] = Field(default_factory=list)
    is_async: bool = False
    is_method: bool = False
    decorators: list[str] = Field(default_factory=list)
    is_staticmethod: bool = False
    is_classmethod: bool = False
    is_property: bool = False
    params: list[ParamSpec] = Field(default_factory=list)
    return_annotation: str | None = None
    has_value_return: bool = False
    has_explicit_none_return: bool = False
    has_yield: bool = False
    raised_exceptions: list[str] = Field(default_factory=list)

    @property
    def documented_params(self) -> list[ParamSpec]:
        """Parameters that must appear in the function's docstring."""
        return [p for p in self.params if not p.is_implicit_self_or_cls]

    @property
    def expects_return_section(self) -> bool:
        """Whether the function requires a ``Returns:`` section (non-generator)."""
        if self.has_yield:
            return False
        if self.return_annotation in NO_RETURN_ANNOTATIONS:
            return False
        if self.return_annotation is not None:
            return True
        return self.has_value_return


class FunctionRecord(BaseModel):
    """One extracted function sample ready for filtering, dedup, and splitting."""

    record_id: str
    repo: str
    license: str = "UNKNOWN"
    file_path: str
    imports: list[str] = Field(default_factory=list)
    relevant_imports: list[str] = Field(default_factory=list)
    class_context: str | None = None
    contract: FunctionContract
    source_without_docstring: str
    docstring: str | None = None
    style: Literal["google", "numpy", "unknown"] = "unknown"
    normalized_ast_hash: str
    split: SplitName | None = None


class SplitStats(BaseModel):
    """Per-split summary statistics recorded in dataset_manifest.json."""

    repos: int
    rows: int
    style_counts: dict[str, int] = Field(default_factory=dict)
    file_sha256: str


class DatasetManifest(BaseModel):
    """Provenance and leakage-audit manifest emitted by dataset_builder."""

    schema_version: str = "1.0"
    seed: int
    source_description: str
    created_at_utc: str
    total_files_seen: int
    syntax_error_files: int
    total_functions_extracted: int
    filter_drop_counts: dict[str, int] = Field(default_factory=dict)
    exact_duplicates_dropped: int
    near_duplicates_dropped: int
    splits: dict[str, SplitStats] = Field(default_factory=dict)
    repo_overlap_count: int = 0
    exact_hash_overlap_count: int = 0


class ValidationResult(BaseModel):
    """Structured output of deterministic AST docstring validation."""

    passed: bool
    missing_params: list[str] = Field(default_factory=list)
    hallucinated_params: list[str] = Field(default_factory=list)
    param_recall: float
    param_precision: float
    return_contract_ok: bool
    return_issue: str | None = None
    yield_contract_ok: bool
    missing_raises: list[str] = Field(default_factory=list)
    style_valid: bool
    hygiene_issues: list[str] = Field(default_factory=list)
    retry_feedback: str = ""


class ModelConfig(BaseModel):
    name_or_path: str
    revision: str = "main"
    trust_remote_code: bool = False
    attn_implementation: str = "sdpa"


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16", "float32"] = "float16"


class LoraConfigSchema(BaseModel):
    r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class TrainingHyperparams(BaseModel):
    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1.5e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 0.3
    optim: str = "paged_adamw_8bit"
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    group_by_length: bool = True
    packing: bool = False
    max_seq_length: int = 2048
    eval_strategy: str = "steps"
    eval_steps: int = 50
    save_strategy: str = "steps"
    save_steps: int = 50
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    logging_steps: int = 10
    seed: int = 42
    data_seed: int = 42
    report_to: str = "none"
    max_steps: int = -1


class DataPathsConfig(BaseModel):
    train_path: str
    val_path: str
    manifest_path: str | None = None


class OutputPathsConfig(BaseModel):
    adapter_dir: str
    runs_dir: str


class TrainConfig(BaseModel):
    """Top-level Pydantic schema validating training YAML configs."""

    model: ModelConfig
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    lora: LoraConfigSchema = Field(default_factory=LoraConfigSchema)
    training: TrainingHyperparams = Field(default_factory=TrainingHyperparams)
    data: DataPathsConfig
    output: OutputPathsConfig
    extra: dict[str, Any] = Field(default_factory=dict)
