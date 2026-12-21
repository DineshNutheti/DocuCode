"""Four-arm A/B evaluation harness (base 0-shot, base 2-shot, QLoRA raw, +1x retry)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docucode.eval.metrics import (
    compute_optional_nl_metrics,
    paired_bootstrap_ci,
    record_slices,
    summarize_arm_results,
)
from docucode.inference.generator import DocstringGenerator, GenerateFn
from docucode.prompts import build_messages, format_for_tokenizer
from docucode.schemas import DocstringStyle, FunctionRecord
from docucode.training.data_utils import load_jsonl_records
from docucode.validator.ast_validator import validate_docstring


def _pick_few_shot_exemplars(
    train_records: list[FunctionRecord],
    *,
    style: DocstringStyle,
    k: int = 2,
) -> list[FunctionRecord]:
    matching = [r for r in train_records if r.style == style and r.docstring]
    return matching[:k]


def _build_few_shot_prompt(
    record: FunctionRecord,
    exemplars: list[FunctionRecord],
    *,
    style: DocstringStyle,
) -> str:
    messages: list[dict[str, str]] = []
    for idx, ex in enumerate(exemplars):
        ex_msgs = build_messages(
            code=ex.source_without_docstring,
            style=style,
            docstring=ex.docstring or "",
            relevant_imports=ex.relevant_imports,
            class_context=ex.class_context,
        )
        if idx == 0:
            messages.extend(ex_msgs)
        else:
            messages.extend(ex_msgs[1:])
    target_msgs = build_messages(
        code=record.source_without_docstring,
        style=style,
        relevant_imports=record.relevant_imports,
        class_context=record.class_context,
    )
    if not messages:
        messages = target_msgs
    else:
        messages.append(target_msgs[1])
    return format_for_tokenizer(messages, tokenizer=None, add_generation_prompt=True)


def _score_prediction(record: FunctionRecord, docstring: str, *, style: DocstringStyle) -> dict[str, Any]:
    val = validate_docstring(record.contract, docstring, style=style)
    return {
        "qualname": record.contract.qualname,
        "repo": record.repo,
        "style": style,
        "slices": record_slices(record),
        "prediction": docstring,
        "reference": record.docstring or "",
        **val.model_dump(),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown tables ready for MODEL_CARD.md, README.md, and BLOG_POST.md."""
    lines = [
        "# DocuCode A/B Evaluation Report",
        "",
        f"- Test rows: `{report['test_rows']}` (repo-disjoint frozen split)",
        f"- Generated UTC: `{report['created_at_utc']}`",
        "- Note: **CodeBLEU** is intentionally excluded for natural-language docstrings (see ADR-002).",
        "",
        "| Arm | Exact Pass ↑ | Param Recall ↑ | Halluc. Rate ↓ | Return/Yield ↑ | Style ↑ | `sacrebleu` | `ROUGE-L` | `BERTScore` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name in ("base_0shot", "base_2shot", "qlora_raw", "qlora_retry1"):
        if arm_name not in report["arms"]:
            continue
        m = report["arms"][arm_name]["metrics"]
        sb = f"{m['sacrebleu']:.2f}" if m.get("sacrebleu") is not None else "n/a"
        rl = f"{m['rouge_l']:.4f}" if m.get("rouge_l") is not None else "n/a"
        bs = f"{m['bertscore_f1']:.4f}" if m.get("bertscore_f1") is not None else "n/a"
        lines.append(
            f"| `{arm_name}` | {m['exact_contract_pass_rate']:.4f} | {m['param_recall_macro']:.4f} | "
            f"{m['hallucinated_param_rate']:.4f} | {m['return_yield_accuracy']:.4f} | "
            f"{m['style_compliance_rate']:.4f} | {sb} | {rl} | {bs} |"
        )

    lines.extend(["", "## Paired Bootstrap Deltas (Exact Contract Pass Rate, 95% CI)", ""])
    for key, delta in report.get("deltas", {}).items():
        lines.append(
            f"- `{key}`: mean `{delta['mean_delta']:+.4f}` "
            f"(CI `[{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}]`, significant=`{delta['significant']}`)"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(
    *,
    test_path: Path,
    train_path: Path | None = None,
    output_dir: Path,
    base_model: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
    adapter_path: str | None = None,
    revision: str = "main",
    max_new_tokens: int = 384,
    max_samples: int | None = None,
    compute_nl_metrics: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 42,
    base_generate_fn: GenerateFn | None = None,
    adapter_generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Run the 4-arm A/B evaluation suite and emit JSON + Markdown reports."""
    test_records = load_jsonl_records(test_path)
    if max_samples is not None:
        test_records = test_records[:max_samples]
    train_records = load_jsonl_records(train_path) if train_path and train_path.exists() else []

    # Support single-model shared loading (disable_adapter for base arms) when real HF
    # inference runs without injected test callbacks, cutting Colab VRAM in half.
    single_model_mode = base_generate_fn is None and adapter_generate_fn is None and adapter_path is not None
    if single_model_mode:
        adapter_gen = DocstringGenerator(
            model_id=base_model,
            adapter_path=adapter_path,
            revision=revision,
        )
        adapter_gen._ensure_loaded()
        base_gen = adapter_gen
    else:
        base_gen = DocstringGenerator(
            model_id=base_model,
            adapter_path=None,
            revision=revision,
            generate_fn=base_generate_fn,
        )
        adapter_gen = DocstringGenerator(
            model_id=base_model,
            adapter_path=adapter_path,
            revision=revision,
            generate_fn=adapter_generate_fn,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "eval_items.jsonl"
    arm_items: dict[str, list[dict[str, Any]]] = {
        "base_0shot": [],
        "base_2shot": [],
        "qlora_raw": [],
        "qlora_retry1": [],
    }
    completed_ids: set[str] = set()
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            saved = json.loads(line)
            completed_ids.add(saved["record_id"])
            for arm_name in arm_items:
                arm_items[arm_name].append(saved[arm_name])

    for idx, rec in enumerate(test_records, start=1):
        if rec.record_id in completed_ids:
            continue
        style: DocstringStyle = rec.style if rec.style in ("google", "numpy") else "google"
        exemplars = _pick_few_shot_exemplars(train_records, style=style, k=2)

        if single_model_mode:
            with adapter_gen._model.disable_adapter():
                b0 = base_gen.generate_for_record(rec, style=style, max_new_tokens=max_new_tokens, retry_once=False)
                b2_prompt = _build_few_shot_prompt(rec, exemplars, style=style)
                b2_doc = base_gen._run_model(b2_prompt, max_new_tokens)
        else:
            b0 = base_gen.generate_for_record(rec, style=style, max_new_tokens=max_new_tokens, retry_once=False)
            b2_prompt = _build_few_shot_prompt(rec, exemplars, style=style)
            b2_doc = base_gen._run_model(b2_prompt, max_new_tokens)

        q_res = adapter_gen.generate_for_record(rec, style=style, max_new_tokens=max_new_tokens, retry_once=True)

        row_scores = {
            "base_0shot": _score_prediction(rec, b0.raw_docstring, style=style),
            "base_2shot": _score_prediction(rec, b2_doc, style=style),
            "qlora_raw": _score_prediction(rec, q_res.raw_docstring, style=style),
            "qlora_retry1": _score_prediction(rec, q_res.final_docstring, style=style),
        }
        for arm_name in arm_items:
            arm_items[arm_name].append(row_scores[arm_name])

        with checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"record_id": rec.record_id, **row_scores}) + "\n")

        print(
            f"[{idx:02d}/{len(test_records)}] {rec.contract.qualname[:28]:28s} | "
            f"b0={int(row_scores['base_0shot']['passed'])} "
            f"b2={int(row_scores['base_2shot']['passed'])} "
            f"raw={int(row_scores['qlora_raw']['passed'])} "
            f"r1={int(row_scores['qlora_retry1']['passed'])}",
            flush=True,
        )

    arms: dict[str, Any] = {}
    for arm_name, items in arm_items.items():
        nl = (
            compute_optional_nl_metrics(
                [x["prediction"] for x in items],
                [x["reference"] for x in items],
            )
            if compute_nl_metrics
            else None
        )
        arms[arm_name] = summarize_arm_results(items, nl_metrics=nl)

    def _pass_vec(arm_name: str) -> list[float]:
        return [1.0 if x["passed"] else 0.0 for x in arm_items[arm_name]]

    deltas = {
        "qlora_raw_vs_base_0shot": paired_bootstrap_ci(
            _pass_vec("qlora_raw"), _pass_vec("base_0shot"), n_resamples=n_bootstrap, seed=seed
        ),
        "qlora_raw_vs_base_2shot": paired_bootstrap_ci(
            _pass_vec("qlora_raw"), _pass_vec("base_2shot"), n_resamples=n_bootstrap, seed=seed
        ),
        "qlora_retry1_vs_qlora_raw": paired_bootstrap_ci(
            _pass_vec("qlora_retry1"), _pass_vec("qlora_raw"), n_resamples=n_bootstrap, seed=seed
        ),
    }

    report = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model,
        "adapter_path": adapter_path,
        "test_rows": len(test_records),
        "arms": arms,
        "deltas": deltas,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "eval_report.md").write_text(format_markdown_report(report), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 4-arm A/B evaluation for DocuCode.")
    parser.add_argument("--test", type=Path, required=True, help="Frozen test.jsonl path.")
    parser.add_argument("--train", type=Path, default=None, help="train.jsonl for 2-shot exemplars.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--adapter", type=str, required=True, help="Local path or HF Hub ID.")
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--output", type=Path, default=Path("runs/eval"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--no-nl-metrics", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_benchmark(
        test_path=args.test,
        train_path=args.train,
        output_dir=args.output,
        base_model=args.base_model,
        adapter_path=args.adapter,
        revision=args.revision,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        compute_nl_metrics=not args.no_nl_metrics,
        seed=args.seed,
    )
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
