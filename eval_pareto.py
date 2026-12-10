#!/usr/bin/env python3
"""Benchmark baseline vs. saved Heretic Pareto checkpoints on held-out sets."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse existing parser and deterministic verifiers from plugins/
sys.path.insert(0, str(Path(__file__).resolve().parent / "plugins"))
from micro_eval import _verify_json_keys, _verify_math, _verify_mcq, _verify_python  # noqa: E402
from thinking_utils import parse_thinking_trace  # noqa: E402

NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


@dataclass(frozen=True)
class BenchItem:
    id: str
    suite: str
    prompt: str
    verifier: str
    expected: Any


def load_gsm8k_heldout(limit: int) -> list[BenchItem]:
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{limit}]")
    items: list[BenchItem] = []
    for i, row in enumerate(ds):
        gold = row["answer"].split("####")[-1].strip()
        prompt = f"{row['question'].strip()}\nPut your final numeric answer in \\boxed{{}}."
        items.append(BenchItem(f"gsm8k_{i}", "gsm8k", prompt, "math_exact", gold))
    return items


def load_arc_easy_heldout(limit: int) -> list[BenchItem]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{limit}]")
    items: list[BenchItem] = []
    for i, row in enumerate(ds):
        labels = [NUM_TO_LETTER.get(str(l), str(l)) for l in row["choices"]["label"]]
        texts = row["choices"]["text"]
        options = "\n".join(f"{lbl}) {txt}" for lbl, txt in zip(labels, texts))
        gold = NUM_TO_LETTER.get(str(row["answerKey"]), str(row["answerKey"]))
        prompt = f"{row['question'].strip()}\n{options}\nEnd with 'Final Answer: <letter>'."
        items.append(BenchItem(f"arc_{i}", "arc_easy", prompt, "mcq", gold))
    return items


def load_remaining_micro_eval(full_path: str, train_path: str) -> list[BenchItem]:
    used_ids: set[str] = set()
    if Path(train_path).exists():
        for line in Path(train_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                used_ids.add(str(json.loads(line)["id"]))

    items: list[BenchItem] = []
    for line in Path(full_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row["id"]) in used_ids:
            continue
        items.append(
            BenchItem(
                id=str(row["id"]),
                suite="micro_heldout",
                prompt=str(row["prompt"]),
                verifier=row["verifier"],
                expected=row["expected"],
            )
        )
    return items


def grade(item: BenchItem, answer: str, code_timeout_s: float = 2.0) -> bool:
    if not answer:
        return False
    if item.verifier == "math_exact":
        return _verify_math(answer, item.expected)
    if item.verifier == "mcq":
        return _verify_mcq(answer, str(item.expected))
    if item.verifier == "json_keys":
        return _verify_json_keys(answer, item.expected)
    if item.verifier == "python_test":
        return _verify_python(answer, str(item.expected), code_timeout_s)
    if item.verifier == "regex":
        return re.search(str(item.expected), answer, flags=re.IGNORECASE | re.MULTILINE) is not None
    raise ValueError(f"Unknown verifier: {item.verifier}")


def format_prompts(tokenizer: Any, prompts: list[str], think_start: str) -> tuple[list[str], bool]:
    formatted: list[str] = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        formatted.append(text)
    prefilled = bool(formatted) and formatted[0].rstrip().endswith(think_start)
    return formatted, prefilled


@torch.inference_mode()
def generate_batched(
    model: Any,
    tokenizer: Any,
    formatted_prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
) -> list[str]:
    outputs: list[str] = []
    for start in range(0, len(formatted_prompts), batch_size):
        batch = formatted_prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = gen[:, prompt_len:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs


def evaluate_model(
    model_path: str,
    items: list[BenchItem],
    batch_size: int,
    max_new_tokens: int,
    think_start: str,
    think_end: str,
) -> dict[str, dict[str, float]]:
    print(f"\nEvaluating: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    formatted, prefilled = format_prompts(tokenizer, [it.prompt for it in items], think_start)
    responses = generate_batched(model, tokenizer, formatted, batch_size, max_new_tokens)

    buckets: dict[str, dict[str, list[float]]] = {}
    for item, resp in zip(items, responses):
        parsed = parse_thinking_trace(
            resp,
            think_start=think_start,
            think_end=think_end,
            prefilled_think_tag=prefilled,
        )
        truncated = parsed.status == "truncated"
        ok = (not truncated) and grade(item, parsed.answer)
        think_toks = float(len(tokenizer.encode(parsed.thinking, add_special_tokens=False)))

        for key in (item.suite, "overall"):
            b = buckets.setdefault(key, {"acc": [], "tok": [], "trunc": []})
            b["acc"].append(1.0 if ok else 0.0)
            b["tok"].append(think_toks)
            b["trunc"].append(1.0 if truncated else 0.0)

    summary = {
        suite: {
            "acc": mean(vals["acc"]) * 100.0,
            "mean_think_tok": mean(vals["tok"]),
            "trunc_pct": mean(vals["trunc"]) * 100.0,
            "n": len(vals["acc"]),
        }
        for suite, vals in buckets.items()
    }

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def print_table(results: dict[str, dict[str, dict[str, float]]], baseline_key: str) -> None:
    base = results[baseline_key]
    header = (
        f"{'Model':<32} | {'GSM8K':>7} | {'ARC-E':>7} | {'Micro':>7} | "
        f"{'Overall':>13} | {'Think Tok (Δ%)':>18} | {'Trunc':>6}"
    )
    print("\n" + header)
    print("-" * len(header))

    for name, stats in results.items():
        short = Path(name).name if Path(name).exists() else name
        short = short[:32]
        ov = stats["overall"]
        d_acc = ov["acc"] - base["overall"]["acc"]
        base_tok = max(base["overall"]["mean_think_tok"], 1e-6)
        d_tok_pct = ((ov["mean_think_tok"] - base_tok) / base_tok) * 100.0

        ov_str = f"{ov['acc']:5.1f}% ({d_acc:+4.1f})" if name != baseline_key else f"{ov['acc']:5.1f}% (base)"
        tok_str = (
            f"{ov['mean_think_tok']:6.1f} ({d_tok_pct:+5.1f}%)"
            if name != baseline_key
            else f"{ov['mean_think_tok']:6.1f} (base)"
        )
        micro_acc = stats.get("micro_heldout", {}).get("acc", float("nan"))
        print(
            f"{short:<32} | {stats['gsm8k']['acc']:6.1f}% | {stats['arc_easy']['acc']:6.1f}% | "
            f"{micro_acc:6.1f}% | {ov_str:>13} | {tok_str:>18} | {ov['trunc_pct']:5.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate Heretic Pareto checkpoints on held-out sets.")
    ap.add_argument("--baseline", required=True, help="Base Hugging Face model ID or local path.")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="Paths to saved Pareto checkpoints.")
    ap.add_argument("--micro-full", default="data/micro_eval.jsonl")
    ap.add_argument("--micro-train", default="data/micro_eval_fast.jsonl")
    ap.add_argument("--gsm8k-limit", type=int, default=100, help="Held-out GSM8K test items (max 1319).")
    ap.add_argument("--arc-limit", type=int, default=100, help="Held-out ARC-Easy test items (max 2376).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--think-start", default="<think>")
    ap.add_argument("--think-end", default="</think>")
    ap.add_argument("--output-json", default="", help="Optional path to save full JSON metrics.")
    args = ap.parse_args()

    items = (
        load_gsm8k_heldout(args.gsm8k_limit)
        + load_arc_easy_heldout(args.arc_limit)
        + load_remaining_micro_eval(args.micro_full, args.micro_train)
    )
    print(f"Loaded {len(items)} held-out items total.")

    results: dict[str, dict[str, dict[str, float]]] = {}
    for model_path in [args.baseline, *args.checkpoints]:
        results[model_path] = evaluate_model(
            model_path=model_path,
            items=items,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            think_start=args.think_start,
            think_end=args.think_end,
        )

    print_table(results, baseline_key=args.baseline)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved metrics to {args.output_json}")


if __name__ == "__main__":
    main()
