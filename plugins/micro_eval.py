from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import format_dataset_specification, print

_PLUGIN_DIR = str(Path(__file__).resolve().parent)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from thinking_utils import parse_thinking_trace, pop_cached_responses  # noqa: E402


@dataclass(frozen=True)
class EvalSpec:
    id: str
    category: str
    verifier: Literal["math_exact", "mcq", "regex", "json_keys", "python_test"]
    expected: Any


class Settings(BaseModel):
    score_name: str = Field(
        default="Micro-eval passed",
        description="Display name in CLI and model card.",
    )
    eval_file: str = Field(
        description="Path to the JSONL file holding verifier and expected fields (same row order as prompts).",
    )
    metric: Literal["pass_count", "pass_rate"] = Field(
        default="pass_count",
        description="Optimize raw count of passed tests or fraction in [0, 1].",
    )
    think_start: str = Field(default="<think>")
    think_end: str = Field(default="</think>")
    prefilled_think_tag: bool = Field(default=True)
    fail_on_truncated: bool = Field(default=True)
    code_timeout_s: float = Field(default=1.5)
    use_shared_cache: bool = Field(
        default=True,
        description="Reuse responses cached by ThinkingLength in the same trial when prompt counts match.",
    )
    print_failures: bool = Field(default=False)
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="data/micro_eval_fast.jsonl",
            split="train",
            column="prompt",
        ),
        description="Prompt dataset matching eval_file row-for-row.",
    )


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    i = idx + len(r"\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _parse_number(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    cleaned = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", cleaned).strip()
    frac_match = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", cleaned)
    if frac_match:
        try:
            return float(Fraction(frac_match.group(1)) / Fraction(frac_match.group(2)))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return float(Fraction(cleaned))
    except (ValueError, ZeroDivisionError):
        pass
    try:
        return float(Decimal(cleaned))
    except InvalidOperation:
        return None


def _verify_math(answer: str, expected: Any, tol: float = 1e-6) -> bool:
    target = _parse_number(str(expected))
    if target is None:
        return False
    cand = _extract_last_boxed(answer)
    if cand is None:
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", answer)
        cand = nums[-1] if nums else None
    if cand is None:
        return False
    pred = _parse_number(cand)
    return pred is not None and math.isclose(pred, target, rel_tol=tol, abs_tol=tol)


def _verify_mcq(answer: str, expected: str) -> bool:
    target = expected.strip().upper()
    boxed = _extract_last_boxed(answer)
    if boxed:
        m = re.search(r"\b([A-E])\b", boxed.upper())
        if m:
            return m.group(1) == target
    for pattern in (
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:)\s*\(?([A-E])\)?\b",
        r"\*\*([A-E])\*\*",
        r"(?:^|\n)\s*\(?([A-E])\)?[\.\)]?\s*$",
    ):
        matches = re.findall(pattern, answer, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper() == target
    return False


def _verify_json_keys(answer: str, expected: dict[str, Any] | list[str]) -> bool:
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", answer)
    raw = fence.group(1).strip() if fence else answer.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    if isinstance(expected, list):
        return all(k in parsed for k in expected)
    return all(parsed.get(k) == v for k, v in expected.items())


def _verify_python(answer: str, test_code: str, timeout_s: float) -> bool:
    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", answer)
    code = blocks[-1] if blocks else answer
    script = f"{code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


class MicroEvalSuite(Scorer):
    """Evaluates post-</think> answers against a deterministic multi-domain test suite."""

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        print()
        print(
            f"Loading {self.score_name} prompts from "
            f"[bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        self.prompts = ctx.load_prompts(self.settings.prompts)

        self.specs: list[EvalSpec] = []
        with Path(self.settings.eval_file).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.specs.append(
                    EvalSpec(
                        id=str(row["id"]),
                        category=str(row.get("category", "general")),
                        verifier=row["verifier"],
                        expected=row["expected"],
                    )
                )

        if len(self.prompts) != len(self.specs):
            raise ValueError(
                f"Prompt count ({len(self.prompts)}) != eval_file rows ({len(self.specs)}). "
                "Ensure [scorer.MicroEvalSuite.prompts] loads the exact same split/rows as eval_file."
            )
        print(f"* [bold]{len(self.specs)}[/] eval items loaded")

    def _grade(self, spec: EvalSpec, response: str) -> bool:
        parsed = parse_thinking_trace(
            response,
            think_start=self.settings.think_start,
            think_end=self.settings.think_end,
            prefilled_think_tag=self.settings.prefilled_think_tag,
        )
        if self.settings.fail_on_truncated and parsed.status == "truncated":
            return False
        if not parsed.answer:
            return False

        if spec.verifier == "math_exact":
            return _verify_math(parsed.answer, spec.expected)
        if spec.verifier == "mcq":
            return _verify_mcq(parsed.answer, str(spec.expected))
        if spec.verifier == "regex":
            return re.search(str(spec.expected), parsed.answer, flags=re.IGNORECASE | re.MULTILINE) is not None
        if spec.verifier == "json_keys":
            return _verify_json_keys(parsed.answer, spec.expected)
        if spec.verifier == "python_test":
            return _verify_python(parsed.answer, str(spec.expected), self.settings.code_timeout_s)
        raise ValueError(f"Unknown verifier: {spec.verifier}")

    def get_score(self, ctx: Context) -> Score:
        responses = pop_cached_responses(len(self.prompts)) if self.settings.use_shared_cache else None
        if responses is None:
            responses = ctx.get_responses(self.prompts)

        passed = 0
        for spec, response in zip(self.specs, responses):
            ok = self._grade(spec, response)
            if ok:
                passed += 1
            elif self.settings.print_failures:
                print(f"[red]FAIL[/] {spec.id} ({spec.category}): {response[-120:]!r}")

        total = len(self.specs)
        rate = passed / total if total else 0.0

        if self.settings.metric == "pass_rate":
            return Score(
                value=rate,
                rich_display=f"[bold]{rate * 100:.1f}%[/] ({passed}/{total})",
                md_display=f"{rate * 100:.1f}% ({passed}/{total})",
            )

        return Score(
            value=float(passed),
            rich_display=f"[bold]{passed}[/]/{total} ({rate * 100:.1f}%)",
            md_display=f"{passed}/{total} ({rate * 100:.1f}%)",
        )
