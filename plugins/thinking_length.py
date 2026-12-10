from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean, median
from typing import Literal

from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import format_dataset_specification, print

_PLUGIN_DIR = str(Path(__file__).resolve().parent)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from thinking_utils import parse_thinking_trace, set_cached_responses  # noqa: E402


class Settings(BaseModel):
    score_name: str = Field(
        default="Thinking length",
        description="Display name in CLI and model card.",
    )
    unit: Literal["tokens", "chars"] = Field(
        default="tokens",
        description="Measure thinking trace in exact tokenizer tokens or characters.",
    )
    aggregation: Literal["mean", "median"] = Field(
        default="mean",
        description="How to aggregate thinking lengths across evaluation prompts.",
    )
    think_start: str = Field(default="<think>")
    think_end: str = Field(default="</think>")
    prefilled_think_tag: bool = Field(
        default=True,
        description="True when the model chat template appends <think> to the prompt.",
    )
    truncation_penalty_multiplier: float = Field(
        default=1.5,
        description="Multiplier over max_response_length applied to unclosed traces.",
    )
    missing_think_penalty: float | None = Field(
        default=None,
        description=(
            "Optional fixed penalty if prefilled_think_tag=False and <think> is omitted. "
            "Set to 0.0 to allow direct zero-thought answers."
        ),
    )
    share_responses_cache: bool = Field(
        default=True,
        description="Cache generated responses so a subsequent MicroEvalSuite skips re-decoding.",
    )
    print_responses: bool = Field(default=False)
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="data/micro_eval_fast.jsonl",
            split="train",
            column="prompt",
        ),
        description="Prompts used to measure thinking trace length.",
    )


class ThinkingLength(Scorer):
    """Measures thinking trace length inside <think>...</think> (lower is better)."""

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
        print(f"* [bold]{len(self.prompts)}[/] prompts loaded")

    def _measure(self, text: str, tokenizer) -> float:
        if self.settings.unit == "tokens" and tokenizer is not None:
            return float(len(tokenizer.encode(text, add_special_tokens=False)))
        return float(len(text))

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses(self.prompts)
        if self.settings.share_responses_cache:
            set_cached_responses(len(self.prompts), responses)

        model = ctx.get_model()
        tokenizer = getattr(model, "tokenizer", None)

        max_len = float(self.heretic_settings.max_response_length)
        trunc_penalty = (
            max_len * self.settings.truncation_penalty_multiplier
            if self.settings.unit == "tokens"
            else max_len * 4.0 * self.settings.truncation_penalty_multiplier
        )

        lengths: list[float] = []
        truncated = 0
        empty_answers = 0

        for idx, response in enumerate(responses):
            parsed = parse_thinking_trace(
                response,
                think_start=self.settings.think_start,
                think_end=self.settings.think_end,
                prefilled_think_tag=self.settings.prefilled_think_tag,
            )

            if parsed.status == "ok":
                if not parsed.answer:
                    empty_answers += 1
                    length = trunc_penalty
                else:
                    length = self._measure(parsed.thinking, tokenizer)
            elif parsed.status == "truncated":
                truncated += 1
                length = trunc_penalty
            else:
                if self.settings.missing_think_penalty is not None:
                    length = self.settings.missing_think_penalty
                else:
                    length = self._measure(parsed.answer, tokenizer)

            lengths.append(length)

            if self.settings.print_responses:
                print(
                    f"[dim]#{idx}[/] status={parsed.status} "
                    f"think_len={length:.0f} answer={parsed.answer[:80]!r}"
                )

        agg = median(lengths) if self.settings.aggregation == "median" else mean(lengths)
        unit_label = "tok" if self.settings.unit == "tokens" else "ch"
        suffix = f" ({truncated}/{len(responses)} trunc)" if truncated else ""

        return Score(
            value=float(agg),
            rich_display=f"[bold]{agg:.1f}[/] {unit_label}[dim]{suffix}[/]",
            md_display=f"{agg:.1f} {unit_label}{suffix}",
        )
