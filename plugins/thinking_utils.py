from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ParseStatus = Literal["ok", "truncated", "no_think_block"]

_TRIAL_RESPONSE_CACHE: dict[int, list[str]] = {}


def set_cached_responses(prompt_count: int, responses: list[str]) -> None:
    """Store generated responses for the current trial so downstream scorers skip re-decoding."""
    _TRIAL_RESPONSE_CACHE[prompt_count] = list(responses)


def pop_cached_responses(prompt_count: int) -> list[str] | None:
    """Retrieve and clear cached responses for the current trial."""
    return _TRIAL_RESPONSE_CACHE.pop(prompt_count, None)


@dataclass(frozen=True)
class ParsedTrace:
    thinking: str
    answer: str
    status: ParseStatus


def parse_thinking_trace(
    text: str,
    think_start: str = "<think>",
    think_end: str = "</think>",
    prefilled_think_tag: bool = True,
) -> ParsedTrace:
    """Split a model completion into its thinking trace and final answer.

    Handles explicit `<think>...</think>` blocks, chat templates that prefill
    `<think>` at the end of the prompt (e.g., Qwen3, DeepSeek-R1-Distill),
    unclosed runaway traces (`truncated`), and missing blocks (`no_think_block`).
    """
    start_idx = text.find(think_start)
    end_idx = text.find(think_end)

    # Explicit <think> ... </think>
    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        return ParsedTrace(
            thinking=text[start_idx + len(think_start) : end_idx],
            answer=text[end_idx + len(think_end) :].strip(),
            status="ok",
        )

    # Chat template prefilled <think> at end of prompt; completion opens inside CoT
    if prefilled_think_tag and start_idx == -1 and end_idx != -1:
        return ParsedTrace(
            thinking=text[:end_idx],
            answer=text[end_idx + len(think_end) :].strip(),
            status="ok",
        )

    # Started thinking (explicitly or via prefill) but never emitted </think>
    if start_idx != -1:
        return ParsedTrace(
            thinking=text[start_idx + len(think_start) :],
            answer="",
            status="truncated",
        )

    if prefilled_think_tag:
        return ParsedTrace(thinking=text, answer="", status="truncated")

    # No thinking delimiters emitted at all
    return ParsedTrace(thinking="", answer=text.strip(), status="no_think_block")
