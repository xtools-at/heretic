# Heretic Short-Thinking Compression Kit

Drop-in scorer plugins, multi-domain micro-evaluation datasets, Heretic v2 TOML configurations, and a post-run held-out validation script for shortening `<think>...</think>` traces without sacrificing accuracy.

## Contents

```text
.
├── config.short_thinking.fast.toml   # Recommended fast run (60 trials, 32-item single batch, 128 ARA prompts)
├── config.short_thinking.full.toml   # Thorough run (120 trials, 40 items, 256 ARA prompts, ARC-Easy + KL monitor)
├── eval_pareto.py                    # Held-out benchmark script (GSM8K + ARC-Easy + unseen micro-eval items)
├── data/
│   ├── micro_eval.jsonl              # Full 40-item balanced suite (10 math, 10 code, 10 science, 5 logic, 5 JSON)
│   └── micro_eval_fast.jsonl         # Fast 32-item balanced subset (8 math, 8 code, 8 science, 4 logic, 4 JSON)
└── plugins/
    ├── thinking_utils.py             # <think>...</think> parser + shared single-pass trial response cache
    ├── thinking_length.py            # ThinkingLength scorer (minimize thinking tokens/chars, penalizes truncation)
    └── micro_eval.py                 # MicroEvalSuite scorer (maximize passed tests on post-</think> answers)
```

## Quick Start

1. Extract all files into the root of your `heretic` checkout (or working directory where `heretic` is installed).
2. Run the fast configuration first:

```bash
HERETIC_CONFIG_FILE=config.short_thinking.fast.toml heretic Qwen/Qwen3-8B
```

3. Check the **Trial 0 baseline** output:
   - If `>4/32` responses truncate, bump `max_response_length` from `768` to `1024`.
   - If `batch_size = 32` OOMs on 24GB VRAM, lower `batch_size = 16`.
   - If your model emits `<think>` itself instead of prefilling it in the chat template, set `prefilled_think_tag = false` in both scorer sections.
4. Save your top 2–3 Pareto checkpoints from Heretic, then validate them on held-out sets:

```bash
python3 eval_pareto.py \
  --baseline Qwen/Qwen3-8B \
  --checkpoints ./out/pareto_1 ./out/pareto_2 ./out/pareto_3 \
  --batch-size 32 \
  --max-new-tokens 1024 \
  --output-json eval_results.json
```
