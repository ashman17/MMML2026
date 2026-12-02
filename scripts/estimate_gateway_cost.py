"""Estimate API cost for CMU AI gateway experiments.

Usage:
    conda run -n 11777-project python MMML2026/scripts/estimate_gateway_cost.py \
        --model gpt-5-mini --requests 1000 --avg-input 800 --avg-output 50

    # With team size to see combined ceiling:
    conda run -n 11777-project python MMML2026/scripts/estimate_gateway_cost.py \
        --model us.anthropic.claude-sonnet-4-6 --requests 1000 \
        --avg-input 2000 --avg-output 200 --team-size 4

Pricing rates are per million tokens.  Update from the model hub as needed:
    https://ai-gateway.andrew.cmu.edu/ui/model-hub-table
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

BUDGET_PER_STUDENT = 100.0


@dataclass
class ModelPricing:
    name: str
    input_cost_per_million: float
    output_cost_per_million: float
    notes: str = ""


# Pricing table for gateway models likely used in this project.
# Rates are approximate; verify against the model hub before large runs.
GATEWAY_MODELS: dict[str, ModelPricing] = {
    # --- Azure GPT ---
    "gpt-5-nano": ModelPricing("gpt-5-nano", 1.10, 4.40),
    "gpt-5-mini": ModelPricing("gpt-5-mini", 1.10, 4.40),
    "gpt-5": ModelPricing("gpt-5", 2.50, 10.00),
    "gpt-5.4-mini": ModelPricing("gpt-5.4-mini", 0.40, 1.60),
    "gpt-5.4": ModelPricing("gpt-5.4", 2.00, 8.00),
    "gpt-5.4-pro": ModelPricing("gpt-5.4-pro", 6.00, 24.00, notes="responses mode only"),
    "gpt-5.5": ModelPricing("gpt-5.5", 2.50, 10.00),
    "gpt-4o": ModelPricing("gpt-4o", 2.50, 10.00),
    "gpt-4.1-mini": ModelPricing("gpt-4.1-mini", 0.40, 1.60),
    # --- Gemini ---
    "gemini/gemini-2.5-flash-lite": ModelPricing("gemini/gemini-2.5-flash-lite", 0.10, 0.40),
    "gemini/gemini-2.5-flash": ModelPricing("gemini/gemini-2.5-flash", 0.30, 2.50),
    "gemini/gemini-2.5-pro": ModelPricing("gemini/gemini-2.5-pro", 1.25, 10.00),
    "gemini/gemini-3.5-flash": ModelPricing("gemini/gemini-3.5-flash", 0.30, 2.50),
    "gemini/gemini-3.8-flash": ModelPricing("gemini/gemini-3.8-flash", 0.30, 2.50),
    # --- Bedrock Anthropic ---
    "us.anthropic.claude-sonnet-4-6": ModelPricing("us.anthropic.claude-sonnet-4-6", 3.00, 15.00),
    "us.anthropic.claude-opus-4-6-v1": ModelPricing("us.anthropic.claude-opus-4-6-v1", 15.00, 75.00),
    "us.anthropic.claude-opus-5": ModelPricing("us.anthropic.claude-opus-5", 15.00, 75.00),
    "us.anthropic.claude-opus-5-5": ModelPricing("us.anthropic.claude-opus-5-5", 15.00, 75.00),
    # --- Bedrock Meta / Kimi ---
    "us.meta.llama3-1-8b-instruct-v1:0": ModelPricing("us.meta.llama3-1-8b-instruct-v1:0", 0.30, 0.60),
    "us.moonshotai.kimi-k3": ModelPricing("us.moonshotai.kimi-k3", 1.00, 3.00),
}


def estimate_cost(
    model: ModelPricing,
    input_tokens: int,
    output_tokens: int,
) -> dict:
    input_cost = (input_tokens / 1_000_000) * model.input_cost_per_million
    output_cost = (output_tokens / 1_000_000) * model.output_cost_per_million
    return {
        "model": model.name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost": round(input_cost, 4),
        "output_cost": round(output_cost, 4),
        "total_cost": round(input_cost + output_cost, 4),
    }


def estimate_batch_cost(
    model: ModelPricing,
    requests: int,
    avg_input_tokens: int,
    avg_output_tokens: int,
) -> dict:
    return estimate_cost(
        model,
        requests * avg_input_tokens,
        requests * avg_output_tokens,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate CMU AI gateway API cost.")
    parser.add_argument(
        "--model", required=True,
        help="Model name (use 'list' to show available models)",
    )
    parser.add_argument("--requests", type=int, default=1000, help="Number of API calls")
    parser.add_argument("--avg-input", type=int, default=800, help="Average input tokens per call")
    parser.add_argument("--avg-output", type=int, default=100, help="Average output tokens per call")
    parser.add_argument(
        "--team-size", type=int, default=1,
        help="Team size — multiplies the per-student $100 ceiling",
    )
    args = parser.parse_args()

    if args.model == "list":
        print("\nAvailable models in pricing table:\n")
        for name, m in GATEWAY_MODELS.items():
            note = f"  [{m.notes}]" if m.notes else ""
            print(f"  {name:<50} in=${m.input_cost_per_million}/M  out=${m.output_cost_per_million}/M{note}")
        return

    if args.model not in GATEWAY_MODELS:
        closest = [k for k in GATEWAY_MODELS if args.model.lower() in k.lower()]
        suggestion = f"\n  Did you mean: {', '.join(closest)}" if closest else ""
        parser.error(
            f"Model '{args.model}' not in pricing table. "
            f"Use --model list to see all.{suggestion}"
        )

    result = estimate_batch_cost(
        GATEWAY_MODELS[args.model],
        args.requests,
        args.avg_input,
        args.avg_output,
    )

    budget = BUDGET_PER_STUDENT * args.team_size
    fits = result["total_cost"] <= budget
    pct = result["total_cost"] / budget * 100

    print("\nCost Estimate")
    print("=" * 50)
    print(f"  Model           : {result['model']}")
    print(f"  Requests        : {args.requests:,}")
    print(f"  Avg input tok   : {args.avg_input:,}")
    print(f"  Avg output tok  : {args.avg_output:,}")
    print(f"  Total input tok : {result['input_tokens']:,}")
    print(f"  Total output tok: {result['output_tokens']:,}")
    print(f"  Input cost      : ${result['input_cost']:.4f}")
    print(f"  Output cost     : ${result['output_cost']:.4f}")
    print(f"  Total cost      : ${result['total_cost']:.4f}")
    print(f"  Team budget     : ${budget:.2f}  ({args.team_size} student(s) × $100)")
    print(f"  Budget usage    : {pct:.1f}%")
    print(f"  Fits budget?    : {'YES' if fits else 'NO — reduce scope or use a cheaper model'}")
    print()

    if not fits:
        cheaper = [
            (n, m) for n, m in GATEWAY_MODELS.items()
            if estimate_batch_cost(m, args.requests, args.avg_input, args.avg_output)["total_cost"] <= budget
        ]
        if cheaper:
            cheapest = sorted(cheaper, key=lambda x: x[1].input_cost_per_million)[:3]
            print("  Cheaper alternatives that fit the budget:")
            for name, m in cheapest:
                c = estimate_batch_cost(m, args.requests, args.avg_input, args.avg_output)
                print(f"    {name:<50} ${c['total_cost']:.4f}")
            print()


if __name__ == "__main__":
    main()
