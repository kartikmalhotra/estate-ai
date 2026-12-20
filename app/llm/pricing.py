"""Token pricing, in USD per million tokens.

Only used to attribute cost; it is not a billing system. Self-hosted models
are priced at zero because their cost is the GPU, which does not vary per
token — the latency and token counts are still recorded so a self-hosted
deployment can be compared against the API on throughput.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.types import Usage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float = 0.0


# Keep keys as substrings so a dated model id still matches its family.
PRICE_TABLE: dict[str, ModelPrice] = {
    "claude-opus-5": ModelPrice(15.00, 75.00, 1.50),
    "claude-sonnet-5-5": ModelPrice(3.00, 15.00, 0.30),
    "claude-sonnet-5": ModelPrice(3.00, 15.00, 0.30),
    "claude-haiku-5-5": ModelPrice(0.80, 4.00, 0.08),
    "claude-fable-5-1": ModelPrice(5.00, 25.00, 0.50),
}

SELF_HOSTED = ModelPrice(0.0, 0.0, 0.0)


def price_for(model: str, provider: str) -> ModelPrice:
    if provider != "anthropic":
        return SELF_HOSTED
    for key, price in PRICE_TABLE.items():
        if key in model:
            return price
    # An unknown Anthropic model is more likely a typo than free; price it as
    # the mid-tier model so cost reports do not silently read zero.
    return PRICE_TABLE["claude-sonnet-5-5"]


def estimate_cost_usd(usage: Usage, model: str, provider: str) -> float:
    price = price_for(model, provider)
    billable_input = max(usage.prompt_tokens - usage.cached_tokens, 0)
    return round(
        (billable_input * price.input_per_mtok) / 1_000_000
        + (usage.cached_tokens * price.cached_input_per_mtok) / 1_000_000
        + (usage.completion_tokens * price.output_per_mtok) / 1_000_000,
        6,
    )
