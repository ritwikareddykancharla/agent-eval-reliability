"""Model ids and the prices used to turn Bedrock token counts into dollars.

Bedrock's pricing page did not render per-model Claude rows when it was read on 2026-12-11, so
Claude prices are Anthropic's published list prices (platform.claude.com/docs/en/about-claude/pricing)
multiplied by the 1.10 premium that page states for regional and multi-region endpoints; the `us.`
inference profiles used here are multi-region. Qwen prices are the Bedrock page's listed on-demand
rates (shown for the Sydney region; no US row was listed). All values are USD per 1M tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

AGENT_MODEL = "us.anthropic.claude-haiku-5-5"
USER_SIM_MODEL = "us.anthropic.claude-sonnet-4-6"
JUDGE_SONNET = "us.anthropic.claude-sonnet-5-5"
JUDGE_QWEN = "qwen.qwen3-235b-a22b-2507-v1:0"

REGIONAL_PREMIUM = 1.10
PRICES_READ_ON = "2026-12-11"
PRICE_SOURCES = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "bedrock": "https://aws.amazon.com/bedrock/pricing/",
}


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_write: float
    cache_read: float
    source: str

    def cost(self, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
        """`input_tokens` excludes cached tokens; cache reads and writes are billed separately."""
        return (
            input_tokens * self.input
            + output_tokens * self.output
            + cache_read * self.cache_read
            + cache_write * self.cache_write
        ) / 1e6


def _claude(inp: float, out: float, write: float, read: float) -> Price:
    p = REGIONAL_PREMIUM
    return Price(inp * p, out * p, write * p, read * p, "anthropic list price x1.10 regional premium")


PRICES: dict[str, Price] = {
    # Haiku 5.5 list price applies to prompts up to 100K tokens; no prompt here comes near that.
    "us.anthropic.claude-haiku-5-5": _claude(0.10, 0.50, 0.125, 0.01),
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": _claude(1.00, 5.00, 1.25, 0.10),
    "us.anthropic.claude-sonnet-4-6": _claude(3.00, 15.00, 3.75, 0.30),
    "us.anthropic.claude-sonnet-5-5": _claude(2.00, 10.00, 2.50, 0.10),
    "qwen.qwen3-235b-a22b-2507-v1:0": Price(0.2266, 0.9064, 0.2266, 0.2266, "bedrock on-demand (Sydney row)"),
    "qwen.qwen3-32b-v1:0": Price(0.1545, 0.6180, 0.1545, 0.1545, "bedrock on-demand (Sydney row)"),
}


def bare_model(model: str) -> str:
    """Strip a litellm provider prefix such as `bedrock/` or `bedrock/converse/`."""
    for prefix in ("bedrock/converse/", "bedrock/"):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


def price_for(model: str) -> Price:
    m = bare_model(model)
    if m not in PRICES:
        raise KeyError(f"no price recorded for {m}")
    return PRICES[m]


def price_table() -> dict[str, dict[str, float | str]]:
    return {
        m: {
            "input_per_1m": round(p.input, 4),
            "output_per_1m": round(p.output, 4),
            "cache_write_per_1m": round(p.cache_write, 4),
            "cache_read_per_1m": round(p.cache_read, 4),
            "source": p.source,
        }
        for m, p in PRICES.items()
    }
