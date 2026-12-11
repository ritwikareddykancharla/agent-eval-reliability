"""The arms of the three studies. The user simulator is Claude Sonnet 4.6 at temperature 0 in every arm."""

from __future__ import annotations

from .pricing import AGENT_MODEL, USER_SIM_MODEL
from .runner import Arm

ARMS: dict[str, Arm] = {
    a.name: a
    for a in [
        Arm("baseline", description="tau2's default single-prompt LLM agent (llm_agent); both parties sample freely"),
        Arm(
            "agent_fixed",
            memo_models=frozenset({AGENT_MODEL}),
            description=(
                "baseline agent memoised: the first reply sampled for an exact input is reused; user simulator free"
            ),
        ),
        Arm(
            "user_fixed",
            memo_models=frozenset({USER_SIM_MODEL}),
            description="user simulator memoised; agent samples freely",
        ),
        Arm("router", agent="router_agent", description="router call plus three specialist sub-agents per domain"),
        Arm(
            "guarded",
            agent="guarded_agent",
            description="policy rules checked in code before each write tool, shorter prompt",
        ),
        Arm("smoke", description="one-task smoke test of the Bedrock routing"),
    ]
}
