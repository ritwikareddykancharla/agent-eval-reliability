"""Design (c): tau2's single-prompt agent with a shorter prompt and policy rules checked in code
before every write tool call.

A blocked call never reaches the environment. The agent sees its own blocked call followed by a
tool error naming the rule, and generates again (at most MAX_BLOCKS times per turn). Blocked
calls are recorded in `GUARD_LOG` under the current simulation id so the benchmark can count
them; they are not part of the trajectory tau2 grades.
"""

from __future__ import annotations

import threading
from typing import Any

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage
from tau2.utils.llm_utils import generate

from ..gateway import current_run
from .guards import CHECKS, describe
from .policy_text import SHORT_POLICY

MAX_BLOCKS = 3
GUARD_LOG: dict[str, list[dict[str, Any]]] = {}
_log_lock = threading.Lock()


def _log(event: dict[str, Any]) -> None:
    run = current_run.get() or "unknown"
    with _log_lock:
        GUARD_LOG.setdefault(run, []).append(event)


def _toolkit_db(tools: list[Any]) -> Any:
    for t in tools:
        owner = getattr(getattr(t, "_func", None), "__self__", None)
        if owner is not None and hasattr(owner, "db"):
            return owner.db
    raise ValueError("cannot reach the domain database from the tool list")


def _domain_of(tools: list[Any]) -> str:
    names = {t.name for t in tools}
    return "airline" if "book_reservation" in names else "retail"


class GuardedAgent(LLMAgent):
    def __init__(self, tools: list[Any], domain_policy: str, llm: str, llm_args: dict | None = None) -> None:
        self.domain = _domain_of(tools)
        super().__init__(tools=tools, domain_policy=SHORT_POLICY[self.domain], llm=llm, llm_args=llm_args)
        self._db = _toolkit_db(tools)
        self._check = CHECKS[self.domain]

    def _generate_next_message(self, message: Any, state: Any) -> AssistantMessage:
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("audio input is not supported")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        blocks = 0
        while True:
            reply = generate(
                model=self.llm,
                tools=self.tools,
                messages=state.system_messages + state.messages,
                call_name="agent_response",
                **self.llm_args,
            )
            violation = None
            for tc in reply.tool_calls or []:
                violation = self._check(self._db, tc.name, tc.arguments, state.messages)
                if violation:
                    break
            if violation is None:
                return reply
            blocks += 1
            _log({"call": describe(tc.name, tc.arguments), "rule": violation, "attempt": blocks})
            if blocks > MAX_BLOCKS:
                return AssistantMessage(
                    role="assistant",
                    content=f"I'm sorry, I can't complete that request: {violation}",
                )
            # Keep the blocked attempt in the agent's private history, answered by a tool error.
            state.messages.append(reply)
            for call in reply.tool_calls or []:
                state.messages.append(
                    ToolMessage(
                        id=call.id,
                        role="tool",
                        content=(
                            f"BLOCKED BY POLICY CHECK (the tool did not run): {violation}"
                            if call.id == tc.id
                            else "Not run: another call in this turn was blocked."
                        ),
                        requestor="assistant",
                        error=True,
                    )
                )


def create_guarded_agent(tools: list[Any], domain_policy: str, **kwargs: Any) -> GuardedAgent:
    return GuardedAgent(
        tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args")
    )
