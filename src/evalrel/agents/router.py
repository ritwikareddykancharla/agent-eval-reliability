"""Design (b): a router with specialist sub-agents.

On every new customer message a small routing call (same model as the agent, short prompt, no
tools) picks one specialist. The specialist answers with its own system prompt, which contains
the policy preamble, the domain basics and only its own policy sections, and with only its own
write tools plus all read tools. The conversation history is shared, so a switch between
specialists mid-conversation keeps context.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from typing import Any

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT, LLMAgent
from tau2.data_model.message import MultiToolMessage, SystemMessage, UserMessage
from tau2.utils.llm_utils import generate

from ..gateway import current_run
from .policy_text import compose

ROUTE_LOG: dict[str, list[str]] = {}
_lock = threading.Lock()


@dataclass(frozen=True)
class Specialist:
    name: str
    purpose: str
    sections: tuple[str, ...]
    write_tools: frozenset[str]


COMMON_TOOLS = frozenset({"calculate", "transfer_to_human_agents"})
SPECIALISTS: dict[str, list[Specialist]] = {
    "retail": [
        Specialist(
            "account",
            "authentication, profile questions, order and product lookups, changing the user's default address",
            ("## Domain basic", "## Generic action rules"),
            frozenset({"modify_user_address"}),
        ),
        Specialist(
            "pending_orders",
            "cancelling a pending order, or changing a pending order's address, payment method or items",
            ("## Domain basic", "## Generic action rules", "## Cancel pending order", "## Modify pending order"),
            frozenset(
                {
                    "cancel_pending_order",
                    "modify_pending_order_address",
                    "modify_pending_order_items",
                    "modify_pending_order_payment",
                }
            ),
        ),
        Specialist(
            "delivered_orders",
            "returning or exchanging items of a delivered order",
            ("## Domain basic", "## Generic action rules", "## Return delivered order", "## Exchange delivered order"),
            frozenset({"return_delivered_order_items", "exchange_delivered_order_items"}),
        ),
    ],
    "airline": [
        Specialist(
            "booking",
            "booking a new reservation",
            ("## Domain Basic", "## Book flight"),
            frozenset({"book_reservation"}),
        ),
        Specialist(
            "changes",
            "changing flights, cabin, checked bags or passengers on an existing reservation",
            ("## Domain Basic", "## Modify flight"),
            frozenset({"update_reservation_flights", "update_reservation_baggages", "update_reservation_passengers"}),
        ),
        Specialist(
            "cancellations",
            "cancelling a reservation, refunds, complaints about cancelled or delayed flights, compensation",
            ("## Domain Basic", "## Cancel flight", "## Refunds and Compensation"),
            frozenset({"cancel_reservation", "send_certificate"}),
        ),
    ],
}

ROUTER_PROMPT = """You route a customer-service conversation to one specialist.
Specialists:
{menu}

Read the conversation and pick the specialist for the customer's current request. If the customer
has several requests, pick the one for the request being handled now. Reply with JSON only:
{{"specialist": "<name>"}}"""


def _domain_of(tools: list[Any]) -> str:
    return "airline" if any(t.name == "book_reservation" for t in tools) else "retail"


class RouterAgent(LLMAgent):
    def __init__(self, tools: list[Any], domain_policy: str, llm: str, llm_args: dict | None = None) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.domain = _domain_of(tools)
        self.specialists = {s.name: s for s in SPECIALISTS[self.domain]}
        all_writes = frozenset().union(*(s.write_tools for s in self.specialists.values()))
        self._tools_for = {
            s.name: [t for t in tools if t.name not in all_writes or t.name in s.write_tools]
            for s in self.specialists.values()
        }
        self._prompt_for = {
            s.name: SYSTEM_PROMPT.format(
                agent_instruction=AGENT_INSTRUCTION, domain_policy=compose(domain_policy, list(s.sections))
            )
            for s in self.specialists.values()
        }
        self.current = next(iter(self.specialists))

    def _route(self, history: list[Any]) -> str:
        menu = "\n".join(f"- {s.name}: {s.purpose}" for s in self.specialists.values())
        lines = []
        for m in history[-12:]:
            role = str(getattr(getattr(m, "role", ""), "value", getattr(m, "role", "")))
            if role in ("user", "assistant") and getattr(m, "content", None):
                lines.append(f"{'customer' if role == 'user' else 'agent'}: {m.content}")
        convo = "\n".join(lines) or "(empty)"
        reply = generate(
            model=self.llm,
            messages=[
                SystemMessage(role="system", content=ROUTER_PROMPT.format(menu=menu)),
                UserMessage(role="user", content=f"Conversation so far:\n{convo}"),
            ],
            call_name="router",
            **self.llm_args,
        )
        text = reply.content or ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            name = json.loads(m.group(0))["specialist"] if m else ""
        except (ValueError, KeyError, TypeError):
            name = ""
        if name not in self.specialists:
            name = next((n for n in self.specialists if n in text), self.current)
        return name

    def _generate_next_message(self, message: Any, state: Any) -> Any:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        if isinstance(message, UserMessage):
            self.current = self._route(state.messages)
            with _lock:
                ROUTE_LOG.setdefault(current_run.get() or "unknown", []).append(self.current)
        return generate(
            model=self.llm,
            tools=self._tools_for[self.current],
            messages=[SystemMessage(role="system", content=self._prompt_for[self.current])] + state.messages,
            call_name="agent_response",
            **self.llm_args,
        )


def create_router_agent(tools: list[Any], domain_policy: str, **kwargs: Any) -> RouterAgent:
    return RouterAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"))
