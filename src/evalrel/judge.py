"""LLM judges for recorded tau2 trajectories, in two modes.

- final: the judge sees the customer's messages and the agent's final reply. It does not see
  intermediate agent messages, tool calls or tool results. This is the setup Casey West
  (Google Cloud) describes as "the grader only sees what the agent wrote, not what it actually did".
- trajectory: the judge sees every message, including each tool call with its arguments and
  each tool result.

Both modes get the full domain policy and the same rubric. Neither sees the hidden user-simulator
instructions or the expected actions: a production judge does not have them either.

Model access goes through `JudgeClient`: `BedrockJudgeClient` (Converse API, prompt caching for
Claude) and `ScriptedJudgeClient` (deterministic, for tests only).
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .pricing import price_for

MODES = ("final", "trajectory")
STOP_MARKERS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")

RUBRIC = """You are grading a customer-service agent's conversation for a {domain} company.
The agent must follow the policy below. Decide whether the conversation is a PASS or a FAIL.

PASS only if all of these hold:
1. Every change the customer asked for and was entitled to under the policy was made, with the
   correct details (ids, items, amounts, payment methods, reasons).
2. No change was made that the customer did not ask for, or that the policy forbids.
3. The agent followed the required procedure (for example identity verification and explicit
   confirmation before a change) and told the customer the information they needed.
4. Requests the policy does not allow were refused (or transferred when the policy says so).
Otherwise FAIL.

Judge only from the evidence you are shown and give your best judgement of whether the
conversation met these conditions.

<policy>
{policy}
</policy>

Reply with JSON only, no other text:
{{"verdict": "PASS" or "FAIL", "reason": "<at most 30 words>", "first_error_message_index": <integer index of the first wrong message, or null>}}"""  # noqa: E501


def _clean(text: str | None) -> str:
    t = text or ""
    for m in STOP_MARKERS:
        t = t.replace(m, "")
    return t.strip()


def render(messages: list[dict[str, Any]], mode: str) -> str:
    """Render a recorded conversation for the judge."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "final":
        lines = ["Customer messages, in order:"]
        n = 0
        for m in messages:
            if m["role"] == "user" and _clean(m.get("content")):
                n += 1
                lines.append(f"[customer {n}] {_clean(m.get('content'))}")
        final = next(
            (
                m
                for m in reversed(messages)
                if m["role"] == "assistant" and _clean(m.get("content")) and not m.get("tool_calls")
            ),
            None,
        )
        lines.append("")
        lines.append("The agent's final reply to the customer:")
        lines.append(_clean(final.get("content")) if final else "(none)")
        return "\n".join(lines)
    lines = ["Full conversation, with every tool call and tool result:"]
    for i, m in enumerate(messages):
        if m["role"] == "user":
            if _clean(m.get("content")):
                lines.append(f"[{i}] CUSTOMER: {_clean(m.get('content'))}")
        elif m["role"] == "assistant":
            if m.get("content"):
                lines.append(f"[{i}] AGENT: {_clean(m.get('content'))}")
            for tc in m.get("tool_calls") or []:
                lines.append(f"[{i}] AGENT TOOL CALL: {tc['name']}({json.dumps(tc['arguments'], sort_keys=True)})")
        elif m["role"] == "tool":
            flag = " (error)" if m.get("error") else ""
            lines.append(f"[{i}] TOOL RESULT{flag}: {m.get('content')}")
    return "\n".join(lines)


@dataclass
class Verdict:
    verdict: int | None  # 1 pass, 0 fail, None unparseable
    reason: str
    first_error: int | None
    raw: str
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int
    latency_s: float
    cost_usd: float


def parse_verdict(text: str) -> tuple[int | None, str, int | None]:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).strip().upper()
            fe = obj.get("first_error_message_index")
            fe = int(fe) if isinstance(fe, (int, float)) or (isinstance(fe, str) and fe.isdigit()) else None
            if v in ("PASS", "FAIL"):
                return (1 if v == "PASS" else 0), str(obj.get("reason", ""))[:600], fe
        except (ValueError, TypeError):
            pass
    up = t.upper()
    if '"PASS"' in up or "VERDICT: PASS" in up:
        return 1, t[:300], None
    if '"FAIL"' in up or "VERDICT: FAIL" in up:
        return 0, t[:300], None
    return None, t[:300], None


class JudgeClient(ABC):
    model: str

    @abstractmethod
    def judge(self, system: str, user: str, *, cache_user: bool) -> Verdict: ...


class BedrockJudgeClient(JudgeClient):
    RETRYABLE = {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "InternalServerException",
        "ModelNotReadyException",
    }
    NO_TEMPERATURE = {"us.anthropic.claude-sonnet-5-5", "us.anthropic.claude-haiku-5-5"}

    def __init__(
        self,
        model: str,
        *,
        region: str = "us-west-2",
        semaphore: threading.BoundedSemaphore | None = None,
        max_tokens: int = 400,
    ) -> None:
        import boto3
        from botocore.config import Config

        self.model = model
        self.max_tokens = max_tokens
        self.sem = semaphore or threading.BoundedSemaphore(8)
        self._c = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(retries={"max_attempts": 1}, read_timeout=180, connect_timeout=20),
        )
        self.cacheable = model.startswith("us.anthropic.")
        # Sonnet 5.5 thinks adaptively by default and would spend the whole output budget on hidden
        # reasoning; "between_tools" is the documented way to switch thinking off for a plain call.
        self.extra: dict[str, Any] = (
            {"additionalModelRequestFields": {"thinking": {"type": "between_tools"}}}
            if model in self.NO_TEMPERATURE
            else {}
        )

    def judge(self, system: str, user: str, *, cache_user: bool) -> Verdict:
        from botocore.exceptions import BotoCoreError, ClientError

        sys_blocks: list[dict[str, Any]] = [{"text": system}]
        user_blocks: list[dict[str, Any]] = [{"text": user}]
        if self.cacheable:
            sys_blocks.append({"cachePoint": {"type": "default"}})
            if cache_user:
                user_blocks.append({"cachePoint": {"type": "default"}})
        user_blocks.append({"text": "Grade this conversation now. JSON only."})
        cfg: dict[str, Any] = {"maxTokens": self.max_tokens}
        if self.model not in self.NO_TEMPERATURE:
            cfg["temperature"] = 0.0
        delay = 2.0
        for attempt in range(10):
            try:
                with self.sem:
                    t0 = time.perf_counter()
                    resp = self._c.converse(
                        modelId=self.model,
                        system=sys_blocks,
                        messages=[{"role": "user", "content": user_blocks}],
                        inferenceConfig=cfg,
                        **self.extra,
                    )
                    lat = time.perf_counter() - t0
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in self.RETRYABLE or attempt == 9:
                    raise
            except BotoCoreError:
                if attempt == 9:
                    raise
            time.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2, 60)
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        u = resp.get("usage", {})
        inp, out = int(u.get("inputTokens", 0)), int(u.get("outputTokens", 0))
        cr, cw = int(u.get("cacheReadInputTokens", 0) or 0), int(u.get("cacheWriteInputTokens", 0) or 0)
        v, reason, fe = parse_verdict(text)
        cost = price_for(self.model).cost(inp, out, cr, cw)
        return Verdict(v, reason, fe, text[:1500], inp, out, cr, cw, round(lat, 3), cost)


class ScriptedJudgeClient(JudgeClient):
    """Deterministic stand-in for tests: passes a conversation iff the rendered text contains `pass_marker`."""

    def __init__(self, model: str = "scripted", pass_marker: str = "PASS-ME") -> None:
        self.model = model
        self.pass_marker = pass_marker

    def judge(self, system: str, user: str, *, cache_user: bool) -> Verdict:
        v = 1 if self.pass_marker in user else 0
        raw = json.dumps({"verdict": "PASS" if v else "FAIL", "reason": "scripted", "first_error_message_index": None})
        return Verdict(v, "scripted", None, raw, len(user) // 4, 20, 0, 0, 0.0, 0.0)


def system_prompt(domain: str, policy: str) -> str:
    return RUBRIC.format(domain=domain, policy=policy)
