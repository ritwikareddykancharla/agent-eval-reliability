"""One interception point for every model call tau2 makes.

tau2 calls `litellm.completion` from `tau2.utils.llm_utils`. `install()` replaces that name with
`Gateway.completion`, which adds four things tau2 does not have:

1. A process-wide limit on concurrent requests and backoff on Bedrock throttling.
2. Bedrock prompt caching (a cache point after the system prompt and after the newest message),
   which changes billing, not sampling.
3. Optional memoisation per model: the first reply sampled for an exact input is returned for
   every later identical input. This is how one party (agent or user simulator) is held fixed
   while the other samples freely, since Bedrock offers no sampling seed.
4. A ledger of tokens, cost and latency per call, attributed to the simulation that made it,
   and a hard spend cap.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .pricing import bare_model, price_for

current_run: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_run", default=None)


class SpendCapExceeded(RuntimeError):
    pass


@dataclass
class CallRecord:
    run_id: str | None
    model: str
    input_tokens: int  # uncached input tokens
    output_tokens: int
    cache_read: int
    cache_write: int
    latency_s: float
    cost_usd: float
    memo_hit: bool
    ts: float = field(default_factory=time.time)


class Ledger:
    """Thread-safe record of every call. Optionally appends each record to a JSONL file."""

    def __init__(self, path: Path | None = None, prior_spend: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.records: list[CallRecord] = []
        self.path = path
        self.prior_spend = prior_spend
        self._file_checked = 0.0
        self._file_total = 0.0
        self._own_at_check = 0.0

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)
            if self.path is not None:
                with self.path.open("a") as fh:
                    fh.write(json.dumps(asdict(rec)) + "\n")

    def spend(self) -> float:
        """Spend so far. With a file, other processes appending to the same ledger are included
        (the file is re-read at most every 15 seconds)."""
        with self._lock:
            own = self.prior_spend + sum(r.cost_usd for r in self.records)
            if self.path is None:
                return own
            now = time.time()
            if now - self._file_checked > 15:
                self._file_total = total_spend(self.path)
                self._file_checked = now
                self._own_at_check = own
            # file total at the last check plus what this process has spent since
            return max(own, self._file_total + (own - self._own_at_check))

    def for_run(self, run_id: str) -> list[CallRecord]:
        with self._lock:
            return [r for r in self.records if r.run_id == run_id]


def total_spend(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in path.read_text().splitlines() if line.strip())


def normalise_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy of litellm messages with provider tool-call ids replaced by ordinals, so that two
    conversations that differ only in random ids hash to the same key."""
    ids: dict[str, str] = {}

    def nid(x: str | None) -> str | None:
        if x is None:
            return None
        if x not in ids:
            ids[x] = f"tc{len(ids)}"
        return ids[x]

    out = []
    for m in messages:
        m2 = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}
        if isinstance(m2.get("content"), list):
            m2["content"] = [
                {k: v for k, v in part.items() if k != "cache_control"} if isinstance(part, dict) else part
                for part in m2["content"]
            ]
        if m2.get("tool_calls"):
            m2["tool_calls"] = [{"id": nid(tc.get("id")), "function": tc.get("function")} for tc in m2["tool_calls"]]
        if "tool_call_id" in m2:
            m2["tool_call_id"] = nid(m2["tool_call_id"])
        out.append(m2)
    return out


def memo_key(model: str, messages: list[dict[str, Any]], tools: Any, kwargs: dict[str, Any]) -> str:
    tool_names = sorted(t["function"]["name"] for t in tools) if tools else []
    payload = {
        "model": bare_model(model),
        "messages": normalise_messages(messages),
        "tools": tool_names,
        "temperature": kwargs.get("temperature"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class MemoStore:
    """SQLite map from memo key to a serialised litellm response."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS memo (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM memo WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_if_absent(self, key: str, value: dict[str, Any]) -> dict[str, Any]:
        """Store `value` unless another thread stored one first; return the stored value."""
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO memo (k, v) VALUES (?, ?)", (key, json.dumps(value)))
            row = self._db.execute("SELECT v FROM memo WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0])

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM memo").fetchone()[0]


def _add_cache_points(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the system prompt and the newest user/assistant text message as cache points."""
    msgs = copy.deepcopy(messages)

    def mark(m: dict[str, Any]) -> None:
        c = m.get("content")
        if isinstance(c, str) and c:
            m["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
        elif isinstance(c, list) and c and isinstance(c[-1], dict):
            c[-1]["cache_control"] = {"type": "ephemeral"}

    if msgs and msgs[0].get("role") == "system":
        mark(msgs[0])
    for m in reversed(msgs[1:]):
        if m.get("role") in ("user", "assistant") and m.get("content"):
            mark(m)
            break
    return msgs


def _usage_numbers(resp: Any) -> tuple[int, int, int, int]:
    """(uncached input, output, cache read, cache write) from a litellm response."""
    u = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
    if u is None:
        return 0, 0, 0, 0
    get = (lambda k: u.get(k)) if isinstance(u, dict) else (lambda k: getattr(u, k, None))
    prompt = int(get("prompt_tokens") or 0)
    out = int(get("completion_tokens") or 0)
    cread = int(get("cache_read_input_tokens") or 0)
    cwrite = int(get("cache_creation_input_tokens") or 0)
    # litellm reports prompt_tokens including cache reads and writes for Bedrock Converse.
    uncached = max(0, prompt - cread - cwrite)
    return uncached, out, cread, cwrite


# Models that reject `temperature` on Bedrock ("temperature is deprecated for this model").
NO_TEMPERATURE = frozenset({"us.anthropic.claude-haiku-5-5", "us.anthropic.claude-sonnet-5-5"})

RETRYABLE_MARKERS = (
    "Throttling",
    "TooManyRequests",
    "Too many requests",
    "RateLimit",
    "ServiceUnavailable",
    "ModelNotReady",
    "InternalServerError",
    "timed out",
    "Timeout",
    "Connection",
    "Invalid Authentication",  # seen transiently while temporary credentials refresh
)


class Gateway:
    def __init__(
        self,
        raw_completion: Callable[..., Any],
        ledger: Ledger,
        *,
        max_concurrency: int = 8,
        spend_cap_usd: float = 35.0,
        prompt_cache: bool = True,
        memo: MemoStore | None = None,
        memo_models: frozenset[str] = frozenset(),
        max_tries: int = 10,
    ) -> None:
        self.raw = raw_completion
        self.ledger = ledger
        self.sem = threading.BoundedSemaphore(max_concurrency)
        self.spend_cap = spend_cap_usd
        self.prompt_cache = prompt_cache
        self.memo = memo
        self.memo_models = frozenset(bare_model(m) for m in memo_models)
        self.max_tries = max_tries

    def _call(self, **kwargs: Any) -> Any:
        delay = 2.0
        for attempt in range(self.max_tries):
            try:
                with self.sem:
                    return self.raw(**kwargs)
            except Exception as exc:  # litellm wraps provider errors in many classes
                text = f"{type(exc).__name__}: {exc}"
                if attempt == self.max_tries - 1 or not any(m in text for m in RETRYABLE_MARKERS):
                    raise
                time.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2, 60.0)
        raise AssertionError("unreachable")

    def completion(self, **kwargs: Any) -> Any:
        import litellm

        if self.ledger.spend() >= self.spend_cap:
            raise SpendCapExceeded(f"spend {self.ledger.spend():.2f} >= cap {self.spend_cap:.2f}")
        model = kwargs["model"]
        bm = bare_model(model)
        kwargs.pop("num_retries", None)  # retries are handled here, with longer backoff
        kwargs.pop("seed", None)  # Bedrock has no sampling seed
        if bm in NO_TEMPERATURE:
            kwargs.pop("temperature", None)
        messages = kwargs["messages"]
        use_memo = self.memo is not None and bm in self.memo_models
        key = memo_key(model, messages, kwargs.get("tools"), kwargs) if use_memo else None
        if use_memo and key is not None:
            hit = self.memo.get(key)  # type: ignore[union-attr]
            if hit is not None:
                self.ledger.add(CallRecord(current_run.get(), bm, 0, 0, 0, 0, 0.0, 0.0, True))
                return litellm.ModelResponse(**hit)
        if self.prompt_cache and bm.startswith("us.anthropic."):
            kwargs["messages"] = _add_cache_points(messages)
        t0 = time.perf_counter()
        resp = self._call(**kwargs)
        latency = time.perf_counter() - t0
        uncached, out, cread, cwrite = _usage_numbers(resp)
        cost = price_for(bm).cost(uncached, out, cread, cwrite)
        self.ledger.add(CallRecord(current_run.get(), bm, uncached, out, cread, cwrite, latency, cost, False))
        if use_memo and key is not None:
            stored = self.memo.put_if_absent(key, resp.to_dict())  # type: ignore[union-attr]
            return litellm.ModelResponse(**stored)
        return resp


_installed: Gateway | None = None


def install(gateway: Gateway) -> Gateway:
    """Route tau2's model calls through `gateway`."""
    import tau2.utils.llm_utils as lu

    global _installed
    if not hasattr(lu, "_evalrel_raw_completion"):
        lu._evalrel_raw_completion = lu.completion  # type: ignore[attr-defined]
    lu.completion = gateway.completion  # type: ignore[assignment]
    _installed = gateway
    return gateway


def raw_litellm_completion() -> Callable[..., Any]:
    import tau2.utils.llm_utils as lu

    return getattr(lu, "_evalrel_raw_completion", lu.completion)
