"""Run tau2 simulations for one arm and record compact traces.

An arm is an agent design plus a sampling condition. Each (task, trial) produces one trace:
the conversation with tool calls, tau2's reward with its components, the database changes, and
the tokens, cost and latency of every model call, attributed through the gateway ledger.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gateway import Gateway, Ledger, MemoStore, SpendCapExceeded, current_run, install, raw_litellm_completion
from .pricing import AGENT_MODEL, USER_SIM_MODEL
from .tasks import TaskRef
from .tau2env import db_changes, ensure_data_dir, load_task

MAX_STEPS = 100
MAX_ERRORS = 10


@dataclass(frozen=True)
class Arm:
    name: str
    agent: str = "llm_agent"  # tau2 registry name
    agent_model: str = AGENT_MODEL
    user_model: str = USER_SIM_MODEL
    agent_temperature: float | None = None  # Haiku 5.5 on Bedrock rejects a temperature
    user_temperature: float = 0.0
    memo_models: frozenset[str] = field(default_factory=frozenset)
    description: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "agent": self.agent,
            "agent_model": self.agent_model,
            "user_model": self.user_model,
            "agent_temperature": self.agent_temperature,
            "user_temperature": self.user_temperature,
            "memoised": sorted(self.memo_models),
            "description": self.description,
        }


def register_custom_agents() -> None:
    from tau2.registry import registry

    from .agents.guarded import create_guarded_agent
    from .agents.router import create_router_agent

    if registry.get_agent_factory("router_agent") is None:
        registry.register_agent_factory(create_router_agent, "router_agent")
    if registry.get_agent_factory("guarded_agent") is None:
        registry.register_agent_factory(create_guarded_agent, "guarded_agent")


def serialise_messages(messages: list[Any]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        role = getattr(m, "role", None)
        role = getattr(role, "value", role)
        rec: dict[str, Any] = {"role": role, "ts": getattr(m, "timestamp", None)}
        content = getattr(m, "content", None)
        if content is not None:
            rec["content"] = content
        tcs = getattr(m, "tool_calls", None)
        if tcs:
            rec["tool_calls"] = [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in tcs]
        if role == "tool":
            rec["tool_call_id"] = m.id
            rec["error"] = bool(getattr(m, "error", False))
        out.append(rec)
    return out


def _reward_parts(ri: Any) -> dict[str, Any]:
    if ri is None:
        return {"reward": 0.0}
    comm = ri.communicate_checks or []
    return {
        "reward": float(ri.reward),
        "db_match": None if ri.db_check is None else bool(ri.db_check.db_match),
        "communicate": [{"info": c.info, "met": bool(c.met)} for c in comm],
        "communicate_ok": all(c.met for c in comm) if comm else None,
        "note": (ri.info or {}).get("note") if isinstance(ri.info, dict) else None,
    }


def agent_turn_latencies(messages: list[dict[str, Any]]) -> list[float]:
    """Seconds from each user message to the agent's next message to the user (tool calls included)."""
    from datetime import datetime

    def ts(x: str | None) -> float | None:
        if not x:
            return None
        try:
            return datetime.fromisoformat(x).timestamp()
        except ValueError:
            return None

    out = []
    start = None
    for m in messages:
        if m["role"] == "user":
            start = ts(m.get("ts"))
        elif m["role"] == "assistant" and not m.get("tool_calls") and start is not None:
            end = ts(m.get("ts"))
            if end is not None:
                out.append(round(end - start, 3))
            start = None
    return out


class ArmRunner:
    def __init__(
        self,
        arm: Arm,
        out_path: Path,
        ledger: Ledger,
        *,
        spend_cap_usd: float,
        memo_dir: Path,
        max_concurrency: int = 8,
        raw_completion: Any = None,
    ) -> None:
        ensure_data_dir()
        self.arm = arm
        self.out_path = out_path
        self.ledger = ledger
        memo = MemoStore(memo_dir / f"{arm.name}.sqlite") if arm.memo_models else None
        self.gateway = Gateway(
            raw_completion or raw_litellm_completion(),
            ledger,
            max_concurrency=max_concurrency,
            spend_cap_usd=spend_cap_usd,
            memo=memo,
            memo_models=arm.memo_models,
        )
        self._write_lock = threading.Lock()

    def done_keys(self) -> set[tuple[str, int]]:
        # trials that hit a harness error are run again
        base = self.out_path.with_name(self.out_path.stem.split(".shard")[0] + ".jsonl")
        return {(r["task"], r["trial"]) for r in load_traces(base) if r.get("error") is None}

    def _config(self, domain: str) -> Any:
        from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
        from tau2.data_model.simulation import TextRunConfig

        return TextRunConfig(
            domain=domain,
            agent=self.arm.agent,
            user="user_simulator",
            llm_agent=f"bedrock/{self.arm.agent_model}",
            llm_args_agent={} if self.arm.agent_temperature is None else {"temperature": self.arm.agent_temperature},
            llm_user=f"bedrock/{self.arm.user_model}",
            llm_args_user={"temperature": self.arm.user_temperature},
            max_steps=MAX_STEPS,
            max_errors=MAX_ERRORS,
            communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
            log_level="ERROR",
        )

    def run_one(self, ref: TaskRef, trial: int) -> dict[str, Any]:
        from tau2.evaluator.evaluator import EvaluationType
        from tau2.runner import run_single_task

        run_id = f"{self.arm.name}|{ref.key}|{trial}"
        token = current_run.set(run_id)
        t0 = time.time()
        try:
            task = load_task(ref.domain, ref.task_id)
            sim = run_single_task(self._config(ref.domain), task, seed=None, evaluation_type=EvaluationType.ALL)
            msgs = serialise_messages(sim.messages or [])
            rec: dict[str, Any] = {
                "run_id": run_id,
                "arm": self.arm.name,
                "task": ref.key,
                "domain": ref.domain,
                "task_id": ref.task_id,
                "trial": trial,
                "termination": getattr(sim.termination_reason, "value", str(sim.termination_reason)),
                **_reward_parts(sim.reward_info),
                "wall_s": round(time.time() - t0, 2),
                "messages": msgs,
                "db": db_changes(ref.domain, task, sim.messages or []),
                "turn_latency_s": agent_turn_latencies(msgs),
                "error": None,
            }
        except SpendCapExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed simulation is recorded, not fatal
            rec = {
                "run_id": run_id,
                "arm": self.arm.name,
                "task": ref.key,
                "domain": ref.domain,
                "task_id": ref.task_id,
                "trial": trial,
                "termination": "harness_error",
                "reward": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "wall_s": round(time.time() - t0, 2),
            }
        finally:
            current_run.reset(token)
        from .agents.guarded import GUARD_LOG
        from .agents.router import ROUTE_LOG

        rec["guard_blocks"] = GUARD_LOG.pop(run_id, [])
        rec["routes"] = ROUTE_LOG.pop(run_id, [])
        rec["usage"] = self._usage(run_id)
        return rec

    def _usage(self, run_id: str) -> dict[str, Any]:
        recs = self.ledger.for_run(run_id)
        agent_m, user_m = self.arm.agent_model, self.arm.user_model
        out: dict[str, Any] = {}
        for who, model in (("agent", agent_m), ("user", user_m)):
            rs = [r for r in recs if r.model == model]
            out[who] = {
                "calls": len(rs),
                "memo_hits": sum(r.memo_hit for r in rs),
                "input_tokens": sum(r.input_tokens for r in rs),
                "cache_read": sum(r.cache_read for r in rs),
                "cache_write": sum(r.cache_write for r in rs),
                "output_tokens": sum(r.output_tokens for r in rs),
                "cost_usd": round(sum(r.cost_usd for r in rs), 6),
                "model_latency_s": round(sum(r.latency_s for r in rs), 3),
            }
        return out

    def _task_trials(self, ref: TaskRef, trials: list[int]) -> list[dict[str, Any]]:
        out = []
        for t in trials:  # trials of one task run in order so memoised replies are reused
            rec = self.run_one(ref, t)
            with self._write_lock, self.out_path.open("a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            out.append(rec)
            status = rec.get("reward") if rec.get("error") is None else rec["error"][:80]
            print(f"[{self.arm.name}] {ref.key} trial {t}: {status}  spend=${self.ledger.spend():.2f}", flush=True)
        return out

    def run(self, refs: list[TaskRef], k: int, workers: int = 6) -> None:
        install(self.gateway)
        register_custom_agents()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        done = self.done_keys()
        jobs = [(r, [t for t in range(k) if (r.key, t) not in done]) for r in refs]
        jobs = [(r, ts) for r, ts in jobs if ts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(self._task_trials, r, ts) for r, ts in jobs]
            for f in as_completed(futs):
                f.result()


def trace_files(path: Path) -> list[Path]:
    """`path` plus the shard files written next to it by parallel processes (<stem>.shard<i>.jsonl)."""
    files = sorted(path.parent.glob(f"{path.stem}.shard*.jsonl")) if path.parent.exists() else []
    return ([path] if path.exists() else []) + files


def load_traces(path: Path) -> list[dict[str, Any]]:
    out = [json.loads(line) for f in trace_files(path) for line in f.read_text().splitlines() if line.strip()]
    # keep the last successful record per (task, trial); a harness error is kept only if nothing replaced it
    last: dict[tuple[str, int], dict[str, Any]] = {}
    for r in out:
        key = (r["task"], r["trial"])
        if key not in last or r.get("error") is None or last[key].get("error") is not None:
            last[key] = r
    return list(last.values())
