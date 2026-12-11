"""Thin helpers around tau2: data directory, task loading, environment replay and database diffs."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "tau2-v2.0.0"


def ensure_data_dir() -> Path:
    """tau2 reads TAU2_DATA_DIR at import time, so call this before importing tau2."""
    os.environ.setdefault("TAU2_DATA_DIR", str(DATA_DIR))
    if not (Path(os.environ["TAU2_DATA_DIR"]) / "tau2" / "domains" / "retail" / "db.json").exists():
        raise FileNotFoundError("tau2 data missing: run `uv run python bench/fetch_tau2_data.py`")
    return Path(os.environ["TAU2_DATA_DIR"])


def load_task(domain: str, task_id: str) -> Any:
    ensure_data_dir()
    from tau2.runner import get_tasks

    return get_tasks(domain, task_ids=[task_id])[0]


def env_constructor(domain: str) -> Any:
    ensure_data_dir()
    from tau2.registry import registry

    return registry.get_env_constructor(domain)


def db_dump(env: Any) -> dict[str, Any]:
    return env.tools.db.model_dump(mode="json")


def replay_tool_calls(domain: str, messages: list[Any]) -> tuple[Any, list[Any]]:
    """Replay every assistant tool call of `messages` on a fresh environment.

    Returns the environment and a copy of `messages` whose tool results are the outputs of
    this replay (so an edited tool call gets a consistent result)."""
    from tau2.data_model.message import AssistantMessage, ToolMessage

    env = env_constructor(domain)()
    out: list[Any] = []
    pending: dict[str, Any] = {}
    for m in messages:
        m2 = deepcopy(m)
        if isinstance(m2, AssistantMessage) and m2.tool_calls:
            for tc in m2.tool_calls:
                pending[tc.id] = env.get_response(tc)
        elif isinstance(m2, ToolMessage) and m2.id in pending:
            resp = pending.pop(m2.id)
            m2.content = resp.content
            m2.error = resp.error
        out.append(m2)
    return env, out


def gold_env(domain: str, task: Any) -> Any:
    env = env_constructor(domain)()
    for action in (task.evaluation_criteria.actions or []) if task.evaluation_criteria else []:
        try:
            env.make_tool_call(tool_name=action.name, requestor=action.requestor, **action.arguments)
        except Exception:  # noqa: BLE001 - tau2 itself logs and ignores failing gold actions
            pass
    return env


def diff_dicts(a: Any, b: Any, path: str = "", limit: int = 60) -> list[dict[str, Any]]:
    """Leaf-level differences between two JSON values, as {path, before, after} records."""
    out: list[dict[str, Any]] = []

    def walk(x: Any, y: Any, p: str) -> None:
        if len(out) >= limit:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                walk(x.get(k, "<absent>"), y.get(k, "<absent>"), f"{p}.{k}" if p else str(k))
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (xi, yi) in enumerate(zip(x, y, strict=True)):
                walk(xi, yi, f"{p}[{i}]")
        elif x != y:
            out.append({"path": p, "before": _short(x), "after": _short(y)})

    walk(a, b, path)
    return out


def _short(v: Any, n: int = 240) -> Any:
    if isinstance(v, (dict, list)):
        import json

        s = json.dumps(v, default=str)
        return s if len(s) <= n else s[: n - 3] + "..."
    if isinstance(v, str) and len(v) > n:
        return v[: n - 3] + "..."
    return v


def db_changes(domain: str, task: Any, messages: list[Any]) -> dict[str, Any]:
    """What the agent changed in the database, and what the task expected to change."""
    initial = db_dump(env_constructor(domain)())
    pred_env, _ = replay_tool_calls(domain, messages)
    gold = gold_env(domain, task)
    return {
        "agent": diff_dicts(initial, db_dump(pred_env)),
        "expected": diff_dicts(initial, db_dump(gold)),
        "match": pred_env.get_db_hash() == gold.get_db_hash(),
    }
