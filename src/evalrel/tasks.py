"""Which tau2 tasks are used, and why.

Airline: the whole 20-task test split of tau2 v2.0.0.

Retail: the v2.0.0 test split has 40 tasks; 11 of them put an `NL_ASSERTION` (an LLM-graded
natural-language check, gpt-5.4-mini by default) into the reward. Those are excluded so that the
ground truth the judges are compared against is computed by code only. From the remaining 29,
20 are drawn with a fixed seed.

Every selected task's official reward is therefore DB state match multiplied by the communicate
check (substring scorer), both deterministic given the trajectory.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

SELECTION_SEED = 20261211
N_PER_DOMAIN = 20
DOMAINS = ("retail", "airline")


@dataclass(frozen=True)
class TaskRef:
    domain: str
    task_id: str

    @property
    def key(self) -> str:
        return f"{self.domain}:{self.task_id}"


def _load(data_dir: Path, domain: str) -> tuple[list[dict], dict[str, list[str]]]:
    base = data_dir / "tau2" / "domains" / domain
    tasks = json.loads((base / "tasks.json").read_text())
    splits = json.loads((base / "split_tasks.json").read_text())
    return tasks, splits


def has_llm_graded_reward(task: dict) -> bool:
    crit = task.get("evaluation_criteria") or {}
    return "NL_ASSERTION" in (crit.get("reward_basis") or []) and bool(crit.get("nl_assertions"))


def select_tasks(data_dir: Path, n_per_domain: int = N_PER_DOMAIN, seed: int = SELECTION_SEED) -> list[TaskRef]:
    out: list[TaskRef] = []
    for domain in DOMAINS:
        tasks, splits = _load(data_dir, domain)
        by_id = {t["id"]: t for t in tasks}
        test_ids = [i for i in splits["test"] if not has_llm_graded_reward(by_id[i])]
        test_ids.sort(key=lambda s: int(s) if s.isdigit() else s)
        rng = random.Random(f"{seed}:{domain}")
        chosen = (
            test_ids
            if len(test_ids) <= n_per_domain
            else sorted(rng.sample(test_ids, n_per_domain), key=lambda s: int(s) if s.isdigit() else s)
        )
        out.extend(TaskRef(domain, i) for i in chosen)
    return out


def selection_report(data_dir: Path) -> dict:
    rep: dict = {"seed": SELECTION_SEED, "domains": {}}
    for domain in DOMAINS:
        tasks, splits = _load(data_dir, domain)
        by_id = {t["id"]: t for t in tasks}
        test = splits["test"]
        excluded = [i for i in test if has_llm_graded_reward(by_id[i])]
        rep["domains"][domain] = {
            "test_split_size": len(test),
            "excluded_llm_graded": len(excluded),
            "eligible": len(test) - len(excluded),
        }
    rep["selected"] = [t.key for t in select_tasks(data_dir)]
    return rep
