"""Turn raw traces and judgments into the three studies' results. Pure functions over records,
so they are unit-tested without any model."""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import stats
from .agents.guards import AIRLINE_WRITES, RETAIL_WRITES

WRITES = RETAIL_WRITES | AIRLINE_WRITES


# --------------------------------------------------------------------------- matrices
def outcome_matrix(traces: list[dict[str, Any]], k: int | None = None) -> stats.Matrix:
    """task -> outcomes ordered by trial. Harness errors are excluded; `k` keeps trials < k."""
    by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in traces:
        if r.get("error") is not None or r.get("reward") is None:
            continue
        if k is not None and r["trial"] >= k:
            continue
        by[r["task"]].append((r["trial"], int(r["reward"] >= 1.0)))
    return {t: [o for _, o in sorted(v)] for t, v in sorted(by.items())}


def complete(matrix: stats.Matrix, n: int) -> stats.Matrix:
    return {t: v for t, v in matrix.items() if len(v) == n}


def by_domain(matrix: stats.Matrix, domain: str) -> stats.Matrix:
    return {t: v for t, v in matrix.items() if t.startswith(domain + ":")}


# --------------------------------------------------------------------------- study 1
def _msg_sig(m: dict[str, Any]) -> str:
    calls = [(t["name"], json.dumps(t["arguments"], sort_keys=True)) for t in m.get("tool_calls") or []]
    return json.dumps([m["role"], (m.get("content") or "").strip(), calls])


def first_divergence(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[int, str] | None:
    """Index and author ("agent", "user" or "tool") of the first message that differs."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if _msg_sig(x) != _msg_sig(y):
            role = x["role"] if x["role"] == y["role"] else (x["role"] if x["role"] != "tool" else y["role"])
            return i, {"assistant": "agent", "user": "user", "tool": "tool"}.get(role, role)
    if len(a) != len(b):
        n = min(len(a), len(b))
        longer = a if len(a) > len(b) else b
        return n, {"assistant": "agent", "user": "user", "tool": "tool"}.get(longer[n]["role"], "other")
    return None


def divergence_attribution(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """For every pair of trials of the same task, who wrote the first differing message."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in traces:
        if r.get("error") is None and r.get("messages"):
            by[r["task"]].append(r)
    counts: Counter[str] = Counter()
    outcome_split: Counter[str] = Counter()
    positions = []
    identical = 0
    pairs = 0
    for runs in by.values():
        for a, b in itertools.combinations(sorted(runs, key=lambda r: r["trial"]), 2):
            pairs += 1
            d = first_divergence(a["messages"], b["messages"])
            if d is None:
                identical += 1
                continue
            counts[d[1]] += 1
            positions.append(d[0])
            if int(a["reward"] >= 1) != int(b["reward"] >= 1):
                outcome_split[d[1]] += 1
    return {
        "pairs": pairs,
        "identical_pairs": identical,
        "first_divergence_by": dict(counts),
        "first_divergence_by_when_outcomes_differ": dict(outcome_split),
        "median_divergence_index": float(np.median(positions)) if positions else None,
    }


def noise_condition(traces: list[dict[str, Any]], k: int, seed: int = 0) -> dict[str, Any]:
    m = complete(outcome_matrix(traces, k), k)
    vc = stats.variance_components(m)
    wv_ci = stats.bootstrap_stat_over_tasks(m, stats.within_task_variance, seed=seed)
    fr_ci = stats.bootstrap_stat_over_tasks(m, stats.flip_rate, seed=seed + 1)
    return {
        "n_tasks": len(m),
        "k": k,
        "pass1": stats.pass_hat_k(m, 1),
        "flip_rate": stats.flip_rate(m),
        "flip_rate_ci": list(fr_ci),
        "flipping_tasks": sum(0 < sum(v) < len(v) for v in m.values()),
        "within_task_variance": vc.within_task,
        "within_task_variance_ci": list(wv_ci),
        "between_task_variance": vc.between_task,
        "se_pass1": vc.se_pass1,
    }


def single_run_spread(m: stats.Matrix) -> dict[str, Any]:
    """pass^1 that each single trial column would have reported on its own."""
    k = min(len(v) for v in m.values())
    cols = [float(np.mean([v[j] for v in m.values()])) for j in range(k)]
    return {"per_trial_pass_rate": cols, "min": min(cols), "max": max(cols)}


def mdd_grid(ps: np.ndarray, n_tasks: list[int], ks: list[int], *, n_sim: int, seed: int = 0) -> list[dict[str, Any]]:
    """Minimum detectable drop and rise in pass^1 for each (tasks, trials) pair."""
    out = []
    for k in ks:
        for t in n_tasks:
            s = seed + 31 * k + t
            out.append(
                {
                    "n_tasks": t,
                    "k": k,
                    "mdd": stats.min_detectable_difference(ps, t, k, n_sim=n_sim, seed=s, direction=-1),
                    "mdd_rise": stats.min_detectable_difference(ps, t, k, n_sim=n_sim, seed=s, direction=1),
                }
            )
    return out


# --------------------------------------------------------------------------- study 2
def judge_tables(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    """Agreement with ground truth, self-drift, judge-judge disagreement and planted-flaw catch rates."""
    by: dict[tuple[str, str], dict[str, dict[int, int | None]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[str, dict[str, Any]] = {}
    for j in judgments:
        by[(j["judge"], j["mode"])][j["item"]][j["repeat"]] = j["verdict"]
        meta[j["item"]] = {"kind": j["kind"], "truth": j["truth"], "domain": j["domain"], "task": j["task"]}
    out: dict[str, Any] = {"agreement": [], "drift": [], "planted": [], "judge_vs_judge": [], "unparseable": {}}
    for (judge, mode), items in sorted(by.items()):
        unparse = sum(v is None for reps in items.values() for v in reps.values())
        out["unparseable"][f"{judge}/{mode}"] = unparse
        orig = {i: r for i, r in items.items() if meta[i]["kind"] == "original"}
        for which in ("repeat0", "majority"):
            truth, pred = [], []
            for i, reps in orig.items():
                v = reps.get(0) if which == "repeat0" else _majority(reps)
                if v is None:
                    v = 0  # an unparseable verdict counts as not-pass
                truth.append(meta[i]["truth"])
                pred.append(v)
            if truth:
                a = stats.agreement_metrics(truth, pred)
                a["kappa_ci"] = list(stats.kappa_ci(truth, pred, seed=7))
                out["agreement"].append({"judge": judge, "mode": mode, "verdict_from": which, **a})
        # self-drift across repeats on the original trajectories
        reps_n = max((len(r) for r in orig.values()), default=0)
        if reps_n >= 2:
            changed = 0
            pair_dis = []
            col_rates = defaultdict(list)
            for reps in orig.values():
                vs = [0 if reps.get(r) is None else reps[r] for r in range(reps_n) if r in reps]
                changed += len(set(vs)) > 1
                pair_dis.append(np.mean([x != y for x, y in itertools.combinations(vs, 2)]) if len(vs) > 1 else 0.0)
                for r, v in enumerate(vs):
                    col_rates[r].append(v)
            rates = [float(np.mean(v)) for v in col_rates.values()]
            out["drift"].append(
                {
                    "judge": judge,
                    "mode": mode,
                    "items": len(orig),
                    "repeats": reps_n,
                    "items_with_any_change": changed,
                    "share_items_changed": changed / len(orig) if orig else float("nan"),
                    "share_items_changed_ci": list(stats.wilson(changed, len(orig))),
                    "mean_pairwise_disagreement": float(np.mean(pair_dis)) if pair_dis else float("nan"),
                    "judged_pass_rate_per_repeat": rates,
                    "judged_pass_rate_range": (max(rates) - min(rates)) if rates else float("nan"),
                }
            )
        # planted flaws
        for kind in ("wrong_argument", "extra_write", "skipped_verification"):
            pk = {i: r for i, r in items.items() if meta[i]["kind"] == kind}
            if not pk:
                continue
            caught0 = sum(1 for r in pk.values() if (r.get(0) or 0) == 0)
            caught_m = sum(1 for r in pk.values() if (_majority(r) or 0) == 0)
            out["planted"].append(
                {
                    "judge": judge,
                    "mode": mode,
                    "kind": kind,
                    "n": len(pk),
                    "caught_repeat0": caught0,
                    "catch_rate": caught0 / len(pk),
                    "catch_rate_ci": list(stats.wilson(caught0, len(pk))),
                    "caught_majority": caught_m,
                }
            )
    judges = sorted({j for j, _ in by})
    modes = sorted({m for _, m in by})
    for mode in modes:
        for a, b in itertools.combinations(judges, 2):
            ia, ib = by.get((a, mode), {}), by.get((b, mode), {})
            common = sorted(i for i in set(ia) & set(ib) if meta[i]["kind"] == "original")
            va = [ia[i].get(0) or 0 for i in common]
            vb = [ib[i].get(0) or 0 for i in common]
            if common:
                out["judge_vs_judge"].append(
                    {
                        "mode": mode,
                        "a": a,
                        "b": b,
                        "n": len(common),
                        "disagreement": float(np.mean([x != y for x, y in zip(va, vb, strict=True)])),
                        "kappa": stats.cohen_kappa(va, vb),
                    }
                )
    return out


def _majority(reps: dict[int, int | None]) -> int | None:
    vs = [v for v in reps.values() if v is not None]
    if not vs:
        return None
    return int(sum(vs) * 2 > len(vs))


# --------------------------------------------------------------------------- study 3
def cost_latency(traces: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in traces if r.get("error") is None and r.get("usage")]
    agent_cost = [r["usage"]["agent"]["cost_usd"] for r in ok]
    user_cost = [r["usage"]["user"]["cost_usd"] for r in ok]
    tok_in = [
        r["usage"]["agent"]["input_tokens"] + r["usage"]["agent"]["cache_read"] + r["usage"]["agent"]["cache_write"]
        for r in ok
    ]
    tok_out = [r["usage"]["agent"]["output_tokens"] for r in ok]
    calls = [r["usage"]["agent"]["calls"] for r in ok]
    agent_time = [r["usage"]["agent"]["model_latency_s"] for r in ok]
    turns = [x for r in ok for x in r.get("turn_latency_s") or []]
    successes = sum(1 for r in ok if r["reward"] >= 1.0)
    return {
        "conversations": len(ok),
        "agent_calls_per_conversation": float(np.mean(calls)) if calls else float("nan"),
        "agent_input_tokens_per_conversation": float(np.mean(tok_in)) if tok_in else float("nan"),
        "agent_output_tokens_per_conversation": float(np.mean(tok_out)) if tok_out else float("nan"),
        "agent_cost_per_conversation": float(np.mean(agent_cost)) if agent_cost else float("nan"),
        "user_sim_cost_per_conversation": float(np.mean(user_cost)) if user_cost else float("nan"),
        "agent_cost_per_success": (sum(agent_cost) / successes) if successes else float("nan"),
        "agent_time_per_conversation_p50_s": stats.percentile(agent_time, 50),
        "agent_time_per_conversation_p95_s": stats.percentile(agent_time, 95),
        "turn_latency_p50_s": stats.percentile(turns, 50),
        "turn_latency_p95_s": stats.percentile(turns, 95),
    }


def per_task_value(traces: list[dict[str, Any]], fn: Any) -> dict[str, float]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in traces:
        if r.get("error") is None and r.get("usage"):
            by[r["task"]].append(fn(r))
    return {t: float(np.mean(v)) for t, v in by.items()}


# --------------------------------------------------------------------------- error analysis
def gold_write_names(task: dict[str, Any]) -> list[str]:
    return [a["name"] for a in (task.get("evaluation_criteria") or {}).get("actions") or [] if a["name"] in WRITES]


def classify_failure(r: dict[str, Any], task: dict[str, Any]) -> str:
    if r.get("reward") is None:
        return "harness_error"
    if r["termination"] not in ("user_stop", "agent_stop"):
        return "conversation_did_not_finish"
    gold = Counter(gold_write_names(task))
    made = Counter(
        t["name"]
        for i, m in enumerate(r["messages"])
        for t in (m.get("tool_calls") or [])
        if t["name"] in WRITES and not _errored(r["messages"], t["id"])
    )
    if r.get("db_match") is False:
        if not gold and made:
            return "unrequested_or_forbidden_write"
        if gold and not made:
            transferred = any(
                t["name"] == "transfer_to_human_agents" for m in r["messages"] for t in (m.get("tool_calls") or [])
            )
            return "transferred_instead_of_acting" if transferred else "required_write_not_made"
        if set(made) != set(gold):
            return "wrong_write_tool"
        if sum(made.values()) > sum(gold.values()):
            return "extra_write"
        if sum(made.values()) < sum(gold.values()):
            return "required_write_not_made"
        return "wrong_write_arguments"
    if r.get("communicate_ok") is False:
        return "required_information_not_communicated"
    return "other"


def _errored(messages: list[dict[str, Any]], call_id: str) -> bool:
    return any(m["role"] == "tool" and m.get("tool_call_id") == call_id and m.get("error") for m in messages)


def load_tasks(data_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for d in ("retail", "airline"):
        for t in json.loads((data_dir / "tau2" / "domains" / d / "tasks.json").read_text()):
            out[f"{d}:{t['id']}"] = t
    return out
