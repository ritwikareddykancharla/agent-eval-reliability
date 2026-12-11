"""Compute the three studies' results from bench/raw/ and write bench/results/*.json.

uv run python bench/analyze.py [--n-sim 2000]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalrel import analysis as A  # noqa: E402
from evalrel import stats  # noqa: E402
from evalrel.arms import ARMS  # noqa: E402
from evalrel.pricing import (  # noqa: E402
    AGENT_MODEL,
    JUDGE_QWEN,
    JUDGE_SONNET,
    PRICE_SOURCES,
    PRICES_READ_ON,
    USER_SIM_MODEL,
    price_table,
)
from evalrel.runner import load_traces  # noqa: E402
from evalrel.tasks import selection_report  # noqa: E402
from evalrel.tau2env import DATA_DIR  # noqa: E402

RAW = ROOT / "bench" / "raw"
RES = ROOT / "bench" / "results"
TRACES = ROOT / "bench" / "traces"


def clean(o):
    """NaN and infinity are not valid JSON; write them as null."""
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False))


def now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def common_meta() -> dict:
    return {
        "generated": now(),
        "tau2": {"release": "v2.0.0", "commit": "989d3285ae669e49503324bdb9981bf14fccedeb"},
        "agent_model": AGENT_MODEL,
        "user_simulator_model": USER_SIM_MODEL,
        "user_simulator_temperature": 0.0,
        "agent_temperature": "not settable (Bedrock rejects temperature for this model); provider default sampling",
        "reward": "tau2 v2.0.0 reward with EvaluationType.ALL: DB state match x communicate check (substring scorer); "
        "the 40 tasks have no LLM-graded component",
        "region": "us-west-2",
    }


def study1(n_sim: int) -> dict:
    base = load_traces(RAW / "baseline.jsonl")
    m5 = A.complete(A.outcome_matrix(base, 5), 5)
    out = {**common_meta(), "study": "noise"}
    out["task_selection"] = selection_report(DATA_DIR)
    out["harness_errors"] = sum(1 for r in base if r.get("error") is not None)
    out["pass_k"] = stats.pass_k_table(m5, [1, 2, 3, 4, 5])
    out["pass_k_by_domain"] = {d: stats.pass_k_table(A.by_domain(m5, d), [1, 5]) for d in ("retail", "airline")}
    out["matrix"] = m5
    out["single_run_spread"] = A.single_run_spread(m5)
    conds = {}
    for arm in ("baseline", "agent_fixed", "user_fixed"):
        tr = load_traces(RAW / f"{arm}.jsonl")
        if tr:
            conds[arm] = {
                **A.noise_condition(tr, 5),
                "description": ARMS[arm].description,
                "memo_hit_share": _memo_share(tr, arm),
            }
    out["conditions"] = conds
    out["flip_rate_by_domain"] = {d: stats.flip_rate(A.by_domain(m5, d)) for d in ("retail", "airline")}
    out["divergence"] = A.divergence_attribution(base)
    ps = stats.shrunk_task_probs(m5)
    out["mdd_model"] = (
        "paired two-sided z-test at alpha 0.05 on per-task success-rate differences; agent B = agent A "
        "shifted by a constant on the logit scale (down for a regression, up for an improvement); per-task probabilities from the baseline (5 trials, "
        "Beta prior of strength 1 at the pooled rate); tasks resampled with replacement; "
        f"{n_sim} simulations per point; smallest difference in steps of 0.01 with power >= 0.8"
    )
    out["mdd_direction"] = (
        "mdd is the smallest drop in pass^1 (a regression) detected with 80% power; mdd_rise is the smallest rise, "
        "NaN when the room between the baseline and 100% is smaller than any detectable rise"
    )
    sizes = sorted({20, 40, 80, 160, 320, 640, len(m5)})
    out["mdd_grid"] = A.mdd_grid(ps, sizes, [1, 3, 5, 10], n_sim=n_sim, seed=500)
    # headline values are the grid cells for the task count actually used, so every figure agrees
    here = {r["k"]: r for r in out["mdd_grid"] if r["n_tasks"] == len(m5)}
    out["mdd_headline"] = {f"k{k}": here[k]["mdd"] for k in (1, 3, 5)}
    out["mdd_rise_headline"] = {f"k{k}": here[k]["mdd_rise"] for k in (1, 3, 5)}
    return out


def _memo_share(traces: list[dict], arm: str) -> float | None:
    if not ARMS[arm].memo_models:
        return None
    who = "agent" if AGENT_MODEL in ARMS[arm].memo_models else "user"
    calls = sum(r["usage"][who]["calls"] for r in traces if r.get("usage"))
    hits = sum(r["usage"][who]["memo_hits"] for r in traces if r.get("usage"))
    return hits / calls if calls else None


def study2() -> dict:
    out = {
        **common_meta(),
        "study": "judges",
        "judges": {"sonnet-5.5": JUDGE_SONNET, "qwen3-235b": JUDGE_QWEN},
        "judge_settings": {
            "sonnet-5.5": "provider default sampling (temperature rejected), thinking off "
            "(thinking type between_tools), max 400 output tokens",
            "qwen3-235b": "temperature 0, max 400 output tokens",
        },
    }
    path = RAW / "judgments.jsonl"
    js = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    out.update(A.judge_tables(js))
    planted = (
        [json.loads(line) for line in (RAW / "planted.jsonl").read_text().splitlines()]
        if (RAW / "planted.jsonl").exists()
        else []
    )
    out["planted_summary"] = (
        json.loads((RAW / "planted_summary.json").read_text()) if (RAW / "planted_summary.json").exists() else {}
    )
    tau2_catch = defaultdict(lambda: [0, 0])
    for p in planted:
        tau2_catch[p["kind"]][0] += int(p["tau2_reward_after_edit"] < 1.0)
        tau2_catch[p["kind"]][1] += 1
    out["tau2_reward_on_planted"] = {k: {"caught": c, "n": n, "catch_rate": c / n} for k, (c, n) in tau2_catch.items()}
    cost = defaultdict(lambda: {"calls": 0, "cost_usd": 0.0, "latency": []})
    for j in js:
        c = cost[f"{j['judge']}/{j['mode']}"]
        c["calls"] += 1
        c["cost_usd"] += j["cost_usd"]
        c["latency"].append(j["latency_s"])
    out["judge_cost"] = {
        k: {
            "calls": v["calls"],
            "cost_usd": v["cost_usd"],
            "cost_per_call": v["cost_usd"] / v["calls"],
            "latency_p50_s": stats.percentile(v["latency"], 50),
            "latency_p95_s": stats.percentile(v["latency"], 95),
        }
        for k, v in cost.items()
    }
    return out


def study3(mdd_k3: float) -> dict:
    out = {**common_meta(), "study": "designs", "k": 3}
    arms = {
        "baseline": [r for r in load_traces(RAW / "baseline.jsonl") if r["trial"] < 3],
        "router": load_traces(RAW / "router.jsonl"),
        "guarded": load_traces(RAW / "guarded.jsonl"),
    }
    mats = {a: A.complete(A.outcome_matrix(t, 3), 3) for a, t in arms.items() if t}
    out["designs"] = {}
    for a, m in mats.items():
        out["designs"][a] = {
            "description": ARMS[a].description,
            "n_tasks": len(m),
            "pass_k": stats.pass_k_table(m, [1, 2, 3]),
            "pass1_by_domain": {d: stats.pass_hat_k(A.by_domain(m, d), 1) for d in ("retail", "airline")},
            "harness_errors": sum(1 for r in arms[a] if r.get("error") is not None),
            **A.cost_latency(arms[a]),
        }
    out["paired_vs_baseline"] = {}
    for a in ("router", "guarded"):
        if a not in mats:
            continue
        p1 = stats.paired_diff(mats["baseline"], mats[a], seed=11)
        p3 = stats.paired_pass_k_diff(mats["baseline"], mats[a], 3, seed=12)
        cost = stats.paired_diff_values(
            A.per_task_value(arms["baseline"], lambda r: r["usage"]["agent"]["cost_usd"]),
            A.per_task_value(arms[a], lambda r: r["usage"]["agent"]["cost_usd"]),
            seed=13,
        )
        toks = stats.paired_diff_values(
            A.per_task_value(
                arms["baseline"],
                lambda r: (
                    r["usage"]["agent"]["input_tokens"]
                    + r["usage"]["agent"]["cache_read"]
                    + r["usage"]["agent"]["cache_write"]
                ),
            ),
            A.per_task_value(
                arms[a],
                lambda r: (
                    r["usage"]["agent"]["input_tokens"]
                    + r["usage"]["agent"]["cache_read"]
                    + r["usage"]["agent"]["cache_write"]
                ),
            ),
            seed=14,
        )
        lat = stats.paired_diff_values(
            A.per_task_value(arms["baseline"], lambda r: r["usage"]["agent"]["model_latency_s"]),
            A.per_task_value(arms[a], lambda r: r["usage"]["agent"]["model_latency_s"]),
            seed=15,
        )
        out["paired_vs_baseline"][a] = {
            "pass1": {**p1, "inside_mdd": abs(p1["diff"]) < mdd_k3, "ci_includes_zero": p1["lo"] <= 0 <= p1["hi"]},
            "pass3": {**p3, "ci_includes_zero": p3["lo"] <= 0 <= p3["hi"]},
            "agent_cost_per_conversation": cost,
            "agent_input_tokens_per_conversation": toks,
            "agent_time_per_conversation_s": lat,
        }
    out["mdd_pass1_at_k3"] = mdd_k3
    g = arms.get("guarded") or []
    rules = Counter(b["rule"].split(".")[0][:90] for r in g for b in r.get("guard_blocks") or [])
    with_block = [r for r in g if r.get("guard_blocks") and r.get("reward") is not None]
    out["guard"] = {
        "conversations": len(g),
        "conversations_with_a_block": len(with_block),
        "blocks": sum(len(r.get("guard_blocks") or []) for r in g),
        "pass_rate_when_blocked": float(np.mean([r["reward"] >= 1 for r in with_block])) if with_block else None,
        "blocks_by_rule": dict(rules.most_common()),
    }
    rt = arms.get("router") or []
    out["router"] = {
        "routing_calls": sum(len(r.get("routes") or []) for r in rt),
        "specialists_used": dict(Counter(x for r in rt for x in r.get("routes") or [])),
        "conversations_with_a_switch": sum(1 for r in rt if len(set(r.get("routes") or [])) > 1),
    }
    return out


def error_analysis(tasks: dict) -> dict:
    out = {"generated": now(), "by_arm": {}, "examples": {}}
    TRACES.mkdir(parents=True, exist_ok=True)
    for f in TRACES.glob("*.json"):
        f.unlink()
    for arm in ("baseline", "router", "guarded"):
        tr = load_traces(RAW / f"{arm}.jsonl")
        if arm == "baseline":
            tr = [r for r in tr if r["trial"] < 3]
        fails = [r for r in tr if r.get("reward") is None or r["reward"] < 1.0]
        cats = Counter()
        for r in fails:
            c = A.classify_failure(r, tasks[r["task"]])
            r["_cat"] = c
            cats[c] += 1
        out["by_arm"][arm] = {"failures": len(fails), "conversations": len(tr), "categories": dict(cats.most_common())}
        for c in cats:
            ex = [r for r in fails if r["_cat"] == c][:3]
            for r in ex:
                name = f"{arm}__{r['task'].replace(':', '-')}__t{r['trial']}__{c}.json"
                small = {
                    k: r[k]
                    for k in ("run_id", "arm", "task", "trial", "reward", "db_match", "communicate", "termination")
                }
                small["category"] = c
                small["db"] = r.get("db")
                small["guard_blocks"] = r.get("guard_blocks")
                small["messages"] = [_shrink(m) for m in r.get("messages") or []]
                (TRACES / name).write_text(json.dumps(small, indent=1))
                out["examples"].setdefault(f"{arm}/{c}", []).append(f"bench/traces/{name}")
    return out


def _shrink(m: dict) -> dict:
    m = {k: v for k, v in m.items() if k != "ts"}
    if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 600:
        m["content"] = m["content"][:600] + " ...[truncated]"
    return m


def spend() -> dict:
    rows = [json.loads(line) for line in (RAW / "spend_ledger.jsonl").read_text().splitlines() if line.strip()]
    by = defaultdict(float)
    for r in rows:
        rid = r.get("run_id") or ""
        if rid.startswith("judge|"):
            key = "judges/" + rid.split("|")[1]
        elif rid.startswith(("pilot", "smoke")) or "|" not in rid:
            key = "pilot_and_smoke"
        else:
            key = "simulations/" + rid.split("|")[0]
        by[key] += r["cost_usd"]
    pilot = [
        json.loads(line)
        for f in ("pilot_baseline", "pilot_router", "pilot_guarded")
        if (RAW / f"{f}.jsonl").exists()
        for line in (RAW / f"{f}.jsonl").read_text().splitlines()
    ]
    # pilot conversations used the same run ids as the full run; move their cost to the pilot line
    for p in pilot:
        c = p["usage"]["agent"]["cost_usd"] + p["usage"]["user"]["cost_usd"]
        by[f"simulations/{p['arm']}"] -= c
        by["pilot_and_smoke"] += c
    by = defaultdict(float, {k: round(v, 6) for k, v in by.items()})
    per_conv = (
        float(np.mean([p["usage"]["agent"]["cost_usd"] + p["usage"]["user"]["cost_usd"] for p in pilot]))
        if pilot
        else None
    )
    return {
        "generated": now(),
        "bedrock_total_usd": sum(by.values()),
        "by_component": dict(sorted(by.items())),
        "hf_jobs_usd": 0.0,
        "cap_usd": 35.0,
        "prices_usd_per_1m_tokens": price_table(),
        "prices_read_on": PRICES_READ_ON,
        "price_sources": PRICE_SOURCES,
        "pilot": {
            "conversations": len(pilot),
            "mean_cost_per_conversation_usd": per_conv,
            "planned_conversations": 40 * 5 * 3 + 40 * 3 * 2,
            "estimate_before_full_run_usd": (per_conv or 0) * (40 * 5 * 3 + 40 * 3 * 2),
            "note": "estimated from 18 pilot conversations (6 tasks x 3 designs) before the full run; memoised arms "
            "cost less than the estimate because repeated inputs are not sent",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sim", type=int, default=2000)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    s1 = study1(args.n_sim)
    dump(RES / "study1_noise.json", s1)
    s2 = study2()
    dump(RES / "study2_judges.json", s2)
    s3 = study3(s1["mdd_headline"]["k3"])
    dump(RES / "study3_designs.json", s3)
    tasks = A.load_tasks(DATA_DIR)
    dump(RES / "error_analysis.json", error_analysis(tasks))
    dump(RES / "spend.json", spend())
    print("wrote", sorted(p.name for p in RES.glob("*.json")))


if __name__ == "__main__":
    main()
