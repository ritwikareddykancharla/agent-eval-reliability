"""Study 2: grade recorded trajectories with two LLM judges in two modes, five times each.

Items are the baseline arm's trajectories (ground truth: tau2's reward) and the planted flaws
(bench/raw/planted.jsonl, ground truth: FAIL). Output: bench/raw/judgments.jsonl, resumable.

    uv run python bench/run_judges.py [--repeats 5] [--limit N] [--items-file ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalrel.gateway import total_spend  # noqa: E402
from evalrel.judge import MODES, BedrockJudgeClient, render, system_prompt  # noqa: E402
from evalrel.pricing import JUDGE_QWEN, JUDGE_SONNET  # noqa: E402
from evalrel.runner import load_traces  # noqa: E402
from evalrel.tau2env import DATA_DIR  # noqa: E402

RAW = ROOT / "bench" / "raw"
OUT = RAW / "judgments.jsonl"
LEDGER = RAW / "spend_ledger.jsonl"
JUDGES = {"sonnet-5.5": JUDGE_SONNET, "qwen3-235b": JUDGE_QWEN}


def load_items(limit: int = 0, trials: int = 3) -> list[dict]:
    items = []
    for r in load_traces(RAW / "baseline.jsonl"):
        if r.get("error") is None and r.get("reward") is not None and r["trial"] < trials:
            items.append(
                {
                    "item": r["run_id"],
                    "kind": "original",
                    "domain": r["domain"],
                    "task": r["task"],
                    "truth": int(r["reward"] >= 1.0),
                    "messages": r["messages"],
                }
            )
    planted = RAW / "planted.jsonl"
    if planted.exists():
        for line in planted.read_text().splitlines():
            p = json.loads(line)
            items.append(
                {
                    "item": p["item"],
                    "kind": p["kind"],
                    "domain": p["domain"],
                    "task": p["task"],
                    "truth": 0,
                    "messages": p["messages"],
                }
            )
    return items[:limit] if limit else items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="concurrent requests per judge (1 keeps the total at 8 while 6 simulation workers run)",
    )
    ap.add_argument("--trials", type=int, default=3, help="baseline trials per task to grade")
    ap.add_argument("--cap", type=float, default=35.0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--judges", default=",".join(JUDGES))
    args = ap.parse_args()

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            j = json.loads(line)
            done.add((j["item"], j["judge"], j["mode"], j["repeat"]))
    policies = {d: (DATA_DIR / "tau2" / "domains" / d / "policy.md").read_text() for d in ("retail", "airline")}
    items = load_items(args.limit, args.trials)
    lock = threading.Lock()
    spent = [total_spend(LEDGER)]
    print(f"{len(items)} items, prior spend ${spent[0]:.2f}", flush=True)

    def work(client: BedrockJudgeClient, jname: str, it: dict, mode: str) -> None:
        system = system_prompt(it["domain"], policies[it["domain"]])
        user = render(it["messages"], mode)
        for rep in range(args.repeats):
            if (it["item"], jname, mode, rep) in done:
                continue
            if spent[0] >= args.cap:
                raise RuntimeError(f"spend cap reached: ${spent[0]:.2f}")
            v = client.judge(system, user, cache_user=True)
            rec = {
                "item": it["item"],
                "kind": it["kind"],
                "domain": it["domain"],
                "task": it["task"],
                "truth": it["truth"],
                "judge": jname,
                "mode": mode,
                "repeat": rep,
                "verdict": v.verdict,
                "reason": v.reason,
                "first_error": v.first_error,
                "raw": v.raw,
                "input_tokens": v.input_tokens,
                "output_tokens": v.output_tokens,
                "cache_read": v.cache_read,
                "cache_write": v.cache_write,
                "latency_s": v.latency_s,
                "cost_usd": v.cost_usd,
            }
            with lock:
                spent[0] += v.cost_usd
                with out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                with LEDGER.open("a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "run_id": f"judge|{jname}|{mode}|{it['item']}|{rep}",
                                "model": client.model,
                                "input_tokens": v.input_tokens,
                                "output_tokens": v.output_tokens,
                                "cache_read": v.cache_read,
                                "cache_write": v.cache_write,
                                "latency_s": v.latency_s,
                                "cost_usd": v.cost_usd,
                                "memo_hit": False,
                            }
                        )
                        + "\n"
                    )

    # one pool per judge, so each judge always has `concurrency` requests in flight
    names = args.judges.split(",")
    pools = {j: ThreadPoolExecutor(max_workers=args.concurrency) for j in names}
    futs = []
    for jname in names:
        client = BedrockJudgeClient(JUDGES[jname], semaphore=threading.BoundedSemaphore(args.concurrency))
        for it in items:
            for mode in MODES:
                futs.append(pools[jname].submit(work, client, jname, it, mode))
    for n, f in enumerate(as_completed(futs), 1):
        f.result()
        if n % 50 == 0:
            print(f"{n}/{len(futs)} item-modes done, spend ${spent[0]:.2f}", flush=True)
    for p in pools.values():
        p.shutdown()
    print(f"done, spend ${spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
