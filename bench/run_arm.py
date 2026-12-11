"""Run one arm of the benchmark on Bedrock and append traces to bench/raw/<arm>.jsonl.

uv run python bench/run_arm.py --arm baseline --k 5 [--tasks retail:12,airline:2] [--limit 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalrel.arms import ARMS  # noqa: E402
from evalrel.gateway import Ledger, total_spend  # noqa: E402
from evalrel.runner import ArmRunner  # noqa: E402
from evalrel.tasks import TaskRef, select_tasks  # noqa: E402
from evalrel.tau2env import ensure_data_dir  # noqa: E402

LEDGER = ROOT / "bench" / "raw" / "spend_ledger.jsonl"
SPEND_CAP = 35.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--tasks", default="", help="comma-separated domain:id; default is the 40-task selection")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N tasks of each domain")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=8, help="concurrent model requests in this process")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1, help="split tasks across processes (tau2 is CPU-bound)")
    ap.add_argument("--out", default="")
    ap.add_argument("--cap", type=float, default=SPEND_CAP)
    args = ap.parse_args()

    data_dir = ensure_data_dir()
    if args.tasks:
        refs = [TaskRef(*t.split(":")) for t in args.tasks.split(",")]
    else:
        refs = select_tasks(data_dir)
        if args.limit:
            refs = [r for d in ("retail", "airline") for r in [x for x in refs if x.domain == d][: args.limit]]
    refs = [r for i, r in enumerate(refs) if i % args.nshards == args.shard]
    out = Path(args.out) if args.out else ROOT / "bench" / "raw" / f"{args.arm}.jsonl"
    if args.nshards > 1:
        out = out.with_name(f"{out.stem}.shard{args.shard}.jsonl")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(LEDGER, prior_spend=total_spend(LEDGER))
    print(f"prior spend ${ledger.prior_spend:.2f}, cap ${args.cap:.2f}, {len(refs)} tasks x k={args.k}", flush=True)
    runner = ArmRunner(
        ARMS[args.arm],
        out,
        ledger,
        spend_cap_usd=args.cap,
        memo_dir=ROOT / "bench" / "raw" / "memo",
        max_concurrency=args.concurrency,
    )
    runner.run(refs, args.k, workers=args.workers)
    print(f"done; total spend ${ledger.spend():.2f}", flush=True)


if __name__ == "__main__":
    main()
