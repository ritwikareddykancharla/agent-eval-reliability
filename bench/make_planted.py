"""Plant flaws into recorded passing trajectories (see src/evalrel/mutations.py).

For each task, the lowest-numbered baseline trial that tau2 scored as a pass is the source. All
three mutations are attempted on it; a mutation that does not apply (for example no write call,
or no alternative argument that still executes) is skipped and counted.

    uv run python bench/make_planted.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalrel.mutations import KINDS, MUTATORS  # noqa: E402
from evalrel.runner import load_traces  # noqa: E402

RAW = ROOT / "bench" / "raw"


def main() -> None:
    traces = [r for r in load_traces(RAW / "baseline.jsonl") if r.get("error") is None and r.get("reward") == 1.0]
    sources: dict[str, dict] = {}
    for r in sorted(traces, key=lambda r: (r["task"], r["trial"])):
        sources.setdefault(r["task"], r)
    out = []
    skipped = {k: 0 for k in KINDS}
    for task, src in sorted(sources.items()):
        for kind in KINDS:
            m = MUTATORS[kind](src["domain"], src["task_id"], src["messages"])
            if m is None:
                skipped[kind] += 1
                continue
            out.append(
                {
                    "item": f"planted|{kind}|{src['run_id']}",
                    "kind": kind,
                    "source": src["run_id"],
                    "domain": src["domain"],
                    "task": task,
                    "planted_label": 0,
                    "tau2_reward_after_edit": m["tau2"]["reward"],
                    "tau2_db_match_after_edit": m["tau2"]["db_match"],
                    "edit": m["edit"],
                    "messages": m["messages"],
                }
            )
    (RAW / "planted.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    summary = {
        "source_trajectories": len(sources),
        "planted": {k: sum(o["kind"] == k for o in out) for k in KINDS},
        "not_applicable": skipped,
    }
    (RAW / "planted_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
