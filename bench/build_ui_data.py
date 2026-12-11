"""Copy results and traces into ui/data/ for the static viewer.

    uv run python bench/build_ui_data.py

Writes ui/data/summary.json (the five results files), ui/data/grid.json (task-by-trial outcomes
for each arm) and one ui/data/traces/<arm>/<task>_t<trial>.json per conversation (messages with
long tool outputs shortened, database diff, reward parts and, for graded baseline trials, every
judge verdict).
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalrel.runner import load_traces  # noqa: E402

RAW = ROOT / "bench" / "raw"
RES = ROOT / "bench" / "results"
UI = ROOT / "ui" / "data"
ARMS = [("baseline", 5), ("agent_fixed", 5), ("user_fixed", 5), ("router", 3), ("guarded", 3)]
TOOL_CHARS = 700


def shrink(m: dict) -> dict:
    out = {k: v for k, v in m.items() if k not in ("ts",)}
    c = out.get("content")
    if m.get("role") == "tool" and isinstance(c, str) and len(c) > TOOL_CHARS:
        out["content"] = c[:TOOL_CHARS] + f" ... [{len(c) - TOOL_CHARS} more characters]"
    return out


def main() -> None:
    if UI.exists():
        shutil.rmtree(UI)
    (UI / "traces").mkdir(parents=True)
    summary = {}
    for name in ("study1_noise", "study2_judges", "study3_designs", "error_analysis", "spend", "pilot_estimate"):
        p = RES / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            d.pop("matrix", None)
            summary[name] = d
    (UI / "summary.json").write_text(json.dumps(summary, separators=(",", ":")))

    verdicts: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    reasons: dict[str, dict[str, str]] = defaultdict(dict)
    jpath = RAW / "judgments.jsonl"
    if jpath.exists():
        for line in jpath.read_text().splitlines():
            j = json.loads(line)
            if j["kind"] != "original":
                continue
            key = f"{j['judge']}/{j['mode']}"
            verdicts[j["item"]][key].append((j["repeat"], j["verdict"]))
            if j["repeat"] == 0:
                reasons[j["item"]][key] = j["reason"]

    grid = []
    for arm, k in ARMS:
        traces = [r for r in load_traces(RAW / f"{arm}.jsonl") if r["trial"] < k]
        if not traces:
            continue
        (UI / "traces" / arm).mkdir()
        by_task: dict[str, list] = defaultdict(lambda k=k: [None] * k)
        for r in traces:
            ok = None if r.get("reward") is None else int(r["reward"] >= 1.0)
            by_task[r["task"]][r["trial"]] = ok
            fname = f"{r['task'].replace(':', '-')}_t{r['trial']}.json"
            judged = {key: [v for _, v in sorted(vs)] for key, vs in sorted(verdicts.get(r["run_id"], {}).items())}
            detail = {
                "run_id": r["run_id"],
                "task": r["task"],
                "trial": r["trial"],
                "reward": r.get("reward"),
                "db_match": r.get("db_match"),
                "communicate": r.get("communicate"),
                "termination": r.get("termination"),
                "error": r.get("error"),
                "db": r.get("db"),
                "guard_blocks": r.get("guard_blocks") or [],
                "routes": r.get("routes") or [],
                "cost_usd": round(r["usage"]["agent"]["cost_usd"] + r["usage"]["user"]["cost_usd"], 5)
                if r.get("usage")
                else None,
                "judges": judged,
                "judge_reasons": reasons.get(r["run_id"], {}),
                "messages": [shrink(m) for m in r.get("messages") or []],
            }
            (UI / "traces" / arm / fname).write_text(json.dumps(detail, separators=(",", ":")))
        rows = [{"task": t, "outcomes": v} for t, v in sorted(by_task.items())]
        grid.append({"arm": arm, "k": k, "rows": rows})
    (UI / "grid.json").write_text(json.dumps(grid, separators=(",", ":")))
    size = sum(p.stat().st_size for p in UI.rglob("*") if p.is_file())
    print(f"ui/data: {len(list(UI.rglob('*.json')))} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
