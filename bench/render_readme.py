"""Write the results tables into README.md from bench/results/*.json.

Each table sits between `<!-- results:NAME -->` and `<!-- /results:NAME -->` markers; text outside
the markers is left alone. CI re-runs this script and fails if README.md changes.

    uv run python bench/render_readme.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"
README = ROOT / "README.md"
ARM = {
    "baseline": "Baseline",
    "agent_fixed": "Agent fixed",
    "user_fixed": "User fixed",
    "router": "Router",
    "guarded": "Guarded",
}
JUDGE = {"sonnet-5.5": "Sonnet 5.5", "qwen3-235b": "Qwen3-235B"}
MODE = {"final": "final reply", "trajectory": "full trajectory"}
KIND = {
    "wrong_argument": "Wrong tool argument",
    "extra_write": "Extra unrequested write",
    "skipped_verification": "Skipped verification",
}


def bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct(x, d=1) -> str:
    return "n/a" if bad(x) else f"{100 * x:.{d}f}%"


def pp(x, d=1) -> str:
    return "n/a" if bad(x) else f"{100 * x:+.{d}f} pp"


def f(x, d=2) -> str:
    return "n/a" if bad(x) else f"{x:.{d}f}"


def usd(x, d=4) -> str:
    return "n/a" if bad(x) else f"${x:.{d}f}"


def ci(lo, hi, fmt=pct) -> str:
    return f"[{fmt(lo)}, {fmt(hi)}]"


def table(head: list[str], rows: list[list[str]], align: str = "") -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def load(name: str) -> dict:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def blocks() -> dict[str, str]:
    s1, s2, s3, sp, er, pe = (
        load(n)
        for n in ("study1_noise", "study2_judges", "study3_designs", "spend", "error_analysis", "pilot_estimate")
    )
    out: dict[str, str] = {}
    if s1:
        dom = s1["pass_k_by_domain"]
        rows = []
        for r in s1["pass_k"]:
            row = [f"pass^{r['k']}", pct(r["value"]), ci(r["lo"], r["hi"])]
            for d in ("retail", "airline"):
                m = next((x for x in dom[d] if x["k"] == r["k"]), None)
                row.append(pct(m["value"]) if m else "")
            rows.append(row)
        out["passk"] = table(["Metric", "All 40 tasks", "95% CI", "Retail", "Airline"], rows)
        rows = []
        for a in ("baseline", "agent_fixed", "user_fixed"):
            c = s1["conditions"].get(a)
            if not c:
                continue
            rows.append(
                [
                    ARM[a],
                    str(c["n_tasks"]),
                    pct(c["pass1"]),
                    f"{c['flipping_tasks']}/{c['n_tasks']}",
                    ci(*c["flip_rate_ci"], fmt=lambda x: pct(x, 0)),
                    f(c["within_task_variance"], 3),
                    ci(*c["within_task_variance_ci"], fmt=lambda x: f(x, 3)),
                    f(c["between_task_variance"], 3),
                    "n/a" if c["memo_hit_share"] is None else pct(c["memo_hit_share"], 0),
                ]
            )
        out["noise"] = table(
            [
                "Condition",
                "Tasks",
                "pass^1",
                "Tasks that flip",
                "95% CI",
                "Within-task variance",
                "95% CI",
                "Between-task variance",
                "Fixed party's calls reused",
            ],
            rows,
        )
        dv = s1["divergence"]
        by = dv["first_divergence_by"]
        byo = dv["first_divergence_by_when_outcomes_differ"]
        out["divergence"] = table(
            [
                "Pairs of baseline runs",
                "Identical",
                "First difference by agent",
                "by user simulator",
                "Outcome differs: agent first",
                "Outcome differs: user first",
            ],
            [
                [
                    str(dv["pairs"]),
                    str(dv["identical_pairs"]),
                    str(by.get("agent", 0)),
                    str(by.get("user", 0)),
                    str(byo.get("agent", 0)),
                    str(byo.get("user", 0)),
                ]
            ],
        )
        ks = sorted({r["k"] for r in s1["mdd_grid"]})
        ns = sorted({r["n_tasks"] for r in s1["mdd_grid"]})
        grid = {(r["n_tasks"], r["k"]): r for r in s1["mdd_grid"]}

        def cell(n, k):
            r = grid.get((n, k))
            if not r:
                return ""
            rise = "none" if bad(r.get("mdd_rise")) else pct(r["mdd_rise"], 0)
            return f"{pct(r['mdd'], 0)} / {rise}"

        out["mdd"] = table(
            ["Tasks"] + [f"k = {k}: drop / rise" for k in ks], [[str(n)] + [cell(n, k) for k in ks] for n in ns]
        )
        sr = s1["single_run_spread"]
        out["single"] = (
            f"Single runs (one column of the grid each) reported pass^1 of "
            f"{', '.join(pct(x) for x in sr['per_trial_pass_rate'])}."
        )
    if s2 and s2.get("agreement"):
        rows = []
        for a in s2["agreement"]:
            if a["verdict_from"] != "repeat0":
                continue
            rows.append(
                [
                    JUDGE[a["judge"]],
                    MODE[a["mode"]],
                    str(a["n"]),
                    f"{pct(a['precision_pass'], 0)} {ci(*a['precision_pass_ci'], fmt=lambda x: pct(x, 0))}",
                    f"{pct(a['recall_pass'], 0)} {ci(*a['recall_pass_ci'], fmt=lambda x: pct(x, 0))}",
                    f"{pct(a['recall_fail'], 0)} {ci(*a['recall_fail_ci'], fmt=lambda x: pct(x, 0))}",
                    f"{f(a['kappa'])} {ci(*a['kappa_ci'], fmt=f)}",
                    f"{pct(a['judged_pass_rate'], 0)} / {pct(a['true_pass_rate'], 0)}",
                ]
            )
        out["judges"] = table(
            [
                "Judge",
                "Mode",
                "n",
                "Precision (pass)",
                "Recall (pass)",
                "Recall (fail)",
                "Cohen's kappa",
                "Judged / true pass rate",
            ],
            rows,
            "llrrrrrr",
        )
        rows = [
            [
                JUDGE[x["judge"]],
                MODE[x["mode"]],
                f"{x['items_with_any_change']}/{x['items']}",
                ci(*x["share_items_changed_ci"], fmt=lambda v: pct(v, 0)),
                pct(x["mean_pairwise_disagreement"]),
                " ".join(pct(v, 0) for v in x["judged_pass_rate_per_repeat"]),
            ]
            for x in s2["drift"]
        ]
        out["drift"] = table(
            [
                "Judge",
                "Mode",
                "Verdict changed across 5 repeats",
                "95% CI",
                "Mean pairwise disagreement",
                "Judged pass rate, repeats 1-5",
            ],
            rows,
            "llrrrr",
        )
        out["jvj"] = table(
            ["Mode", "n", "Sonnet 5.5 vs Qwen3-235B disagree", "Kappa"],
            [[MODE[x["mode"]], str(x["n"]), pct(x["disagreement"]), f(x["kappa"])] for x in s2["judge_vs_judge"]],
        )
        cols = sorted({(p["judge"], p["mode"]) for p in s2["planted"]})
        rows = []
        for k in KIND:
            t = s2["tau2_reward_on_planted"].get(k)
            if not t:
                continue
            row = [KIND[k], str(t["n"]), pct(t["catch_rate"], 0)]
            for c in cols:
                p = next((x for x in s2["planted"] if x["kind"] == k and (x["judge"], x["mode"]) == c), None)
                row.append(f"{pct(p['catch_rate'], 0)} {ci(*p['catch_rate_ci'], fmt=lambda v: pct(v, 0))}" if p else "")
            rows.append(row)
        out["planted"] = table(["Flaw", "n", "tau2 reward"] + [f"{JUDGE[j]}, {MODE[m]}" for j, m in cols], rows)
        jc = s2.get("judge_cost", {})
        out["judgecost"] = table(
            ["Judge / mode", "Calls", "Cost", "Per call", "Latency p50", "p95"],
            [
                [
                    k,
                    str(v["calls"]),
                    usd(v["cost_usd"], 2),
                    usd(v["cost_per_call"]),
                    f"{f(v['latency_p50_s'], 1)} s",
                    f"{f(v['latency_p95_s'], 1)} s",
                ]
                for k, v in sorted(jc.items())
            ],
        )
    if s3 and s3.get("designs"):
        rows = []
        for a in ("baseline", "router", "guarded"):
            x = s3["designs"].get(a)
            if not x:
                continue
            pk = {r["k"]: r for r in x["pass_k"]}
            rows.append(
                [
                    ARM[a],
                    str(x["n_tasks"]),
                    f"{pct(pk[1]['value'])} {ci(pk[1]['lo'], pk[1]['hi'], lambda v: pct(v, 0))}",
                    f"{pct(pk[3]['value'])} {ci(pk[3]['lo'], pk[3]['hi'], lambda v: pct(v, 0))}",
                    f"{x['agent_input_tokens_per_conversation']:,.0f} / {x['agent_output_tokens_per_conversation']:,.0f}",
                    usd(x["agent_cost_per_conversation"]),
                    usd(x["agent_cost_per_success"]),
                    usd(x["user_sim_cost_per_conversation"]),
                    f"{f(x['turn_latency_p50_s'], 1)} / {f(x['turn_latency_p95_s'], 1)} s",
                    f"{f(x['agent_time_per_conversation_p50_s'], 0)} / {f(x['agent_time_per_conversation_p95_s'], 0)} s",
                    str(x["harness_errors"]),
                ]
            )
        out["designs"] = table(
            [
                "Design",
                "Tasks",
                "pass^1 [95% CI]",
                "pass^3 [95% CI]",
                "Agent tokens in / out",
                "Agent cost / conv.",
                "Agent cost / pass",
                "User-sim cost / conv.",
                "Turn latency p50 / p95",
                "Agent model time / conv. p50 / p95",
                "Harness errors",
            ],
            rows,
        )
        rows = []
        for a, v in s3["paired_vs_baseline"].items():
            rows.append(
                [
                    f"{ARM[a]} minus baseline",
                    f"{pp(v['pass1']['diff'])} {ci(v['pass1']['lo'], v['pass1']['hi'], pp)}",
                    "yes" if v["pass1"]["inside_mdd"] else "no",
                    f"{pp(v['pass3']['diff'])} {ci(v['pass3']['lo'], v['pass3']['hi'], pp)}",
                    f"{usd(v['agent_cost_per_conversation']['diff'])} {ci(v['agent_cost_per_conversation']['lo'], v['agent_cost_per_conversation']['hi'], usd)}",
                    f"{v['agent_input_tokens_per_conversation']['diff']:+,.0f}",
                    f"{f(v['agent_time_per_conversation_s']['diff'], 1)} s {ci(v['agent_time_per_conversation_s']['lo'], v['agent_time_per_conversation_s']['hi'], lambda z: f(z, 1))}",
                ]
            )
        out["paired"] = table(
            [
                "Comparison",
                "Δ pass^1 [95% CI]",
                f"Inside MDD ({pct(s3['mdd_pass1_at_k3'], 0)})?",
                "Δ pass^3 [95% CI]",
                "Δ agent cost / conv.",
                "Δ agent input tokens",
                "Δ agent model time / conv.",
            ],
            rows,
        )
    if er:
        cats = sorted({c for a in er["by_arm"].values() for c in a["categories"]})
        rows = [
            [c.replace("_", " ")]
            + [
                str(er["by_arm"][a]["categories"].get(c, 0)) if a in er["by_arm"] else ""
                for a in ("baseline", "router", "guarded")
            ]
            for c in cats
        ]
        rows.append(
            ["total failures / conversations"]
            + [
                f"{er['by_arm'][a]['failures']}/{er['by_arm'][a]['conversations']}" if a in er["by_arm"] else ""
                for a in ("baseline", "router", "guarded")
            ]
        )
        out["errors"] = table(["Failure category", "Baseline (runs 1-3)", "Router", "Guarded"], rows)
    if sp:
        rows = [[k, usd(v, 2)] for k, v in sp["by_component"].items()]
        rows.append(["Total Bedrock", usd(sp["bedrock_total_usd"], 2)])
        rows.append(["Hugging Face Jobs", usd(sp["hf_jobs_usd"], 2)])
        out["spend"] = table(["Component", "USD"], rows)
        pr = sp["prices_usd_per_1m_tokens"]
        out["prices"] = table(
            ["Model", "Input", "Output", "Cache write", "Cache read"],
            [
                [
                    m,
                    *(
                        str(p.get(k, ""))
                        for k in ("input_per_1m", "output_per_1m", "cache_write_per_1m", "cache_read_per_1m")
                    ),
                ]
                for m, p in pr.items()
            ],
        )
    if pe:
        out["pilot"] = (
            f"Pilot (written before the full run): {pe['pilot']}. Mean cost per conversation: "
            + ", ".join(f"{k} {usd(v, 4)}" for k, v in pe["mean_cost_per_conversation_usd"].items())
            + f". Estimate for the whole plan: {usd(pe['total_estimate_usd'], 2)} against a "
            f"{usd(pe['cap_usd'], 0)} cap."
        )
    return out


def main() -> None:
    text = README.read_text()
    for name, body in blocks().items():
        pat = re.compile(rf"(<!-- results:{name} -->\n).*?(<!-- /results:{name} -->)", re.DOTALL)
        text, n = pat.subn(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), text)
        if n == 0:
            print(f"note: no marker for {name}")
    README.write_text(text)
    print("README.md tables updated")


if __name__ == "__main__":
    main()
