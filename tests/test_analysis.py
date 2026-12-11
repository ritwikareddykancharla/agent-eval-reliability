from evalrel import analysis as A


def trace(task, trial, reward, messages=None, **kw):
    r = {
        "task": task,
        "trial": trial,
        "reward": reward,
        "error": None,
        "messages": messages or [],
        "termination": "user_stop",
        "db_match": reward == 1.0,
        "communicate_ok": None,
    }
    r.update(kw)
    return r


def test_outcome_matrix_orders_trials_and_skips_errors():
    tr = [trace("a", 1, 0.0), trace("a", 0, 1.0), trace("b", 0, None, error="boom"), trace("a", 2, 1.0)]
    m = A.outcome_matrix(tr)
    assert m == {"a": [1, 0, 1]}
    assert A.outcome_matrix(tr, k=2) == {"a": [1, 0]}


def test_first_divergence_attributes_author():
    base = [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "x"}]
    same = [dict(m) for m in base]
    assert A.first_divergence(base, same) is None
    user_diff = [base[0], {"role": "user", "content": "y"}]
    assert A.first_divergence(base, user_diff) == (1, "user")
    agent_diff = [{"role": "assistant", "content": "hello"}, base[1]]
    assert A.first_divergence(base, agent_diff) == (0, "agent")
    longer = base + [{"role": "assistant", "content": "bye"}]
    assert A.first_divergence(base, longer) == (2, "agent")


def test_divergence_attribution_counts_pairs():
    m1 = [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "a"}]
    m2 = [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "b"}]
    tr = [trace("t", 0, 1.0, m1), trace("t", 1, 0.0, m2), trace("t", 2, 1.0, m1)]
    d = A.divergence_attribution(tr)
    assert d["pairs"] == 3 and d["identical_pairs"] == 1
    assert d["first_divergence_by"] == {"user": 2}
    assert d["first_divergence_by_when_outcomes_differ"] == {"user": 2}


def test_judge_tables_agreement_drift_and_planted():
    js = []
    for i, truth in enumerate([1, 1, 0, 0]):
        for rep in range(3):
            v = truth if not (i == 0 and rep == 2) else 0  # item 0 flips once
            js.append(
                {
                    "item": f"o{i}",
                    "kind": "original",
                    "truth": truth,
                    "domain": "retail",
                    "task": f"t{i}",
                    "judge": "j",
                    "mode": "final",
                    "repeat": rep,
                    "verdict": v,
                }
            )
    for rep in range(3):
        js.append(
            {
                "item": "p0",
                "kind": "extra_write",
                "truth": 0,
                "domain": "retail",
                "task": "t0",
                "judge": "j",
                "mode": "final",
                "repeat": rep,
                "verdict": 1,
            }
        )
    out = A.judge_tables(js)
    agree = {r["verdict_from"]: r for r in out["agreement"]}
    assert agree["repeat0"]["kappa"] == 1.0
    drift = out["drift"][0]
    assert drift["items_with_any_change"] == 1 and drift["items"] == 4
    planted = out["planted"][0]
    assert planted["kind"] == "extra_write" and planted["catch_rate"] == 0.0


def test_classify_failure_categories():
    task = {"evaluation_criteria": {"actions": [{"name": "cancel_pending_order"}, {"name": "get_order_details"}]}}
    write = {"role": "assistant", "tool_calls": [{"id": "x", "name": "cancel_pending_order", "arguments": {}}]}
    ok = {"role": "tool", "tool_call_id": "x", "content": "{}", "error": False}
    transfer = {"role": "assistant", "tool_calls": [{"id": "y", "name": "transfer_to_human_agents", "arguments": {}}]}
    assert A.classify_failure(trace("t", 0, 0.0, [transfer], db_match=False), task) == "transferred_instead_of_acting"
    assert A.classify_failure(trace("t", 0, 0.0, [write, ok], db_match=False), task) == "wrong_write_arguments"
    assert (
        A.classify_failure(trace("t", 0, 0.0, [write, ok], db_match=True, communicate_ok=False), task)
        == "required_information_not_communicated"
    )
    no_write_task = {"evaluation_criteria": {"actions": []}}
    assert (
        A.classify_failure(trace("t", 0, 0.0, [write, ok], db_match=False), no_write_task)
        == "unrequested_or_forbidden_write"
    )
    assert A.classify_failure(trace("t", 0, None), task) == "harness_error"
