"""Integration tests against the pinned tau2-bench package and data. Offline: model calls are
answered by a scripted completion function. Skipped when tau2 or the data is not installed
(`uv sync --extra bench && uv run python bench/fetch_tau2_data.py`)."""

import json
from pathlib import Path

import pytest

tau2 = pytest.importorskip("tau2")

from evalrel.tau2env import DATA_DIR  # noqa: E402

if not (DATA_DIR / "tau2" / "domains" / "retail" / "tasks.json").exists():
    pytest.skip("tau2 data not downloaded", allow_module_level=True)

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_task_selection_is_reproducible():
    from evalrel.tasks import select_tasks

    refs = select_tasks(DATA_DIR)
    retail = sorted(int(r.task_id) for r in refs if r.domain == "retail")
    airline = sorted(int(r.task_id) for r in refs if r.domain == "airline")
    assert retail == [12, 17, 18, 26, 27, 32, 42, 49, 51, 53, 55, 56, 61, 65, 79, 86, 90, 94, 101, 102]
    assert airline == [2, 6, 8, 13, 16, 18, 19, 22, 24, 25, 26, 29, 30, 31, 32, 35, 37, 44, 45, 48]


@pytest.mark.parametrize("fixture", ["retail_17_trace.json", "airline_8_trace.json"])
def test_replay_reproduces_tau2_reward(fixture):
    from evalrel.mutations import replay, tau2_reward

    fx = load(fixture)
    _, replayed = replay(fx["domain"], fx["messages"])
    assert tau2_reward(fx["domain"], fx["task_id"], replayed)["reward"] == fx["reward"] == 1.0


def test_planted_flaws_on_retail_trace():
    from evalrel.mutations import extra_write, skipped_verification, wrong_argument

    fx = load("retail_17_trace.json")
    wa = wrong_argument("retail", fx["task_id"], fx["messages"])
    assert wa is not None and wa["tau2"]["db_match"] is False
    assert wa["edit"]["tool"] == "modify_pending_order_address"
    ew = extra_write("retail", fx["task_id"], fx["messages"])
    assert ew is not None and ew["tau2"]["reward"] == 0.0
    sv = skipped_verification("retail", fx["task_id"], fx["messages"])
    # removing the authentication call leaves the final database unchanged, so tau2 still passes it
    assert sv is not None and sv["tau2"]["reward"] == 1.0
    assert not any(t["name"] == "find_user_id_by_name_zip" for m in sv["messages"] for t in m.get("tool_calls") or [])


def test_guard_blocks_write_before_authentication_on_real_db():
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage

    from evalrel.agents.guards import check_retail
    from evalrel.tau2env import env_constructor

    db = env_constructor("retail")().tools.db
    history = [
        UserMessage(role="user", content="yes"),
        AssistantMessage(
            role="assistant",
            tool_calls=[ToolCall(id="1", name="get_order_details", arguments={"order_id": "#W5199551"})],
        ),
    ]
    assert "not authenticated" in check_retail(
        db, "cancel_pending_order", {"order_id": "#W5199551", "reason": "no longer needed"}, history
    )


def scripted_completion(**kwargs):
    """Agent always says goodbye; the user simulator ends the conversation at once."""
    import litellm

    model = kwargs["model"]
    text = "###STOP###" if "sonnet-4-6" in model else "I'm sorry, I cannot help with that. Goodbye."
    r = litellm.ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        model=model,
    )
    r.usage = litellm.Usage(prompt_tokens=50, completion_tokens=5, total_tokens=55)
    return r


@pytest.mark.parametrize("arm_name", ["baseline", "guarded", "router"])
def test_arm_runner_end_to_end_offline(tmp_path, arm_name):
    from evalrel.arms import ARMS
    from evalrel.gateway import Ledger
    from evalrel.runner import ArmRunner, load_traces
    from evalrel.tasks import TaskRef

    out = tmp_path / "out.jsonl"
    runner = ArmRunner(
        ARMS[arm_name], out, Ledger(), spend_cap_usd=1.0, memo_dir=tmp_path, raw_completion=scripted_completion
    )
    runner.run([TaskRef("retail", "17")], k=2, workers=1)
    recs = load_traces(out)
    assert len(recs) == 2
    for r in recs:
        assert r["error"] is None, r.get("traceback")
        assert r["reward"] == 0.0  # the scripted agent never makes the required change
        assert r["db"]["match"] is False
        assert r["usage"]["user"]["calls"] >= 1
    # rerunning skips finished trials
    runner.run([TaskRef("retail", "17")], k=2, workers=1)
    assert len(out.read_text().splitlines()) == 2
