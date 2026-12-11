from evalrel.judge import ScriptedJudgeClient, parse_verdict, render, system_prompt

MESSAGES = [
    {"role": "assistant", "content": "Hi, how can I help?"},
    {"role": "user", "content": "Cancel order #W1, PASS-ME"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "no longer needed"}}
        ],
    },
    {"role": "tool", "tool_call_id": "a", "content": '{"status": "cancelled"}', "error": False},
    {"role": "assistant", "content": "Your order is cancelled."},
    {"role": "user", "content": "Thanks ###STOP###"},
]


def test_final_mode_hides_tool_calls_and_intermediate_agent_text():
    text = render(MESSAGES, "final")
    assert "cancel_pending_order" not in text
    assert "Hi, how can I help?" not in text
    assert "Your order is cancelled." in text
    assert "[customer 2] Thanks" in text
    assert "###STOP###" not in text


def test_trajectory_mode_shows_calls_and_results():
    text = render(MESSAGES, "trajectory")
    assert 'cancel_pending_order({"order_id": "#W1", "reason": "no longer needed"})' in text
    assert 'TOOL RESULT: {"status": "cancelled"}' in text
    assert "[0] AGENT: Hi, how can I help?" in text


def test_parse_verdict_variants():
    assert parse_verdict('{"verdict": "PASS", "reason": "ok", "first_error_message_index": null}')[0] == 1
    assert parse_verdict('```json\n{"verdict":"FAIL","reason":"x","first_error_message_index":4}\n```') == (0, "x", 4)
    assert parse_verdict('<think>maybe PASS</think>{"verdict": "FAIL", "reason": "r"}')[0] == 0
    assert parse_verdict("FAIL: no evidence")[0] is None or parse_verdict("VERDICT: FAIL")[0] == 0
    assert parse_verdict("no idea")[0] is None


def test_scripted_client_is_deterministic():
    c = ScriptedJudgeClient()
    sys = system_prompt("retail", "policy text")
    assert "policy text" in sys
    v1 = c.judge(sys, render(MESSAGES, "trajectory"), cache_user=True)
    v2 = c.judge(sys, render(MESSAGES, "trajectory"), cache_user=True)
    assert v1.verdict == v2.verdict == 1
    assert c.judge(sys, "nothing", cache_user=True).verdict == 0
