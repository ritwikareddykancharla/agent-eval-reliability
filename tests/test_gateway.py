import litellm
import pytest

from evalrel.gateway import (
    Gateway,
    Ledger,
    MemoStore,
    SpendCapExceeded,
    _add_cache_points,
    _usage_numbers,
    current_run,
    memo_key,
    normalise_messages,
)
from evalrel.pricing import AGENT_MODEL, USER_SIM_MODEL, price_for


def fake_response(
    text: str, prompt: int = 100, out: int = 10, cread: int = 0, cwrite: int = 0
) -> litellm.ModelResponse:
    r = litellm.ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        model="fake",
    )
    r.usage = litellm.Usage(
        prompt_tokens=prompt,
        completion_tokens=out,
        total_tokens=prompt + out,
        cache_read_input_tokens=cread,
        cache_creation_input_tokens=cwrite,
    )
    return r


class Counter:
    def __init__(self, fail_times: int = 0, exc: Exception | None = None):
        self.calls: list[dict] = []
        self.fail_times = fail_times
        self.exc = exc or RuntimeError("ThrottlingException: slow down")

    def __call__(self, **kw):
        self.calls.append(kw)
        if len(self.calls) <= self.fail_times:
            raise self.exc
        return fake_response(f"reply {len(self.calls)}")


MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]


def test_normalise_replaces_random_tool_ids():
    a = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "toolu_X", "function": {"name": "f"}}]},
        {"role": "tool", "tool_call_id": "toolu_X", "content": "1"},
    ]
    b = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "toolu_Y", "function": {"name": "f"}}]},
        {"role": "tool", "tool_call_id": "toolu_Y", "content": "1"},
    ]
    assert normalise_messages(a) == normalise_messages(b)
    assert memo_key("bedrock/m", a, None, {}) == memo_key("m", b, None, {})


def test_cache_points_mark_system_and_last_message():
    out = _add_cache_points(MSGS)
    assert out[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert MSGS[1]["content"] == "hello"  # input not mutated


def test_usage_subtracts_cache_tokens():
    assert _usage_numbers(fake_response("x", prompt=1000, out=5, cread=800, cwrite=100)) == (100, 5, 800, 100)


def test_gateway_records_cost_and_strips_unsupported_params():
    raw = Counter()
    led = Ledger()
    g = Gateway(raw, led, prompt_cache=False)
    tok = current_run.set("run1")
    try:
        g.completion(model=f"bedrock/{AGENT_MODEL}", messages=MSGS, temperature=0.0, seed=3, num_retries=2)
    finally:
        current_run.reset(tok)
    sent = raw.calls[0]
    assert "temperature" not in sent and "seed" not in sent and "num_retries" not in sent
    rec = led.for_run("run1")[0]
    assert rec.cost_usd == pytest.approx(price_for(AGENT_MODEL).cost(100, 10))


def test_gateway_retries_throttling(monkeypatch):
    monkeypatch.setattr("evalrel.gateway.time.sleep", lambda s: None)
    raw = Counter(fail_times=2)
    g = Gateway(raw, Ledger(), prompt_cache=False)
    g.completion(model=f"bedrock/{USER_SIM_MODEL}", messages=MSGS, temperature=0.0)
    assert len(raw.calls) == 3


def test_gateway_does_not_retry_validation_errors(monkeypatch):
    monkeypatch.setattr("evalrel.gateway.time.sleep", lambda s: None)
    raw = Counter(fail_times=5, exc=ValueError("ValidationException: bad input"))
    g = Gateway(raw, Ledger(), prompt_cache=False)
    with pytest.raises(ValueError):
        g.completion(model=f"bedrock/{USER_SIM_MODEL}", messages=MSGS)
    assert len(raw.calls) == 1


def test_spend_cap_stops_calls():
    g = Gateway(Counter(), Ledger(prior_spend=40.0), spend_cap_usd=35.0)
    with pytest.raises(SpendCapExceeded):
        g.completion(model=f"bedrock/{USER_SIM_MODEL}", messages=MSGS)


def test_memo_returns_first_reply_for_same_input(tmp_path):
    raw = Counter()
    led = Ledger()
    g = Gateway(
        raw, led, prompt_cache=False, memo=MemoStore(tmp_path / "m.sqlite"), memo_models=frozenset({USER_SIM_MODEL})
    )
    r1 = g.completion(model=f"bedrock/{USER_SIM_MODEL}", messages=MSGS, temperature=0.0)
    r2 = g.completion(model=f"bedrock/{USER_SIM_MODEL}", messages=MSGS, temperature=0.0)
    assert r1.choices[0].message.content == r2.choices[0].message.content == "reply 1"
    assert len(raw.calls) == 1
    assert [r.memo_hit for r in led.records] == [False, True]
    # a model outside memo_models is never memoised
    g.completion(model=f"bedrock/{AGENT_MODEL}", messages=MSGS)
    g.completion(model=f"bedrock/{AGENT_MODEL}", messages=MSGS)
    assert len(raw.calls) == 3
