import json

import pytest
from fastapi.testclient import TestClient

from evalrel.api import create_app
from evalrel.judge import ScriptedJudgeClient


@pytest.fixture()
def client(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "study1_noise.json").write_text(json.dumps({"study": "noise"}))
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<!doctype html><title>viewer</title>")
    data = tmp_path / "data"
    for d in ("retail", "airline"):
        (data / "tau2" / "domains" / d).mkdir(parents=True)
        (data / "tau2" / "domains" / d / "policy.md").write_text(f"# {d} policy")
    app = create_app(results_dir=results, ui_dir=ui, data_dir=data, judge_clients={"qwen3-235b": ScriptedJudgeClient()})
    return TestClient(app)


def test_health_and_static_ui(client):
    assert client.get("/health").json()["results"] == ["study1_noise"]
    assert "viewer" in client.get("/").text


def test_results_endpoint(client):
    assert client.get("/api/results/study1_noise").json() == {"study": "noise"}
    assert client.get("/api/results/study2_judges").status_code == 404
    assert client.get("/api/results/secrets").status_code == 404


def test_pass_k_endpoint(client):
    r = client.post("/api/stats/pass-k", json={"matrix": {"a": [1, 1, 0], "b": [1, 1, 1]}, "ks": [1, 3]})
    body = r.json()
    assert body["pass_k"][0]["value"] == pytest.approx((2 / 3 + 1) / 2)
    assert body["pass_k"][1]["value"] == pytest.approx(0.5)
    assert body["flip_rate"] == 0.5
    assert client.post("/api/stats/pass-k", json={"matrix": {"a": [1], "b": [1, 0]}}).status_code == 422
    assert client.post("/api/stats/pass-k", json={"matrix": {"a": [1, 0]}, "ks": [3]}).status_code == 422


def test_mdd_endpoint_shrinks_with_tasks(client):
    ps = [0.2, 0.5, 0.7, 0.9, 0.4, 0.6]
    small = client.post("/api/stats/mdd", json={"pass_rates": ps, "n_tasks": 40, "trials": 1, "n_sim": 300}).json()
    big = client.post("/api/stats/mdd", json={"pass_rates": ps, "n_tasks": 400, "trials": 1, "n_sim": 300}).json()
    assert big["mdd_pass1"] < small["mdd_pass1"]


def test_judge_endpoints_with_scripted_client(client):
    msgs = [
        {"role": "user", "content": "please PASS-ME"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "1", "name": "get_user_details", "arguments": {}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        {"role": "assistant", "content": "done"},
    ]
    r = client.post(
        "/api/judge", json={"domain": "retail", "mode": "trajectory", "judge": "qwen3-235b", "messages": msgs}
    )
    assert r.json()["verdict"] == "PASS"
    rendered = client.post("/api/judge/render", json={"domain": "airline", "mode": "final", "messages": msgs}).json()
    assert "airline policy" in rendered["system"] and "get_user_details" not in rendered["user"]
