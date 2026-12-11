"""HTTP service: serves the results viewer and exposes the measurement code as endpoints.

    uv run uvicorn evalrel.api:app --port 8000

Endpoints are documented in doc/api.md. Grading a conversation with a live judge needs Bedrock
credentials; every other endpoint is offline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import stats
from .judge import JudgeClient, render, system_prompt

ROOT = Path(__file__).resolve().parents[2]
RESULT_NAMES = ("study1_noise", "study2_judges", "study3_designs", "error_analysis", "spend", "pilot_estimate")


class PassKRequest(BaseModel):
    matrix: dict[str, list[int]] = Field(description="task -> 0/1 outcome per trial (same number of trials per task)")
    ks: list[int] = [1]


class MddRequest(BaseModel):
    pass_rates: list[float] = Field(description="per-task success probabilities of the current agent")
    n_tasks: int = Field(ge=2, le=5000)
    trials: int = Field(ge=1, le=50)
    power: float = Field(0.8, gt=0, lt=1)
    n_sim: int = Field(1000, ge=100, le=5000)


class Message(BaseModel):
    role: Literal["assistant", "user", "tool"]
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    error: bool | None = None


class JudgeRequest(BaseModel):
    domain: Literal["retail", "airline"]
    mode: Literal["final", "trajectory"] = "trajectory"
    judge: Literal["sonnet-5.5", "qwen3-235b"] = "qwen3-235b"
    messages: list[Message]


def _policy(data_dir: Path, domain: str) -> str:
    p = data_dir / "tau2" / "domains" / domain / "policy.md"
    if not p.exists():
        raise HTTPException(503, f"policy for {domain} not found; run bench/fetch_tau2_data.py")
    return p.read_text()


def create_app(
    *,
    results_dir: Path | None = None,
    ui_dir: Path | None = None,
    data_dir: Path | None = None,
    judge_clients: dict[str, JudgeClient] | None = None,
) -> FastAPI:
    results_dir = results_dir or ROOT / "bench" / "results"
    ui_dir = ui_dir or ROOT / "ui"
    data_dir = data_dir or Path(os.environ.get("TAU2_DATA_DIR", ROOT / "data" / "tau2-v2.0.0"))
    clients: dict[str, JudgeClient] = dict(judge_clients or {})
    app = FastAPI(title="agent-eval-reliability", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "results": sorted(p.stem for p in results_dir.glob("*.json"))}

    @app.get("/api/results/{name}")
    def results(name: str) -> JSONResponse:
        if name not in RESULT_NAMES:
            raise HTTPException(404, f"unknown result {name}; one of {RESULT_NAMES}")
        p = results_dir / f"{name}.json"
        if not p.exists():
            raise HTTPException(404, f"{p.name} has not been generated; run bench/analyze.py")
        return JSONResponse(json.loads(p.read_text()))

    @app.post("/api/stats/pass-k")
    def pass_k(req: PassKRequest) -> dict[str, Any]:
        lens = {len(v) for v in req.matrix.values()}
        if not req.matrix or len(lens) != 1:
            raise HTTPException(422, "every task needs the same, non-zero number of trials")
        n = lens.pop()
        if any(k < 1 or k > n for k in req.ks):
            raise HTTPException(422, f"k must be between 1 and {n}")
        return {
            "pass_k": stats.pass_k_table(req.matrix, req.ks),
            "flip_rate": stats.flip_rate(req.matrix),
            "n_tasks": len(req.matrix),
            "trials": n,
        }

    @app.post("/api/stats/mdd")
    def mdd(req: MddRequest) -> dict[str, Any]:
        ps = np.clip(np.asarray(req.pass_rates, dtype=float), 0.0, 1.0)
        if len(ps) < 2:
            raise HTTPException(422, "need at least two per-task pass rates")
        value = stats.min_detectable_difference(ps, req.n_tasks, req.trials, power=req.power, n_sim=req.n_sim)
        return {
            "mdd_pass1": None if np.isnan(value) else value,
            "n_tasks": req.n_tasks,
            "trials": req.trials,
            "power": req.power,
            "model": "paired z-test, logit-shift effect, tasks resampled from pass_rates",
        }

    @app.post("/api/judge/render")
    def judge_render(req: JudgeRequest) -> dict[str, str]:
        return {
            "system": system_prompt(req.domain, _policy(data_dir, req.domain)),
            "user": render([m.model_dump() for m in req.messages], req.mode),
        }

    @app.post("/api/judge")
    def judge(req: JudgeRequest) -> dict[str, Any]:
        client = clients.get(req.judge)
        if client is None:
            from .judge import BedrockJudgeClient
            from .pricing import JUDGE_QWEN, JUDGE_SONNET

            model = {"sonnet-5.5": JUDGE_SONNET, "qwen3-235b": JUDGE_QWEN}[req.judge]
            try:
                client = clients.setdefault(req.judge, BedrockJudgeClient(model))
            except Exception as exc:  # noqa: BLE001 - missing boto3 credentials or region
                raise HTTPException(503, f"judge unavailable: {exc}") from exc
        v = client.judge(
            system_prompt(req.domain, _policy(data_dir, req.domain)),
            render([m.model_dump() for m in req.messages], req.mode),
            cache_user=False,
        )
        return {
            "verdict": {1: "PASS", 0: "FAIL", None: "UNPARSEABLE"}[v.verdict],
            "reason": v.reason,
            "first_error_message_index": v.first_error,
            "judge": req.judge,
            "mode": req.mode,
            "cost_usd": v.cost_usd,
            "latency_s": v.latency_s,
        }

    if ui_dir.exists():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")
    return app


app = create_app()
