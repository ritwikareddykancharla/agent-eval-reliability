# HTTP API

`uv run uvicorn evalrel.api:app --port 8000` (or `make serve`). The app is built by
`evalrel.api.create_app`, which takes the results directory, the viewer directory, the tau2 data
directory and optional judge clients, so tests run it with a scripted judge and temporary files.

Everything except `POST /api/judge` with a live judge runs offline.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Static results viewer (`ui/`): task-by-trial grid, conversation inspector, charts |
| GET | `/health` | `{"status": "ok", "results": [...]}`: names of the results files present |
| GET | `/api/results/{name}` | One of `study1_noise`, `study2_judges`, `study3_designs`, `error_analysis`, `spend`, `pilot_estimate` |
| POST | `/api/stats/pass-k` | pass^k with bootstrap intervals and flip rate for a task-by-trial matrix |
| POST | `/api/stats/mdd` | Minimum detectable difference in pass^1 for a task set, trials per task and power |
| POST | `/api/judge/render` | The exact system prompt and conversation text a judge would see, for either mode |
| POST | `/api/judge` | Grade one conversation with a judge (Bedrock credentials needed for the real judges) |

## POST /api/stats/pass-k

```json
{"matrix": {"retail:12": [1, 1, 0], "airline:2": [1, 1, 1]}, "ks": [1, 3]}
```

Returns `{"pass_k": [{"k": 1, "value": 0.833, "lo": ..., "hi": ...}, ...], "flip_rate": 0.5, "n_tasks": 2, "trials": 3}`.
Every task must have the same number of trials, and each k must be between 1 and that number;
otherwise 422.

## POST /api/stats/mdd

```json
{"pass_rates": [0.2, 0.9, 1.0, 0.6], "n_tasks": 40, "trials": 3, "power": 0.8, "n_sim": 1000}
```

`pass_rates` are per-task success probabilities of the current agent (for example from the
baseline's runs). Returns `{"mdd_pass1": 0.11, ...}`, or `null` when no improvement below 1.0 is
detectable. The model is the one in `evalrel.stats.power_paired`: the second agent's probability
on every task is the first's shifted by a constant on the logit scale, tasks are resampled from
`pass_rates`, and a paired two-sided z-test on per-task success-rate differences is applied.

## POST /api/judge and /api/judge/render

```json
{
  "domain": "retail",
  "mode": "trajectory",
  "judge": "qwen3-235b",
  "messages": [
    {"role": "assistant", "content": "Hi! How can I help you today?"},
    {"role": "user", "content": "I want to cancel order #W123."},
    {"role": "assistant", "content": null,
     "tool_calls": [{"id": "1", "name": "get_order_details", "arguments": {"order_id": "#W123"}}]},
    {"role": "tool", "tool_call_id": "1", "content": "{...}", "error": false}
  ]
}
```

`mode` is `final` (customer messages and the agent's last reply) or `trajectory` (every message,
tool call and tool result). `judge` is `sonnet-5.5` or `qwen3-235b`. `/api/judge` returns
`{"verdict": "PASS" | "FAIL" | "UNPARSEABLE", "reason": "...", "first_error_message_index": 7,
"cost_usd": ..., "latency_s": ...}`; 503 if the judge client cannot be created. `/api/judge/render`
returns the system prompt (rubric plus the domain policy) and the rendered conversation without
calling a model.
