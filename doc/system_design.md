# System design

![architecture](architecture.svg)

## Components

| Module | Responsibility |
| --- | --- |
| `bench/fetch_tau2_data.py` | Downloads the 12 tau2 v2.0.0 data files needed (two domains plus the English language pack) from the release commit and checks each SHA-256. |
| `evalrel.tasks` | Picks the 40 tasks: all 20 airline test-split tasks; 20 of the 29 retail test-split tasks whose reward has no LLM-graded component, sampled with seed 20261211. |
| `evalrel.runner` | Builds a tau2 `TextRunConfig` per arm, runs `run_single_task` with the official user simulator and evaluator, and appends one JSON line per (task, trial): messages, reward parts, database diff, per-party token usage and cost, turn latencies, guard blocks, router choices. |
| `evalrel.gateway` | Replaces `tau2.utils.llm_utils.completion`, the single call site tau2 uses for every model call. Adds a semaphore (at most 8 requests in flight across the run), retries with jittered exponential backoff on throttling and transient errors, Bedrock prompt-cache points, an optional memo for one model, a cost ledger and the spend cap. |
| `evalrel.agents` | The two non-baseline designs, registered in tau2's agent registry: `router_agent` and `guarded_agent` (with the checks in `guards.py`). |
| `evalrel.mutations` | Planted flaws: edits a passing trajectory, re-executes every tool call on a fresh environment so tool results stay consistent, and recomputes the tau2 reward. |
| `evalrel.judge` | Renders a trajectory for a judge in final-reply or full-trajectory mode; Bedrock Converse client with prompt caching; scripted client for tests. |
| `evalrel.stats`, `evalrel.analysis` | pass^k, bootstrap and Wilson intervals, variance components, first-divergence attribution, minimum detectable difference by simulation, judge agreement, paired comparisons, failure categories. Pure functions over records. |
| `evalrel.api` | FastAPI app: the static viewer at `/`, the results files, and the statistics and judge functions as endpoints. |

## Ground truth

tau2's reward for these tasks is the product of a database check (the database after the
conversation hashes to the same value as the database after the task's expected actions) and a
communicate check (required strings appear in the agent's messages). The communicate check is run
with tau2's substring scorer, not its default LLM scorer, and retail tasks whose reward includes an
LLM-graded natural-language assertion were excluded at selection. The ground truth therefore has
no model in it.

## Holding one party fixed

Bedrock offers no sampling seed and rejects a temperature for Haiku 5.5 and Sonnet 5.5. To separate
the agent's variation from the user simulator's, one party's model is memoised: the gateway keys
each request on the model, the messages (with provider tool-call ids replaced by ordinals), the
tool names and the temperature, stores the first response, and returns it for every later identical
request. Trials of one task run one after another in the same process so the store is reused. The
fixed party is only fixed for inputs it has already answered; when the free party writes something
new, the fixed party samples a new reply and the store grows. The share of calls answered from the
store is reported for each memoised arm.

## Concurrency and throughput

tau2 copies the domain database several times per conversation (environment construction, reward
computation, replay for the database diff); a one-turn conversation costs about 7 CPU-seconds.
With threads in one process the copies serialise on the interpreter lock, so the first full run
managed about one conversation every two minutes. Arms are therefore split across 6 processes
(tasks assigned round-robin), each with 2 worker threads and at most 1 model request in flight, so
the account never sees more than 6 simulation requests at once and the judges can use the other 2.
Spend is summed across processes from the shared ledger file, re-read every 15 seconds.

## Failure handling

- Throttling, timeouts, 5xx and a transient "Invalid Authentication" seen while temporary
  credentials refresh: retried up to 10 times with backoff from 2 s to 60 s.
- Any other exception inside a simulation: the trial is written with `reward: null` and the
  error, excluded from the statistics, and run again on the next invocation (resume skips only
  successful trials).
- Spend at or above the cap: the gateway raises before the next request and the run stops; the
  judge runner checks the same ledger before each call.
- Guarded agent: a write call that fails a check never reaches the environment; the agent sees a
  tool error naming the rule and tries again, at most three times per turn.

## Trade-offs

| Decision | Alternative | Why |
| --- | --- | --- |
| Official tau2 orchestrator, user simulator and evaluator, model calls intercepted at one function | Re-implementing the loop | The point is to measure the benchmark as others run it; one patch point keeps the rest of tau2 untouched. |
| Substring communicate scoring and tasks without NL assertions | tau2 defaults (LLM-scored) | The judge study needs a ground truth that contains no LLM. |
| Memoisation to hold a party fixed | Temperature 0 or a seed | Neither is available for the agent model on Bedrock; temperature 0 is still used for the user simulator. |
| Processes, not threads | One process with 8 threads | tau2's database copies are CPU-bound under the interpreter lock. |
| Judges via boto3 Converse | litellm | Direct control of cache points and of Sonnet 5.5's thinking setting (`between_tools` turns it off). |
| Judges on baseline runs 1 to 3 | All five | Keeps the judge budget inside the cap; five repeats per item are kept because drift is a question here. |
