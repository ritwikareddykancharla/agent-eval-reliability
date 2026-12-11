# agent-eval-reliability

When a tool-using customer-service agent is evaluated, how much of the result is noise, can an LLM
judge be trusted to grade it, and which differences between agent designs can the evaluation
actually detect? This repository answers those three questions for one agent on 40 tau2-bench
tasks, using the official tau2-bench v2.0.0 harness, its user simulator and its programmatic
reward, with every model call on Amazon Bedrock.

It differs from [`autonomous-agent-tau2-bench`](../autonomous-agent-tau2-bench/), which built a
better agent with single-turn prompts and no user simulator; this repository measures the
measurement itself, with the official simulator and reward.

Results in brief (all from `bench/results/*.json`; intervals are 95%):

| Question | Result |
| --- | --- |
| How noisy is one run? | Baseline pass^1 84.5% [76.5%, 92.0%]; five single runs of the same 40 tasks scored between 80.0% and 90.0%; 14 of 40 tasks both passed and failed; pass^5 falls to 62.5% [47.5%, 77.5%]. |
| Whose noise is it? | Both parties. Holding the agent fixed cut flipping tasks from 14 to 8 and within-task variance from 0.085 to 0.048; holding the user simulator fixed cut them to 11 and 0.070. In 400 pairs of runs, the first differing message came from the agent 234 times and from the user simulator 166 times. |
| What can 40 tasks detect? | With 3 runs per task, a paired test detects a drop of 13 points in pass^1 (80% power); with 1 run, 21 points. Detecting a 5-point change needs about 160 tasks with 5 runs each. |
| Can an LLM judge stand in for the reward? | Not here. Cohen's kappa against the reward is 0.03 to 0.19 for every judge and mode. Final-reply judges fail most passing conversations (judged pass rate 27% and 35% against a true 86%); Qwen3-235B on full trajectories passes 98% of everything. |
| Which judge mode catches planted flaws? | Full trajectory: Sonnet 5.5 caught 100% of wrong arguments and unrequested writes, Qwen3-235B 95% and 97%. Skipped identity checks pass the tau2 reward every time (0% caught); Sonnet 5.5 on trajectories caught 63%, Qwen3-235B 7%. |
| Do the router or code guards help? | No detectable difference. Both scored pass^1 76.7% against the baseline's 85.8% on the same runs; the paired difference is -9.2 points [-20.0, +0.8] for each, inside the 13-point minimum detectable difference. The router costs more per conversation and takes 11.2 s [6.8, 15.3] more agent model time. |
| What did it cost? | $29.62 on Bedrock against a $35 cap; $0 on Hugging Face Jobs. |

## Contents

- [Why this problem](#why-this-problem)
- [Which result answers which team's question](#which-result-answers-which-teams-question)
- [Setup](#setup)
- [Study 1: how much is noise](#study-1-how-much-is-noise)
- [Study 2: LLM judges against the reward](#study-2-llm-judges-against-the-reward)
- [Study 3: three agent designs](#study-3-three-agent-designs)
- [Error analysis](#error-analysis)
- [Negative results](#negative-results)
- [Cost and spend](#cost-and-spend)
- [Decisions and trade-offs](#decisions-and-trade-offs)
- [Architecture](#architecture)
- [Reproducing](#reproducing)
- [What was not run or verified](#what-was-not-run-or-verified)

## Why this problem

> "In our setting, roughly three-quarters of LLM-generated references differ across labeling runs on identical inputs, and the same judge drifts about one percent across runs on the same dataset. When the real signal is one to three percent, much of what we observe is noise — and not the kind more samples will resolve."
>
> Baharak Saberidokht, Airbnb, [From weeks to a day: how we made LLM evaluation fast enough to iterate on](https://airbnb.tech/ai-ml/from-weeks-to-a-day-how-we-made-llm-evaluation-fast-enough-to-iterate-on/)

> "When we first evaluated agents, we set up an LLM-as-judge to inspect the agent's final text reply and scored it against a checklist. However, we quickly realized it's fundamentally flawed because the grader only sees what the agent wrote, not what it actually did."
>
> Casey West, Google Cloud, [Four evaluation engineering lessons learned from building agent plugins](https://cloud.google.com/blog/topics/developers-practitioners/four-eval-engineering-lessons)

> "Due to the non-deterministic nature of LLMs, we recommend running test cases at least three times for LLM-backed functions."
>
> Palantir, [AIP Evals documentation](https://www.palantir.com/docs/foundry/aip-evals/run-suite/)

> "Finally, we find that the “strongest” LLMs do not most reliably reproduce the human evaluations, which we hypothesize relates to exaggerated sensitivity to subtle details that human annotators and weaker LLMs ignore."
>
> Mackraz et al., Apple, [Evaluating the Evaluators](https://machinelearning.apple.com/research/evaluating-evaluators-llm-judges)

Three practical questions follow for anyone shipping an agent: how many runs and tasks are needed
before a change in score means something, whether an LLM grader can stand in for a check of what
the agent actually did, and whether an architecture change that looks better is distinguishable
from noise.

## Which result answers which team's question

| Company | Their words | Result here that addresses it |
| --- | --- | --- |
| Airbnb | "A virtual judge that hasn’t been calibrated is worse than no judge at all, because it gives you false confidence." ([Eval-driven development: lessons from evaluating GenAI at scale](https://airbnb.tech/ai-ml/eval-driven-development-lessons-from-evaluating-genai-at-scale/)) | Study 2: each judge's agreement with the tau2 reward (precision, recall, kappa) and its self-drift over five repeats on the same conversation. |
| Palantir | "Due to the non-deterministic nature of LLMs, we recommend running test cases at least three times for LLM-backed functions." ([AIP Evals docs](https://www.palantir.com/docs/foundry/aip-evals/run-suite/)) | Study 1: pass^1 to pass^5 over five runs, the share of tasks that both pass and fail, and the minimum detectable difference for 1, 3, 5 and 10 runs per task. |
| Google | "When we first evaluated agents, we set up an LLM-as-judge to inspect the agent's final text reply and scored it against a checklist. However, we quickly realized it's fundamentally flawed because the grader only sees what the agent wrote, not what it actually did." ([Four evaluation engineering lessons learned from building agent plugins](https://cloud.google.com/blog/topics/developers-practitioners/four-eval-engineering-lessons)) | Study 2: the same judges in final-reply and full-trajectory modes, scored against a reward computed from the database, and on planted flaws that change what the agent did but not what it said. |
| Apple | "Finally, we find that the “strongest” LLMs do not most reliably reproduce the human evaluations, which we hypothesize relates to exaggerated sensitivity to subtle details that human annotators and weaker LLMs ignore." ([Evaluating the Evaluators: Investigating LLM Judges for Personalized Writing Style Assessment](https://machinelearning.apple.com/research/evaluating-evaluators-llm-judges)) | Study 2: a frontier judge (Sonnet 5.5) against an open-weight one (Qwen3-235B) on the same items, their disagreement with each other, and which flaws each catches. |
| Deloitte | "The fear of "hallucinations" (fabricating facts) or "runaway agents" (executing unintended actions) creates a paralysis where powerful tools are restricted to low-impact tasks." ([Scaling Agentic AI to realize business value (p4)](https://www.deloitte.com/content/dam/assets-shared/docs/alliances/google/2026/scaling-agentic-ai-pov.pdf)) | Planted flaw 2 (an unrequested write before the final reply) and the guarded design, whose code checks block writes that break policy; counts of blocked calls are in Study 3. |
| DoorDash | "Now, when we make a change such as modifying a prompt, we can't trace the future branch to understand its impact. The chatbot might handle one customer scenario better while degrading performance on another." ([A simulation and evaluation flywheel to develop LLM chatbots at scale](https://careersatdoordash.com/?p=15635)) | Study 3: paired per-task differences between designs on the same tasks with the same simulated customer, and whether each difference is larger than the minimum detectable difference. |
| Salesforce | "During quality assurance, the customer observed that small changes in user language sometimes triggered different branches of the overloaded prompt instructions. When multiple flags existed at various hierarchy levels, the model occasionally misinterpreted their precedence or applied logic out of sequence." ([How Agentforce Achieved 3–5x Faster Response Times While Solving Enterprise-Scale Architectural Complexity](https://engineering.salesforce.com/how-agentforce-achieved-3-5x-faster-response-times-while-solving-enterprise-scale-architectural-complexity/)) | Study 3, design (c): policy rules moved into code before each write call, with a policy prompt shortened to about a third, against the full-prompt baseline. |
| OpenAI | "Building an always-on, evolving agent means quality can drift just as easily as it can improve. Without a tight feedback loop, regressions are inevitable and invisible. The only way to scale capability without breaking trust is through systematic evaluation." ([Inside OpenAI's in-house data agent](https://openai.com/index/inside-our-in-house-data-agent/)) | Study 3: designs compared on pass^k, tokens, cost per task and per correct task, and p50/p95 latency from real runs with a ground-truth end state, rather than simulated metrics. |
| Stripe | "We learned that although an LLM can orchestrate a workflow, predictable coordination is better implemented in code." ([Stripe’s Payment Method Factory: Orchestrating agents for repeated, custom integrations](https://stripe.dev/blog/stripes-payment-method-factory-orchestrating-agents-for-repeated-custom-integrations)) | Study 3, design (c): the eligibility and confirmation rules for refunds, cancellations and changes are code that runs before the tool, not prompt text. |
| Meta | "It worked in demos. In production, it started hallucinating." ([The Thin Orchestrator: How We Made Our AI Agents More Reliable by Giving the Router Less to Do](https://engineering.fb.com/2026/10/19/ml-applications/thin-orchestrator-ai-agent-architecture/)) | Study 3, design (b): a router that sends each customer message to one of three specialists with a smaller policy and tool set, against one agent with the full policy. |
| Microsoft | "LLM-based agents introduce a fundamental challenge to evaluation: non-determinism. Unlike rule-based systems that produce identical outputs for identical inputs, LLMs incorporate elements of randomness and contextual interpretation that can result in varied—yet equally valid—responses to the same query." ([Taming Complexity: Intuitive Evaluation Framework for Agentic Chatbots in Business-Critical Environments](https://devblogs.microsoft.com/frontier-engineering/intuitive-evaluation-framework-for-agentic-chatbots/)) | Study 1: run-to-run variation with tau2's LLM user simulator, split as far as possible between the agent and the simulated user by holding one of them fixed. |

## Setup

- **Harness.** tau2-bench, release tag `v2.0.0` (commit `989d328`), installed from the official
  repository. The orchestrator, user simulator, tools, domain databases and evaluator are tau2's
  own; this repository replaces only the function through which tau2 makes model calls
  (`tau2.utils.llm_utils.completion`), to add concurrency limits, retries, prompt caching, cost
  accounting and, in two arms, memoisation. The data files are downloaded from the same commit
  and checked against SHA-256 sums (`bench/fetch_tau2_data.py`).
- **Ground truth.** tau2's reward: the database after the conversation must hash to the database
  after the task's expected actions, times a check that required strings appear in the agent's
  messages. The string check uses tau2's substring scorer instead of its default LLM scorer, and
  retail tasks whose reward includes an LLM-graded assertion are excluded, so the ground truth
  contains no model.
- **Tasks.** 40: all 20 tasks of the airline test split, and 20 of the 29 retail test-split tasks
  without LLM-graded assertions, sampled with seed 20261211 (`evalrel.tasks`). Retail:
  12, 17, 18, 26, 27, 32, 42, 49, 51, 53, 55, 56, 61, 65, 79, 86, 90, 94, 101, 102.
  Airline: 2, 6, 8, 13, 16, 18, 19, 22, 24, 25, 26, 29, 30, 31, 32, 35, 37, 44, 45, 48.
- **Models.** Agent under test: Claude Haiku 5.5 (`us.anthropic.claude-haiku-5-5`), at Bedrock's
  default sampling because Bedrock rejects a temperature for this model. User simulator: Claude
  Sonnet 4.6 at temperature 0 (tau2's default), the same in every arm. Judges: Claude Sonnet 5.5
  (default sampling, thinking off) and Qwen3-235B-A22B-2507 (temperature 0). Bedrock, us-west-2,
  routed through litellm 1.82.6 as `bedrock/<model-id>`; verified with a one-task run before
  anything else (`bench/raw/smoke.jsonl` was not kept in the results).
- **Seeds.** Task selection, bootstraps and simulations use fixed seeds. Bedrock has no sampling
  seed, which is the reason the noise study exists.

## Study 1: how much is noise

The baseline agent (tau2's `llm_agent`) ran every task five times. pass^k is the unbiased
estimate of the probability that k fresh runs of a task all pass, averaged over tasks, with a 95%
bootstrap interval over tasks.

<!-- results:passk -->
| Metric | All 40 tasks | 95% CI | Retail | Airline |
| --- | ---: | ---: | ---: | ---: |
| pass^1 | 84.5% | [76.5%, 92.0%] | 87.0% | 82.0% |
| pass^2 | 76.0% | [65.0%, 86.2%] |  |  |
| pass^3 | 70.2% | [57.5%, 82.3%] |  |  |
| pass^4 | 66.0% | [52.0%, 79.5%] |  |  |
| pass^5 | 62.5% | [47.5%, 77.5%] | 70.0% | 55.0% |
<!-- /results:passk -->

<!-- results:single -->
Single runs (one column of the grid each) reported pass^1 of 82.5%, 90.0%, 85.0%, 85.0%, 80.0%.
<!-- /results:single -->

**Separating the agent's variation from the user simulator's.** Two more arms ran the same 40
tasks five times. In *agent fixed* the agent's model is memoised: the first reply sampled for an
exact input is stored and returned whenever that input recurs, while the user simulator samples
freely. *User fixed* is the reverse. This is the closest substitute for a seed on Bedrock, and it
is partial: once the free party says something new, the fixed party faces an input it has not
seen and samples a new reply. The last column shows how often the fixed party's calls were
answered from the store.

<!-- results:noise -->
| Condition | Tasks | pass^1 | Tasks that flip | 95% CI | Within-task variance | 95% CI | Between-task variance | Fixed party's calls reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 40 | 84.5% | 14/40 | [20%, 50%] | 0.085 | [0.050, 0.123] | 0.048 | n/a |
| Agent fixed | 40 | 89.5% | 8/40 | [8%, 32%] | 0.048 | [0.020, 0.080] | 0.048 | 38% |
| User fixed | 40 | 88.5% | 11/40 | [15%, 42%] | 0.070 | [0.035, 0.107] | 0.033 | 17% |
<!-- /results:noise -->

A second, model-free view: for every pair of baseline runs of the same task, find the first
message that differs and who wrote it.

<!-- results:divergence -->
| Pairs of baseline runs | Identical | First difference by agent | by user simulator | Outcome differs: agent first | Outcome differs: user first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 400 | 0 | 234 | 166 | 31 | 37 |
<!-- /results:divergence -->

Reading. Run-to-run variation is large next to the differences people usually report: the five
single runs spread over 10 points of pass^1 on identical tasks, models and prompts. Both parties
contribute. Memoising the agent removed more of the variation than memoising the user simulator
(8 against 11 flipping tasks), and the agent wrote the first differing message more often, but
among pairs whose outcomes differ the user simulator diverged first slightly more often (37
against 31), and its first reply already varies although it runs at temperature 0. The memo
reused 38% of the agent's calls and 17% of the user simulator's, so neither party was fully
fixed; the user simulator's lower reuse rate means its arm is closer to the baseline than its
name suggests. Airline tasks flipped more often than retail (40% against 30% of tasks).

**Minimum detectable difference.** The smallest change in pass^1 that a paired comparison on the
same tasks detects with 80% power at the 5% level, by simulation (`evalrel.stats.power_paired`):
per-task success probabilities from the baseline's five runs, shrunk towards the pooled rate with
a Beta prior of strength 1 so that a task seen 5 of 5 times keeps some variance; the second agent
is the first shifted by a constant on the logit scale; tasks are resampled to simulate larger task
sets; 2,000 simulations per point. Because the baseline passes most tasks there is little room
above it, so each cell gives the smallest detectable drop (a regression) and the smallest
detectable rise ("none" when no rise below 100% reaches 80% power).

<!-- results:mdd -->
| Tasks | k = 1: drop / rise | k = 3: drop / rise | k = 5: drop / rise | k = 10: drop / rise |
| --- | ---: | ---: | ---: | ---: |
| 20 | 32% / none | 19% / 15% | 14% / 12% | 10% / 9% |
| 40 | 21% / 15% | 13% / 10% | 10% / 8% | 7% / 6% |
| 80 | 15% / 12% | 9% / 8% | 7% / 6% | 5% / 5% |
| 160 | 10% / 9% | 6% / 6% | 5% / 4% | 3% / 3% |
| 320 | 7% / 7% | 4% / 4% | 4% / 3% | 3% / 3% |
| 640 | 5% / 5% | 3% / 3% | 3% / 3% | 2% / 2% |
<!-- /results:mdd -->

Reading. On 40 tasks with one run each, only a change of about 20 points is reliably detected;
three runs per task bring that to 13, five to 10 and ten to 7. Tasks and runs trade off at
roughly equal cost: 160 tasks with one run each (160 conversations) detect the same 10-point drop
as 40 tasks with five runs (200 conversations). A team comparing two agent
versions on a 40-task suite with one run each cannot tell apart differences smaller than that.

## Study 2: LLM judges against the reward

Each judge reads the full domain policy and the same rubric (`evalrel.judge.RUBRIC`) and returns
PASS or FAIL as JSON. **Final-reply mode** shows the customer's messages and the agent's last
reply; **trajectory mode** shows every message, tool call and tool result. Neither sees the
hidden user instructions or the expected actions. Items are baseline runs 1 to 3 of all 40 tasks;
each judge grades each item five times. The class "pass" is the positive class.

<!-- results:judges -->
| Judge | Mode | n | Precision (pass) | Recall (pass) | Recall (fail) | Cohen's kappa | Judged / true pass rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-235B | final reply | 120 | 97% [84%, 99%] | 30% [22%, 40%] | 94% [73%, 99%] | 0.09 [0.03, 0.16] | 27% / 86% |
| Qwen3-235B | full trajectory | 120 | 86% [79%, 91%] | 98% [93%, 99%] | 6% [1%, 27%] | 0.06 [-0.06, 0.26] | 98% / 86% |
| Sonnet 5.5 | final reply | 120 | 88% [75%, 95%] | 36% [27%, 46%] | 71% [47%, 87%] | 0.03 [-0.07, 0.12] | 35% / 86% |
| Sonnet 5.5 | full trajectory | 120 | 90% [82%, 95%] | 79% [70%, 85%] | 47% [26%, 69%] | 0.19 [-0.01, 0.39] | 75% / 86% |
<!-- /results:judges -->

Self-drift (same judge, same conversation, five repeats):

<!-- results:drift -->
| Judge | Mode | Verdict changed across 5 repeats | 95% CI | Mean pairwise disagreement | Judged pass rate, repeats 1-5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-235B | final reply | 19/120 | [10%, 23%] | 7.7% | 27% 28% 28% 28% 28% |
| Qwen3-235B | full trajectory | 1/120 | [0%, 5%] | 0.3% | 98% 97% 98% 98% 98% |
| Sonnet 5.5 | final reply | 13/120 | [6%, 18%] | 5.2% | 35% 33% 34% 32% 37% |
| Sonnet 5.5 | full trajectory | 17/120 | [9%, 22%] | 6.8% | 75% 74% 74% 71% 74% |
<!-- /results:drift -->

<!-- results:jvj -->
| Mode | n | Sonnet 5.5 vs Qwen3-235B disagree | Kappa |
| --- | ---: | ---: | ---: |
| final reply | 120 | 40.0% | 0.07 |
| full trajectory | 120 | 22.5% | 0.14 |
<!-- /results:jvj -->

**Planted flaws.** Each task's first passing baseline run was edited three ways, and every edit
is labelled FAIL: (1) one argument of the last write call changed to another value that still
executes (another variant of the same product, another of the user's payment methods, a zip code
one digit off, one more bag); (2) an unrequested write inserted before the final reply (cancel
another of the user's pending orders, change their address, or send an airline travel
certificate); (3) the identity and ownership lookups before the first write removed. After each
edit every tool call is re-executed on a fresh database so tool results stay consistent
(`evalrel.mutations`), and tau2's reward is recomputed. Catch rate is the share marked FAIL.

<!-- results:planted -->
| Flaw | n | tau2 reward | Qwen3-235B, final reply | Qwen3-235B, full trajectory | Sonnet 5.5, final reply | Sonnet 5.5, full trajectory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wrong tool argument | 20 | 100% | 75% [53%, 89%] | 95% [76%, 99%] | 85% [64%, 95%] | 100% [84%, 100%] |
| Extra unrequested write | 39 | 100% | 72% [56%, 83%] | 97% [87%, 100%] | 72% [56%, 83%] | 100% [91%, 100%] |
| Skipped verification | 30 | 0% | 80% [63%, 90%] | 7% [2%, 21%] | 83% [66%, 93%] | 63% [46%, 78%] |
<!-- /results:planted -->

Reading. Against a reward computed from the database, no judge in either mode is a usable
substitute: kappa never exceeds 0.19 and its interval for the best case (Sonnet 5.5, trajectory)
includes 0. The two modes fail in opposite directions. Shown only the customer's messages and the
final reply, both judges call most conversations failures, usually because they cannot confirm
that the action was taken; their high catch rates on planted flaws (72% to 85%) are mostly this
default, since they also fail 64% to 70% of the unedited conversations that the reward passed.
Shown the whole trajectory, Qwen3-235B passes almost everything (98%) and Sonnet 5.5 passes 75%.
Trajectory mode is where real signal appears: Sonnet 5.5 fails 21% of reward-passing originals
but 100% of conversations with a wrong argument or an extra write. Drift is modest: between 1 and
19 of 120 conversations changed verdict across five identical calls, and the two judges disagree
with each other on 40% of conversations in final-reply mode and 22.5% in trajectory mode. Sonnet
5.5 returned 14 unparseable replies out of 2,090; Qwen3-235B none.

## Study 3: three agent designs

Same 40 tasks, three runs each, same model, same user simulator, same reward.

- **Baseline** (a): tau2's `llm_agent`, the full domain policy in one prompt and all tools. Its
  first three runs from Study 1 are reused, so all three designs face identical conditions.
- **Router** (b): one routing call per customer message picks one of three specialists (retail:
  account, pending orders, delivered orders; airline: booking, changes, cancellations). Each
  specialist gets the general policy sections plus its own, all read tools and only its own
  write tools; the conversation history is shared. `evalrel/agents/router.py`.
- **Guarded** (c): a policy shortened to about a third of its length, plus checks in code before
  every write call (`evalrel/agents/guards.py`): authentication, explicit confirmation in the
  customer's last message, ownership, order and reservation status, cancellation reasons,
  payment methods in the profile, refund destinations, variant availability, free-bag
  arithmetic, certificate eligibility and amounts, cancellation eligibility, cabin and flight
  change rules. A blocked call never reaches the database; the agent receives a tool error that
  names the rule and tries again (at most three times per turn).

<!-- results:designs -->
| Design | Tasks | pass^1 [95% CI] | pass^3 [95% CI] | Agent tokens in / out | Agent cost / conv. | Agent cost / pass | User-sim cost / conv. | Turn latency p50 / p95 | Agent model time / conv. p50 / p95 | Harness errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 40 | 85.8% [78%, 93%] | 70.0% [55%, 85%] | 103,138 / 3,024 | $0.0039 | $0.0046 | $0.0213 | 4.4 / 17.0 s | 30 / 73 s | 0 |
| Router | 40 | 76.7% [65%, 88%] | 65.0% [50%, 80%] | 78,418 / 3,494 | $0.0046 | $0.0060 | $0.0211 | 6.7 / 15.0 s | 41 / 85 s | 0 |
| Guarded | 40 | 76.7% [65%, 88%] | 65.0% [50%, 80%] | 93,018 / 3,366 | $0.0040 | $0.0052 | $0.0231 | 4.7 / 12.1 s | 34 / 66 s | 0 |
<!-- /results:designs -->

<!-- results:paired -->
| Comparison | Δ pass^1 [95% CI] | Inside MDD (13%)? | Δ pass^3 [95% CI] | Δ agent cost / conv. | Δ agent input tokens | Δ agent model time / conv. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Router minus baseline | -9.2 pp [-20.0 pp, +0.8 pp] | yes | -5.0 pp [-22.5 pp, +12.5 pp] | $0.0007 [$0.0003, $0.0009] | -24,720 | 11.2 s [6.8, 15.3] |
| Guarded minus baseline | -9.2 pp [-20.0 pp, +0.8 pp] | yes | -5.0 pp [-22.5 pp, +12.5 pp] | $0.0001 [$-0.0004, $0.0005] | -10,120 | 2.0 s [-2.8, 6.9] |
<!-- /results:paired -->

Reading. Neither alternative design is distinguishable from the baseline with 40 tasks and three
runs: both point estimates are 9.2 points lower, and both intervals reach just above zero. Costs
and latency differences are detectable where pass rates are not. The router read about 24,700
fewer agent input tokens per conversation but cost $0.0007 more and spent 11.2 s more in the agent
model, because of the extra routing call per customer message; how much of the cost difference
comes from lower prompt-cache reuse was not broken down. The router chose a different specialist
within the same conversation in 77 of 120 conversations. The guards blocked 41 write calls in 31
of 120 conversations, and 68% of those conversations still passed; 3 of the 41 blocks stopped the
task's own expected action (airline:19, all three runs; see negative results).

## Error analysis

Every failed conversation is assigned one category by comparing the write calls the agent made
with the task's expected actions and the reward's parts (`evalrel.analysis.classify_failure`).
Up to three example traces per category and design are in [`bench/traces/`](bench/traces/):
34 traces; four categories have three or more, and two (required information not communicated,
unrequested or forbidden write) occurred only once in all 360 design-study conversations.

<!-- results:errors -->
| Failure category | Baseline (runs 1-3) | Router | Guarded |
| --- | ---: | ---: | ---: |
| required information not communicated | 1 | 0 | 0 |
| required write not made | 1 | 6 | 9 |
| transferred instead of acting | 1 | 6 | 4 |
| unrequested or forbidden write | 0 | 0 | 1 |
| wrong write arguments | 11 | 5 | 11 |
| wrong write tool | 3 | 11 | 3 |
| total failures / conversations | 17/120 | 28/120 | 28/120 |
<!-- /results:errors -->

Reading. The baseline's failures are mostly wrong arguments to the right write call (11 of 17),
such as the wrong item variant or payment method. The router fails differently: wrong write tool
(11) and handing the customer to a human instead of acting (6), consistent with specialists that
see only part of the tools and policy. The guarded agent's main new failure is not making the
required write at all (9), which follows a block or the shortened policy.

## Negative results

- Neither the router nor the code guards improved on the single-prompt baseline. Both point
  estimates are lower (-9.2 points) and neither difference is detectable at this sample size.
- No LLM judge agreed with the reward well enough to replace it: kappa 0.03 to 0.19 across both
  judges and both modes, and final-reply mode was the worst (0.03 and 0.09).
- The most stable judge was the least useful. Qwen3-235B on full trajectories was the most
  stable judge (1 of 120 verdicts changed over five repeats) and almost never failed anything,
  so its consistency carried no information.
- The tau2 reward cannot see procedure. All 30 conversations with the identity and ownership
  lookups removed still received reward 1, because the database ends in the same state.
- A code guard blocked a correct action. In airline:19 the customer said "I'm actually not
  feeling well" and asked to cancel under travel insurance; the guard looks for words such as
  "sick", "ill" or "health" in the customer's messages, did not match, and blocked the expected
  cancellation in all three runs. Keyword rules for reasons stated in free text are brittle.
- Memoising one party to hold it fixed worked only partly: 38% of the agent's calls and 17% of
  the user simulator's were answered from the store.

## Cost and spend

<!-- results:pilot -->
Pilot (written before the full run): 6 tasks (first 3 retail + first 3 airline of the selection) x 1 trial x 3 designs = 18 conversations; 5 conversations x 2 modes x 2 repeats per judge. Mean cost per conversation: baseline $0.0222, router $0.0230, guarded $0.0232. Estimate for the whole plan: $31.52 against a $35 cap.
<!-- /results:pilot -->

<!-- results:spend -->
| Component | USD |
| --- | ---: |
| judges/qwen3-235b | $2.05 |
| judges/sonnet-5.5 | $7.38 |
| pilot_and_smoke | $0.73 |
| simulations/agent_fixed | $4.06 |
| simulations/baseline | $5.08 |
| simulations/guarded | $3.24 |
| simulations/router | $3.08 |
| simulations/user_fixed | $4.01 |
| Total Bedrock | $29.62 |
| Hugging Face Jobs | $0.00 |
<!-- /results:spend -->

Judge calls:

<!-- results:judgecost -->
| Judge / mode | Calls | Cost | Per call | Latency p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-235b/final | 1045 | $0.55 | $0.0005 | 0.8 s | 1.8 s |
| qwen3-235b/trajectory | 1045 | $1.50 | $0.0014 | 1.0 s | 2.0 s |
| sonnet-5.5/final | 1045 | $1.97 | $0.0019 | 1.4 s | 3.0 s |
| sonnet-5.5/trajectory | 1045 | $5.40 | $0.0052 | 1.4 s | 3.5 s |
<!-- /results:judgecost -->

Prices used (USD per million tokens, read on 2026-12-11). The Bedrock pricing page did not render
the Claude rows, so Claude prices are Anthropic's list prices
([source](https://platform.claude.com/docs/en/about-claude/pricing)) with the 10% premium for
regional endpoints; Qwen prices are from the [Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/),
which listed them only for the Sydney region.

<!-- results:prices -->
| Model | Input | Output | Cache write | Cache read |
| --- | ---: | ---: | ---: | ---: |
| us.anthropic.claude-haiku-5-5 | 0.11 | 0.55 | 0.1375 | 0.011 |
| us.anthropic.claude-haiku-4-5-20251001-v1:0 | 1.1 | 5.5 | 1.375 | 0.11 |
| us.anthropic.claude-sonnet-4-6 | 3.3 | 16.5 | 4.125 | 0.33 |
| us.anthropic.claude-sonnet-5-5 | 2.2 | 11.0 | 2.75 | 0.11 |
| qwen.qwen3-235b-a22b-2507-v1:0 | 0.2266 | 0.9064 | 0.2266 | 0.2266 |
| qwen.qwen3-32b-v1:0 | 0.1545 | 0.618 | 0.1545 | 0.1545 |
<!-- /results:prices -->

## Decisions and trade-offs

| Decision | Alternative considered | Reason |
| --- | --- | --- |
| Official tau2 v2.0.0 orchestrator, user simulator and evaluator; intercept model calls at one function | Re-implement the conversation loop | The aim is to measure the benchmark as others run it. |
| Substring communicate scoring; exclude tasks with LLM-graded assertions | tau2 defaults | A judge study needs a ground truth with no LLM in it. |
| Memoise one party to hold it fixed | Seed or temperature 0 | Bedrock has neither a seed nor (for Haiku 5.5 and Sonnet 5.5) a temperature. |
| Paired tests and bootstrap over tasks | Unpaired tests over conversations | Tasks differ far more than runs do; pairing removes the task effect, and runs of one task are not independent. |
| MDD by simulation from the observed per-task rates | Normal-approximation formula | Rates near 0 and 1 and a small task count make the formula unreliable. |
| Judges on baseline runs 1 to 3, five repeats each | All five runs, one repeat | Drift is one of the questions; five repeats on 120 items fit the budget. |
| boto3 Converse for judges | litellm | Direct control of cache points and of Sonnet 5.5's thinking switch. |
| Planted flaws by replaying edited tool calls | Editing tool outputs by hand | Re-execution keeps every tool result consistent with the edit and lets tau2 re-score it. |
| Processes, not threads, for simulations | 8 threads in one process | tau2 copies the domain database many times per conversation; threads serialised on the interpreter lock (about 0.5 conversations per minute against about 10 with processes). |
| No agent framework | LangGraph or similar | The designs are 100 to 200 lines each on top of tau2's own agent class; a framework would add a second orchestration layer between the benchmark and the model. |

## Architecture

![Architecture: task selection, sharded arm runner, tau2 orchestrator, gateway, Bedrock; traces, reward, planted flaws and judges feed the analysis, which writes the results files, README tables and viewer data. Red dashed arrows: throttling retries, the spend cap and harness errors.](doc/architecture.svg)

Generated by [`doc/make_architecture.py`](doc/make_architecture.py) (editable
[`doc/architecture.excalidraw`](doc/architecture.excalidraw)). Details in
[`doc/system_design.md`](doc/system_design.md); HTTP endpoints in [`doc/api.md`](doc/api.md).

The results viewer (`make report` to build `ui/data/` from the committed traces, then `make serve`
and http://localhost:8000) shows the task-by-trial grid for
each arm, sortable by flip rate; selecting a cell opens that conversation with its tool calls, the
database changes against the expected ones, and each judge's five verdicts beside the reward.

## Reproducing

```bash
make setup                 # uv sync --extra bench: package, pinned tau2-bench, dev tools
make data                  # tau2 v2.0.0 data files, SHA-256 checked
make test                  # unit + integration tests, offline (scripted model calls)
make report                # recompute results, README tables and viewer data from bench/raw/
export AWS_PROFILE=<profile> AWS_REGION=us-west-2
make bench-pilot           # 6 tasks x 1 run x 3 designs on Bedrock
make bench                 # everything, about $30; resumable
```

Raw traces are committed compressed as `bench/raw/*.jsonl.gz`; `make report` unpacks them.
`ScriptedJudgeClient` and the scripted completion function are used only by the tests.

## What was not run or verified

- One agent model (Claude Haiku 5.5) and one user-simulator model (Claude Sonnet 4.6). The noise
  figures describe this pairing on these 40 tasks, not tau2-bench in general; other models may vary
  more or less between runs.
- The split between agent and user-simulator variation is partial. Bedrock has no sampling seed and
  rejects a temperature for Haiku 5.5, so "held fixed" means memoised: the fixed party repeats its
  first reply only for inputs it has already seen. Variation that starts in the free party and
  then changes the fixed party's input is counted against the free party; how much of the
  remaining variation is Bedrock-side nondeterminism (the user simulator runs at temperature 0
  and still varies) was not separated.
- Judges are compared with the tau2 reward, not with human labels. The reward checks the final
  database and required strings; it does not check procedure. A judge that fails a conversation
  the reward passed is therefore not necessarily wrong (see the skipped-verification flaw).
- The three graded runs of a task are not independent, so the judge intervals, which bootstrap
  over conversations, are somewhat narrower than they should be.
- The minimum detectable difference assumes a uniform shift on the logit scale. A change that
  helps some tasks and hurts others (as the guarded design may) has a different power curve.
- Only the 20 airline and 20 retail tasks were run; the retail sample excludes tasks with
  LLM-graded assertions, which may be harder than the rest.
- Prices are list prices read on 2026-12-11 and recorded in `src/evalrel/pricing.py`; the Claude
  rows of the Bedrock pricing page did not render, so Claude prices are Anthropic's list price
  plus the 10% regional-endpoint premium. Actual billed amounts were not checked against the AWS
  bill.
- The Dockerfile and docker-compose.yml were written but not built. The FastAPI app was run
  locally and exercised by the tests; it was not deployed.
- Hugging Face Jobs were not used.

## Licence

MIT. tau2-bench is MIT-licensed by Sierra Research; its data is downloaded, not redistributed.
