#!/usr/bin/env bash
# Full Bedrock run of the simulations for all three studies. Resumable: finished (task, trial)
# pairs are skipped. tau2 spends several CPU-seconds per conversation (database copies), so each
# arm is split across NSHARDS processes; each process sends at most CONC requests at a time, and
# NSHARDS x CONC stays at or below 8 (the judges, when run alongside, use the rest).
# Spend is capped by bench/run_arm.py (--cap, default $35), counted across processes.
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION="${AWS_REGION:-us-west-2}"
NSHARDS="${NSHARDS:-6}"
CONC="${CONC:-1}"
run() {  # arm k
  for i in $(seq 0 $((NSHARDS - 1))); do
    uv run python bench/run_arm.py --arm "$1" --k "$2" --shard "$i" --nshards "$NSHARDS" \
      --workers "${WORKERS:-2}" --concurrency "$CONC" &
  done
  wait
}
run baseline 5
run agent_fixed 5
run user_fixed 5
run router 3
run guarded 3
