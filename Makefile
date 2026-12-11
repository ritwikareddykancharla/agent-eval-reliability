# Bedrock targets need AWS credentials with Bedrock access in us-west-2, for example
#   export AWS_PROFILE=<profile> AWS_REGION=us-west-2
.PHONY: setup data test lint bench-pilot bench report serve diagram

setup:            ## install the package, the pinned tau2-bench and dev tools
	uv sync --extra bench

data:             ## download the tau2 v2.0.0 domain data and check SHA-256 sums
	uv run python bench/fetch_tau2_data.py

test:             ## unit and integration tests (offline; tau2 tests skip if tau2 or data is missing)
	uv run pytest -q

lint:
	uv run ruff check src tests bench doc
	uv run ruff format --check src tests bench

bench-pilot: data ## 6 tasks x 1 trial x 3 designs on Bedrock (about $0.45), for the cost estimate
	for a in baseline router guarded; do \
	  uv run python bench/run_arm.py --arm $$a --k 1 --limit 3 --out bench/raw/pilot_$$a.jsonl; \
	done

bench: data       ## full run: simulations, planted flaws, judges, analysis, README tables, viewer data
	bench/run_bedrock.sh
	uv run python bench/make_planted.py
	uv run python bench/run_judges.py --concurrency 4
	$(MAKE) report
	gzip -kf bench/raw/*.jsonl

report: data      ## recompute results from bench/raw/ without any model call
	uv run python bench/unpack_raw.py
	uv run python bench/analyze.py
	uv run python bench/render_readme.py
	uv run python bench/build_ui_data.py

serve:            ## results viewer and API on http://localhost:8000
	uv run uvicorn evalrel.api:app --port 8000

diagram:
	python3 doc/make_architecture.py
	node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg
