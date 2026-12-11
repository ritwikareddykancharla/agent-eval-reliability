# Unbuilt and untested: Docker is not installed on the machine this was written on.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    AWS_REGION=us-west-2 \
    TAU2_DATA_DIR=/app/data/tau2-v2.0.0

# Dependencies first so the layer is cached when only source changes. The bench extra pulls the
# pinned tau2-bench release, needed only for the benchmark service.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra bench --no-install-project

COPY src ./src
COPY bench ./bench
COPY ui ./ui
RUN uv sync --frozen --no-dev --extra bench && uv run --no-dev python bench/fetch_tau2_data.py

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uv", "run", "--no-dev", "uvicorn", "evalrel.api:app", "--host", "0.0.0.0", "--port", "8000"]
