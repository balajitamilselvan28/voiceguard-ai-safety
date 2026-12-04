FROM ghcr.io/astral-sh/uv:0.8.15 AS uv

FROM python:3.12.4-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app
COPY --from=uv /uv /uvx /usr/local/bin/

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 10001 voiceguard \
    && mkdir -p /data \
    && chown -R voiceguard:voiceguard /app /data

FROM base AS runtime
ENV VOICEGUARD_DATABASE_PATH=/data/voiceguard.sqlite3
USER voiceguard
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2); assert response.status == 200 and json.load(response) == {'status': 'ok'}"]
CMD ["uvicorn", "voiceguard.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS test
COPY tests ./tests
COPY scripts ./scripts
COPY data ./data
RUN uv sync --frozen --group dev \
    && chown -R voiceguard:voiceguard /app
USER voiceguard
CMD ["sh", "-c", "pytest -q && python scripts/smoke_test.py"]
