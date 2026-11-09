FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Dependencies first, for layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra openai --no-install-project

COPY src ./src
COPY config ./config
COPY scripts/traffic.py ./scripts/traffic.py
RUN uv sync --frozen --no-dev --extra openai

RUN useradd --system --uid 10001 --no-create-home gateway
USER 10001

ENV PATH=/app/.venv/bin:$PATH \
    GATEWAY_CONFIG=/app/config/gateway.fake.yaml
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"]

CMD ["llm-gateway", "serve", "--host", "0.0.0.0", "--port", "8080"]
