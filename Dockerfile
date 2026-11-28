FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn irisops.app:app --host 127.0.0.1 --port 8000 & exec streamlit run src/irisops/web.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
