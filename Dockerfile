# Ubuntu 24.04 ships Python 3.12, the version this project uses.
FROM ubuntu:24.04 AS build
RUN apt-get update -q && apt-get install -yq --no-install-recommends python3 python3-pip
RUN pip install --break-system-packages --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra service --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra service --no-editable

# No tender documents and no keys in here: documents come from a mounted private bucket and the key
# from Secret Manager.
FROM ubuntu:24.04
# Tesseract reads scanned PDF pages.
RUN apt-get update -q \
    && apt-get install -yq --no-install-recommends ca-certificates python3 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1001 --no-create-home app && mkdir /data && chown app /data
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY golden/manifest.csv golden/manifest.csv
USER app
ARG COMMIT=unknown
ENV TENDERLENS_COMMIT=$COMMIT DATA_DIR=/data PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH
CMD ["sh", "-c", "exec uvicorn --factory tenderlens.api:from_env --host 0.0.0.0 --port ${PORT:-8080}"]
