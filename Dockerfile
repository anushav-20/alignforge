# ---- Stage 1: build a wheel and install dependencies (CPU-only PyTorch keeps the image small) ----
FROM python:3.12-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY alignforge ./alignforge
RUN pip install --no-cache-dir ".[viz]"

# ---- Stage 2: slim, non-root runtime ----
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin /usr/local/bin
WORKDIR /app
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app docs ./docs
COPY --chown=app:app configs ./configs
USER app
ENV PYTHONUNBUFFERED=1
CMD ["python", "scripts/run_pipeline.py", "--quick"]
