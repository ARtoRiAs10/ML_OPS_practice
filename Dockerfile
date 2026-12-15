FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
RUN groupadd -r app && useradd -r -g app app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src ./src
# Train a checksum-verified artifact at build time (synthetic, seeded, ~seconds).
RUN PYTHONPATH=/app/src python -m mlops_practice.cli train --samples 2000 && chown -R app:app /app/artifacts
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "mlops_practice.serving:app", "--host", "0.0.0.0", "--port", "8000"]
