FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
COPY agents ./agents
COPY extractors ./extractors
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir ".[api,free,gcs]" \
    && /opt/venv/bin/pip uninstall -y invoice-guard-agent \
    && ! ls -d /opt/venv/lib/python3.12/site-packages/src /opt/venv/lib/python3.12/site-packages/extractors 2>/dev/null

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app \
    && mkdir /data /data/logs && chown -R app /data
COPY --from=build /opt/venv /opt/venv
# The code locates logs and memory relative to its own files, so run it from /app and
# point those writable paths at the /data volume.
COPY src /app/src
COPY agents /app/agents
COPY extractors /app/extractors
RUN rm -rf /app/logs /app/src/memory.json /app/src/idp_memory.json \
    && ln -s /data/logs /app/logs \
    && ln -s /data/memory.json /app/src/memory.json \
    && ln -s /data/idp_memory.json /app/src/idp_memory.json
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 IDP_API_DIR=/data/uploads
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
