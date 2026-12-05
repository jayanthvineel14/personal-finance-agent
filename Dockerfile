# Build stage: install the package and its dependencies into a virtual environment.
FROM python:3.12-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY pyproject.toml README.md LICENSE ./
COPY finance_agent ./finance_agent
RUN pip install --no-cache-dir .

# Runtime stage: the virtual environment only, running as an unprivileged user.
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FINANCE_AGENT_DB=/data/finance.db

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data \
    && chown app:app /data

COPY --from=build /opt/venv /opt/venv
WORKDIR /app
# Fictional demo data for `finance_agent.cli seed-demo`; owned by root, so read-only for the app user.
COPY sample_data ./sample_data

USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"]

# Secrets (FINANCE_AGENT_TOKEN, FIELD_ENCRYPTION_KEY, API keys) are supplied at run time, never baked in.
CMD ["uvicorn", "finance_agent.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
