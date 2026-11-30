FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/reprolens

COPY pyproject.toml README.md ./
COPY reprolens ./reprolens
COPY data ./data

RUN python -m pip install --default-timeout=300 --retries=5 . \
    && groupadd --system reprolens \
    && useradd --system --gid reprolens --home-dir /nonexistent \
        --shell /usr/sbin/nologin reprolens \
    && chown -R reprolens:reprolens /opt/reprolens

USER reprolens

ENTRYPOINT ["reprolens"]
CMD ["--help"]
