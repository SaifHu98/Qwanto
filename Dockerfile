# Multi-stage Dockerfile for Qwanto Native CPU Inference + OpenAI Gateway
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    clang \
    libomp-dev \
    python3 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY c ./c
COPY Makefile ./Makefile

# Build native qwnrun binary (portable x86-64/host fallback if AVX2 is unsupported)
RUN make -C c CC=gcc qwnrun

FROM ubuntu:22.04 AS runner

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PORT=8000
ENV HOST=127.0.0.1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libomp5 \
    python3 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/c ./c
COPY docs/model-manifest.json ./docs/model-manifest.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

# Pass --model /path/to/model.qwn at runtime (models are never baked into images).
# For non-loopback container networking, override --host 0.0.0.0 and set QWANTO_API_KEY.
ENTRYPOINT ["python3", "c/openai_server.py"]
CMD ["--host", "127.0.0.1", "--port", "8000"]
