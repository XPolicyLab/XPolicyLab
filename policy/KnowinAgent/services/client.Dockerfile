FROM node:22-bookworm-slim
ARG CODEX_VERSION=0.169.0
RUN test -n "$CODEX_VERSION" && npm install --global "@openai/codex@$CODEX_VERSION" && npm cache clean --force
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates git && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
