#!/usr/bin/env bash
# KnowinAgent requires no training or finetuning.
# It uses only official unmodified pretrained perception checkpoints (Ruicheng/moge-3-vitg, facebook/sam3)
# and an interactive frontier LLM API at evaluation time.
set -euo pipefail

echo "[KnowinAgent][TRAIN] no training step required; KnowinAgent uses official public pretrained perception models and zero-knowledge test-time program synthesis."
