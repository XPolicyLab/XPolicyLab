#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REX_M1_PREVIEW_CONDA_ENV="${VLA_DELTA_CONDA_ENV:-vla_delta_preview}"
exec bash "$here/../Rex_M1_preview/install.sh"
