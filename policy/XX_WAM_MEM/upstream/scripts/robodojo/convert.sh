#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec "$python_bin" -m xx_wam_mem.cli convert "$@"
