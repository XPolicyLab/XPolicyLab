#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/training_common.sh"
case "${1:-}" in
  self-distill|prepare-vpp2) exec "$python_bin" -m logic_s0_5.sandbox "$@" ;;
  convert|prepare) exec "$python_bin" -m vpp2.cli "$@" ;;
  -h|--help) echo "Usage: bash process_data.sh {convert|prepare|self-distill|prepare-vpp2} [arguments]" ;;
  *) echo "Usage: bash process_data.sh {convert|prepare|self-distill|prepare-vpp2} [arguments]" >&2; exit 2 ;;
esac
