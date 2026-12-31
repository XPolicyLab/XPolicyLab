#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/training_common.sh"
exec "$python_bin" -m vpp2.cli init-action "$@"
