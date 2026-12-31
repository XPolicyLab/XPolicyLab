#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/paths.sh"
if [[ $# -lt 10 || $1 != RoboDojo || $3 != s020000 || $4 != arx_x5 || $5 != ee ]]; then
    echo "Usage: $0 RoboDojo TASK s020000 arx_x5 ee SEED GPU CLIENT_ENV ADDITIONAL_INFO PORT [HOST]" >&2
    exit 2
fi
# websockets honors system HTTP proxy settings, even for local policy servers.
policy_host="${11:-localhost}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},localhost,127.0.0.1,::1,$policy_host"
export NO_PROXY="$no_proxy"
exec bash "$xpl_root/utils/setup_env_client.sh" "$xpl_root/utils" "$policy_dir/deploy.yml" \
    "$8" "${10}" "$1" "$2" "$4" XX_WAM_MEM "$9" "$(dirname "$xpl_root")" "$6" "$7" "$policy_host"
